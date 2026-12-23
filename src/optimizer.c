/*
 * optimizer.c - AdamW optimizer and the choice of which parameter ranges are trainable.
 * (part of the stacked GPT program; shared declarations are in sgpt.h)
 *
 * Training minimises the loss by gradient descent: w <- w - lr * (direction from gradient).
 * Plain SGD uses the raw gradient; AdamW (Loshchilov & Hutter) adapts the step per weight and
 * decouples weight decay. See adamw_step for the formulas. The optimizer state (m, v) lives
 * in Model, one number per parameter, and is reset at the start of every stacking stage
 * (train_steps) because the weights it described have changed meaning (new layers were added).
 *
 * Which parameters train is expressed as a list of Ranges (trainable_ranges), so frozen
 * parts cost nothing: no contribution to the clipping norm, no moment update, no weight change.
 */
#include "sgpt.h"

/* ------------------------------------------------------------------ optimizer */
/* Which slices of the flat parameter array get updated at this stage of stacking.
 * ft = first trainable layer, n_act = current depth, train_emb = also train wte.
 * Because every layer's 12 tensors are contiguous (see layout() in model.c), one layer is
 * ONE Range starting at ln1w with length layer_size(). The layers [ft, n_act) are trained;
 * layers below ft (frozen) and layers >= n_act (not yet active, still untouched) are left out.
 * The final layernorm (lnfw then lnfb, 2C numbers, adjacent in memory) is always trained.
 * Returns the number of ranges written to r (at most MAXL + 2). Excluding a range matters:
 * adamw_step skips it entirely, so frozen weights stay bit-identical and cost no optimizer work. */
static Range rg(const real *base, const real *p, size_t len, real lm, int rows, int cols)
{
    return (Range){(size_t)(p - base), len, lm, rows, cols};
}

int trainable_ranges(Model *M, int ft, int n_act, int train_emb, Range *r)
{
    int n = 0;
    const Config *c = &M->c;
    const real *base = M->params;
    size_t C = (size_t)c->C;
    /* layer-wise learning rates: the top layer (n_act-1) and the final layernorm use the full lr, every layer
     * below multiplies by layer_decay once more, the embedding matrix is treated as layer "-1" */
    if (train_emb)
        r[n++] = rg(base, M->P.wte, (size_t)c->V * C, (real)pow(topt.layer_decay, n_act), 0, 0);
    for (int l = ft; l < n_act; l++)
    {
        real lm = (real)pow(topt.layer_decay, n_act - 1 - l);
        if (!M->optim)
            r[n++] = rg(base, M->P.l[l].ln1w, layer_size(c), lm, 0, 0); /* AdamW: the whole layer is one range */
        else
        {
            /* Muon: the four weight matrices get their own ranges (they are updated as matrices); everything
             * between them (layernorm gains, biases) stays on AdamW. Layer layout, see layout() in model.c:
             * ln1w ln1b | qkvw | qkvb | apw | apb ln2w ln2b | fcw | fcb | fpw | fpb */
            r[n++] = rg(base, M->P.l[l].ln1w, 2 * C, lm, 0, 0);
            r[n++] = rg(base, M->P.l[l].qkvw, 3 * C * C, lm, (int)(3 * C), (int)C);
            r[n++] = rg(base, M->P.l[l].qkvb, 3 * C, lm, 0, 0);
            r[n++] = rg(base, M->P.l[l].apw, C * C, lm, (int)C, (int)C);
            r[n++] = rg(base, M->P.l[l].apb, 3 * C, lm, 0, 0);
            r[n++] = rg(base, M->P.l[l].fcw, 4 * C * C, lm, (int)(4 * C), (int)C);
            r[n++] = rg(base, M->P.l[l].fcb, 4 * C, lm, 0, 0);
            r[n++] = rg(base, M->P.l[l].fpw, 4 * C * C, lm, (int)C, (int)(4 * C));
            r[n++] = rg(base, M->P.l[l].fpb, C, lm, 0, 0);
        }
    }
    r[n++] = rg(base, M->P.lnfw, 2 * C, 1, 0, 0);
    return n;
}

/* ---- Muon ----
 * AdamW rescales every weight's update separately. For a weight MATRIX that is a poor fit: gradients of a
 * matrix are usually dominated by a few directions (a low-rank, "spiky" matrix), so most of the update goes
 * into directions that were already learning fast. Muon instead takes the matrix of (momentum) gradients G,
 * and replaces it by the nearest matrix with all singular values equal to 1 (its "orthogonalization"):
 *       G = U S V^T   ->   U V^T
 * Every direction then moves by the same amount, including the weak ones. Computing the SVD would be slow;
 * instead a few Newton-Schulz iterations push all singular values toward 1 using only matrix multiplies:
 *       X <- a X + (b A + c A^2) X      with  A = X X^T      (a, b, c) = (3.4445, -4.7750, 2.0315)
 * The coefficients are chosen so that 5 iterations bring the singular values of a normalised X into about
 * [0.7, 1.15], which is all that is needed (it does not have to converge exactly). X is first divided by its
 * Frobenius norm so that all singular values start <= 1, and the matrix is turned so that it has fewer rows
 * than columns (then A is the small side).
 * Only the hidden 2-D weight matrices use Muon. Embeddings, layernorm gains and biases stay on AdamW. */
static void mm(real *Cm, const real *A, const real *B, int m, int k, int n) /* Cm(m x n) = A(m x k) * B(k x n) */
{
#pragma omp parallel for
    for (int i = 0; i < m; i++)
    {
        real *ci = Cm + (size_t)i * n;
        for (int j = 0; j < n; j++)
            ci[j] = 0;
        for (int p = 0; p < k; p++)
        {
            real a = A[(size_t)i * k + p];
            const real *bp = B + (size_t)p * n;
            for (int j = 0; j < n; j++)
                ci[j] += a * bp[j];
        }
    }
}
static void mmt(real *A, const real *X, int m, int n) /* A(m x m) = X(m x n) * X^T */
{
#pragma omp parallel for
    for (int i = 0; i < m; i++)
        for (int j = 0; j < m; j++)
        {
            real s = 0;
            const real *xi = X + (size_t)i * n, *xj = X + (size_t)j * n;
            for (int p = 0; p < n; p++)
                s += xi[p] * xj[p];
            A[(size_t)i * m + j] = s;
        }
}
/* In place: X (rows x cols, row-major) -> approximately U V^T. */
void muon_orthogonalize(real *X, int rows, int cols)
{
    int tr = rows > cols, m = tr ? cols : rows, n = tr ? rows : cols;
    real *Y = malloc((size_t)m * n * sizeof(real)), *A = malloc((size_t)m * m * sizeof(real));
    real *B = malloc((size_t)m * m * sizeof(real)), *Tm = malloc((size_t)m * n * sizeof(real));
    double sq = 0;
    for (int i = 0; i < m; i++)
        for (int j = 0; j < n; j++)
        {
            real v = tr ? X[(size_t)j * cols + i] : X[(size_t)i * cols + j]; /* Y = X, or X transposed */
            Y[(size_t)i * n + j] = v;
            sq += (double)v * v;
        }
    real inv = (real)(1.0 / (sqrt(sq) + 1e-7));
    for (size_t i = 0; i < (size_t)m * n; i++)
        Y[i] *= inv;
    const real a = (real)3.4445, b = (real)-4.7750, c = (real)2.0315;
    for (int it = 0; it < 5; it++)
    {
        mmt(A, Y, m, n);      /* A = Y Y^T */
        mm(B, A, A, m, m, m); /* A^2 */
        for (size_t i = 0; i < (size_t)m * m; i++)
            B[i] = b * A[i] + c * B[i]; /* b A + c A^2 */
        mm(Tm, B, Y, m, m, n);          /* (b A + c A^2) Y */
        for (size_t i = 0; i < (size_t)m * n; i++)
            Y[i] = a * Y[i] + Tm[i];
    }
    for (int i = 0; i < m; i++)
        for (int j = 0; j < n; j++)
        {
            real v = Y[(size_t)i * n + j];
            if (tr)
                X[(size_t)j * cols + i] = v;
            else
                X[(size_t)i * cols + j] = v;
        }
    free(Y);
    free(A);
    free(B);
    free(Tm);
}
/* One Muon update of the matrix in range r. M->m holds the momentum buffer (M->v is not used).
 *   buf = mu buf + g;   u = g + mu buf  (Nesterov);   u <- orthogonalize(u);
 *   w -= lr * ( 0.2 sqrt(max(rows, cols)) * u  +  wd * w )
 * An orthogonalized matrix has entries of size about 1/sqrt(max(rows, cols)); the factor 0.2 sqrt(max(..))
 * rescales them to the size of a typical AdamW update (about 0.2 per weight), so the SAME learning rate
 * works for Muon and AdamW and the layers on AdamW and on Muon train at a comparable speed. */
static void muon_matrix(Model *M, const Range *r, real lrk, real wd, real coef)
{
    const real mu = (real)0.95;
    size_t n = r->len;
    real *u = malloc(n * sizeof(real));
    for (size_t i = 0; i < n; i++)
    {
        real g = M->grads[r->off + i] * coef;
        M->m[r->off + i] = mu * M->m[r->off + i] + g;
        u[i] = g + mu * M->m[r->off + i];
    }
    muon_orthogonalize(u, r->rows, r->cols);
    real scale = (real)0.2 * sqrt((real)(r->rows > r->cols ? r->rows : r->cols));
    for (size_t i = 0; i < n; i++)
        M->params[r->off + i] -= lrk * (scale * u[i] + wd * M->params[r->off + i]);
    free(u);
}

/* One AdamW update over the given ranges.
 *   m = b1 m + (1-b1) g                 running mean of gradients        (momentum)
 *   v = b2 v + (1-b2) g^2               running mean of squared gradients (per-weight scale)
 *   mhat = m / (1 - b1^t), vhat = v / (1 - b2^t)    bias correction: m and v start at 0, so
 *                                       early on they are biased toward 0; t = step count (1-based)
 *   w -= lr * ( mhat / (sqrt(vhat) + eps) + wd * w )
 * The step is the gradient divided by its typical size, so every weight moves about lr per
 * step regardless of gradient scale. Weight decay wd * w is DECOUPLED: it is added outside the
 * adaptive normalisation (not folded into g as L2 regularisation would be), so it shrinks
 * weights at a fixed rate. Here it is applied uniformly to every trainable parameter,
 * biases and layernorm gains included (no exclusion list); train_steps passes wd = 0 anyway.
 * clip > 0: gradient clipping by GLOBAL norm: if ||g|| (over all trainable ranges) exceeds clip,
 * every gradient is scaled by clip/||g||. This keeps the direction but bounds the step after a
 * loss spike. Moments of parameters outside r are never touched.
 * Each range carries its own lr multiplier (Range.lrmul): that is how layer-wise learning rates work.
 * Ranges with rows > 0 are weight matrices of a Muon model and take the Muon update above instead. */
/* Measurements for the training log: the gradient norm of the latest step, and how often clipping was active since the last print. */
double opt_gnorm, opt_gmax;
long opt_clipped, opt_steps;
void adamw_step(Model *M, const Range *r, int nr, real lr, int t, real wd, real clip)
{
    double sq = 0; /* sum of g^2 over trainable params, in double for accuracy */
    for (int k = 0; k < nr; k++)
        for (size_t i = 0; i < r[k].len; i++)
        {
            double g = M->grads[r[k].off + i];
            sq += g * g;
        }
    real norm = sqrt((real)sq), coef = (clip > 0 && norm > clip) ? clip / norm : 1;
    opt_gnorm = (double)norm;
    if (opt_gnorm > opt_gmax)
        opt_gmax = opt_gnorm;
    opt_steps++;
    opt_clipped += coef < 1;
    /* b1: momentum horizon ~10 steps; b2: second-moment horizon ~20 steps (short, suits small runs) */
    const real b1 = 0.9, b2 = 0.95, eps = 1e-8;
    real c1 = 1 - pow(b1, t), c2 = 1 - pow(b2, t);
    for (int k = 0; k < nr; k++)
    {
        real lrk = lr * r[k].lrmul; /* this slice's own learning rate (layer-wise lr) */
        if (r[k].rows)
        {
            muon_matrix(M, &r[k], lrk, wd, coef);
            continue;
        } /* a weight matrix under Muon */
        for (size_t i = 0; i < r[k].len; i++)
        {
            size_t j = r[k].off + i;
            real g = M->grads[j] * coef;
            M->m[j] = b1 * M->m[j] + (1 - b1) * g;
            M->v[j] = b2 * M->v[j] + (1 - b2) * g * g;
            M->params[j] -= lrk * ((M->m[j] / c1) / (sqrt(M->v[j] / c2) + eps) + wd * M->params[j]);
        }
    }
}
