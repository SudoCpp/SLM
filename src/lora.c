/*
 * lora.c - LoRA (low-rank adapters): teach a model new things without overwriting what it knows.
 *
 * THE IDEA. A weight matrix W (say the 128 x 128 attention projection) normally changes in all
 * 16,384 places when you train, so new lessons can overwrite old ones ("catastrophic forgetting").
 * LoRA freezes the original matrix W0 and learns a small CORRECTION next to it:
 *
 *        W = W0 + s * B * A          A is [r][in], B is [out][r], r is small (4..16), s = alpha / r
 *
 * Only A and B are trained (r * (in + out) numbers instead of in * out). B starts at zero, so at the
 * beginning W == W0 and the model behaves exactly as before. Because W0 is never touched, the adapter
 * can be thrown away (/lora off) to get the old model back, saved as its own small file, or merged.
 *
 * HOW IT FITS THIS FRAMEWORK (the "materialize" trick). The forward and backward kernels, the KV-cache
 * generation and the model file all stay unchanged: M->params always holds the EFFECTIVE weights
 * W = W0 + s*B*A, so everything downstream just sees an ordinary model. Each training step then is:
 *   1. forward() / backward() as usual. backward() gives dW, the gradient w.r.t. the full matrix W.
 *   2. Chain rule through W = W0 + s*B*A:   dB = s * dW * A^T     dA = s * B^T * dW
 *   3. Clip the global norm of (dA, dB), take an Adam step on A and B only.
 *   4. Recompute W = W0 + s*B*A in M->params.
 * Everything else (embedding, layernorms, biases, and the W0 copies) stays frozen.
 *
 * Adapted matrices: per layer the four big ones, qkvw [3C][C], apw [C][C], fcw [4C][C], fpw [C][4C].
 * Memory cost: one extra copy of those matrices (W0) plus the tiny A, B and their Adam moments.
 * File format (.lora): "LORA1\0\0\0", ints (r, L, C, sizeof(real)), double alpha, uint64 hash of W0,
 * then A and B of every adapted matrix in order. The hash lets us warn if an adapter is loaded onto a
 * different base model than the one it was trained on.
 */
#include "sgpt.h"
#include "blas_helpers.h" /* optional CBLAS path, built only with -DHAVE_BLAS */

#define NM 4 /* adapted matrices per layer */

typedef struct
{
    int out, in;                       /* W is [out][in] */
    real *W, *dW;                      /* effective weight and its gradient, inside M->params / M->grads */
    real *W0;                          /* frozen copy of the original weight */
    real *A, *B;                       /* A [r][in], B [out][r] */
    real *gA, *gB, *mA, *vA, *mB, *vB; /* gradients and Adam moments of A and B */
} LMat;

struct Lora
{
    int r, L;
    double alpha;
    size_t C;
    int nm;
    LMat m[MAXL * NM];
};

static void mat_list(Model *M, Lora *Lr)
{
    size_t C = (size_t)M->c.C;
    int k = 0;
    for (int l = 0; l < M->c.L; l++)
    {
        real *w[NM] = {M->P.l[l].qkvw, M->P.l[l].apw, M->P.l[l].fcw, M->P.l[l].fpw};
        real *g[NM] = {M->G.l[l].qkvw, M->G.l[l].apw, M->G.l[l].fcw, M->G.l[l].fpw};
        int o[NM] = {(int)(3 * C), (int)C, (int)(4 * C), (int)C}, in[NM] = {(int)C, (int)C, (int)C, (int)(4 * C)};
        for (int j = 0; j < NM; j++, k++)
        {
            Lr->m[k].W = w[j];
            Lr->m[k].dW = g[j];
            Lr->m[k].out = o[j];
            Lr->m[k].in = in[j];
        }
    }
    Lr->nm = k;
}

/* W = W0 + s * B * A for one matrix. */
static void mat_apply(const LMat *m, int r, real s)
{
#ifdef HAVE_BLAS
    size_t nw = (size_t)m->out * (size_t)m->in;
    memcpy(m->W, m->W0, nw * sizeof(real));
    sgpt_gemm(CblasNoTrans, CblasNoTrans, m->out, m->in, r,
              s, m->B, r, m->A, m->in, (real)1.0, m->W, m->in);
#else
#pragma omp parallel for schedule(static)
    for (int o = 0; o < m->out; o++)
    {
        real *w = m->W + (size_t)o * m->in;
        const real *w0 = m->W0 + (size_t)o * m->in, *b = m->B + (size_t)o * r;
        for (int i = 0; i < m->in; i++)
            w[i] = w0[i];
        for (int k = 0; k < r; k++)
        {
            real sb = s * b[k];
            if (sb == 0)
                continue;
            const real *a = m->A + (size_t)k * m->in;
            for (int i = 0; i < m->in; i++)
                w[i] += sb * a[i];
        }
    }
#endif
}

/* Hash of the frozen base weights, to recognise the base model an adapter belongs to. */
static uint64_t base_hash(const Lora *Lr)
{
    uint64_t h = 1469598103934665603ULL;
    for (int k = 0; k < Lr->nm; k++)
    {
        const unsigned char *p = (const unsigned char *)Lr->m[k].W0;
        size_t n = (size_t)Lr->m[k].out * Lr->m[k].in * sizeof(real);
        for (size_t i = 0; i < n; i += 7)
        {
            h ^= p[i];
            h *= 1099511628211ULL;
        } /* every 7th byte is plenty for an identity check */
    }
    return h;
}

/* Turn LoRA on: copy W0, create A (random) and B (zero). Returns 0 on success. */
int lora_enable(Model *M, int r, double alpha)
{
    if (M->lora)
    {
        fprintf(stderr, "LoRA is already on (/lora off first)\n");
        return 1;
    }
    if (r < 1 || r > M->c.C)
    {
        fprintf(stderr, "LoRA rank must be 1..%d\n", M->c.C);
        return 1;
    }
    Lora *Lr = calloc(1, sizeof *Lr);
    Lr->r = r;
    Lr->alpha = alpha > 0 ? alpha : 2.0 * r;
    Lr->L = M->c.L;
    Lr->C = (size_t)M->c.C;
    mat_list(M, Lr);
    for (int k = 0; k < Lr->nm; k++)
    {
        LMat *m = &Lr->m[k];
        size_t nw = (size_t)m->out * m->in, na = (size_t)r * m->in, nb = (size_t)m->out * r;
        m->W0 = malloc(nw * sizeof(real));
        memcpy(m->W0, m->W, nw * sizeof(real));
        m->A = malloc(na * sizeof(real));
        m->B = calloc(nb, sizeof(real));
        m->gA = calloc(na, sizeof(real));
        m->gB = calloc(nb, sizeof(real));
        m->mA = calloc(na, sizeof(real));
        m->vA = calloc(na, sizeof(real));
        m->mB = calloc(nb, sizeof(real));
        m->vB = calloc(nb, sizeof(real));
        fill_normal(m->A, na, 1.0 / sqrt((double)m->in));
    }
    M->lora = Lr;
    printf("LoRA on: rank %d, alpha %g, %d matrices, %.3fM trainable adapter params (the base weights are frozen)\n",
           r, Lr->alpha, Lr->nm, lora_params(M) / 1e6);
    return 0;
}

size_t lora_params(const Model *M)
{
    size_t n = 0;
    const Lora *Lr = M->lora;
    if (!Lr)
        return 0;
    for (int k = 0; k < Lr->nm; k++)
        n += (size_t)Lr->r * (Lr->m[k].in + Lr->m[k].out);
    return n;
}
int lora_rank(const Model *M) { return M->lora ? M->lora->r : 0; }

/* Forget the Adam moments (called at the start of every train_steps / teach_pair, like the normal optimizer). */
void lora_reset_opt(Model *M)
{
    Lora *Lr = M->lora;
    if (!Lr)
        return;
    for (int k = 0; k < Lr->nm; k++)
    {
        LMat *m = &Lr->m[k];
        size_t na = (size_t)Lr->r * m->in, nb = (size_t)m->out * Lr->r;
        memset(m->mA, 0, na * sizeof(real));
        memset(m->vA, 0, na * sizeof(real));
        memset(m->mB, 0, nb * sizeof(real));
        memset(m->vB, 0, nb * sizeof(real));
    }
}

/* Gradients of A and B from dW (see the header): dB = s dW A^T, dA = s B^T dW. */
static void mat_grads(LMat *m, int r, real s)
{
#ifdef HAVE_BLAS
    sgpt_gemm(CblasNoTrans, CblasTrans, m->out, r, m->in,
              s, m->dW, m->in, m->A, m->in, (real)0.0, m->gB, r);
    sgpt_gemm(CblasTrans, CblasNoTrans, r, m->in, m->out,
              s, m->B, r, m->dW, m->in, (real)0.0, m->gA, m->in);
#else
#pragma omp parallel for schedule(static)
    for (int o = 0; o < m->out; o++)
    {
        const real *dw = m->dW + (size_t)o * m->in;
        for (int k = 0; k < r; k++)
        {
            const real *a = m->A + (size_t)k * m->in;
            double acc = 0;
            for (int i = 0; i < m->in; i++)
                acc += (double)dw[i] * a[i];
            m->gB[(size_t)o * r + k] = s * (real)acc;
        }
    }
#pragma omp parallel for schedule(static)
    for (int k = 0; k < r; k++)
    {
        real *ga = m->gA + (size_t)k * m->in;
        for (int i = 0; i < m->in; i++)
            ga[i] = 0;
        for (int o = 0; o < m->out; o++)
        {
            real sb = s * m->B[(size_t)o * r + k];
            if (sb == 0)
                continue;
            const real *dw = m->dW + (size_t)o * m->in;
            for (int i = 0; i < m->in; i++)
                ga[i] += sb * dw[i];
        }
    }
#endif
}

/* Gradients of A and B only (no update): used by the self test. */
void lora_grads(Model *M)
{
    Lora *Lr = M->lora;
    real s = (real)(Lr->alpha / Lr->r);
    for (int k = 0; k < Lr->nm; k++)
        mat_grads(&Lr->m[k], Lr->r, s);
}
/* Recompute M->params from W0, A, B (after changing A or B, loading, or turning LoRA on). */
void lora_apply(Model *M)
{
    Lora *Lr = M->lora;
    real s = (real)(Lr->alpha / Lr->r);
    for (int k = 0; k < Lr->nm; k++)
        mat_apply(&Lr->m[k], Lr->r, s);
}

/* One optimizer step on A and B (replaces adamw_step while LoRA is on). Uses the same Adam constants
 * and global-norm clip as adamw_step, and reports the gradient norm to the training log the same way. */
void lora_step(Model *M, real lr, int t, real clip)
{
    Lora *Lr = M->lora;
    int r = Lr->r;
    real s = (real)(Lr->alpha / r);
    double sq = 0;
    for (int k = 0; k < Lr->nm; k++)
    {
        LMat *m = &Lr->m[k];
        mat_grads(m, r, s);
        size_t na = (size_t)r * m->in, nb = (size_t)m->out * r;
        for (size_t i = 0; i < na; i++)
            sq += (double)m->gA[i] * m->gA[i];
        for (size_t i = 0; i < nb; i++)
            sq += (double)m->gB[i] * m->gB[i];
    }
    real norm = sqrt((real)sq), coef = (clip > 0 && norm > clip) ? clip / norm : 1;
    opt_gnorm = (double)norm;
    if (opt_gnorm > opt_gmax)
        opt_gmax = opt_gnorm;
    opt_steps++;
    opt_clipped += coef < 1;
    const real b1 = 0.9, b2 = 0.95, eps = 1e-8;
    real c1 = 1 - pow(b1, t), c2 = 1 - pow(b2, t);
    for (int k = 0; k < Lr->nm; k++)
    {
        LMat *m = &Lr->m[k];
        size_t na = (size_t)r * m->in, nb = (size_t)m->out * r;
        for (size_t i = 0; i < na; i++)
        {
            real g = m->gA[i] * coef;
            m->mA[i] = b1 * m->mA[i] + (1 - b1) * g;
            m->vA[i] = b2 * m->vA[i] + (1 - b2) * g * g;
            m->A[i] -= lr * ((m->mA[i] / c1) / (sqrt(m->vA[i] / c2) + eps));
        }
        for (size_t i = 0; i < nb; i++)
        {
            real g = m->gB[i] * coef;
            m->mB[i] = b1 * m->mB[i] + (1 - b1) * g;
            m->vB[i] = b2 * m->vB[i] + (1 - b2) * g * g;
            m->B[i] -= lr * ((m->mB[i] / c1) / (sqrt(m->vB[i] / c2) + eps));
        }
        mat_apply(m, r, s);
    }
}

static void lora_release(Lora *Lr)
{
    for (int k = 0; k < Lr->nm; k++)
    {
        LMat *m = &Lr->m[k];
        free(m->W0);
        free(m->A);
        free(m->B);
        free(m->gA);
        free(m->gB);
        free(m->mA);
        free(m->vA);
        free(m->mB);
        free(m->vB);
    }
    free(Lr);
}
/* Free the adapter and keep the weights as they are now (the correction becomes a permanent part of the model). */
void lora_merge(Model *M)
{
    if (!M->lora)
        return;
    lora_release(M->lora);
    M->lora = NULL;
}
/* Free the adapter AND restore the original base weights: the model is as it was before LoRA was turned on. */
void lora_disable(Model *M)
{
    Lora *Lr = M->lora;
    if (!Lr)
        return;
    for (int k = 0; k < Lr->nm; k++)
        memcpy(Lr->m[k].W, Lr->m[k].W0, (size_t)Lr->m[k].out * Lr->m[k].in * sizeof(real));
    lora_release(Lr);
    M->lora = NULL;
}
void lora_free(Model *M)
{
    if (M->lora)
    {
        lora_release(M->lora);
        M->lora = NULL;
    }
}

/* Save A and B (not the base) to a small file. Returns 0 on success. */
int lora_save(const Model *M, const char *path)
{
    const Lora *Lr = M->lora;
    if (!Lr)
        return 1;
    FILE *f = fopen(path, "wb");
    if (!f)
        return 1;
    int h[4] = {Lr->r, Lr->L, (int)Lr->C, (int)sizeof(real)};
    uint64_t hash = base_hash(Lr);
    fwrite("LORA1\0\0\0", 1, 8, f);
    fwrite(h, sizeof h, 1, f);
    fwrite(&Lr->alpha, sizeof(double), 1, f);
    fwrite(&hash, sizeof hash, 1, f);
    for (int k = 0; k < Lr->nm; k++)
    {
        const LMat *m = &Lr->m[k];
        fwrite(m->A, sizeof(real), (size_t)Lr->r * m->in, f);
        fwrite(m->B, sizeof(real), (size_t)m->out * Lr->r, f);
    }
    int bad = ferror(f);
    fclose(f);
    return bad;
}

/* Load an adapter onto the current model (turns LoRA on with the file's rank). The current weights become
 * the base W0, so load it onto the same base it was trained on; a different base gets a warning. 0 = ok. */
int lora_load(Model *M, const char *path, char *err, size_t errn)
{
    if (M->lora)
    {
        snprintf(err, errn, "LoRA is already on (/lora off first)");
        return 1;
    }
    FILE *f = fopen(path, "rb");
    if (!f)
    {
        snprintf(err, errn, "cannot open %s", path);
        return 1;
    }
    char magic[8];
    int h[4];
    double alpha;
    uint64_t hash;
    if (fread(magic, 1, 8, f) != 8 || memcmp(magic, "LORA1", 5) || fread(h, sizeof h, 1, f) != 1 || fread(&alpha, sizeof alpha, 1, f) != 1 || fread(&hash, sizeof hash, 1, f) != 1)
    {
        fclose(f);
        snprintf(err, errn, "%s is not a LoRA file", path);
        return 1;
    }
    if (h[1] != M->c.L || h[2] != M->c.C || h[3] != (int)sizeof(real))
    {
        fclose(f);
        snprintf(err, errn, "adapter is for %d layers, width %d (this model: %d, %d)", h[1], h[2], M->c.L, M->c.C);
        return 1;
    }
    if (lora_enable(M, h[0], alpha))
    {
        fclose(f);
        snprintf(err, errn, "cannot enable LoRA");
        return 1;
    }
    Lora *Lr = M->lora;
    int ok = 1;
    for (int k = 0; k < Lr->nm && ok; k++)
    {
        LMat *m = &Lr->m[k];
        ok = fread(m->A, sizeof(real), (size_t)Lr->r * m->in, f) == (size_t)Lr->r * m->in && fread(m->B, sizeof(real), (size_t)m->out * Lr->r, f) == (size_t)m->out * Lr->r;
    }
    fclose(f);
    if (!ok)
    {
        lora_disable(M);
        snprintf(err, errn, "%s is truncated", path);
        return 1;
    }
    if (hash != base_hash(Lr))
        printf("warning: this adapter was trained on a different base model; the result may be nonsense\n");
    lora_apply(M);
    return 0;
}

/* ------------------------------------------------------------------ self test */
/* Finite-difference check of dA and dB (the chain rule through W = W0 + s*B*A), and that turning LoRA off
 * restores the original weights bit for bit. Returns 0 when everything passes. */
int lora_selftest(void)
{
    Config c = {32, 8, 16, 2, 2, 0, 0, 0};
    Model M;
    model_init(&M, &c, 0.1);
    fill_normal(M.params, M.n, 0.1);
    int B = 2, T = 8, x[16], y[16];
    for (int i = 0; i < 16; i++)
    {
        x[i] = rnd32() % 32;
        y[i] = rnd32() % 32;
    }
    real *orig = malloc(M.n * sizeof(real));
    memcpy(orig, M.params, M.n * sizeof(real));
    lora_enable(&M, 3, 6.0);
    Lora *Lr = M.lora;
    for (int k = 0; k < Lr->nm; k++)
        fill_normal(Lr->m[k].B, (size_t)Lr->m[k].out * Lr->r, 0.3); /* B = 0 would make dA trivially 0 */
    lora_apply(&M);
    Acts a;
    acts_alloc(&a, &c, B, T, 2, 0, 1);
    forward(&M, &a, x, y);
    memset(M.grads, 0, M.n * sizeof(real));
    backward(&M, &a, x, y, 0, 1);
    lora_grads(&M);
    double eps = (sizeof(real) == 8) ? 1e-6 : 1e-2, worst = 0;
    int bad = 0;
    for (int k = 0; k < 24; k++)
    {
        LMat *m = &Lr->m[rnd32() % Lr->nm];
        int isA = k & 1;
        size_t n = isA ? (size_t)Lr->r * m->in : (size_t)m->out * Lr->r, j = rnd32() % n;
        real *p = isA ? &m->A[j] : &m->B[j], ana = isA ? m->gA[j] : m->gB[j], keep = *p;
        *p = keep + eps;
        lora_apply(&M);
        real lp = forward(&M, &a, x, y);
        *p = keep - eps;
        lora_apply(&M);
        real lm = forward(&M, &a, x, y);
        *p = keep;
        double num = ((double)lp - (double)lm) / (2 * eps), rel = fabs(num - ana) / (fabs(num) + fabs(ana) + 1e-9);
        if (rel > worst)
            worst = rel;
        if (rel > ((sizeof(real) == 8) ? 1e-5 : 5e-2) && fabs(num - ana) > 1e-7)
            bad++;
    }
    printf("[lora] gradient check: worst relative error %.2e, %d bad\n", worst, bad);
    lora_disable(&M);
    int same = memcmp(orig, M.params, M.n * sizeof(real)) == 0;
    printf("[lora] /lora off restores the base weights exactly: %s\n", same ? "yes" : "NO");
    acts_free(&a);
    free(orig);
    model_free(&M);
    return bad != 0 || !same;
}
