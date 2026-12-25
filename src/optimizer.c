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
 * ft = first trainable layer, active_layers = current depth, train_emb = also train token_embedding.
 * Because every layer's 12 tensors are contiguous (see layout() in model.c), one layer is
 * ONE Range starting at attn_norm_gain with length layer_size(). The layers [ft, active_layers) are trained;
 * layers below ft (frozen) and layers >= active_layers (not yet active, still untouched) are left out.
 * The final layernorm (final_norm_gain then final_norm_bias, 2C numbers, adjacent in memory) is always trained.
 * Returns the number of ranges written to r (at most MAX_LAYERS + 2). Excluding a range matters:
 * adamw_step skips it entirely, so frozen weights stay bit-identical and cost no optimizer work. */
static Range rg(const real *base, const real *start, size_t length, real lr_multiplier, int rows, int cols)
{
    return (Range){(size_t)(start - base), length, lr_multiplier, rows, cols};
}

int trainable_ranges(Model *model, int first_trained, int active_layers, int train_embedding, Range *ranges)
{
    int num_ranges = 0;
    const Config *config = &model->config;
    const real *base = model->params;
    size_t embed_dim = (size_t)config->embed_dim;
    /* layer-wise learning rates: the top layer (active_layers-1) and the final layernorm use the full lr, every layer
     * below multiplies by layer_decay once more, the embedding matrix is treated as layer "-1" */
    if (train_embedding)
        ranges[num_ranges++] = rg(base, model->weights.token_embedding, (size_t)config->vocab_size * embed_dim, (real)pow(train_options.layer_decay, active_layers), 0, 0);
    for (int layer = first_trained; layer < active_layers; layer++)
    {
        real lr_multiplier = (real)pow(train_options.layer_decay, active_layers - 1 - layer);
        if (!model->optimizer)
            ranges[num_ranges++] = rg(base, model->weights.layers[layer].attn_norm_gain, layer_size(config), lr_multiplier, 0, 0); /* AdamW: the whole layer is one range */
        else
        {
            /* Muon: the four weight matrices get their own ranges (they are updated as matrices); everything
             * between them (layernorm gains, biases) stays on AdamW. Layer layout, see layout() in model.c:
             * attn_norm_gain attn_norm_bias | qkv_weight | qkv_bias | attn_proj_weight | attn_proj_bias mlp_norm_gain mlp_norm_bias | mlp_up_weight | mlp_up_bias | mlp_down_weight | mlp_down_bias */
            ranges[num_ranges++] = rg(base, model->weights.layers[layer].attn_norm_gain, 2 * embed_dim, lr_multiplier, 0, 0);
            ranges[num_ranges++] = rg(base, model->weights.layers[layer].qkv_weight, 3 * embed_dim * embed_dim, lr_multiplier, (int)(3 * embed_dim), (int)embed_dim);
            ranges[num_ranges++] = rg(base, model->weights.layers[layer].qkv_bias, 3 * embed_dim, lr_multiplier, 0, 0);
            ranges[num_ranges++] = rg(base, model->weights.layers[layer].attn_proj_weight, embed_dim * embed_dim, lr_multiplier, (int)embed_dim, (int)embed_dim);
            ranges[num_ranges++] = rg(base, model->weights.layers[layer].attn_proj_bias, 3 * embed_dim, lr_multiplier, 0, 0);
            ranges[num_ranges++] = rg(base, model->weights.layers[layer].mlp_up_weight, 4 * embed_dim * embed_dim, lr_multiplier, (int)(4 * embed_dim), (int)embed_dim);
            ranges[num_ranges++] = rg(base, model->weights.layers[layer].mlp_up_bias, 4 * embed_dim, lr_multiplier, 0, 0);
            ranges[num_ranges++] = rg(base, model->weights.layers[layer].mlp_down_weight, 4 * embed_dim * embed_dim, lr_multiplier, (int)embed_dim, (int)(4 * embed_dim));
            ranges[num_ranges++] = rg(base, model->weights.layers[layer].mlp_down_bias, embed_dim, lr_multiplier, 0, 0);
        }
    }
    ranges[num_ranges++] = rg(base, model->weights.final_norm_gain, 2 * embed_dim, 1, 0, 0);
    return num_ranges;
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
static void mm(real *product, const real *left, const real *right, int rows, int inner, int cols) /* Cm(m x n) = A(m x k) * B(k x n) */
{
#pragma omp parallel for
    for (int row = 0; row < rows; row++)
    {
        real *out_row = product + (size_t)row * cols;
        for (int col = 0; col < cols; col++)
            out_row[col] = 0;
        for (int t = 0; t < inner; t++)
        {
            real left_val = left[(size_t)row * inner + t];
            const real *right_row = right + (size_t)t * cols;
            for (int col = 0; col < cols; col++)
                out_row[col] += left_val * right_row[col];
        }
    }
}
static void mmt(real *product, const real *matrix, int rows, int cols) /* A(m x m) = X(m x n) * X^T */
{
#pragma omp parallel for
    for (int row = 0; row < rows; row++)
        for (int col = 0; col < rows; col++)
        {
            real sum = 0;
            const real *row_i = matrix + (size_t)row * cols, *row_j = matrix + (size_t)col * cols;
            for (int t = 0; t < cols; t++)
                sum += row_i[t] * row_j[t];
            product[(size_t)row * rows + col] = sum;
        }
}
/* In place: X (rows x cols, row-major) -> approximately U V^T. */
void muon_orthogonalize(real *grad, int rows, int cols)
{
    int transposed = rows > cols, short_side = transposed ? cols : rows, long_side = transposed ? rows : cols;
    real *scaled = malloc((size_t)short_side * long_side * sizeof(real)), *gram = malloc((size_t)short_side * short_side * sizeof(real));
    real *poly = malloc((size_t)short_side * short_side * sizeof(real)), *next = malloc((size_t)short_side * long_side * sizeof(real));
    double sum_squares = 0;
    for (int row = 0; row < short_side; row++)
        for (int col = 0; col < long_side; col++)
        {
            real value = transposed ? grad[(size_t)col * cols + row] : grad[(size_t)row * cols + col]; /* Y = X, or X transposed */
            scaled[(size_t)row * long_side + col] = value;
            sum_squares += (double)value * value;
        }
    real inv_norm = (real)(1.0 / (sqrt(sum_squares) + 1e-7));
    for (size_t row = 0; row < (size_t)short_side * long_side; row++)
        scaled[row] *= inv_norm;
    const real coef_a = (real)3.4445, coef_b = (real)-4.7750, coef_c = (real)2.0315;
    for (int iteration = 0; iteration < 5; iteration++)
    {
        mmt(gram, scaled, short_side, long_side);                 /* A = Y Y^T */
        mm(poly, gram, gram, short_side, short_side, short_side); /* A^2 */
        for (size_t row = 0; row < (size_t)short_side * short_side; row++)
            poly[row] = coef_b * gram[row] + coef_c * poly[row];   /* b A + c A^2 */
        mm(next, poly, scaled, short_side, short_side, long_side); /* (b A + c A^2) Y */
        for (size_t row = 0; row < (size_t)short_side * long_side; row++)
            scaled[row] = coef_a * scaled[row] + next[row];
    }
    for (int row = 0; row < short_side; row++)
        for (int col = 0; col < long_side; col++)
        {
            real value = scaled[(size_t)row * long_side + col];
            if (transposed)
                grad[(size_t)col * cols + row] = value;
            else
                grad[(size_t)row * cols + col] = value;
        }
    free(scaled);
    free(gram);
    free(poly);
    free(next);
}
/* One Muon update of the matrix in range r. M->m holds the momentum buffer (M->v is not used).
 *   buf = mu buf + g;   u = g + mu buf  (Nesterov);   u <- orthogonalize(u);
 *   w -= lr * ( 0.2 sqrt(max(rows, cols)) * u  +  wd * w )
 * An orthogonalized matrix has entries of size about 1/sqrt(max(rows, cols)); the factor 0.2 sqrt(max(..))
 * rescales them to the size of a typical AdamW update (about 0.2 per weight), so the SAME learning rate
 * works for Muon and AdamW and the layers on AdamW and on Muon train at a comparable speed. */
static void muon_matrix(Model *model, const Range *range, real lr, real weight_decay, real clip_scale)
{
    const real momentum = (real)0.95;
    size_t count = range->length;
    real *update = malloc(count * sizeof(real));
    for (size_t i = 0; i < count; i++)
    {
        real grad = model->grads[range->offset + i] * clip_scale;
        model->adam_mean[range->offset + i] = momentum * model->adam_mean[range->offset + i] + grad;
        update[i] = grad + momentum * model->adam_mean[range->offset + i];
    }
    muon_orthogonalize(update, range->rows, range->cols);
    real scale = (real)0.2 * sqrt((real)(range->rows > range->cols ? range->rows : range->cols));
    for (size_t i = 0; i < count; i++)
        model->params[range->offset + i] -= lr * (scale * update[i] + weight_decay * model->params[range->offset + i]);
    free(update);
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
void adamw_step(Model *model, const Range *ranges, int num_ranges, real lr, int step, real weight_decay, real max_norm)
{
    double sum_squares = 0; /* sum of g^2 over trainable params, in double for accuracy */
    for (int range_num = 0; range_num < num_ranges; range_num++)
        for (size_t i = 0; i < ranges[range_num].length; i++)
        {
            double grad = model->grads[ranges[range_num].offset + i];
            sum_squares += grad * grad;
        }
    real norm = sqrt((real)sum_squares), coef = (max_norm > 0 && norm > max_norm) ? max_norm / norm : 1;
    opt_gnorm = (double)norm;
    if (opt_gnorm > opt_gmax)
        opt_gmax = opt_gnorm;
    opt_steps++;
    opt_clipped += coef < 1;
    /* b1: momentum horizon ~10 steps; b2: second-moment horizon ~20 steps (short, suits small runs) */
    const real beta1 = 0.9, beta2 = 0.95, epsilon = 1e-8;
    real correction1 = 1 - pow(beta1, step), correction2 = 1 - pow(beta2, step);
    for (int range_num = 0; range_num < num_ranges; range_num++)
    {
        real range_lr = lr * ranges[range_num].lr_multiplier; /* this slice's own learning rate (layer-wise lr) */
        if (ranges[range_num].rows)
        {
            muon_matrix(model, &ranges[range_num], range_lr, weight_decay, coef);
            continue;
        } /* a weight matrix under Muon */
        for (size_t i = 0; i < ranges[range_num].length; i++)
        {
            size_t param = ranges[range_num].offset + i;
            real grad = model->grads[param] * coef;
            model->adam_mean[param] = beta1 * model->adam_mean[param] + (1 - beta1) * grad;
            model->adam_variance[param] = beta2 * model->adam_variance[param] + (1 - beta2) * grad * grad;
            model->params[param] -= range_lr * ((model->adam_mean[param] / correction1) / (sqrt(model->adam_variance[param] / correction2) + epsilon) + weight_decay * model->params[param]);
        }
    }
}
