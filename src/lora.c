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
 * Adapted matrices: per layer the four big ones, qkv_weight [3C][C], attn_proj_weight [C][C], mlp_up_weight [4C][C], mlp_down_weight [C][4C].
 * Memory cost: one extra copy of those matrices (W0) plus the tiny A, B and their Adam moments.
 * File format (.lora): "LORA1\0\0\0", ints (r, L, C, sizeof(real)), double alpha, uint64 hash of W0,
 * then A and B of every adapted matrix in order. The hash lets us warn if an adapter is loaded onto a
 * different base model than the one it was trained on.
 */
#include "sgpt.h"
#include "blas_helpers.h" /* optional CBLAS path, built only with -DHAVE_BLAS */

#define MATRICES_PER_LAYER 4 /* adapted matrices per layer */

typedef struct
{
    int out_dim, in_dim;                                                           /* W is [out][in] */
    real *weight, *weight_grad;                                                    /* effective weight and its gradient, inside M->params / M->grads */
    real *base_weight;                                                             /* frozen copy of the original weight */
    real *down, *up;                                                               /* A [r][in], B [out][r] */
    real *grad_down, *grad_up, *down_mean, *down_variance, *up_mean, *up_variance; /* gradients and Adam moments of A and B */
} LMat;

struct Lora
{
    int rank, num_layers;
    double alpha;
    size_t embed_dim;
    int num_matrices;
    LMat matrices[MAX_LAYERS * MATRICES_PER_LAYER];
};

static void mat_list(Model *model, Lora *lora)
{
    size_t embed_dim = (size_t)model->config.embed_dim;
    int matrix_num = 0;
    for (int layer = 0; layer < model->config.num_layers; layer++)
    {
        real *weights[MATRICES_PER_LAYER] = {model->weights.layers[layer].qkv_weight, model->weights.layers[layer].attn_proj_weight, model->weights.layers[layer].mlp_up_weight, model->weights.layers[layer].mlp_down_weight};
        real *grads[MATRICES_PER_LAYER] = {model->weight_grads.layers[layer].qkv_weight, model->weight_grads.layers[layer].attn_proj_weight, model->weight_grads.layers[layer].mlp_up_weight, model->weight_grads.layers[layer].mlp_down_weight};
        int out_dims[MATRICES_PER_LAYER] = {(int)(3 * embed_dim), (int)embed_dim, (int)(4 * embed_dim), (int)embed_dim}, in_dims[MATRICES_PER_LAYER] = {(int)embed_dim, (int)embed_dim, (int)embed_dim, (int)(4 * embed_dim)};
        for (int which = 0; which < MATRICES_PER_LAYER; which++, matrix_num++)
        {
            lora->matrices[matrix_num].weight = weights[which];
            lora->matrices[matrix_num].weight_grad = grads[which];
            lora->matrices[matrix_num].out_dim = out_dims[which];
            lora->matrices[matrix_num].in_dim = in_dims[which];
        }
    }
    lora->num_matrices = matrix_num;
}

/* W = W0 + s * B * A for one matrix. */
static void mat_apply(const LMat *mat, int rank, real scale)
{
#ifdef HAVE_BLAS
    size_t num_weights = (size_t)mat->out_dim * (size_t)mat->in_dim;
    memcpy(mat->weight, mat->base_weight, num_weights * sizeof(real));
    sgpt_gemm(CblasNoTrans, CblasNoTrans, mat->out_dim, mat->in_dim, rank,
              scale, mat->up, rank, mat->down, mat->in_dim, (real)1.0, mat->weight, mat->in_dim);
#else
#pragma omp parallel for schedule(static)
    for (int out_row = 0; out_row < mat->out_dim; out_row++)
    {
        real *weight_row = mat->weight + (size_t)out_row * mat->in_dim;
        const real *base_row = mat->base_weight + (size_t)out_row * mat->in_dim, *up_row = mat->up + (size_t)out_row * rank;
        for (int i = 0; i < mat->in_dim; i++)
            weight_row[i] = base_row[i];
        for (int t = 0; t < rank; t++)
        {
            real scaled_up = scale * up_row[t];
            if (scaled_up == 0)
                continue;
            const real *down_row = mat->down + (size_t)t * mat->in_dim;
            for (int i = 0; i < mat->in_dim; i++)
                weight_row[i] += scaled_up * down_row[i];
        }
    }
#endif
}

/* Hash of the frozen base weights, to recognise the base model an adapter belongs to. */
static uint64_t base_hash(const Lora *lora)
{
    uint64_t hash = 1469598103934665603ULL;
    for (int matrix_num = 0; matrix_num < lora->num_matrices; matrix_num++)
    {
        const unsigned char *bytes = (const unsigned char *)lora->matrices[matrix_num].base_weight;
        size_t num_bytes = (size_t)lora->matrices[matrix_num].out_dim * lora->matrices[matrix_num].in_dim * sizeof(real);
        for (size_t i = 0; i < num_bytes; i += 7)
        {
            hash ^= bytes[i];
            hash *= 1099511628211ULL;
        } /* every 7th byte is plenty for an identity check */
    }
    return hash;
}

/* Turn LoRA on: copy W0, create A (random) and B (zero). Returns 0 on success. */
int lora_enable(Model *model, int rank, double alpha)
{
    if (model->lora)
    {
        fprintf(stderr, "LoRA is already on (/lora off first)\n");
        return 1;
    }
    if (rank < 1 || rank > model->config.embed_dim)
    {
        fprintf(stderr, "LoRA rank must be 1..%d\n", model->config.embed_dim);
        return 1;
    }
    Lora *lora = calloc(1, sizeof *lora);
    lora->rank = rank;
    lora->alpha = alpha > 0 ? alpha : 2.0 * rank;
    lora->num_layers = model->config.num_layers;
    lora->embed_dim = (size_t)model->config.embed_dim;
    mat_list(model, lora);
    for (int matrix_num = 0; matrix_num < lora->num_matrices; matrix_num++)
    {
        LMat *mat = &lora->matrices[matrix_num];
        size_t num_weights = (size_t)mat->out_dim * mat->in_dim, down_size = (size_t)rank * mat->in_dim, up_size = (size_t)mat->out_dim * rank;
        mat->base_weight = malloc(num_weights * sizeof(real));
        memcpy(mat->base_weight, mat->weight, num_weights * sizeof(real));
        mat->down = malloc(down_size * sizeof(real));
        mat->up = calloc(up_size, sizeof(real));
        mat->grad_down = calloc(down_size, sizeof(real));
        mat->grad_up = calloc(up_size, sizeof(real));
        mat->down_mean = calloc(down_size, sizeof(real));
        mat->down_variance = calloc(down_size, sizeof(real));
        mat->up_mean = calloc(up_size, sizeof(real));
        mat->up_variance = calloc(up_size, sizeof(real));
        fill_normal(mat->down, down_size, 1.0 / sqrt((double)mat->in_dim));
    }
    model->lora = lora;
    printf("LoRA on: rank %d, alpha %g, %d matrices, %.3fM trainable adapter params (the base weights are frozen)\n",
           rank, lora->alpha, lora->num_matrices, lora_params(model) / 1e6);
    return 0;
}

size_t lora_params(const Model *model)
{
    size_t total = 0;
    const Lora *lora = model->lora;
    if (!lora)
        return 0;
    for (int matrix_num = 0; matrix_num < lora->num_matrices; matrix_num++)
        total += (size_t)lora->rank * (lora->matrices[matrix_num].in_dim + lora->matrices[matrix_num].out_dim);
    return total;
}
int lora_rank(const Model *model) { return model->lora ? model->lora->rank : 0; }

/* Forget the Adam moments (called at the start of every train_steps / teach_pair, like the normal optimizer). */
void lora_reset_opt(Model *model)
{
    Lora *lora = model->lora;
    if (!lora)
        return;
    for (int matrix_num = 0; matrix_num < lora->num_matrices; matrix_num++)
    {
        LMat *mat = &lora->matrices[matrix_num];
        size_t down_size = (size_t)lora->rank * mat->in_dim, up_size = (size_t)mat->out_dim * lora->rank;
        memset(mat->down_mean, 0, down_size * sizeof(real));
        memset(mat->down_variance, 0, down_size * sizeof(real));
        memset(mat->up_mean, 0, up_size * sizeof(real));
        memset(mat->up_variance, 0, up_size * sizeof(real));
    }
}

/* Gradients of A and B from dW (see the header): dB = s dW A^T, dA = s B^T dW. */
static void mat_grads(LMat *mat, int rank, real scale)
{
#ifdef HAVE_BLAS
    sgpt_gemm(CblasNoTrans, CblasTrans, mat->out_dim, rank, mat->in_dim,
              scale, mat->weight_grad, mat->in_dim, mat->down, mat->in_dim, (real)0.0, mat->grad_up, rank);
    sgpt_gemm(CblasTrans, CblasNoTrans, rank, mat->in_dim, mat->out_dim,
              scale, mat->up, rank, mat->weight_grad, mat->in_dim, (real)0.0, mat->grad_down, mat->in_dim);
#else
#pragma omp parallel for schedule(static)
    for (int out_row = 0; out_row < mat->out_dim; out_row++)
    {
        const real *grad_row = mat->weight_grad + (size_t)out_row * mat->in_dim;
        for (int t = 0; t < rank; t++)
        {
            const real *down_row = mat->down + (size_t)t * mat->in_dim;
            double total = 0;
            for (int i = 0; i < mat->in_dim; i++)
                total += (double)grad_row[i] * down_row[i];
            mat->grad_up[(size_t)out_row * rank + t] = scale * (real)total;
        }
    }
#pragma omp parallel for schedule(static)
    for (int t = 0; t < rank; t++)
    {
        real *grad_down_row = mat->grad_down + (size_t)t * mat->in_dim;
        for (int i = 0; i < mat->in_dim; i++)
            grad_down_row[i] = 0;
        for (int out_row = 0; out_row < mat->out_dim; out_row++)
        {
            real scaled_up = scale * mat->up[(size_t)out_row * rank + t];
            if (scaled_up == 0)
                continue;
            const real *grad_row = mat->weight_grad + (size_t)out_row * mat->in_dim;
            for (int i = 0; i < mat->in_dim; i++)
                grad_down_row[i] += scaled_up * grad_row[i];
        }
    }
#endif
}

/* Gradients of A and B only (no update): used by the self test. */
void lora_grads(Model *model)
{
    Lora *lora = model->lora;
    real scale = (real)(lora->alpha / lora->rank);
    for (int matrix_num = 0; matrix_num < lora->num_matrices; matrix_num++)
        mat_grads(&lora->matrices[matrix_num], lora->rank, scale);
}
/* Recompute M->params from W0, A, B (after changing A or B, loading, or turning LoRA on). */
void lora_apply(Model *model)
{
    Lora *lora = model->lora;
    real scale = (real)(lora->alpha / lora->rank);
    for (int matrix_num = 0; matrix_num < lora->num_matrices; matrix_num++)
        mat_apply(&lora->matrices[matrix_num], lora->rank, scale);
}

/* One optimizer step on A and B (replaces adamw_step while LoRA is on). Uses the same Adam constants
 * and global-norm clip as adamw_step, and reports the gradient norm to the training log the same way. */
void lora_step(Model *model, real lr, int step, real max_norm)
{
    Lora *lora = model->lora;
    int rank = lora->rank;
    real scale = (real)(lora->alpha / rank);
    double sum_squares = 0;
    for (int matrix_num = 0; matrix_num < lora->num_matrices; matrix_num++)
    {
        LMat *mat = &lora->matrices[matrix_num];
        mat_grads(mat, rank, scale);
        size_t down_size = (size_t)rank * mat->in_dim, up_size = (size_t)mat->out_dim * rank;
        for (size_t i = 0; i < down_size; i++)
            sum_squares += (double)mat->grad_down[i] * mat->grad_down[i];
        for (size_t i = 0; i < up_size; i++)
            sum_squares += (double)mat->grad_up[i] * mat->grad_up[i];
    }
    real norm = sqrt((real)sum_squares), clip_scale = (max_norm > 0 && norm > max_norm) ? max_norm / norm : 1;
    opt_gnorm = (double)norm;
    if (opt_gnorm > opt_gmax)
        opt_gmax = opt_gnorm;
    opt_steps++;
    opt_clipped += clip_scale < 1;
    const real beta1 = 0.9, beta2 = 0.95, epsilon = 1e-8;
    real correction1 = 1 - pow(beta1, step), correction2 = 1 - pow(beta2, step);
    for (int matrix_num = 0; matrix_num < lora->num_matrices; matrix_num++)
    {
        LMat *mat = &lora->matrices[matrix_num];
        size_t down_size = (size_t)rank * mat->in_dim, up_size = (size_t)mat->out_dim * rank;
        for (size_t i = 0; i < down_size; i++)
        {
            real grad = mat->grad_down[i] * clip_scale;
            mat->down_mean[i] = beta1 * mat->down_mean[i] + (1 - beta1) * grad;
            mat->down_variance[i] = beta2 * mat->down_variance[i] + (1 - beta2) * grad * grad;
            mat->down[i] -= lr * ((mat->down_mean[i] / correction1) / (sqrt(mat->down_variance[i] / correction2) + epsilon));
        }
        for (size_t i = 0; i < up_size; i++)
        {
            real grad = mat->grad_up[i] * clip_scale;
            mat->up_mean[i] = beta1 * mat->up_mean[i] + (1 - beta1) * grad;
            mat->up_variance[i] = beta2 * mat->up_variance[i] + (1 - beta2) * grad * grad;
            mat->up[i] -= lr * ((mat->up_mean[i] / correction1) / (sqrt(mat->up_variance[i] / correction2) + epsilon));
        }
        mat_apply(mat, rank, scale);
    }
}

static void lora_release(Lora *lora)
{
    for (int matrix_num = 0; matrix_num < lora->num_matrices; matrix_num++)
    {
        LMat *mat = &lora->matrices[matrix_num];
        free(mat->base_weight);
        free(mat->down);
        free(mat->up);
        free(mat->grad_down);
        free(mat->grad_up);
        free(mat->down_mean);
        free(mat->down_variance);
        free(mat->up_mean);
        free(mat->up_variance);
    }
    free(lora);
}
/* Free the adapter and keep the weights as they are now (the correction becomes a permanent part of the model). */
void lora_merge(Model *model)
{
    if (!model->lora)
        return;
    lora_release(model->lora);
    model->lora = NULL;
}
/* Free the adapter AND restore the original base weights: the model is as it was before LoRA was turned on. */
void lora_disable(Model *model)
{
    Lora *lora = model->lora;
    if (!lora)
        return;
    for (int matrix_num = 0; matrix_num < lora->num_matrices; matrix_num++)
        memcpy(lora->matrices[matrix_num].weight, lora->matrices[matrix_num].base_weight, (size_t)lora->matrices[matrix_num].out_dim * lora->matrices[matrix_num].in_dim * sizeof(real));
    lora_release(lora);
    model->lora = NULL;
}
void lora_free(Model *model)
{
    if (model->lora)
    {
        lora_release(model->lora);
        model->lora = NULL;
    }
}

/* Save A and B (not the base) to a small file. Returns 0 on success. */
int lora_save(const Model *model, const char *path)
{
    const Lora *lora = model->lora;
    if (!lora)
        return 1;
    FILE *file = fopen(path, "wb");
    if (!file)
        return 1;
    int header[4] = {lora->rank, lora->num_layers, (int)lora->embed_dim, (int)sizeof(real)};
    uint64_t hash = base_hash(lora);
    fwrite("LORA1\0\0\0", 1, 8, file);
    fwrite(header, sizeof header, 1, file);
    fwrite(&lora->alpha, sizeof(double), 1, file);
    fwrite(&hash, sizeof hash, 1, file);
    for (int matrix_num = 0; matrix_num < lora->num_matrices; matrix_num++)
    {
        const LMat *mat = &lora->matrices[matrix_num];
        fwrite(mat->down, sizeof(real), (size_t)lora->rank * mat->in_dim, file);
        fwrite(mat->up, sizeof(real), (size_t)mat->out_dim * lora->rank, file);
    }
    int failed = ferror(file);
    fclose(file);
    return failed;
}

/* Load an adapter onto the current model (turns LoRA on with the file's rank). The current weights become
 * the base W0, so load it onto the same base it was trained on; a different base gets a warning. 0 = ok. */
int lora_load(Model *model, const char *path, char *error, size_t error_size)
{
    if (model->lora)
    {
        snprintf(error, error_size, "LoRA is already on (/lora off first)");
        return 1;
    }
    FILE *file = fopen(path, "rb");
    if (!file)
    {
        snprintf(error, error_size, "cannot open %s", path);
        return 1;
    }
    char magic[8];
    int header[4];
    double alpha;
    uint64_t hash;
    if (fread(magic, 1, 8, file) != 8 || memcmp(magic, "LORA1", 5) || fread(header, sizeof header, 1, file) != 1 || fread(&alpha, sizeof alpha, 1, file) != 1 || fread(&hash, sizeof hash, 1, file) != 1)
    {
        fclose(file);
        snprintf(error, error_size, "%s is not a LoRA file", path);
        return 1;
    }
    if (header[1] != model->config.num_layers || header[2] != model->config.embed_dim || header[3] != (int)sizeof(real))
    {
        fclose(file);
        snprintf(error, error_size, "adapter is for %d layers, width %d (this model: %d, %d)", header[1], header[2], model->config.num_layers, model->config.embed_dim);
        return 1;
    }
    if (lora_enable(model, header[0], alpha))
    {
        fclose(file);
        snprintf(error, error_size, "cannot enable LoRA");
        return 1;
    }
    Lora *lora = model->lora;
    int ok = 1;
    for (int matrix_num = 0; matrix_num < lora->num_matrices && ok; matrix_num++)
    {
        LMat *mat = &lora->matrices[matrix_num];
        ok = fread(mat->down, sizeof(real), (size_t)lora->rank * mat->in_dim, file) == (size_t)lora->rank * mat->in_dim && fread(mat->up, sizeof(real), (size_t)mat->out_dim * lora->rank, file) == (size_t)mat->out_dim * lora->rank;
    }
    fclose(file);
    if (!ok)
    {
        lora_disable(model);
        snprintf(error, error_size, "%s is truncated", path);
        return 1;
    }
    if (hash != base_hash(lora))
        printf("warning: this adapter was trained on a different base model; the result may be nonsense\n");
    lora_apply(model);
    return 0;
}

/* ------------------------------------------------------------------ self test */
/* Finite-difference check of dA and dB (the chain rule through W = W0 + s*B*A), and that turning LoRA off
 * restores the original weights bit for bit. Returns 0 when everything passes. */
int lora_selftest(void)
{
    Config config = {32, 8, 16, 2, 2, 0, 0, 0};
    Model model;
    model_init(&model, &config, 0.1);
    fill_normal(model.params, model.param_count, 0.1);
    int batch_size = 2, seq_len = 8, inputs[16], targets[16];
    for (int i = 0; i < 16; i++)
    {
        inputs[i] = rnd32() % 32;
        targets[i] = rnd32() % 32;
    }
    real *orig = malloc(model.param_count * sizeof(real));
    memcpy(orig, model.params, model.param_count * sizeof(real));
    lora_enable(&model, 3, 6.0);
    Lora *lora = model.lora;
    for (int check = 0; check < lora->num_matrices; check++)
        fill_normal(lora->matrices[check].up, (size_t)lora->matrices[check].out_dim * lora->rank, 0.3); /* B = 0 would make dA trivially 0 */
    lora_apply(&model);
    Acts acts;
    acts_alloc(&acts, &config, batch_size, seq_len, 2, 0, 1);
    forward(&model, &acts, inputs, targets);
    memset(model.grads, 0, model.param_count * sizeof(real));
    backward(&model, &acts, inputs, targets, 0, 1);
    lora_grads(&model);
    double epsilon = (sizeof(real) == 8) ? 1e-6 : 1e-2, worst = 0;
    int failures = 0;
    for (int check = 0; check < 24; check++)
    {
        LMat *mat = &lora->matrices[rnd32() % lora->num_matrices];
        int is_down = check & 1;
        size_t size = is_down ? (size_t)lora->rank * mat->in_dim : (size_t)mat->out_dim * lora->rank, entry = rnd32() % size;
        real *weight = is_down ? &mat->down[entry] : &mat->up[entry], analytic = is_down ? mat->grad_down[entry] : mat->grad_up[entry], keep = *weight;
        *weight = keep + epsilon;
        lora_apply(&model);
        real loss_plus = forward(&model, &acts, inputs, targets);
        *weight = keep - epsilon;
        lora_apply(&model);
        real loss_minus = forward(&model, &acts, inputs, targets);
        *weight = keep;
        double numeric = ((double)loss_plus - (double)loss_minus) / (2 * epsilon), rel_error = fabs(numeric - analytic) / (fabs(numeric) + fabs(analytic) + 1e-9);
        if (rel_error > worst)
            worst = rel_error;
        if (rel_error > ((sizeof(real) == 8) ? 1e-5 : 5e-2) && fabs(numeric - analytic) > ((sizeof(real) == 8) ? 1e-7 : FLOAT_NOISE_FLOOR))
            failures++;
    }
    printf("[lora] gradient check: worst relative error %.2e, %d bad\n", worst, failures);
    lora_disable(&model);
    int same = memcmp(orig, model.params, model.param_count * sizeof(real)) == 0;
    printf("[lora] /lora off restores the base weights exactly: %s\n", same ? "yes" : "NO");
    acts_free(&acts);
    free(orig);
    model_free(&model);
    return failures != 0 || !same;
}
