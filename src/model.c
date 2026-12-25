/*
 * model.c - Model layout: Config, parameter pointers, model_init, activation mode.
 * (part of the stacked GPT program; shared declarations are in sgpt.h)
 *
 * FLAT PARAMETER LAYOUT
 *   All weights live in ONE contiguous array M->params of M->n reals. The named pointers
 *   (M->P.wte, M->P.l[3].qkvw, ...) are just offsets into it. The gradients (M->grads, with
 *   pointers M->G), and the Adam moments (M->m, M->v) have exactly the same layout. Why:
 *     - the optimizer is one loop over n numbers, no per-tensor bookkeeping;
 *     - saving/loading a model is a single memcpy/fwrite of the array;
 *     - zeroing gradients, gradient-norm clipping, or "train only this layer" (a range of
 *       the array) are trivial;
 *     - stacking can copy whole layers with one memcpy since a layer is contiguous.
 *   layout() is the single place that defines the order, and is used with base == NULL to
 *   count and with a base pointer to assign the pointers.
 *
 *   Order:  token_embedding | layer 0 | layer 1 | ... | layer L-1 | lnf (final layernorm: weight, bias)
 *   Positions are NOT learned: rotary embeddings (RoPE) are applied inside attention, so there
 *   is no position table. The output head reuses token_embedding (weight tying), so no separate matrix.
 *
 *   Per layer (C = width, matrices stored W[out][in], see below):
 *     attn_norm_gain, attn_norm_bias    C, C        layernorm before attention (scale, shift)
 *     qkv_weight          3C x C      query, key, value projections stacked (3C outputs)
 *     qkv_bias          3C
 *     attn_proj_weight           C x C       attention output projection ("ap")
 *     attn_proj_bias           C
 *     mlp_norm_gain, mlp_norm_bias    C, C        layernorm before the MLP
 *     mlp_up_weight           4C x C      MLP up-projection ("fc"), hidden width 4C
 *     mlp_up_bias           4C
 *     mlp_down_weight           C x 4C      MLP down-projection ("fp")
 *     mlp_down_bias           C
 *   Parameters per layer = 2C + (3C^2 + 3C) + (C^2 + C) + 2C + (4C^2 + 4C) + (4C^2 + C)
 *                        = 12 C^2 + 13 C                      (layer_size)
 *   Total n = V*C + L*(12 C^2 + 13 C) + 2C.
 *   Example: V=512, C=64, L=4: 32768 + 4*(49152+832) + 128 = 232832.
 *
 * MATRIX CONVENTION W[out][in]
 *   A matrix W with Co outputs and Ci inputs is stored row-major as W[o*Ci + i], so row o
 *   holds the weights that produce output o:  y[o] = bias[o] + sum_i W[o*Ci + i] * x[i].
 *   Each output's weights are contiguous in memory, which makes the dot products in
 *   matmul_forward cache friendly (same convention as PyTorch nn.Linear).
 *
 * IDENTITY INIT (why stacking works)
 *   Each block computes   x = x + Attn(LN1(x));   x = x + MLP(LN2(x))   (residual connections).
 *   If the output projections attn_proj_weight and mlp_down_weight (and their biases) are ZERO, both added terms are
 *   exactly 0, so the block is the identity function: x -> x. Therefore a freshly added
 *   layer does not change the network's output at all: the grown model (2 -> 4 -> 8 layers)
 *   starts with exactly the loss the smaller model had, and training continues from there
 *   instead of from a damaged network. Only the "inner" weights (qkv_weight, mlp_up_weight) get random
 *   values: they must be non-zero so that the gradient reaching attn_proj_weight/mlp_down_weight is non-zero (if
 *   everything were zero, nothing could ever learn). Layernorm scales start at 1, shifts at 0.
 *   The weight standard deviation sd is typically 0.02 (GPT-2 style).
 *
 * MIXED ACTIVATIONS
 *   The MLP has 4C hidden units. In "mixed" mode unit j uses activation number j % NUM_ACTIVATIONS
 *   (6 different functions, see activations.c); otherwise every unit is GELU (id 0). The id
 *   table M->act has 4C entries and is shared by all layers, so layers can be copied freely.
 */
#include "sgpt.h"

/* ------------------------------------------------------------------ model layout */

/* Walk the parameter layout and return the total number of reals. With base == NULL it only
 * counts; otherwise it also sets every pointer in p to base + its offset. The order of the
 * TAKE lines IS the file/memory format: change it and old model files become unreadable.
 * Layer tensors are contiguous (the attn_norm_gain..fpb of one layer form one block of layer_size). */
size_t layout(Ptrs *ptrs, const Config *config, real *base)
{
    size_t offset = 0, embed_dim = config->embed_dim;
    /* TAKE: assign the current offset to ptr (if base given), then advance by len reals */
#define TAKE(ptr, len)             \
    do                             \
    {                              \
        if (base)                  \
            (ptr) = base + offset; \
        offset += (len);           \
    } while (0)
    TAKE(ptrs->token_embedding, (size_t)config->vocab_size * embed_dim);
    for (int layer = 0; layer < config->num_layers; layer++)
    {
        TAKE(ptrs->layers[layer].attn_norm_gain, embed_dim);
        TAKE(ptrs->layers[layer].attn_norm_bias, embed_dim);
        TAKE(ptrs->layers[layer].qkv_weight, 3 * embed_dim * embed_dim);
        TAKE(ptrs->layers[layer].qkv_bias, 3 * embed_dim);
        TAKE(ptrs->layers[layer].attn_proj_weight, embed_dim * embed_dim);
        TAKE(ptrs->layers[layer].attn_proj_bias, embed_dim);
        TAKE(ptrs->layers[layer].mlp_norm_gain, embed_dim);
        TAKE(ptrs->layers[layer].mlp_norm_bias, embed_dim);
        TAKE(ptrs->layers[layer].mlp_up_weight, 4 * embed_dim * embed_dim);
        TAKE(ptrs->layers[layer].mlp_up_bias, 4 * embed_dim);
        TAKE(ptrs->layers[layer].mlp_down_weight, 4 * embed_dim * embed_dim);
        TAKE(ptrs->layers[layer].mlp_down_bias, embed_dim);
    }
    TAKE(ptrs->final_norm_gain, embed_dim);
    TAKE(ptrs->final_norm_bias, embed_dim);
#undef TAKE
    return offset;
}
/* Number of parameters of one transformer block: 12 C^2 + 13 C (derivation in the header).
 * Equals the span from attn_norm_gain to mlp_down_bias in layout(); used to copy whole layers at once. */
size_t layer_size(const Config *config)
{
    size_t embed_dim = config->embed_dim;
    return 12 * embed_dim * embed_dim + 13 * embed_dim;
}

/* p[i] = N(0, sd^2) random numbers. */
void fill_normal(real *values, size_t count, double std_dev)
{
    for (size_t i = 0; i < count; i++)
        values[i] = (real)(std_dev * rnd_normal());
}
static void fill_const(real *values, size_t count, double value)
{
    for (size_t i = 0; i < count; i++)
        values[i] = (real)value;
}

/* Allocate a model for config c with all tensors initialized as described in the header:
 * random N(0, sd^2) for the embedding and the qkv / fc weights, ones for layernorm scales,
 * zeros elsewhere (so every block is the identity). Also builds the RoPE tables and an empty
 * tokenizer (byte level) that the caller may fill in. grads / m / v start at zero. */
void model_init(Model *model, const Config *config, double std_dev)
{
    model->config = *config;
    model->lora = NULL;
    model->activation_mode = 0;
    model->optimizer = 0;
    model->ablate_layer = -1;
    model->ablate_unit = 0;
    model->activation_ids = calloc((size_t)config->num_layers * 4 * config->embed_dim, 1);
    memset(&model->tokenizer, 0, sizeof model->tokenizer);
    model->param_count = layout(&model->weights, config, NULL);
    model->params = calloc(model->param_count, sizeof(real));
    model->grads = calloc(model->param_count, sizeof(real));
    model->adam_mean = calloc(model->param_count, sizeof(real));
    model->adam_variance = calloc(model->param_count, sizeof(real));
    layout(&model->weights, config, model->params);
    layout(&model->weight_grads, config, model->grads); /* same offsets, different base arrays */
    size_t embed_dim = config->embed_dim;
    fill_normal(model->weights.token_embedding, (size_t)config->vocab_size * embed_dim, std_dev);
    for (int layer = 0; layer < config->num_layers; layer++)
    {
        fill_const(model->weights.layers[layer].attn_norm_gain, embed_dim, 1);
        fill_const(model->weights.layers[layer].mlp_norm_gain, embed_dim, 1);
        fill_normal(model->weights.layers[layer].qkv_weight, 3 * embed_dim * embed_dim, std_dev);
        fill_normal(model->weights.layers[layer].mlp_up_weight, 4 * embed_dim * embed_dim, std_dev);
        /* attn_proj_weight, mlp_down_weight, and all biases stay 0: every block starts as the identity function */
    }
    fill_const(model->weights.final_norm_gain, embed_dim, 1);
    /* RoPE: each head's vector is seen as hs/2 pairs; pair i is rotated by angle pos * theta_i
     * with theta_i = base^(-2i/hs): fast rotation for early pairs, slow for later ones.
     * Tables hold cos and sin for every position t < T and pair i, laid out [T][hs/2]. */
    int head_size = config->embed_dim / config->num_heads, half_head = head_size / 2; /* rotary tables: angle = pos * base^(-2i/hs) */
    model->rope_cos = malloc(((size_t)config->seq_len * half_head + 1) * sizeof(real));
    model->rope_sin = malloc(((size_t)config->seq_len * half_head + 1) * sizeof(real));
    for (int position = 0; position < config->seq_len; position++)
        for (int pair = 0; pair < half_head; pair++)
        {
            double angle = position * pow(ROPE_BASE, -2.0 * pair / head_size);
            model->rope_cos[(size_t)position * half_head + pair] = (real)cos(angle);
            model->rope_sin[(size_t)position * half_head + pair] = (real)sin(angle);
        }
}

/* Choose the hidden-unit activations: mixed = 1 -> unit j uses function j % NUM_ACTIVATIONS, so each
 * group of NUM_ACTIVATIONS neighbouring units covers all function types; mixed = 0 -> all GELU (id 0). */
void set_act_mode(Model *model, int mixed)
{
    model->activation_mode = mixed;
    size_t hidden_dim = (size_t)4 * model->config.embed_dim;
    for (size_t node = 0; node < model->config.num_layers * hidden_dim; node++)
        model->activation_ids[node] = mixed == ACT_MODE_MIXED ? (unsigned char)(node % hidden_dim % NUM_ACTIVATIONS) : 0;
}
