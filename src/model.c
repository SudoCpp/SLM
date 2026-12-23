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
 *   Order:  wte | layer 0 | layer 1 | ... | layer L-1 | lnf (final layernorm: weight, bias)
 *   Positions are NOT learned: rotary embeddings (RoPE) are applied inside attention, so there
 *   is no position table. The output head reuses wte (weight tying), so no separate matrix.
 *
 *   Per layer (C = width, matrices stored W[out][in], see below):
 *     ln1w, ln1b    C, C        layernorm before attention (scale, shift)
 *     qkvw          3C x C      query, key, value projections stacked (3C outputs)
 *     qkvb          3C
 *     apw           C x C       attention output projection ("ap")
 *     apb           C
 *     ln2w, ln2b    C, C        layernorm before the MLP
 *     fcw           4C x C      MLP up-projection ("fc"), hidden width 4C
 *     fcb           4C
 *     fpw           C x 4C      MLP down-projection ("fp")
 *     fpb           C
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
 *   If the output projections apw and fpw (and their biases) are ZERO, both added terms are
 *   exactly 0, so the block is the identity function: x -> x. Therefore a freshly added
 *   layer does not change the network's output at all: the grown model (2 -> 4 -> 8 layers)
 *   starts with exactly the loss the smaller model had, and training continues from there
 *   instead of from a damaged network. Only the "inner" weights (qkvw, fcw) get random
 *   values: they must be non-zero so that the gradient reaching apw/fpw is non-zero (if
 *   everything were zero, nothing could ever learn). Layernorm scales start at 1, shifts at 0.
 *   The weight standard deviation sd is typically 0.02 (GPT-2 style).
 *
 * MIXED ACTIVATIONS
 *   The MLP has 4C hidden units. In "mixed" mode unit j uses activation number j % NACT
 *   (6 different functions, see activations.c); otherwise every unit is GELU (id 0). The id
 *   table M->act has 4C entries and is shared by all layers, so layers can be copied freely.
 */
#include "sgpt.h"

/* ------------------------------------------------------------------ model layout */

/* Walk the parameter layout and return the total number of reals. With base == NULL it only
 * counts; otherwise it also sets every pointer in p to base + its offset. The order of the
 * TAKE lines IS the file/memory format: change it and old model files become unreadable.
 * Layer tensors are contiguous (the ln1w..fpb of one layer form one block of layer_size). */
size_t layout(Ptrs *p, const Config *c, real *base)
{
    size_t n = 0, C = c->C;
    /* TAKE: assign the current offset to ptr (if base given), then advance by len reals */
#define TAKE(ptr, len)        \
    do                        \
    {                         \
        if (base)             \
            (ptr) = base + n; \
        n += (len);           \
    } while (0)
    TAKE(p->wte, (size_t)c->V * C);
    for (int l = 0; l < c->L; l++)
    {
        TAKE(p->l[l].ln1w, C);
        TAKE(p->l[l].ln1b, C);
        TAKE(p->l[l].qkvw, 3 * C * C);
        TAKE(p->l[l].qkvb, 3 * C);
        TAKE(p->l[l].apw, C * C);
        TAKE(p->l[l].apb, C);
        TAKE(p->l[l].ln2w, C);
        TAKE(p->l[l].ln2b, C);
        TAKE(p->l[l].fcw, 4 * C * C);
        TAKE(p->l[l].fcb, 4 * C);
        TAKE(p->l[l].fpw, 4 * C * C);
        TAKE(p->l[l].fpb, C);
    }
    TAKE(p->lnfw, C);
    TAKE(p->lnfb, C);
#undef TAKE
    return n;
}
/* Number of parameters of one transformer block: 12 C^2 + 13 C (derivation in the header).
 * Equals the span from ln1w to fpb in layout(); used to copy whole layers at once. */
size_t layer_size(const Config *c)
{
    size_t C = c->C;
    return 12 * C * C + 13 * C;
}

/* p[i] = N(0, sd^2) random numbers. */
void fill_normal(real *p, size_t n, double sd)
{
    for (size_t i = 0; i < n; i++)
        p[i] = (real)(sd * rnd_normal());
}
static void fill_const(real *p, size_t n, double x)
{
    for (size_t i = 0; i < n; i++)
        p[i] = (real)x;
}

/* Allocate a model for config c with all tensors initialized as described in the header:
 * random N(0, sd^2) for the embedding and the qkv / fc weights, ones for layernorm scales,
 * zeros elsewhere (so every block is the identity). Also builds the RoPE tables and an empty
 * tokenizer (byte level) that the caller may fill in. grads / m / v start at zero. */
void model_init(Model *M, const Config *c, double sd)
{
    M->c = *c;
    M->lora = NULL;
    M->mixed = 0;
    M->optim = 0;
    M->abl_l = -1;
    M->abl_j = 0;
    M->act = calloc((size_t)4 * c->C, 1);
    memset(&M->tok, 0, sizeof M->tok);
    M->n = layout(&M->P, c, NULL);
    M->params = calloc(M->n, sizeof(real));
    M->grads = calloc(M->n, sizeof(real));
    M->m = calloc(M->n, sizeof(real));
    M->v = calloc(M->n, sizeof(real));
    layout(&M->P, c, M->params);
    layout(&M->G, c, M->grads); /* same offsets, different base arrays */
    size_t C = c->C;
    fill_normal(M->P.wte, (size_t)c->V * C, sd);
    for (int l = 0; l < c->L; l++)
    {
        fill_const(M->P.l[l].ln1w, C, 1);
        fill_const(M->P.l[l].ln2w, C, 1);
        fill_normal(M->P.l[l].qkvw, 3 * C * C, sd);
        fill_normal(M->P.l[l].fcw, 4 * C * C, sd);
        /* apw, fpw, and all biases stay 0: every block starts as the identity function */
    }
    fill_const(M->P.lnfw, C, 1);
    /* RoPE: each head's vector is seen as hs/2 pairs; pair i is rotated by angle pos * theta_i
     * with theta_i = base^(-2i/hs): fast rotation for early pairs, slow for later ones.
     * Tables hold cos and sin for every position t < T and pair i, laid out [T][hs/2]. */
    int hs = c->C / c->NH, h2 = hs / 2; /* rotary tables: angle = pos * base^(-2i/hs) */
    M->rcos = malloc(((size_t)c->T * h2 + 1) * sizeof(real));
    M->rsin = malloc(((size_t)c->T * h2 + 1) * sizeof(real));
    for (int t = 0; t < c->T; t++)
        for (int i = 0; i < h2; i++)
        {
            double ang = t * pow(ROPE_BASE, -2.0 * i / hs);
            M->rcos[(size_t)t * h2 + i] = (real)cos(ang);
            M->rsin[(size_t)t * h2 + i] = (real)sin(ang);
        }
}

/* Choose the hidden-unit activations: mixed = 1 -> unit j uses function j % NACT, so each
 * group of NACT neighbouring units covers all function types; mixed = 0 -> all GELU (id 0). */
void set_act_mode(Model *M, int mixed)
{
    M->mixed = mixed;
    for (int j = 0; j < 4 * M->c.C; j++)
        M->act[j] = mixed ? (unsigned char)(j % NACT) : 0;
}
