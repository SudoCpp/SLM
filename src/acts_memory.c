/*
 * acts_memory.c - Activation buffers: allocation of per-layer activations (shared scratch for frozen layers).
 * (part of the stacked GPT program; shared declarations are in sgpt.h)
 *
 * Backprop needs the intermediate values of the forward pass. Per layer we keep (B=batch, T=positions, C=width):
 *   ln1, ln1m, ln1r   LayerNorm 1 output, mean, rstd (input to qkv matmul / for LN backward)
 *   qkv   (BT,3C)     q (rotated), k (rotated), v: needed to differentiate attention
 *   att   (B,NH,T,km) softmax weights (km < T when sparse, so memory is O(T*km) not O(T^2))
 *   atty  (BT,C)      attention output before the projection (input of the proj matmul, for dW)
 *   ap, res2          projected attention output, and the residual stream after the attention add
 *   ln2, ln2m, ln2r   LayerNorm 2 output, mean, rstd
 *   fch   (BT,4C)     MLP hidden PRE-activation (needed for f'(x))
 *   fchg  (BT,4C)     hidden POST-activation (input of the second MLP matmul, for dW)
 *   fp, res3          MLP output and the residual stream after the MLP add (= next layer's input)
 * Network-level: enc (embeddings), lnf* (final LayerNorm), logits and probs (BT,V) - the
 * largest buffers, since V is big.
 * Gradient buffers (dres, dlnf, dfchg, ...) exist only when training and are SHARED by all layers:
 * backward walks layers one at a time, so a single set of per-layer gradient scratch is reused.
 *
 * FROZEN LAYERS: progressive stacking trains only the layers from first_train upward; the
 * lower layers are frozen. They still run forward, but no gradient ever flows through them,
 * so their saved activations would never be read again. All of them therefore point (la[l])
 * at ONE shared `scratch` LayerActs that each frozen layer overwrites in turn. Memory then
 * grows only with the number of TRAINABLE layers, not with total depth.
 * Everything is calloc'd (zeroed) and tracked in blocks[] so acts_free can release it.
 */
#include "sgpt.h"

/* ------------------------------------------------------------------ activations */

/* Allocate n zeroed reals and remember the block for acts_free. Also tallies a->bytes. */
static real *aalloc(Acts *a, size_t n)
{
    real *p = calloc(n, sizeof(real));
    a->blocks[a->nb++] = p;
    a->bytes += n * sizeof(real);
    return p;
}
/* Allocate every per-layer activation buffer listed in the file header. */
static void layer_alloc(Acts *a, LayerActs *L, const Config *c)
{
    size_t BT = (size_t)a->B * a->T, C = c->C, NH = c->NH, T = a->T;
    L->ln1 = aalloc(a, BT * C);
    L->ln1m = aalloc(a, BT);
    L->ln1r = aalloc(a, BT);
    L->qkv = aalloc(a, BT * 3 * C);
    L->atty = aalloc(a, BT * C);
    L->att = aalloc(a, (size_t)a->B * NH * T * a->km); /* km < T when attention is sparse */
    L->ap = aalloc(a, BT * C);
    L->res2 = aalloc(a, BT * C);
    L->ln2 = aalloc(a, BT * C);
    L->ln2m = aalloc(a, BT);
    L->ln2r = aalloc(a, BT);
    L->fch = aalloc(a, BT * 4 * C);
    L->fchg = aalloc(a, BT * 4 * C);
    L->fp = aalloc(a, BT * C);
    L->res3 = aalloc(a, BT * C);
}
/* Allocate all buffers for a batch of B sequences of T tokens and n_act layers (training = also gradient buffers).
 * Layers below first_train share one scratch buffer (their activations are never needed again). */
void acts_alloc(Acts *a, const Config *c, int B, int T, int n_act, int first_train, int training)
{
    memset(a, 0, sizeof(*a));
    a->B = B;
    a->T = T;
    a->n_act = n_act;
    a->first_train = first_train;
    a->km = sparse_km(T, c->win, c->stride, c->sink);
    size_t BT = (size_t)B * T, C = c->C, V = c->V;
    a->enc = aalloc(a, BT * C);
    a->lnf = aalloc(a, BT * C);
    a->lnfm = aalloc(a, BT);
    a->lnfr = aalloc(a, BT);
    a->logits = aalloc(a, BT * V);
    a->probs = aalloc(a, BT * V);
    layer_alloc(a, &a->scratch, c);
    for (int l = 0; l < n_act; l++)
        if (l < first_train)
            a->la[l] = &a->scratch;
        else
        {
            layer_alloc(a, &a->own[l], c);
            a->la[l] = &a->own[l];
        }
    if (training)
    {
        a->dres = aalloc(a, BT * C);
        a->dlnf = aalloc(a, BT * C);
        a->dfchg = aalloc(a, BT * 4 * C);
        a->dfch = aalloc(a, BT * 4 * C);
        a->dln2 = aalloc(a, BT * C);
        a->datty = aalloc(a, BT * C);
        a->dqkv = aalloc(a, BT * 3 * C);
        a->dln1 = aalloc(a, BT * C);
    }
}
/* Free every block allocated through aalloc. */
void acts_free(Acts *a)
{
    for (int i = 0; i < a->nb; i++)
        free(a->blocks[i]);
    a->nb = 0;
}
