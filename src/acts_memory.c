/*
 * acts_memory.c - Activation buffers: allocation of per-layer activations (shared scratch for frozen layers).
 * (part of the stacked GPT program; shared declarations are in sgpt.h)
 *
 * Backprop needs the intermediate values of the forward pass. Per layer we keep (B=batch, T=positions, C=width):
 *   ln1, attn_norm_mean, attn_norm_inv_std   LayerNorm 1 output, mean, rstd (input to qkv matmul / for LN backward)
 *   qkv   (BT,3C)     q (rotated), k (rotated), v: needed to differentiate attention
 *   att   (B,NH,T,km) softmax weights (km < T when sparse, so memory is O(T*km) not O(T^2))
 *   attn_mix  (BT,C)      attention output before the projection (input of the proj matmul, for dW)
 *   ap, after_attn          projected attention output, and the residual stream after the attention add
 *   ln2, mlp_norm_mean, mlp_norm_inv_std   LayerNorm 2 output, mean, rstd
 *   mlp_hidden   (BT,4C)     MLP hidden PRE-activation (needed for f'(x))
 *   mlp_activated  (BT,4C)     hidden POST-activation (input of the second MLP matmul, for dW)
 *   fp, block_out          MLP output and the residual stream after the MLP add (= next layer's input)
 * Network-level: enc (embeddings), lnf* (final LayerNorm), logits and probs (BT,V) - the
 * largest buffers, since V is big.
 * Gradient buffers (grad_residual, grad_final_norm, grad_mlp_activated, ...) exist only when training and are SHARED by all layers:
 * backward walks layers one at a time, so a single set of per-layer gradient scratch is reused.
 *
 * FROZEN LAYERS: progressive stacking trains only the layers from first_trained_layer upward; the
 * lower layers are frozen. They still run forward, but no gradient ever flows through them,
 * so their saved activations would never be read again. All of them therefore point (la[l])
 * at ONE shared `scratch` LayerActs that each frozen layer overwrites in turn. Memory then
 * grows only with the number of TRAINABLE layers, not with total depth.
 * Everything is calloc'd (zeroed) and tracked in blocks[] so acts_free can release it.
 */
#include "sgpt.h"

/* ------------------------------------------------------------------ activations */

/* Allocate n zeroed reals and remember the block for acts_free. Also tallies a->bytes. */
static real *aalloc(Acts *acts, size_t count)
{
    real *memory = calloc(count, sizeof(real));
    acts->blocks[acts->num_blocks++] = memory;
    acts->bytes += count * sizeof(real);
    return memory;
}
/* Allocate every per-layer activation buffer listed in the file header. */
static void layer_alloc(Acts *acts, LayerActs *layer, const Config *config)
{
    size_t num_positions = (size_t)acts->batch_size * acts->seq_len, embed_dim = config->embed_dim, num_heads = config->num_heads, seq_len = acts->seq_len;
    layer->attn_norm_out = aalloc(acts, num_positions * embed_dim);
    layer->attn_norm_mean = aalloc(acts, num_positions);
    layer->attn_norm_inv_std = aalloc(acts, num_positions);
    layer->qkv = aalloc(acts, num_positions * 3 * embed_dim);
    layer->attn_mix = aalloc(acts, num_positions * embed_dim);
    layer->attn_probs = aalloc(acts, (size_t)acts->batch_size * num_heads * seq_len * acts->max_keys); /* km < T when attention is sparse */
    layer->attn_proj_out = aalloc(acts, num_positions * embed_dim);
    layer->after_attn = aalloc(acts, num_positions * embed_dim);
    layer->mlp_norm_out = aalloc(acts, num_positions * embed_dim);
    layer->mlp_norm_mean = aalloc(acts, num_positions);
    layer->mlp_norm_inv_std = aalloc(acts, num_positions);
    layer->mlp_hidden = aalloc(acts, num_positions * 4 * embed_dim);
    layer->mlp_activated = aalloc(acts, num_positions * 4 * embed_dim);
    layer->mlp_out = aalloc(acts, num_positions * embed_dim);
    layer->block_out = aalloc(acts, num_positions * embed_dim);
}
/* Allocate all buffers for a batch of B sequences of T tokens and active_layers layers (training = also gradient buffers).
 * Layers below first_trained_layer share one scratch buffer (their activations are never needed again). */
void acts_alloc(Acts *acts, const Config *config, int batch_size, int seq_len, int active_layers, int first_trained_layer, int training)
{
    memset(acts, 0, sizeof(*acts));
    acts->batch_size = batch_size;
    acts->seq_len = seq_len;
    acts->active_layers = active_layers;
    acts->first_trained_layer = first_trained_layer;
    acts->max_keys = sparse_km(seq_len, config->window, config->stride, config->sink_count);
    size_t num_positions = (size_t)batch_size * seq_len, embed_dim = config->embed_dim, vocab_size = config->vocab_size;
    acts->embedded = aalloc(acts, num_positions * embed_dim);
    acts->final_norm_out = aalloc(acts, num_positions * embed_dim);
    acts->final_norm_mean = aalloc(acts, num_positions);
    acts->final_norm_inv_std = aalloc(acts, num_positions);
    acts->logits = aalloc(acts, num_positions * vocab_size);
    acts->probs = aalloc(acts, num_positions * vocab_size);
    layer_alloc(acts, &acts->scratch, config);
    for (int layer = 0; layer < active_layers; layer++)
        if (layer < first_trained_layer)
            acts->layer[layer] = &acts->scratch;
        else
        {
            layer_alloc(acts, &acts->trained_layer[layer], config);
            acts->layer[layer] = &acts->trained_layer[layer];
        }
    if (training)
    {
        acts->grad_residual = aalloc(acts, num_positions * embed_dim);
        acts->grad_final_norm = aalloc(acts, num_positions * embed_dim);
        acts->grad_mlp_activated = aalloc(acts, num_positions * 4 * embed_dim);
        acts->grad_mlp_hidden = aalloc(acts, num_positions * 4 * embed_dim);
        acts->grad_mlp_norm = aalloc(acts, num_positions * embed_dim);
        acts->grad_attn_mix = aalloc(acts, num_positions * embed_dim);
        acts->grad_qkv = aalloc(acts, num_positions * 3 * embed_dim);
        acts->grad_attn_norm = aalloc(acts, num_positions * embed_dim);
    }
}
/* Free every block allocated through aalloc. */
void acts_free(Acts *acts)
{
    for (int i = 0; i < acts->num_blocks; i++)
        free(acts->blocks[i]);
    acts->num_blocks = 0;
}
