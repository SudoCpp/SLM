/*
 * sparse_attention.c - Sparse attention pattern: which earlier tokens a query may attend to.
 * (part of the stacked GPT program; shared declarations are in sgpt.h)
 *
 * BACKGROUND: THE TRANSFORMER BLOCK (used by every file in this group)
 * --------------------------------------------------------------------
 * The network is a GPT: token ids -> embedding vectors -> L identical blocks -> final
 * LayerNorm -> logits over the vocabulary. The activations of the whole network are a
 * "residual stream" x of shape (B,T,C): B sequences in the batch, T positions, C channels.
 * Each block READS the stream, computes an update, and ADDS it back:
 *
 *     x = x + Attention( LN1(x) )          (pre-LayerNorm: normalize first, then transform)
 *     x = x + MLP( LN2(x) )                (MLP = C -> 4C -> activation -> C)
 *
 * Because of the "+", the identity path is always open: gradients flow straight down the
 * stream and a freshly added block can start as (near) identity (see model.c / stacking.c).
 * After the last block: lnf = LN(x); logits = lnf . token_embedding^T. The output head REUSES the token
 * embedding matrix token_embedding (V,C) ("tied embeddings", see forward_backward.c); there is no
 * separate output matrix. softmax(logits) is the next-token distribution.
 *
 * MULTI-HEAD CAUSAL SELF-ATTENTION
 * --------------------------------
 *   qkv = LN1(x) . Wqkv^T + b          shape (B,T,3C): q, k, v stacked along the last axis
 *   split C into NH heads of size hs = C/NH; head h owns channels [h*hs, (h+1)*hs)
 *   score(t,j) = q_t . k_j / sqrt(hs)  for key positions j <= t   (causal: no peeking ahead)
 *   w(t,.)     = softmax_j score(t,j)  (weights >= 0, sum to 1)
 *   y_t        = sum_j w(t,j) v_j      (weighted average of value vectors)
 *   out        = concat_heads(y) . Wproj^T + b     (output projection, back to C)
 * The 1/sqrt(hs) keeps the dot-product variance near 1 so softmax does not saturate.
 * Different heads can learn different "where to look" patterns, at the same total cost.
 *
 * SPARSE ATTENTION: WHICH KEYS DOES QUERY t SEE?
 * ----------------------------------------------
 * Dense causal attention costs O(T^2) time and memory per head (the att matrix is T x T).
 * Here query t is only allowed keys j <= t that satisfy ANY of:
 *   - window: j in the last `win` positions (t-win+1 .. t)   -> local context, like n-grams
 *   - sink:   j < sink, the first few tokens                 -> "attention sinks": softmax
 *             must put its mass somewhere, and a stable always-visible token is a good dump
 *   - stride: (t - j) is a multiple of `stride`              -> sparse long-range links, so
 *             information can still hop far back in a few layers
 * Cost per query is about win + sink + T/stride instead of t, so the attention matrix is
 * (B,NH,T,km) with km the maximum key count (sparse_km) rather than T. win <= 0 means dense.
 * The pattern depends only on (t, win, stride, sink), never on data, so forward, backward
 * and the KV-cache decoder all recompute exactly the same index lists.
 */
#include "sgpt.h"

/* ------------------------------------------------------------------ sparse attention pattern */
/* Query t may attend to key j <= t when: it is within the last `win` tokens, or among the first
 * `sink` tokens, or (t - j) is a multiple of `stride`. win <= 0 means dense. */

/* Upper bound km on the number of keys any query can have; sizes the att buffers (acts_memory.c).
 * Dense: T. Sparse: window + sinks + at most T/stride strided keys, +1 slack, capped at T. */
int sparse_km(int seq_len, int window, int stride, int sink_count)
{
    if (window <= 0 || window >= seq_len) return seq_len;
    int max_keys = window + sink_count + (stride > 0 ? seq_len / stride : 0) + 1;
    return max_keys < seq_len ? max_keys : seq_len;
}
/* Write the allowed keys of query t into idx in increasing order; returns how many.
 * Costs O(number of keys), not O(t). */
int sparse_keys(int position, int window, int stride, int sink_count, int *key_indices)
{
    int num_keys = 0;
    /* dense, or the window still covers everything from position 0: all of 0..t */
    if (window <= 0 || position < window)
    {
        for (int key_pos = 0; key_pos <= position; key_pos++) key_indices[num_keys++] = key_pos;
        return num_keys;
    }
    int window_start = position - window + 1;                                      /* the window is [lo, t], lo >= 1 here */
    for (int key_pos = 0; key_pos < sink_count && key_pos < window_start; key_pos++) key_indices[num_keys++] = key_pos;     /* sinks below the window */
    if (stride > 0)
    {                                          /* t - k*stride, in [sink, lo) */
        /* k = 1.. counts strides back from t. kmin is the first k that lands left of the window
         * (t - k*stride < lo); kmax the last k that is still >= sink (those < sink are already
         * listed as sinks). Looping k downward makes the indices come out increasing. */
        int first_step = (position - window_start) / stride + 1, last_step = position >= sink_count ? (position - sink_count) / stride : -1;
        for (int step = last_step; step >= first_step; step--) key_indices[num_keys++] = position - step * stride;
    }
    for (int key_pos = window_start; key_pos <= position; key_pos++) key_indices[num_keys++] = key_pos;
    return num_keys;
}
