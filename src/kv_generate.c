/*
 * kv_generate.c - KV cache, one-position decoding, text generation and chat loop.
 * (part of the stacked GPT program; shared declarations are in sgpt.h)
 *
 * AUTOREGRESSIVE GENERATION
 * A GPT models p(next token | all previous tokens). To write text we repeat:
 *   1. run the network on the tokens so far, get logits (one score per vocabulary id)
 *      for the NEXT token,
 *   2. turn the logits into probabilities and sample one token,
 *   3. append it to the context and go back to 1.
 *
 * WHY A KV CACHE
 * The naive way to do step 1 is to run the whole forward pass over the entire context
 * every time. With t tokens of context, one step then costs t positions through every
 * layer, and attention inside it costs O(t^2). Generating T tokens costs O(T^3) overall,
 * almost all of it recomputing numbers that did not change.
 * What does not change: in a causal model, the hidden state of position i only depends on
 * tokens 0..i. So the keys k_i and values v_i that every layer computes for an old
 * position i are the same forever. We store them once (the "KV cache") and each new token
 * needs only:
 *   - embed the token (one row of token_embedding),
 *   - per layer: layernorm, compute its own q, k, v (a matrix-VECTOR product),
 *   - rotate q and k with RoPE at the token's position (positions are absolute, so the
 *     cached keys were rotated when they were stored and never need rotating again),
 *   - append k and v to the cache,
 *   - attend: dot q with the cached keys the sparse pattern allows, softmax, and take the
 *     weighted sum of the cached values,
 *   - output projection, MLP, residual connections,
 *   - after the last layer: final layernorm and logits = hidden . token_embedding^T (tied embedding).
 * One step is therefore O(t) for attention plus O(1) positions of weight multiplications.
 * Queries are not cached: a query is only ever used by its own position.
 *
 * MATVEC vs MATMUL
 * Training pushes B*T rows through each weight matrix at once (matmul: many rows, lots of
 * reuse of each weight, parallelise over rows). Decoding has exactly ONE row, so it is a
 * matrix-vector product (matvec): memory-bound, every weight is read once per token, and
 * the only thing left to parallelise over is the output elements.
 *
 * MEMORY LAYOUT
 *   kc->k, kc->v : [layer][T][C]   i.e. index ((l*T + pos)*C + channel); the C channels are
 *                  NH heads of head_size = C/NH values each, head h at offset h*hs.
 *   kc->tok      : the token ids currently in the cache (needed for the rebase below).
 *
 * WHEN THE CONTEXT FILLS UP ("rebase")
 * The model was trained with positions 0..T-1 only, so we cannot go past T. When the cache
 * is full we drop the oldest half, keep the newest T/2 tokens and RE-ENCODE them from
 * position 0. We cannot simply shift the cache: the stored keys were rotated for their old
 * positions, and RoPE encodes position in the rotation, so they would carry wrong
 * positions. Re-encoding costs T/2 steps but happens only once every T/2 tokens.
 *
 * SAMPLING
 * logits -> divide by temperature -> softmax -> draw from that distribution.
 * temp < 1 sharpens it (safer, more repetitive), temp > 1 flattens it (wilder).
 * temp <= 0 means greedy: always take the highest logit (no random draw, and no division by 0).
 * If the scores are not finite (training diverged) generation stops with a message.
 *
 * Also in this file: a streaming UTF-8 output filter and the interactive chat loop.
 */
#include "sgpt.h"
#include "blas_helpers.h" /* optional CBLAS path, built only with -DHAVE_BLAS */

/* ------------------------------------------------------------------ KV cache + one-position decoding */
/* Layer norm of a single row (same arithmetic as layernorm_forward, so the cache path matches
 * the full forward pass): normalise to mean 0 / variance 1, then scale by w and shift by b. */
static void ln_row(real *out, const real *input, const real *gain, const real *bias, int embed_dim)
{
    real mean_val = 0, sq_sum = 0;
    for (int i = 0; i < embed_dim; i++)
        mean_val += input[i];
    mean_val /= embed_dim;
    for (int i = 0; i < embed_dim; i++)
        sq_sum += (input[i] - mean_val) * (input[i] - mean_val);
    real inv_std = 1 / sqrt(sq_sum / embed_dim + (real)1e-5);
    for (int i = 0; i < embed_dim; i++)
        out[i] = (input[i] - mean_val) * inv_std * gain[i] + (bias ? bias[i] : 0);
}
/* o = W x + bias for ONE row. W is [Co][Ci] row-major, so output j is a dot product of x with
 * a contiguous row of W. Parallel over outputs (a 1-row matmul has no rows to split); the
 * `if` skips threading for small products where thread startup would cost more than it saves. */
static void matvec(real *out, const real *input, const real *weight, const real *bias, int in_dim, int out_dim)
{
#ifdef HAVE_BLAS
    if (bias)
    {
        for (int out_col = 0; out_col < out_dim; out_col++)
            out[out_col] = bias[out_col];
        sgpt_gemv(CblasNoTrans, out_dim, in_dim, (real)1.0, weight, in_dim, input, 1, (real)1.0, out, 1);
    }
    else
    {
        sgpt_gemv(CblasNoTrans, out_dim, in_dim, (real)1.0, weight, in_dim, input, 1, (real)0.0, out, 1);
    }
#else
    /* SPEED: same four-rows-at-a-time grouping as matmul_forward */
    int grouped = out_dim - out_dim % ROWS_PER_PASS;
#pragma omp parallel for if ((size_t)in_dim * out_dim > 65536)
    for (int out_col = 0; out_col < grouped; out_col += ROWS_PER_PASS)
    {
        const real *weight_row_0 = weight + (size_t)out_col * in_dim, *weight_row_1 = weight_row_0 + in_dim;
        const real *weight_row_2 = weight_row_1 + in_dim, *weight_row_3 = weight_row_2 + in_dim;
        real sum_0 = 0, sum_1 = 0, sum_2 = 0, sum_3 = 0;
#pragma omp simd reduction(+ : sum_0, sum_1, sum_2, sum_3)
        for (int i = 0; i < in_dim; i++)
        {
            real input_value = input[i];
            sum_0 += input_value * weight_row_0[i];
            sum_1 += input_value * weight_row_1[i];
            sum_2 += input_value * weight_row_2[i];
            sum_3 += input_value * weight_row_3[i];
        }
        out[out_col] = sum_0 + (bias ? bias[out_col] : 0);
        out[out_col + 1] = sum_1 + (bias ? bias[out_col + 1] : 0);
        out[out_col + 2] = sum_2 + (bias ? bias[out_col + 2] : 0);
        out[out_col + 3] = sum_3 + (bias ? bias[out_col + 3] : 0);
    }
    for (int out_col = grouped; out_col < out_dim; out_col++)
    {
        const real *weight_row = weight + (size_t)out_col * in_dim;
        real sum = 0;
#pragma omp simd reduction(+ : sum)
        for (int i = 0; i < in_dim; i++)
            sum += input[i] * weight_row[i];
        out[out_col] = sum + (bias ? bias[out_col] : 0);
    }
#endif
}

/* Allocate an empty cache (n = 0) plus the per-step scratch buffers, sized from the model config. */
void kv_init(KVCache *cache, const Model *model)
{
    const Config *config = &model->config;
    size_t embed_dim = (size_t)config->embed_dim;
    memset(cache, 0, sizeof *cache);
    cache->capacity = config->seq_len;
    cache->keys = calloc((size_t)config->num_layers * config->seq_len * embed_dim, sizeof(real));
    cache->values = calloc((size_t)config->num_layers * config->seq_len * embed_dim, sizeof(real));
    cache->tokens = calloc((size_t)config->seq_len, sizeof(int));
    cache->key_indices = calloc((size_t)config->seq_len, sizeof(int));
    cache->residual = calloc(embed_dim, sizeof(real));
    cache->norm_out = calloc(embed_dim, sizeof(real));
    cache->qkv = calloc(3 * embed_dim, sizeof(real));
    cache->attn_out = calloc(embed_dim, sizeof(real));
    cache->mlp_hidden = calloc(4 * embed_dim, sizeof(real));
    cache->mlp_activated = calloc(4 * embed_dim, sizeof(real));
    cache->attn_scores = calloc((size_t)config->seq_len, sizeof(real));
    cache->logits = calloc((size_t)config->vocab_size, sizeof(real));
}
/* Release everything kv_init allocated. */
void kv_free(KVCache *kc)
{
    free(kc->keys);
    free(kc->values);
    free(kc->tokens);
    free(kc->key_indices);
    free(kc->residual);
    free(kc->norm_out);
    free(kc->qkv);
    free(kc->attn_out);
    free(kc->mlp_hidden);
    free(kc->mlp_activated);
    free(kc->attn_scores);
    free(kc->logits);
    memset(kc, 0, sizeof *kc);
}

/* Attention for ONE position, all heads: score its query against the cached keys it may see, turn the scores into
 * probabilities and mix the cached values with them. query and out hold embed_dim numbers; scores needs num_keys. */
static void attend(real *out, const real *query_all, const real *layer_keys, const real *layer_values, const int *key_indices, int num_keys, real *scores, int embed_dim, int num_heads)
{
    int head_size = embed_dim / num_heads;
    real scale = 1 / sqrt((real)head_size);
    for (int head = 0; head < num_heads; head++)
    {
        const real *query = query_all + head * head_size;
        real max_score = -1e30, total = 0;
        for (int key_num = 0; key_num < num_keys; key_num++)
        {
            const real *key = layer_keys + (size_t)key_indices[key_num] * embed_dim + head * head_size;
            real score = 0;
            for (int i = 0; i < head_size; i++)
                score += query[i] * key[i];
            scores[key_num] = score * scale;
            if (scores[key_num] > max_score)
                max_score = scores[key_num];
        }
        for (int key_num = 0; key_num < num_keys; key_num++)
        {
            scores[key_num] = exp(scores[key_num] - max_score);
            total += scores[key_num];
        }
        for (int key_num = 0; key_num < num_keys; key_num++)
            scores[key_num] /= total;
        real *out_vec = out + head * head_size;
        for (int i = 0; i < head_size; i++)
            out_vec[i] = 0;
        for (int key_num = 0; key_num < num_keys; key_num++)
        {
            const real *value = layer_values + (size_t)key_indices[key_num] * embed_dim + head * head_size;
            for (int i = 0; i < head_size; i++)
                out_vec[i] += scores[key_num] * value[i];
        }
    }
}

/* Run ONE token through all layers at position kc->n (must be < T). Keys/values of the earlier
 * positions come from the cache; only this position's q/k/v are computed.
 * want_logits = 0 skips the final layernorm and the V-wide output matvec (the most expensive
 * single product), used when we only need to fill the cache, e.g. for prompt tokens. */
static void kv_step(const Model *model, KVCache *cache, int token, int want_logits)
{
    const Config *config = &model->config;
    const Ptrs *weights = &model->weights;
    int embed_dim = config->embed_dim, num_heads = config->num_heads, head_size = embed_dim / num_heads, half_head = head_size / 2, vocab_size = config->vocab_size, seq_len = config->seq_len, position = cache->count;
    /* residual stream x starts as the token embedding (no learned position vector: RoPE handles position) */
    memcpy(cache->residual, weights->token_embedding + (size_t)token * embed_dim, (size_t)embed_dim * sizeof(real));
    for (int layer = 0; layer < config->num_layers; layer++)
    {
        /* ---- attention block (pre-norm): x += proj(attention(ln1(x))) ---- */
        ln_row(cache->norm_out, cache->residual, weights->layers[layer].attn_norm_gain, weights->layers[layer].attn_norm_bias, embed_dim);
        matvec(cache->qkv, cache->norm_out, weights->layers[layer].qkv_weight, weights->layers[layer].qkv_bias, embed_dim, 3 * embed_dim);
        /* qkv = [q | k | v], C each. Rotate q and k per head by the angle for position pos (sgn=+1: forward rotation). v is not rotated. */
        for (int head = 0; head < num_heads; head++)
        {
            rope_head(cache->qkv + head * head_size, head_size, model->rope_cos + (size_t)position * half_head, model->rope_sin + (size_t)position * half_head, 1);
            rope_head(cache->qkv + embed_dim + head * head_size, head_size, model->rope_cos + (size_t)position * half_head, model->rope_sin + (size_t)position * half_head, 1);
        }
        /* append this position's (already rotated) k and v to this layer's cache */
        real *layer_keys = cache->keys + (size_t)layer * seq_len * embed_dim, *layer_values = cache->values + (size_t)layer * seq_len * embed_dim;
        memcpy(layer_keys + (size_t)position * embed_dim, cache->qkv + embed_dim, (size_t)embed_dim * sizeof(real));
        memcpy(layer_values + (size_t)position * embed_dim, cache->qkv + 2 * embed_dim, (size_t)embed_dim * sizeof(real));
        /* indices of the earlier positions (and itself) this query may see: dense, or window/stride/sink */
        int num_keys = sparse_keys(position, config->window, config->stride, config->sink_count, cache->key_indices);
        attend(cache->attn_out, cache->qkv, layer_keys, layer_values, cache->key_indices, num_keys, cache->attn_scores, embed_dim, num_heads);
        /* output projection of the concatenated heads, added back to the residual stream */
        matvec(cache->norm_out, cache->attn_out, weights->layers[layer].attn_proj_weight, weights->layers[layer].attn_proj_bias, embed_dim, embed_dim);
        for (int i = 0; i < embed_dim; i++)
            cache->residual[i] += cache->norm_out[i];
        /* ---- MLP block: x += fp(act(fc(ln2(x)))), hidden width 4C, per-unit activation ---- */
        ln_row(cache->norm_out, cache->residual, weights->layers[layer].mlp_norm_gain, weights->layers[layer].mlp_norm_bias, embed_dim);
        matvec(cache->mlp_hidden, cache->norm_out, weights->layers[layer].mlp_up_weight, weights->layers[layer].mlp_up_bias, embed_dim, 4 * embed_dim);
        act_forward(cache->mlp_activated, cache->mlp_hidden, 1, 4 * embed_dim, model->activation_ids + (size_t)layer * 4 * embed_dim);
        matvec(cache->norm_out, cache->mlp_activated, weights->layers[layer].mlp_down_weight, weights->layers[layer].mlp_down_bias, 4 * embed_dim, embed_dim);
        for (int i = 0; i < embed_dim; i++)
            cache->residual[i] += cache->norm_out[i];
    }
    if (want_logits)
    { /* logits[v] = h . token_embedding[v]: the output layer shares the embedding matrix */
        ln_row(cache->norm_out, cache->residual, weights->final_norm_gain, weights->final_norm_bias, embed_dim);
        matvec(cache->logits, cache->norm_out, weights->token_embedding, NULL, embed_dim, vocab_size);
    }
    cache->tokens[position] = token;
    cache->count++; /* remember the token so a rebase can replay it */
}
/* CHUNKED PREFILL: read several prompt tokens in one go. Instead of sending one token through all layers and then the
 * next, the whole chunk goes through each layer together, so the matrix multiplies work on many rows at once (and can
 * use several cores). Same arithmetic as kv_step. Only the LAST token's scores (cache->logits) are computed.
 * The cache must have room: cache->count + count <= cache->capacity. */
static void prefill_chunk(const Model *model, KVCache *cache, const int *tokens, int count, int want_logits)
{
    const Config *config = &model->config;
    const Ptrs *weights = &model->weights;
    int embed_dim = config->embed_dim, num_heads = config->num_heads, head_size = embed_dim / num_heads, half_head = head_size / 2;
    int seq_len = config->seq_len, start = cache->count;
    size_t row_size = (size_t)count * embed_dim;
    real *residual = malloc(row_size * sizeof(real)), *normed = malloc(row_size * sizeof(real)), *qkv = malloc(3 * row_size * sizeof(real));
    real *attn_out = malloc(row_size * sizeof(real)), *hidden = malloc(4 * row_size * sizeof(real)), *activated = malloc(4 * row_size * sizeof(real));
    real *mean = malloc((size_t)count * sizeof(real)), *inv_std = malloc((size_t)count * sizeof(real)), *scores = malloc((size_t)seq_len * sizeof(real));
    int *key_indices = malloc((size_t)seq_len * sizeof(int));
    for (int row = 0; row < count; row++)
        memcpy(residual + (size_t)row * embed_dim, weights->token_embedding + (size_t)tokens[row] * embed_dim, (size_t)embed_dim * sizeof(real));
    for (int layer = 0; layer < config->num_layers; layer++)
    {
        const __typeof__(weights->layers[0]) *w = &weights->layers[layer];
        real *layer_keys = cache->keys + (size_t)layer * seq_len * embed_dim, *layer_values = cache->values + (size_t)layer * seq_len * embed_dim;
        layernorm_forward(normed, mean, inv_std, residual, w->attn_norm_gain, w->attn_norm_bias, count, embed_dim);
        matmul_forward(qkv, normed, w->qkv_weight, w->qkv_bias, count, embed_dim, 3 * embed_dim);
        for (int row = 0; row < count; row++) /* rotate q and k, then store every position's k and v first */
        {
            real *row_qkv = qkv + (size_t)row * 3 * embed_dim;
            int position = start + row;
            for (int head = 0; head < num_heads; head++)
            {
                rope_head(row_qkv + head * head_size, head_size, model->rope_cos + (size_t)position * half_head, model->rope_sin + (size_t)position * half_head, 1);
                rope_head(row_qkv + embed_dim + head * head_size, head_size, model->rope_cos + (size_t)position * half_head, model->rope_sin + (size_t)position * half_head, 1);
            }
            memcpy(layer_keys + (size_t)position * embed_dim, row_qkv + embed_dim, (size_t)embed_dim * sizeof(real));
            memcpy(layer_values + (size_t)position * embed_dim, row_qkv + 2 * embed_dim, (size_t)embed_dim * sizeof(real));
        }
        for (int row = 0; row < count; row++) /* each position only looks at itself and earlier ones */
        {
            int num_keys = sparse_keys(start + row, config->window, config->stride, config->sink_count, key_indices);
            attend(attn_out + (size_t)row * embed_dim, qkv + (size_t)row * 3 * embed_dim, layer_keys, layer_values, key_indices, num_keys, scores, embed_dim, num_heads);
        }
        matmul_forward(normed, attn_out, w->attn_proj_weight, w->attn_proj_bias, count, embed_dim, embed_dim);
        for (size_t i = 0; i < row_size; i++)
            residual[i] += normed[i];
        layernorm_forward(normed, mean, inv_std, residual, w->mlp_norm_gain, w->mlp_norm_bias, count, embed_dim);
        matmul_forward(hidden, normed, w->mlp_up_weight, w->mlp_up_bias, count, embed_dim, 4 * embed_dim);
        act_forward(activated, hidden, count, 4 * embed_dim, model->activation_ids + (size_t)layer * 4 * embed_dim);
        matmul_forward(normed, activated, w->mlp_down_weight, w->mlp_down_bias, count, 4 * embed_dim, embed_dim);
        for (size_t i = 0; i < row_size; i++)
            residual[i] += normed[i];
    }
    if (want_logits)
    {
        layernorm_forward(normed, mean, inv_std, residual + (size_t)(count - 1) * embed_dim, weights->final_norm_gain, weights->final_norm_bias, 1, embed_dim);
        matvec(cache->logits, normed, weights->token_embedding, NULL, embed_dim, config->vocab_size);
    }
    memcpy(cache->tokens + start, tokens, (size_t)count * sizeof(int));
    cache->count += count;
    free(residual);
    free(normed);
    free(qkv);
    free(attn_out);
    free(hidden);
    free(activated);
    free(mean);
    free(inv_std);
    free(scores);
    free(key_indices);
}
void kv_prefill(const Model *model, KVCache *cache, const int *tokens, int count)
{
    for (int done = 0; done < count; done += PREFILL_CHUNK)
    {
        int chunk = count - done < PREFILL_CHUNK ? count - done : PREFILL_CHUNK;
        prefill_chunk(model, cache, tokens + done, chunk, done + chunk == count);
    }
}

/* Append a token. If the cache is full, drop the oldest half and re-encode the rest from
 * position 0 first, so positions and contexts always look like they did in training. */
void kv_push(const Model *model, KVCache *cache, int token, int want_logits)
{
    if (cache->count >= cache->capacity)
    {
        /* rebase: the newest half is copied out, the cache is emptied, and the kept tokens are replayed at positions 0..keep-1 */
        int keep = cache->capacity / 2;
        if (keep < 1)
            keep = 1;
        int *recent = malloc((size_t)keep * sizeof(int));
        memcpy(recent, cache->tokens + (cache->capacity - keep), (size_t)keep * sizeof(int));
        cache->count = 0;
        for (int i = 0; i < keep; i++)
            kv_step(model, cache, recent[i], 0);
        free(recent);
    }
    kv_step(model, cache, token, want_logits);
}

/* Terminal-safe output of generated bytes. A token can end in the middle of a multi-byte UTF-8
 * character (and an untrained model can emit broken sequences), so bytes are checked as they stream:
 * complete valid sequences pass through, anything else is shown as '?'. */
/* State machine: b = bytes of the sequence being assembled, have = how many so far, need = how many
 * continuation bytes are still missing. A sequence is printed only when complete and valid. */
typedef struct
{
    unsigned char b[4];
    int have, need;
    unsigned char lo, hi;
} U8Out; /* lo..hi: allowed range of the next byte */
static void u8_put(U8Out *utf8, unsigned char byte)
{
    if (utf8->need)
    {
        if (byte >= utf8->lo && byte <= utf8->hi)
        {
            utf8->b[utf8->have++] = byte;
            utf8->lo = 0x80;
            utf8->hi = 0xBF;
            if (--utf8->need == 0)
            {
                fwrite(utf8->b, 1, (size_t)utf8->have, stdout);
                utf8->have = 0;
            }
            return;
        }
        putchar('?');
        utf8->need = 0;
        utf8->have = 0; /* broken sequence; c is handled fresh below */
    }
    if (byte == '\n' || byte == '\t' || (byte >= 32 && byte < 127))
        putchar(byte);
    else if (byte >= 0xC2 && byte <= 0xF4)
    {
        utf8->b[0] = byte;
        utf8->have = 1;
        utf8->need = byte >= 0xF0 ? 3 : byte >= 0xE0 ? 2
                                                     : 1;
        utf8->lo = 0x80;
        utf8->hi = 0xBF; /* Unicode rules for the 2nd byte: no overlongs, surrogates or > U+10FFFF */
        if (byte == 0xE0)
            utf8->lo = 0xA0;
        else if (byte == 0xED)
            utf8->hi = 0x9F;
        else if (byte == 0xF0)
            utf8->lo = 0x90;
        else if (byte == 0xF4)
            utf8->hi = 0x8F;
    }
    else
        putchar('?');
}
/* End of output: a half-finished sequence is shown as a single "?". */
static void u8_flush(U8Out *u)
{
    if (u->need)
        putchar('?');
    u->need = 0;
    u->have = 0;
}

/* Where generated text goes: through the UTF-8 filter to the screen, and also collected into a string. */
typedef struct
{
    U8Out u8;
    char *text;
    size_t length, capacity;
} Sink;

static void sink_put(Sink *sink, const unsigned char *bytes, size_t length)
{
    for (size_t i = 0; i < length; i++)
    {
        u8_put(&sink->u8, bytes[i]);
        if (sink->length + 1 >= sink->capacity)
        {
            sink->capacity = sink->capacity ? sink->capacity * 2 : 256;
            sink->text = realloc(sink->text, sink->capacity);
        }
        sink->text[sink->length++] = (char)bytes[i];
    }
}

/* ------------------------------------------------------------------ choosing the next token */
SampleOptions sample_options = {.top_k = 0, .top_p = 1.0, .repeat_penalty = 1.0, .repeat_last = 64}; /* defaults: all off */

typedef struct
{
    double probability;
    int token;
} Candidate;

StopRules stop_rules;      /* defaults: no extra stops, a blank line ends a chat reply */
static int last_stop = -1; /* which of the extra stop strings ended the latest reply (-1 = none) */

int stop_rules_add(const char *text)
{
    if (stop_rules.count >= MAX_STOPS)
        return 0;
    char *out = stop_rules.text[stop_rules.count];
    int length = 0;
    for (const char *in = text; *in; in++)
    {
        char byte = *in;
        if (byte == '\\' && (in[1] == 'n' || in[1] == 't'))
        {
            byte = in[1] == 'n' ? '\n' : '\t';
            in++;
        }
        if (length >= 64)
            return 0;
        out[length++] = byte;
    }
    if (!length)
        return 0;
    out[length] = 0;
    stop_rules.count++;
    return 1;
}
static int more_likely_first(const void *first, const void *second)
{
    const Candidate *a = first, *b = second;
    return a->probability > b->probability ? -1 : a->probability < b->probability ? 1
                                                                                  : a->token - b->token;
}

/* Pick the next token from the scores. recent[] = tokens already produced in this reply. probs and adjusted are
 * scratch space for num_valid numbers. Returns -1 if the scores are not finite.
 *   1. repetition penalty: a recently used token has its score pushed down;
 *   2. temperature + softmax: scores become probabilities (temperature <= 0: just take the best);
 *   3. top-k, then top-p: unlikely tokens are removed;
 *   4. draw one token at random in proportion to what is left. */
static int pick_token(const real *logits, int num_valid, double temperature, const int *recent, int recent_count, real *probs, real *adjusted)
{
    memcpy(adjusted, logits, (size_t)num_valid * sizeof(real));
    if (sample_options.repeat_penalty > 1.0)
    {
        int first = recent_count > sample_options.repeat_last ? recent_count - sample_options.repeat_last : 0;
        for (int i = first; i < recent_count; i++)
        {
            int token = recent[i], seen_before = 0;
            for (int j = first; j < i; j++)
                seen_before |= recent[j] == token; /* penalize each token once */
            if (!seen_before)
                adjusted[token] = adjusted[token] > 0 ? adjusted[token] / (real)sample_options.repeat_penalty : adjusted[token] * (real)sample_options.repeat_penalty;
        }
    }
    int pick = 0;
    if (temperature <= 0.0)
    {
        for (int i = 1; i < num_valid; i++)
            if (adjusted[i] > adjusted[pick])
                pick = i;
        return pick;
    }
    /* subtracting the max avoids overflow and does not change the result */
    real max_logit = adjusted[0], total = 0;
    for (int i = 1; i < num_valid; i++)
        if (adjusted[i] > max_logit)
            max_logit = adjusted[i];
    for (int i = 0; i < num_valid; i++)
    {
        probs[i] = exp((adjusted[i] - max_logit) / (real)temperature);
        total += probs[i];
    }
    if (!isfinite((double)total))
        return -1;
    if ((sample_options.top_k > 0 && sample_options.top_k < num_valid) || sample_options.top_p < 1.0)
    {
        Candidate *candidates = malloc((size_t)num_valid * sizeof(Candidate));
        for (int i = 0; i < num_valid; i++)
            candidates[i] = (Candidate){probs[i], i};
        qsort(candidates, (size_t)num_valid, sizeof(Candidate), more_likely_first);
        int keep = sample_options.top_k > 0 && sample_options.top_k < num_valid ? sample_options.top_k : num_valid;
        if (sample_options.top_p < 1.0)
        {
            double kept_total = 0, running = 0;
            for (int i = 0; i < keep; i++)
                kept_total += candidates[i].probability;
            for (int i = 0; i < keep; i++)
            {
                running += candidates[i].probability;
                if (running >= sample_options.top_p * kept_total)
                {
                    keep = i + 1;
                    break;
                }
            }
        }
        for (int i = keep; i < num_valid; i++)
            probs[candidates[i].token] = 0;
        free(candidates);
        total = 0;
        for (int i = 0; i < num_valid; i++)
            total += probs[i];
    }
    /* inverse-CDF sampling: draw a number in [0, total) and take the first token whose running total reaches it */
    double target = rnd_uniform() * total, running = 0;
    pick = num_valid - 1;
    for (int i = 0; i < num_valid; i++)
    {
        running += probs[i];
        if (probs[i] > 0 && running >= target)
        {
            pick = i;
            break;
        }
    }
    while (pick > 0 && probs[pick] == 0)
        pick--; /* rounding must not select a removed token */
    return pick;
}

/* Continue `prompt` by up to n_tokens tokens. temp < 1 = safer, > 1 = wilder, <= 0 = greedy.
 * echo = print the prompt first. Output is streamed token by token.
 *
 * stops = NULL, or a NULL-terminated list of strings (each at most 64 bytes). Generation ends as soon as the
 * output contains one of them, and the stop string itself is neither printed nor returned. This is how a chat
 * turn ends: the model is trained on "User: ...\nAssistant: ...\nUser: ..." so after its answer it starts
 * writing the next "\nUser:", and we cut it there. A stop string can arrive split over several tokens, so any
 * text that could still turn into a stop string is HELD BACK (not shown yet) until it is clear.
 *
 * Returns the generated text as a malloc'ed string (the caller frees it). */
char *generate_ex(Model *model, const char *prompt, int max_tokens, double temperature, int echo, const char *const *stops)
{
    if (!model->tokenizer.token_length)
        tok_finalize(&model->tokenizer); /* a model never trained has no merges yet: plain bytes */
    int seq_len = model->config.seq_len, vocab_size = model->config.vocab_size, num_valid = 256 + model->tokenizer.num_merges;
    if (num_valid > vocab_size)
        num_valid = vocab_size;
    size_t prompt_length = strlen(prompt);
    if (prompt_length == 0)
    {
        prompt = " ";
        prompt_length = 1;
    }
    int *prompt_tokens = malloc((prompt_length + 1) * sizeof(int));
    int prompt_count = (int)tok_encode(&model->tokenizer, (const unsigned char *)prompt, prompt_length, prompt_tokens);
    KVCache cache;
    kv_init(&cache, model);
    real *probs = malloc((size_t)num_valid * sizeof(real));
    Sink sink;
    memset(&sink, 0, sizeof sink);
    unsigned char pending[1024];
    size_t pending_length = 0;
    int finished = 0; /* text produced but not shown yet */
    if (echo)
        printf("%s", prompt);
    last_stop = -1;
    /* feed the prompt (only its last T tokens if it is longer); logits are needed just after the final one */
    int prompt_start = prompt_count > seq_len ? prompt_count - seq_len : 0;
    kv_prefill(model, &cache, prompt_tokens + prompt_start, prompt_count - prompt_start);
    real *adjusted = malloc((size_t)num_valid * sizeof(real));
    int *reply_tokens = malloc(((size_t)(max_tokens > 0 ? max_tokens : 0) + 1) * sizeof(int));
    int reply_count = 0;
    for (int step = 0; step < max_tokens && !finished; step++)
    {
        int pick = pick_token(cache.logits, num_valid, temperature, reply_tokens, reply_count, probs, adjusted);
        if (pick < 0)
        {
            fprintf(stderr, "\ngeneration stopped: the model produced non-finite scores (did training diverge?)\n");
            break;
        }
        reply_tokens[reply_count++] = pick;
        /* a token is a byte string: add it to the pending text, then decide how much of that is safe to show */
        size_t piece_length = (size_t)model->tokenizer.token_length[pick];
        if (pending_length + piece_length > sizeof pending)
        {
            sink_put(&sink, pending, pending_length);
            pending_length = 0;
        }
        memcpy(pending + pending_length, model->tokenizer.token_bytes[pick], piece_length);
        pending_length += piece_length;
        size_t show = pending_length;
        if (stops)
        {
            size_t cut_at = (size_t)-1, held = 0;
            for (int stop_num = 0; stops[stop_num]; stop_num++)
            {
                size_t stop_length = strlen(stops[stop_num]);
                for (size_t i = 0; i + stop_length <= pending_length; i++) /* the stop string appears in full */
                    if (!memcmp(pending + i, stops[stop_num], stop_length))
                    {
                        if (i < cut_at)
                            cut_at = i;
                        break;
                    }
                for (size_t overlap = stop_length - 1 < pending_length ? stop_length - 1 : pending_length; overlap > 0; overlap--) /* the end of the text might be its beginning */
                    if (!memcmp(pending + pending_length - overlap, stops[stop_num], overlap))
                    {
                        if (overlap > held)
                            held = overlap;
                        break;
                    }
            }
            if (cut_at != (size_t)-1)
            {
                show = cut_at;
                finished = 1;
                for (int extra = 0; extra < stop_rules.count; extra++) /* remember if one of the user's stops did it */
                    if (!memcmp(pending + cut_at, stop_rules.text[extra], strlen(stop_rules.text[extra]) <= pending_length - cut_at ? strlen(stop_rules.text[extra]) : 0) && strlen(stop_rules.text[extra]) <= pending_length - cut_at)
                        last_stop = extra;
            }
            else
                show = pending_length - held;
        }
        sink_put(&sink, pending, show);
        if (finished)
            pending_length = 0;
        else
        {
            memmove(pending, pending + show, pending_length - show);
            pending_length -= show;
        }
        fflush(stdout);
        if (step + 1 < max_tokens && !finished)
            kv_push(model, &cache, pick, 1);
    }
    if (!finished)
        sink_put(&sink, pending, pending_length); /* the held-back tail never became a stop string */
    u8_flush(&sink.u8);
    fflush(stdout);
    kv_free(&cache);
    free(probs);
    free(prompt_tokens);
    free(adjusted);
    free(reply_tokens);
    if (!sink.text)
        sink.text = malloc(1);
    sink.text[sink.length] = 0;
    return sink.text;
}

/* Plain continuation of a prompt (no stop strings), followed by a newline. */
void generate(Model *model, const char *prompt, int max_tokens, double temperature, int echo)
{
    const char *stops[MAX_STOPS + 1];
    for (int i = 0; i < stop_rules.count; i++)
        stops[i] = stop_rules.text[i];
    stops[stop_rules.count] = NULL;
    free(generate_ex(model, prompt, max_tokens, temperature, echo, stop_rules.count ? stops : NULL));
    printf("\n");
}

/* ---- User / Assistant conversation ----
 * A base model only continues text. To make it answer, we show it the layout it was fine-tuned on:
 *     User: <what you typed>
 *     Assistant:                <- the model writes from here
 * and stop it when it begins the next "\nUser:" (or a blank line). The finished turn is appended to the
 * history, so the next question is asked in the context of the earlier ones. The prompt only ever holds
 * the last T tokens, so the oldest whole turns are dropped to keep it within about the context length. */
void talk_turn(Model *model, char **history, const char *user, int max_tokens, double temperature)
{
    /* "\nUser:" always ends a reply. A blank line does too unless --keep-blank-lines. Then the user's own stops. */
    const char *stops[MAX_STOPS + 3];
    int num_stops = 0;
    stops[num_stops++] = "\nUser:";
    if (!stop_rules.keep_blank_lines)
        stops[num_stops++] = "\n\n";
    for (int i = 0; i < stop_rules.count; i++)
        stops[num_stops++] = stop_rules.text[i];
    stops[num_stops] = NULL;
    if (!*history)
        *history = strdup("");
    /* FACTS (facts.c): look up the facts this question (or the previous user line) needs and put them at the TOP of the prompt.
     * They are not stored in the history: they are looked up again for every turn, so a changed fact applies immediately. */
    char fact_header[300] = "", previous_question[256] = "";
    if (facts_enabled())
    {
        const char *last_user = NULL;
        for (const char *found = *history; (found = strstr(found, "User:")); found += 5)
            last_user = found;
        if (last_user)
        {
            last_user += 5;
            size_t length = strcspn(last_user, "\n");
            if (length > sizeof previous_question - 1)
                length = sizeof previous_question - 1;
            memcpy(previous_question, last_user, length);
            previous_question[length] = 0;
        }
        if (facts_select(user, previous_question, fact_header, sizeof fact_header))
            printf("  [facts: %.*s]\n", (int)strcspn(fact_header + 7, "\n"), fact_header + 7);
    }
    size_t history_length = strlen(*history), needed = history_length + strlen(user) + 32;
    *history = realloc(*history, needed);
    snprintf(*history + history_length, needed - history_length, "User: %s\nAssistant:", user);
    size_t limit = 2 * (size_t)model->config.seq_len;
    limit = limit > strlen(fact_header) + 64 ? limit - strlen(fact_header) : 64; /* the facts line uses up part of the context */
    while (strlen(*history) > limit)                                             /* roughly 2.2 bytes per token */
    {
        char *last_user = strstr(*history + 1, "\nUser:");
        if (!last_user)
            break;
        memmove(*history, last_user + 1, strlen(last_user + 1) + 1);
    }
    printf("Assistant:");
    fflush(stdout);
    char *prompt = malloc(strlen(fact_header) + strlen(*history) + 1);
    strcpy(prompt, fact_header);
    strcat(prompt, *history);
    char *reply = generate_ex(model, prompt, max_tokens, temperature, 0, stops);
    free(prompt);
    printf("\n");
    size_t reply_length = strlen(reply);
    while (reply_length && isspace((unsigned char)reply[reply_length - 1]))
        reply[--reply_length] = 0;
    /* a custom end marker such as <end> is part of the trained format, so it goes back into the history */
    const char *marker = last_stop >= 0 ? stop_rules.text[last_stop] : "";
    history_length = strlen(*history);
    needed = history_length + reply_length + strlen(marker) + 4;
    *history = realloc(*history, needed);
    snprintf(*history + history_length, needed - history_length, "%s%s\n", reply, marker);
    free(reply);
}

/* Conversation loop for the command line (--talk): a line typed is the next "User:" turn. Ctrl-D quits. */
void talk_loop(Model *model, double temperature, int max_tokens)
{
    char line[4096], *hist = strdup("");
    printf("Talk to the model (User:/Assistant: format). Ctrl-D quits.\n");
    for (;;)
    {
        printf("You: ");
        fflush(stdout);
        if (!fgets(line, sizeof line, stdin))
            break;
        line[strcspn(line, "\n")] = 0;
        if (*line)
            talk_turn(model, &hist, line, max_tokens, temperature);
    }
    printf("\n");
    free(hist);
}

/* Interactive loop: each line typed is a fresh prompt (no memory between lines); the model continues it
 * for `len` tokens. Ends at EOF (Ctrl-D). */
void chat_loop(Model *model, double temperature, int max_tokens)
{
    char line[4096];
    printf("Type some text and press Enter; the model continues it. Ctrl-D quits.\n");
    for (;;)
    {
        printf("> ");
        fflush(stdout);
        if (!fgets(line, sizeof line, stdin))
            break;
        line[strcspn(line, "\n")] = 0;
        generate(model, line, max_tokens, temperature, 0);
    }
    printf("\n");
}
