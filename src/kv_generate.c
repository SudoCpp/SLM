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
#include "blas_helpers.h"   /* optional CBLAS path, built only with -DHAVE_BLAS */

/* ------------------------------------------------------------------ KV cache + one-position decoding */
/* Layer norm of a single row (same arithmetic as layernorm_forward, so the cache path matches
 * the full forward pass): normalise to mean 0 / variance 1, then scale by w and shift by b. */
static void ln_row(real *out, const real *input, const real *gain, const real *bias, int embed_dim)
{
    real mean_val = 0, sq_sum = 0;
    for (int i = 0; i < embed_dim; i++) mean_val += input[i];
    mean_val /= embed_dim;
    for (int i = 0; i < embed_dim; i++) sq_sum += (input[i] - mean_val) * (input[i] - mean_val);
    real inv_std = 1 / sqrt(sq_sum / embed_dim + (real)1e-5);
    for (int i = 0; i < embed_dim; i++) out[i] = (input[i] - mean_val) * inv_std * gain[i] + (bias ? bias[i] : 0);
}
/* o = W x + bias for ONE row. W is [Co][Ci] row-major, so output j is a dot product of x with
 * a contiguous row of W. Parallel over outputs (a 1-row matmul has no rows to split); the
 * `if` skips threading for small products where thread startup would cost more than it saves. */
static void matvec(real *out, const real *input, const real *weight, const real *bias, int in_dim, int out_dim)
{
#ifdef HAVE_BLAS
    if (bias)
    {
        for (int out_col = 0; out_col < out_dim; out_col++) out[out_col] = bias[out_col];
        sgpt_gemv(CblasNoTrans, out_dim, in_dim, (real)1.0, weight, in_dim, input, 1, (real)1.0, out, 1);
    }
    else
    {
        sgpt_gemv(CblasNoTrans, out_dim, in_dim, (real)1.0, weight, in_dim, input, 1, (real)0.0, out, 1);
    }
#else
    #pragma omp parallel for if((size_t)in_dim * out_dim > 65536)
    for (int out_col = 0; out_col < out_dim; out_col++)
    {
        const real *weight_row = weight + (size_t)out_col * in_dim; real sum = bias ? bias[out_col] : 0;
        #pragma omp simd reduction(+:sum)
        for (int i = 0; i < in_dim; i++) sum += input[i] * weight_row[i];
        out[out_col] = sum;
    }
#endif
}

/* Allocate an empty cache (n = 0) plus the per-step scratch buffers, sized from the model config. */
void kv_init(KVCache *cache, const Model *model)
{
    const Config *config = &model->config; size_t embed_dim = (size_t)config->embed_dim;
    memset(cache, 0, sizeof *cache); cache->capacity = config->seq_len;
    cache->keys = calloc((size_t)config->num_layers * config->seq_len * embed_dim, sizeof(real)); cache->values = calloc((size_t)config->num_layers * config->seq_len * embed_dim, sizeof(real));
    cache->tokens = calloc((size_t)config->seq_len, sizeof(int)); cache->key_indices = calloc((size_t)config->seq_len, sizeof(int));
    cache->residual = calloc(embed_dim, sizeof(real)); cache->norm_out = calloc(embed_dim, sizeof(real)); cache->qkv = calloc(3 * embed_dim, sizeof(real));
    cache->attn_out = calloc(embed_dim, sizeof(real)); cache->mlp_hidden = calloc(4 * embed_dim, sizeof(real)); cache->mlp_activated = calloc(4 * embed_dim, sizeof(real));
    cache->attn_scores = calloc((size_t)config->seq_len, sizeof(real)); cache->logits = calloc((size_t)config->vocab_size, sizeof(real));
}
/* Release everything kv_init allocated. */
void kv_free(KVCache *kc)
{
    free(kc->keys); free(kc->values); free(kc->tokens); free(kc->key_indices); free(kc->residual); free(kc->norm_out); free(kc->qkv);
    free(kc->attn_out); free(kc->mlp_hidden); free(kc->mlp_activated); free(kc->attn_scores); free(kc->logits); memset(kc, 0, sizeof *kc);
}

/* Run ONE token through all layers at position kc->n (must be < T). Keys/values of the earlier
 * positions come from the cache; only this position's q/k/v are computed.
 * want_logits = 0 skips the final layernorm and the V-wide output matvec (the most expensive
 * single product), used when we only need to fill the cache, e.g. for prompt tokens. */
static void kv_step(const Model *model, KVCache *cache, int token, int want_logits)
{
    const Config *config = &model->config; const Ptrs *weights = &model->weights;
    int embed_dim = config->embed_dim, num_heads = config->num_heads, head_size = embed_dim / num_heads, half_head = head_size / 2, vocab_size = config->vocab_size, seq_len = config->seq_len, position = cache->count;
    real scale = 1 / sqrt((real)head_size);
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
        for (int head = 0; head < num_heads; head++)
        {
            /* per head: scores = q.k/sqrt(hs), numerically stable softmax (subtract max), then weighted sum of v */
            const real *query = cache->qkv + head * head_size; real max_score = -1e30, total = 0;
            for (int key_num = 0; key_num < num_keys; key_num++)
            {
                const real *key = layer_keys + (size_t)cache->key_indices[key_num] * embed_dim + head * head_size; real score = 0;
                for (int i = 0; i < head_size; i++) score += query[i] * key[i];
                cache->attn_scores[key_num] = score * scale; if (cache->attn_scores[key_num] > max_score) max_score = cache->attn_scores[key_num];
            }
            for (int key_num = 0; key_num < num_keys; key_num++)
            {
                cache->attn_scores[key_num] = exp(cache->attn_scores[key_num] - max_score); total += cache->attn_scores[key_num];
            }
            for (int key_num = 0; key_num < num_keys; key_num++) cache->attn_scores[key_num] /= total;
            real *out_vec = cache->attn_out + head * head_size;
            for (int i = 0; i < head_size; i++) out_vec[i] = 0;
            for (int key_num = 0; key_num < num_keys; key_num++)
            {
                const real *value = layer_values + (size_t)cache->key_indices[key_num] * embed_dim + head * head_size;
                for (int i = 0; i < head_size; i++) out_vec[i] += cache->attn_scores[key_num] * value[i];
            }
        }
        /* output projection of the concatenated heads, added back to the residual stream */
        matvec(cache->norm_out, cache->attn_out, weights->layers[layer].attn_proj_weight, weights->layers[layer].attn_proj_bias, embed_dim, embed_dim);
        for (int i = 0; i < embed_dim; i++) cache->residual[i] += cache->norm_out[i];
        /* ---- MLP block: x += fp(act(fc(ln2(x)))), hidden width 4C, per-unit activation ---- */
        ln_row(cache->norm_out, cache->residual, weights->layers[layer].mlp_norm_gain, weights->layers[layer].mlp_norm_bias, embed_dim);
        matvec(cache->mlp_hidden, cache->norm_out, weights->layers[layer].mlp_up_weight, weights->layers[layer].mlp_up_bias, embed_dim, 4 * embed_dim);
        act_forward(cache->mlp_activated, cache->mlp_hidden, 1, 4 * embed_dim, model->activation_ids);
        matvec(cache->norm_out, cache->mlp_activated, weights->layers[layer].mlp_down_weight, weights->layers[layer].mlp_down_bias, 4 * embed_dim, embed_dim);
        for (int i = 0; i < embed_dim; i++) cache->residual[i] += cache->norm_out[i];
    }
    if (want_logits)
    {   /* logits[v] = h . token_embedding[v]: the output layer shares the embedding matrix */
        ln_row(cache->norm_out, cache->residual, weights->final_norm_gain, weights->final_norm_bias, embed_dim);
        matvec(cache->logits, cache->norm_out, weights->token_embedding, NULL, embed_dim, vocab_size);
    }
    cache->tokens[position] = token; cache->count++;   /* remember the token so a rebase can replay it */
}
/* Append a token. If the cache is full, drop the oldest half and re-encode the rest from
 * position 0 first, so positions and contexts always look like they did in training. */
void kv_push(const Model *model, KVCache *cache, int token, int want_logits)
{
    if (cache->count >= cache->capacity)
    {
        /* rebase: the newest half is copied out, the cache is emptied, and the kept tokens are replayed at positions 0..keep-1 */
        int keep = cache->capacity / 2; if (keep < 1) keep = 1;
        int *recent = malloc((size_t)keep * sizeof(int));
        memcpy(recent, cache->tokens + (cache->capacity - keep), (size_t)keep * sizeof(int));
        cache->count = 0;
        for (int i = 0; i < keep; i++) kv_step(model, cache, recent[i], 0);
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
    unsigned char b[4]; int have, need; unsigned char lo, hi;
} U8Out;   /* lo..hi: allowed range of the next byte */
static void u8_put(U8Out *utf8, unsigned char byte)
{
    if (utf8->need)
    {
        if (byte >= utf8->lo && byte <= utf8->hi)
        {
            utf8->b[utf8->have++] = byte; utf8->lo = 0x80; utf8->hi = 0xBF;
            if (--utf8->need == 0)
            {
                fwrite(utf8->b, 1, (size_t)utf8->have, stdout); utf8->have = 0;
            }
            return;
        }
        putchar('?'); utf8->need = 0; utf8->have = 0;                    /* broken sequence; c is handled fresh below */
    }
    if (byte == '\n' || byte == '\t' || (byte >= 32 && byte < 127)) putchar(byte);
    else if (byte >= 0xC2 && byte <= 0xF4)
    {
        utf8->b[0] = byte; utf8->have = 1; utf8->need = byte >= 0xF0 ? 3 : byte >= 0xE0 ? 2 : 1;
        utf8->lo = 0x80; utf8->hi = 0xBF;                                /* Unicode rules for the 2nd byte: no overlongs, surrogates or > U+10FFFF */
        if (byte == 0xE0) utf8->lo = 0xA0;
        else if (byte == 0xED) utf8->hi = 0x9F;
        else if (byte == 0xF0) utf8->lo = 0x90;
        else if (byte == 0xF4) utf8->hi = 0x8F;
    }
    else putchar('?');
}
/* End of output: a half-finished sequence is shown as a single "?". */
static void u8_flush(U8Out *u)
{
    if (u->need) putchar('?');
    u->need = 0; u->have = 0;
}

/* Where generated text goes: through the UTF-8 filter to the screen, and also collected into a string. */
typedef struct { U8Out u8; char *text; size_t length, capacity; } Sink;

static void sink_put(Sink *sink, const unsigned char *bytes, size_t length)
{
    for (size_t i = 0; i < length; i++)
    {
        u8_put(&sink->u8, bytes[i]);
        if (sink->length + 1 >= sink->capacity) { sink->capacity = sink->capacity ? sink->capacity * 2 : 256; sink->text = realloc(sink->text, sink->capacity); }
        sink->text[sink->length++] = (char)bytes[i];
    }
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
    if (!model->tokenizer.token_length) tok_finalize(&model->tokenizer);          /* a model never trained has no merges yet: plain bytes */
    int seq_len = model->config.seq_len, vocab_size = model->config.vocab_size, num_valid = 256 + model->tokenizer.num_merges; if (num_valid > vocab_size) num_valid = vocab_size;
    size_t prompt_length = strlen(prompt); if (prompt_length == 0)
    {
        prompt = " "; prompt_length = 1;
    }
    int *prompt_tokens = malloc((prompt_length + 1) * sizeof(int));
    int prompt_count = (int)tok_encode(&model->tokenizer, (const unsigned char *)prompt, prompt_length, prompt_tokens);
    KVCache cache; kv_init(&cache, model);
    real *probs = malloc((size_t)num_valid * sizeof(real));
    Sink sink; memset(&sink, 0, sizeof sink);
    unsigned char pending[1024]; size_t pending_length = 0; int finished = 0;       /* text produced but not shown yet */
    if (echo) printf("%s", prompt);
    /* feed the prompt (only its last T tokens if it is longer); logits are needed just after the final one */
    for (int i = prompt_count > seq_len ? prompt_count - seq_len : 0; i < prompt_count; i++) kv_push(model, &cache, prompt_tokens[i], i == prompt_count - 1);
    for (int step = 0; step < max_tokens && !finished; step++)
    {
        const real *logits = cache.logits; int pick = 0;
        if (temperature <= 0.0)
        {   /* greedy: the single most likely token */
            for (int i = 1; i < num_valid; i++) if (logits[i] > logits[pick]) pick = i;
        }
        else
        {
            /* softmax with temperature: exp((logit - max)/temp); subtracting the max avoids overflow and does not change the result */
            real max_logit = logits[0], total = 0;
            for (int i = 1; i < num_valid; i++) if (logits[i] > max_logit) max_logit = logits[i];       /* ids without a string are never picked */
            for (int i = 0; i < num_valid; i++)
            {
                probs[i] = exp((logits[i] - max_logit) / (real)temperature); total += probs[i];
            }
            /* inverse-CDF sampling: draw u in [0,sum) and take the first id whose running total reaches it */
            if (!isfinite((double)total))
            {
                fprintf(stderr, "\ngeneration stopped: the model produced non-finite scores (did training diverge?)\n");
                break;
            }
            double target = rnd_uniform() * total, running = 0; pick = num_valid - 1;
            for (int i = 0; i < num_valid; i++)
            {
                running += probs[i]; if (running >= target)
                {
                    pick = i; break;
                }
            }
        }
        /* a token is a byte string: add it to the pending text, then decide how much of that is safe to show */
        size_t piece_length = (size_t)model->tokenizer.token_length[pick];
        if (pending_length + piece_length > sizeof pending) { sink_put(&sink, pending, pending_length); pending_length = 0; }
        memcpy(pending + pending_length, model->tokenizer.token_bytes[pick], piece_length); pending_length += piece_length;
        size_t show = pending_length;
        if (stops)
        {
            size_t cut_at = (size_t)-1, held = 0;
            for (int stop_num = 0; stops[stop_num]; stop_num++)
            {
                size_t stop_length = strlen(stops[stop_num]);
                for (size_t i = 0; i + stop_length <= pending_length; i++)                  /* the stop string appears in full */
                    if (!memcmp(pending + i, stops[stop_num], stop_length)) { if (i < cut_at) cut_at = i; break; }
                for (size_t overlap = stop_length - 1 < pending_length ? stop_length - 1 : pending_length; overlap > 0; overlap--)   /* the end of the text might be its beginning */
                    if (!memcmp(pending + pending_length - overlap, stops[stop_num], overlap)) { if (overlap > held) held = overlap; break; }
            }
            if (cut_at != (size_t)-1) { show = cut_at; finished = 1; }
            else show = pending_length - held;
        }
        sink_put(&sink, pending, show);
        if (finished) pending_length = 0; else { memmove(pending, pending + show, pending_length - show); pending_length -= show; }
        fflush(stdout);
        if (step + 1 < max_tokens && !finished) kv_push(model, &cache, pick, 1);
    }
    if (!finished) sink_put(&sink, pending, pending_length);                          /* the held-back tail never became a stop string */
    u8_flush(&sink.u8); fflush(stdout); kv_free(&cache); free(probs); free(prompt_tokens);
    if (!sink.text) sink.text = malloc(1);
    sink.text[sink.length] = 0;
    return sink.text;
}

/* Plain continuation of a prompt (no stop strings), followed by a newline. */
void generate(Model *model, const char *prompt, int max_tokens, double temperature, int echo)
{
    free(generate_ex(model, prompt, max_tokens, temperature, echo, NULL));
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
    static const char *const stops[] = { "\nUser:", "\n\n", NULL };
    if (!*history) *history = strdup("");
    /* FACTS (facts.c): look up the facts this question (or the previous user line) needs and put them at the TOP of the prompt.
     * They are not stored in the history: they are looked up again for every turn, so a changed fact applies immediately. */
    char fact_header[300] = "", previous_question[256] = "";
    if (facts_enabled())
    {
        const char *last_user = NULL; for (const char *found = *history; (found = strstr(found, "User:")); found += 5) last_user = found;
        if (last_user) { last_user += 5; size_t length = strcspn(last_user, "\n"); if (length > sizeof previous_question - 1) length = sizeof previous_question - 1; memcpy(previous_question, last_user, length); previous_question[length] = 0; }
        if (facts_select(user, previous_question, fact_header, sizeof fact_header)) printf("  [facts: %.*s]\n", (int)strcspn(fact_header + 7, "\n"), fact_header + 7);
    }
    size_t history_length = strlen(*history), needed = history_length + strlen(user) + 32;
    *history = realloc(*history, needed);
    snprintf(*history + history_length, needed - history_length, "User: %s\nAssistant:", user);
    size_t limit = 2 * (size_t)model->config.seq_len; limit = limit > strlen(fact_header) + 64 ? limit - strlen(fact_header) : 64;      /* the facts line uses up part of the context */
    while (strlen(*history) > limit)                            /* roughly 2.2 bytes per token */
    {
        char *last_user = strstr(*history + 1, "\nUser:"); if (!last_user) break;
        memmove(*history, last_user + 1, strlen(last_user + 1) + 1);
    }
    printf("Assistant:"); fflush(stdout);
    char *prompt = malloc(strlen(fact_header) + strlen(*history) + 1); strcpy(prompt, fact_header); strcat(prompt, *history);
    char *reply = generate_ex(model, prompt, max_tokens, temperature, 0, stops); free(prompt);
    printf("\n");
    size_t reply_length = strlen(reply); while (reply_length && isspace((unsigned char)reply[reply_length - 1])) reply[--reply_length] = 0;
    history_length = strlen(*history); needed = history_length + reply_length + 4;
    *history = realloc(*history, needed);
    snprintf(*history + history_length, needed - history_length, "%s\n", reply);
    free(reply);
}

/* Conversation loop for the command line (--talk): a line typed is the next "User:" turn. Ctrl-D quits. */
void talk_loop(Model *model, double temperature, int max_tokens)
{
    char line[4096], *hist = strdup("");
    printf("Talk to the model (User:/Assistant: format). Ctrl-D quits.\n");
    for (;;)
    {
        printf("You: "); fflush(stdout);
        if (!fgets(line, sizeof line, stdin)) break;
        line[strcspn(line, "\n")] = 0;
        if (*line) talk_turn(model, &hist, line, max_tokens, temperature);
    }
    printf("\n"); free(hist);
}

/* Interactive loop: each line typed is a fresh prompt (no memory between lines); the model continues it
 * for `len` tokens. Ends at EOF (Ctrl-D). */
void chat_loop(Model *model, double temperature, int max_tokens)
{
    char line[4096];
    printf("Type some text and press Enter; the model continues it. Ctrl-D quits.\n");
    for (;;)
    {
        printf("> "); fflush(stdout);
        if (!fgets(line, sizeof line, stdin)) break;
        line[strcspn(line, "\n")] = 0;
        generate(model, line, max_tokens, temperature, 0);
    }
    printf("\n");
}
