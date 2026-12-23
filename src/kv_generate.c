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
 *   - embed the token (one row of wte),
 *   - per layer: layernorm, compute its own q, k, v (a matrix-VECTOR product),
 *   - rotate q and k with RoPE at the token's position (positions are absolute, so the
 *     cached keys were rotated when they were stored and never need rotating again),
 *   - append k and v to the cache,
 *   - attend: dot q with the cached keys the sparse pattern allows, softmax, and take the
 *     weighted sum of the cached values,
 *   - output projection, MLP, residual connections,
 *   - after the last layer: final layernorm and logits = hidden . wte^T (tied embedding).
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
static void ln_row(real *out, const real *x, const real *w, const real *b, int C)
{
    real m = 0, v = 0;
    for (int i = 0; i < C; i++)
        m += x[i];
    m /= C;
    for (int i = 0; i < C; i++)
        v += (x[i] - m) * (x[i] - m);
    real s = 1 / sqrt(v / C + (real)1e-5);
    for (int i = 0; i < C; i++)
        out[i] = (x[i] - m) * s * w[i] + (b ? b[i] : 0);
}
/* o = W x + bias for ONE row. W is [Co][Ci] row-major, so output j is a dot product of x with
 * a contiguous row of W. Parallel over outputs (a 1-row matmul has no rows to split); the
 * `if` skips threading for small products where thread startup would cost more than it saves. */
static void matvec(real *o, const real *x, const real *W, const real *bias, int Ci, int Co)
{
#ifdef HAVE_BLAS
    if (bias)
    {
        for (int j = 0; j < Co; j++)
            o[j] = bias[j];
        sgpt_gemv(CblasNoTrans, Co, Ci, (real)1.0, W, Ci, x, 1, (real)1.0, o, 1);
    }
    else
    {
        sgpt_gemv(CblasNoTrans, Co, Ci, (real)1.0, W, Ci, x, 1, (real)0.0, o, 1);
    }
#else
#pragma omp parallel for if ((size_t)Ci * Co > 65536)
    for (int j = 0; j < Co; j++)
    {
        const real *w = W + (size_t)j * Ci;
        real s = bias ? bias[j] : 0;
#pragma omp simd reduction(+ : s)
        for (int i = 0; i < Ci; i++)
            s += x[i] * w[i];
        o[j] = s;
    }
#endif
}

/* Allocate an empty cache (n = 0) plus the per-step scratch buffers, sized from the model config. */
void kv_init(KVCache *kc, const Model *M)
{
    const Config *c = &M->c;
    size_t C = (size_t)c->C;
    memset(kc, 0, sizeof *kc);
    kc->T = c->T;
    kc->k = calloc((size_t)c->L * c->T * C, sizeof(real));
    kc->v = calloc((size_t)c->L * c->T * C, sizeof(real));
    kc->tok = calloc((size_t)c->T, sizeof(int));
    kc->idx = calloc((size_t)c->T, sizeof(int));
    kc->x = calloc(C, sizeof(real));
    kc->h = calloc(C, sizeof(real));
    kc->qkv = calloc(3 * C, sizeof(real));
    kc->y = calloc(C, sizeof(real));
    kc->hid = calloc(4 * C, sizeof(real));
    kc->hidg = calloc(4 * C, sizeof(real));
    kc->sc = calloc((size_t)c->T, sizeof(real));
    kc->logits = calloc((size_t)c->V, sizeof(real));
}
/* Release everything kv_init allocated. */
void kv_free(KVCache *kc)
{
    free(kc->k);
    free(kc->v);
    free(kc->tok);
    free(kc->idx);
    free(kc->x);
    free(kc->h);
    free(kc->qkv);
    free(kc->y);
    free(kc->hid);
    free(kc->hidg);
    free(kc->sc);
    free(kc->logits);
    memset(kc, 0, sizeof *kc);
}

/* Run ONE token through all layers at position kc->n (must be < T). Keys/values of the earlier
 * positions come from the cache; only this position's q/k/v are computed.
 * want_logits = 0 skips the final layernorm and the V-wide output matvec (the most expensive
 * single product), used when we only need to fill the cache, e.g. for prompt tokens. */
static void kv_step(const Model *M, KVCache *kc, int token, int want_logits)
{
    const Config *c = &M->c;
    const Ptrs *P = &M->P;
    int C = c->C, NH = c->NH, hs = C / NH, h2 = hs / 2, V = c->V, T = c->T, pos = kc->n;
    real scale = 1 / sqrt((real)hs);
    /* residual stream x starts as the token embedding (no learned position vector: RoPE handles position) */
    memcpy(kc->x, P->wte + (size_t)token * C, (size_t)C * sizeof(real));
    for (int l = 0; l < c->L; l++)
    {
        /* ---- attention block (pre-norm): x += proj(attention(ln1(x))) ---- */
        ln_row(kc->h, kc->x, P->l[l].ln1w, P->l[l].ln1b, C);
        matvec(kc->qkv, kc->h, P->l[l].qkvw, P->l[l].qkvb, C, 3 * C);
        /* qkv = [q | k | v], C each. Rotate q and k per head by the angle for position pos (sgn=+1: forward rotation). v is not rotated. */
        for (int h = 0; h < NH; h++)
        {
            rope_head(kc->qkv + h * hs, hs, M->rcos + (size_t)pos * h2, M->rsin + (size_t)pos * h2, 1);
            rope_head(kc->qkv + C + h * hs, hs, M->rcos + (size_t)pos * h2, M->rsin + (size_t)pos * h2, 1);
        }
        /* append this position's (already rotated) k and v to this layer's cache */
        real *kl = kc->k + (size_t)l * T * C, *vl = kc->v + (size_t)l * T * C;
        memcpy(kl + (size_t)pos * C, kc->qkv + C, (size_t)C * sizeof(real));
        memcpy(vl + (size_t)pos * C, kc->qkv + 2 * C, (size_t)C * sizeof(real));
        /* indices of the earlier positions (and itself) this query may see: dense, or window/stride/sink */
        int n = sparse_keys(pos, c->win, c->stride, c->sink, kc->idx);
        for (int h = 0; h < NH; h++)
        {
            /* per head: scores = q.k/sqrt(hs), numerically stable softmax (subtract max), then weighted sum of v */
            const real *q = kc->qkv + h * hs;
            real mx = -1e30, sum = 0;
            for (int ci = 0; ci < n; ci++)
            {
                const real *k = kl + (size_t)kc->idx[ci] * C + h * hs;
                real s = 0;
                for (int i = 0; i < hs; i++)
                    s += q[i] * k[i];
                kc->sc[ci] = s * scale;
                if (kc->sc[ci] > mx)
                    mx = kc->sc[ci];
            }
            for (int ci = 0; ci < n; ci++)
            {
                kc->sc[ci] = exp(kc->sc[ci] - mx);
                sum += kc->sc[ci];
            }
            for (int ci = 0; ci < n; ci++)
                kc->sc[ci] /= sum;
            real *o = kc->y + h * hs;
            for (int i = 0; i < hs; i++)
                o[i] = 0;
            for (int ci = 0; ci < n; ci++)
            {
                const real *v = vl + (size_t)kc->idx[ci] * C + h * hs;
                for (int i = 0; i < hs; i++)
                    o[i] += kc->sc[ci] * v[i];
            }
        }
        /* output projection of the concatenated heads, added back to the residual stream */
        matvec(kc->h, kc->y, P->l[l].apw, P->l[l].apb, C, C);
        for (int i = 0; i < C; i++)
            kc->x[i] += kc->h[i];
        /* ---- MLP block: x += fp(act(fc(ln2(x)))), hidden width 4C, per-unit activation ---- */
        ln_row(kc->h, kc->x, P->l[l].ln2w, P->l[l].ln2b, C);
        matvec(kc->hid, kc->h, P->l[l].fcw, P->l[l].fcb, C, 4 * C);
        act_forward(kc->hidg, kc->hid, 1, 4 * C, M->act);
        matvec(kc->h, kc->hidg, P->l[l].fpw, P->l[l].fpb, 4 * C, C);
        for (int i = 0; i < C; i++)
            kc->x[i] += kc->h[i];
    }
    if (want_logits)
    { /* logits[v] = h . wte[v]: the output layer shares the embedding matrix */
        ln_row(kc->h, kc->x, P->lnfw, P->lnfb, C);
        matvec(kc->logits, kc->h, P->wte, NULL, C, V);
    }
    kc->tok[pos] = token;
    kc->n++; /* remember the token so a rebase can replay it */
}
/* Append a token. If the cache is full, drop the oldest half and re-encode the rest from
 * position 0 first, so positions and contexts always look like they did in training. */
void kv_push(const Model *M, KVCache *kc, int token, int want_logits)
{
    if (kc->n >= kc->T)
    {
        /* rebase: the newest half is copied out, the cache is emptied, and the kept tokens are replayed at positions 0..keep-1 */
        int keep = kc->T / 2;
        if (keep < 1)
            keep = 1;
        int *tmp = malloc((size_t)keep * sizeof(int));
        memcpy(tmp, kc->tok + (kc->T - keep), (size_t)keep * sizeof(int));
        kc->n = 0;
        for (int i = 0; i < keep; i++)
            kv_step(M, kc, tmp[i], 0);
        free(tmp);
    }
    kv_step(M, kc, token, want_logits);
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
static void u8_put(U8Out *u, unsigned char c)
{
    if (u->need)
    {
        if (c >= u->lo && c <= u->hi)
        {
            u->b[u->have++] = c;
            u->lo = 0x80;
            u->hi = 0xBF;
            if (--u->need == 0)
            {
                fwrite(u->b, 1, (size_t)u->have, stdout);
                u->have = 0;
            }
            return;
        }
        putchar('?');
        u->need = 0;
        u->have = 0; /* broken sequence; c is handled fresh below */
    }
    if (c == '\n' || c == '\t' || (c >= 32 && c < 127))
        putchar(c);
    else if (c >= 0xC2 && c <= 0xF4)
    {
        u->b[0] = c;
        u->have = 1;
        u->need = c >= 0xF0 ? 3 : c >= 0xE0 ? 2
                                            : 1;
        u->lo = 0x80;
        u->hi = 0xBF; /* Unicode rules for the 2nd byte: no overlongs, surrogates or > U+10FFFF */
        if (c == 0xE0)
            u->lo = 0xA0;
        else if (c == 0xED)
            u->hi = 0x9F;
        else if (c == 0xF0)
            u->lo = 0x90;
        else if (c == 0xF4)
            u->hi = 0x8F;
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
    size_t n, cap;
} Sink;

static void sink_put(Sink *s, const unsigned char *p, size_t n)
{
    for (size_t i = 0; i < n; i++)
    {
        u8_put(&s->u8, p[i]);
        if (s->n + 1 >= s->cap)
        {
            s->cap = s->cap ? s->cap * 2 : 256;
            s->text = realloc(s->text, s->cap);
        }
        s->text[s->n++] = (char)p[i];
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
char *generate_ex(Model *M, const char *prompt, int n_tokens, double temp, int echo, const char *const *stops)
{
    if (!M->tok.slen)
        tok_finalize(&M->tok); /* a model never trained has no merges yet: plain bytes */
    int T = M->c.T, V = M->c.V, nvalid = 256 + M->tok.nm;
    if (nvalid > V)
        nvalid = V;
    size_t plen = strlen(prompt);
    if (plen == 0)
    {
        prompt = " ";
        plen = 1;
    }
    int *pt = malloc((plen + 1) * sizeof(int));
    int np = (int)tok_encode(&M->tok, (const unsigned char *)prompt, plen, pt);
    KVCache kc;
    kv_init(&kc, M);
    real *pr = malloc((size_t)nvalid * sizeof(real));
    Sink sink;
    memset(&sink, 0, sizeof sink);
    unsigned char pend[1024];
    size_t npend = 0;
    int finished = 0; /* text produced but not shown yet */
    if (echo)
        printf("%s", prompt);
    /* feed the prompt (only its last T tokens if it is longer); logits are needed just after the final one */
    for (int i = np > T ? np - T : 0; i < np; i++)
        kv_push(M, &kc, pt[i], i == np - 1);
    for (int k = 0; k < n_tokens && !finished; k++)
    {
        const real *x = kc.logits;
        int pick = 0;
        if (temp <= 0.0)
        { /* greedy: the single most likely token */
            for (int i = 1; i < nvalid; i++)
                if (x[i] > x[pick])
                    pick = i;
        }
        else
        {
            /* softmax with temperature: exp((logit - max)/temp); subtracting the max avoids overflow and does not change the result */
            real mx = x[0], sum = 0;
            for (int i = 1; i < nvalid; i++)
                if (x[i] > mx)
                    mx = x[i]; /* ids without a string are never picked */
            for (int i = 0; i < nvalid; i++)
            {
                pr[i] = exp((x[i] - mx) / (real)temp);
                sum += pr[i];
            }
            /* inverse-CDF sampling: draw u in [0,sum) and take the first id whose running total reaches it */
            if (!isfinite((double)sum))
            {
                fprintf(stderr, "\ngeneration stopped: the model produced non-finite scores (did training diverge?)\n");
                break;
            }
            double u = rnd_uniform() * sum, acc = 0;
            pick = nvalid - 1;
            for (int i = 0; i < nvalid; i++)
            {
                acc += pr[i];
                if (acc >= u)
                {
                    pick = i;
                    break;
                }
            }
        }
        /* a token is a byte string: add it to the pending text, then decide how much of that is safe to show */
        size_t sl = (size_t)M->tok.slen[pick];
        if (npend + sl > sizeof pend)
        {
            sink_put(&sink, pend, npend);
            npend = 0;
        }
        memcpy(pend + npend, M->tok.str[pick], sl);
        npend += sl;
        size_t show = npend;
        if (stops)
        {
            size_t cut = (size_t)-1, hold = 0;
            for (int s = 0; stops[s]; s++)
            {
                size_t ls = strlen(stops[s]);
                for (size_t i = 0; i + ls <= npend; i++) /* the stop string appears in full */
                    if (!memcmp(pend + i, stops[s], ls))
                    {
                        if (i < cut)
                            cut = i;
                        break;
                    }
                for (size_t kk = ls - 1 < npend ? ls - 1 : npend; kk > 0; kk--) /* the end of the text might be its beginning */
                    if (!memcmp(pend + npend - kk, stops[s], kk))
                    {
                        if (kk > hold)
                            hold = kk;
                        break;
                    }
            }
            if (cut != (size_t)-1)
            {
                show = cut;
                finished = 1;
            }
            else
                show = npend - hold;
        }
        sink_put(&sink, pend, show);
        if (finished)
            npend = 0;
        else
        {
            memmove(pend, pend + show, npend - show);
            npend -= show;
        }
        fflush(stdout);
        if (k + 1 < n_tokens && !finished)
            kv_push(M, &kc, pick, 1);
    }
    if (!finished)
        sink_put(&sink, pend, npend); /* the held-back tail never became a stop string */
    u8_flush(&sink.u8);
    fflush(stdout);
    kv_free(&kc);
    free(pr);
    free(pt);
    if (!sink.text)
        sink.text = malloc(1);
    sink.text[sink.n] = 0;
    return sink.text;
}

/* Plain continuation of a prompt (no stop strings), followed by a newline. */
void generate(Model *M, const char *prompt, int n_tokens, double temp, int echo)
{
    free(generate_ex(M, prompt, n_tokens, temp, echo, NULL));
    printf("\n");
}

/* ---- User / Assistant conversation ----
 * A base model only continues text. To make it answer, we show it the layout it was fine-tuned on:
 *     User: <what you typed>
 *     Assistant:                <- the model writes from here
 * and stop it when it begins the next "\nUser:" (or a blank line). The finished turn is appended to the
 * history, so the next question is asked in the context of the earlier ones. The prompt only ever holds
 * the last T tokens, so the oldest whole turns are dropped to keep it within about the context length. */
void talk_turn(Model *M, char **hist, const char *user, int n_tokens, double temp)
{
    static const char *const stops[] = {"\nUser:", "\n\n", NULL};
    if (!*hist)
        *hist = strdup("");
    /* FACTS (facts.c): look up the facts this question (or the previous user line) needs and put them at the TOP of the prompt.
     * They are not stored in the history: they are looked up again for every turn, so a changed fact applies immediately. */
    char fh[300] = "", prevq[256] = "";
    if (facts_enabled())
    {
        const char *p = NULL;
        for (const char *q = *hist; (q = strstr(q, "User:")); q += 5)
            p = q;
        if (p)
        {
            p += 5;
            size_t l = strcspn(p, "\n");
            if (l > sizeof prevq - 1)
                l = sizeof prevq - 1;
            memcpy(prevq, p, l);
            prevq[l] = 0;
        }
        if (facts_select(user, prevq, fh, sizeof fh))
            printf("  [facts: %.*s]\n", (int)strcspn(fh + 7, "\n"), fh + 7);
    }
    size_t n = strlen(*hist), need = n + strlen(user) + 32;
    *hist = realloc(*hist, need);
    snprintf(*hist + n, need - n, "User: %s\nAssistant:", user);
    size_t limit = 2 * (size_t)M->c.T;
    limit = limit > strlen(fh) + 64 ? limit - strlen(fh) : 64; /* the facts line uses up part of the context */
    while (strlen(*hist) > limit)                              /* roughly 2.2 bytes per token */
    {
        char *p = strstr(*hist + 1, "\nUser:");
        if (!p)
            break;
        memmove(*hist, p + 1, strlen(p + 1) + 1);
    }
    printf("Assistant:");
    fflush(stdout);
    char *prompt = malloc(strlen(fh) + strlen(*hist) + 1);
    strcpy(prompt, fh);
    strcat(prompt, *hist);
    char *reply = generate_ex(M, prompt, n_tokens, temp, 0, stops);
    free(prompt);
    printf("\n");
    size_t rl = strlen(reply);
    while (rl && isspace((unsigned char)reply[rl - 1]))
        reply[--rl] = 0;
    n = strlen(*hist);
    need = n + rl + 4;
    *hist = realloc(*hist, need);
    snprintf(*hist + n, need - n, "%s\n", reply);
    free(reply);
}

/* Conversation loop for the command line (--talk): a line typed is the next "User:" turn. Ctrl-D quits. */
void talk_loop(Model *M, double temp, int len)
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
            talk_turn(M, &hist, line, len, temp);
    }
    printf("\n");
    free(hist);
}

/* Interactive loop: each line typed is a fresh prompt (no memory between lines); the model continues it
 * for `len` tokens. Ends at EOF (Ctrl-D). */
void chat_loop(Model *M, double temp, int len)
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
        generate(M, line, len, temp, 0);
    }
    printf("\n");
}
