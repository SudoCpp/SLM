/*
 * data.c - Training data: load text, tokenize it, sample batches.
 * (part of the stacked GPT program; shared declarations are in sgpt.h)
 *
 * Data pipeline:  file / database / synthetic generator
 *                   -> raw  (the text as bytes)
 *                   -> data (the same text as token ids, via the BPE tokenizer)
 *                   -> get_batch (random windows of the token stream).
 *
 * NEXT-TOKEN PREDICTION. The GPT learns to predict token t+1 from tokens 0..t. A training
 * example is therefore a window of T+1 consecutive tokens split in two views:
 *       x = data[o .. o+T-1]        (inputs)
 *       y = data[o+1 .. o+T]        (targets = inputs shifted left by one)
 * so y[t] is "the token that follows x[t]". One window gives T training predictions at once
 * (causal attention lets position t see only x[0..t]). A batch is B windows at random offsets
 * o, stored row-major as x[b*T + t].
 */
#include "sgpt.h"
#include <sys/stat.h>

/* ------------------------------------------------------------------ data */
/* Globals declared in sgpt.h.
 * raw = the text as bytes; data = the same text as token ids (made by tokenize_data) */
unsigned char *raw;
size_t nraw;
int *data;
size_t ndata;
size_t nval;          /* tokens [ndata - nval, ndata) are held out for validation (never trained on) */
unsigned char *dmask; /* per token: 1 = inside an assistant reply; used when topt.mask_answers is set */
/* ---- CURRICULUM (coarse to fine) ----
 * The text can be given as several TIERS, ordered from simple/coarse to detailed/fine (--curriculum a.txt,b.txt,c.txt, /curriculum).
 * They are stored one after another in raw/data; tier k covers tokens [tier_tok[k], tier_tok[k+1]). Early in a run get_batch()
 * samples only from the first tier; later tiers are unlocked one by one (data_set_progress) and EARLIER TIERS KEEP BEING SAMPLED,
 * so simple material is rehearsed while the detail is added. Why: a child learns "a cow is an animal" before "a cow has four
 * stomachs"; a small model that first sees only short, regular text fits its basic structure quickly, and the later, harder
 * text builds on it instead of competing with it. */
#define MAXTIER 8
int ntier; /* 0 or 1 = no curriculum */
static size_t tier_byte[MAXTIER + 1], tier_tok[MAXTIER + 1];
static double progress; /* where we are in the run, 0..1 (set by train_steps) */
/* Replace the training text. The old token stream is dropped because it no longer matches. */
void raw_set(unsigned char *b, size_t n)
{ /* takes ownership of b; drops stale tokens */
    free(raw);
    free(data);
    data = NULL;
    ndata = 0;
    raw = b;
    nraw = n;
    ntier = 0;
}
/* Load several files as curriculum tiers, coarse first. Returns 0, or -1 if a file cannot be read (nothing changed). */
int data_load_tiers(char **paths, int n)
{
    if (n < 1 || n > MAXTIER)
        return -1;
    unsigned char *all = NULL;
    size_t len = 0, starts[MAXTIER + 1];
    for (int k = 0; k < n; k++)
    {
        FILE *f = fopen(paths[k], "rb");
        if (!f)
        {
            free(all);
            return -1;
        }
        fseek(f, 0, SEEK_END);
        long sz = ftell(f);
        fseek(f, 0, SEEK_SET);
        if (sz <= 0)
        {
            fclose(f);
            free(all);
            return -1;
        }
        all = realloc(all, len + (size_t)sz + 3);
        starts[k] = len;
        if (fread(all + len, 1, (size_t)sz, f) != (size_t)sz)
        {
            fclose(f);
            free(all);
            return -1;
        }
        fclose(f);
        len += (size_t)sz;
        if (all[len - 1] != '\n')
            all[len++] = '\n';
        all[len++] = '\n'; /* a blank line between tiers = a conversation boundary */
    }
    raw_set(all, len);
    ntier = n;
    for (int k = 0; k < n; k++)
        tier_byte[k] = starts[k];
    tier_byte[n] = len;
    printf("curriculum: %d tiers, coarse to fine:", n);
    for (int k = 0; k < n; k++)
        printf(" %s (%zu KB)", paths[k], (tier_byte[k + 1] - tier_byte[k]) / 1024);
    printf("\n");
    return 0;
}
void data_set_progress(double p) { progress = p < 0 ? 0 : p > 1 ? 1
                                                                : p; }
/* Tier k is unlocked at progress k/K * ramp (default ramp 0.6: with 3 tiers they open at 0%, 20% and 40% of the run, and the last
 * 60% sees everything). Returns how many tiers are open now. */
int data_tiers_open(void)
{
    if (ntier < 2)
        return ntier;
    double ramp = topt.curr_ramp > 0 ? topt.curr_ramp : 0.6;
    int open = 1;
    for (int k = 1; k < ntier; k++)
        if (progress >= ramp * k / ntier)
            open = k + 1;
    return open;
}
/* Tiny fake corpus of simple "subject verb object." sentences, for demos and tests without a
 * data file. Highly repetitive, so a small model can nearly solve it. n = approx. bytes
 * (+128 slack in the buffer covers the last sentence, at most ~60 bytes). */
void make_synthetic(size_t n)
{
    const char *S[] = {"the cat", "a dog", "the bird", "a fox", "my friend", "the old man"};
    const char *Vb[] = {"sat on", "ran to", "looked at", "jumped on", "walked past", "slept near"};
    const char *O[] = {"the mat.", "a tree.", "the sun.", "a hill.", "the river.", "an old house."};
    unsigned char *buf = malloc(n + 128);
    size_t len = 0;
    while (len < n)
        len += (size_t)sprintf((char *)buf + len, "%s %s %s ", S[rnd32() % 6], Vb[rnd32() % 6], O[rnd32() % 6]);
    raw_set(buf, len);
}
/* Read a whole file into raw. Does not exit on failure, so callers (e.g. the UI) can recover. */
int try_load_file(const char *path)
{ /* 0 = ok, -1 = failed (nothing changed) */
    struct stat st;
    if (stat(path, &st) == 0 && S_ISDIR(st.st_mode)) /* a folder: convert every document in it (doc2txt.c) */
    {
        size_t n;
        unsigned char *b = corpus_from_dir(path, &n);
        if (!b)
            return -1;
        raw_set(b, n);
        return 0;
    }
    FILE *f = fopen(path, "rb");
    if (!f)
        return -1;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (n <= 0)
    {
        fclose(f);
        return -1;
    }
    unsigned char *b = malloc((size_t)n);
    if (fread(b, 1, (size_t)n, f) != (size_t)n)
    {
        fclose(f);
        free(b);
        return -1;
    }
    fclose(f);
    raw_set(b, (size_t)n);
    return 0;
}
/* Like try_load_file, but a missing/empty file is fatal (command line use). */
void load_file(const char *path)
{
    if (try_load_file(path))
    {
        fprintf(stderr, "cannot read %s (missing or empty)\n", path);
        exit(1);
    }
}
/* raw -> data. A token covers >= 1 byte, so nraw ints always suffice for the output.
 * bytes/token is the compression ratio: how much longer a context the tokens buy. */
/* ---- answer-only loss ----
 * For conversation text ("User: ...\nAssistant: ...\n") we want the model to learn to WRITE the assistant's
 * replies, not to write the questions. So every token gets a flag: 1 if it belongs to a reply. A reply is
 *     the text after "Assistant:" up to and including the end of that line (a blank line after it too),
 *     plus the "User:" label that directly follows (so the model also learns when a reply is over).
 * get_batch then sets the target of every other position to -1, which forward()/backward() skip.
 * The flags are first set per BYTE of the raw text, then copied per token: a token's bytes are stored in
 * tk->str, and the token list is the text cut into consecutive pieces, so a running byte position works. */
static void build_answer_mask(const Tokenizer *tk)
{
    free(dmask);
    dmask = NULL;
    unsigned char *bm = calloc(nraw + 1, 1);
    size_t replies = 0;
    for (size_t i = 0; i + 10 <= nraw; i++)
    {
        if (memcmp(raw + i, "Assistant:", 10))
            continue;
        size_t s = i + 10, e = s;
        while (e < nraw && raw[e] != '\n')
            e++;
        if (e < nraw)
        {
            e++;
            if (e < nraw && raw[e] == '\n')
                e++; /* blank line: the conversation ends here */
            else if (e + 5 <= nraw && !memcmp(raw + e, "User:", 5))
                e += 5; /* the next turn's label */
        }
        memset(bm + s, 1, e - s);
        replies++;
        i = e - 1;
    }
    if (!replies)
    {
        printf("answer-only loss: no \"Assistant:\" found in this text, training on everything\n");
        free(bm);
        return;
    }
    dmask = malloc(ndata + 1);
    size_t pos = 0, on = 0;
    for (size_t k = 0; k < ndata; k++)
    {
        dmask[k] = pos < nraw ? bm[pos] : 0;
        on += dmask[k];
        pos += (size_t)tk->slen[data[k]];
    }
    printf("answer-only loss: %zu replies, %.1f%% of the tokens are trained on\n", replies, ndata ? 100.0 * (double)on / (double)ndata : 0.0);
    free(bm);
}

void tokenize_data(const Tokenizer *tk)
{
    free(data);
    data = malloc((nraw ? nraw : 1) * sizeof(int));
    ndata = tok_encode(tk, raw, nraw, data);
    printf("tokenized %zu bytes into %zu tokens (%.2f bytes/token)\n", nraw, ndata, ndata ? (double)nraw / (double)ndata : 0.0);
    free(dmask);
    dmask = NULL;
    if (ntier > 1) /* byte offsets of the tiers -> token offsets (a token covers slen[] bytes) */
    {
        size_t pos = 0, k = 0;
        int t = 0;
        for (; k < ndata && t < ntier; k++)
        {
            while (t < ntier && pos >= tier_byte[t])
                tier_tok[t++] = k;
            pos += (size_t)tk->slen[data[k]];
        }
        while (t <= ntier)
            tier_tok[t++] = ndata;
        tier_tok[ntier] = ndata;
        printf("curriculum tiers in tokens:");
        for (int j = 0; j < ntier; j++)
            printf(" %zu", tier_tok[j + 1] - tier_tok[j]);
        printf("\n");
    }
    if (topt.mask_answers)
        build_answer_mask(tk);
}

/* Hold out the last topt.val_frac of the tokens for validation (needs enough tokens for a few windows;
 * otherwise there is no validation set). Called at the start of every training run. */
void data_split(int T)
{
    nval = 0;
    if (topt.val_frac <= 0 || topt.val_batches <= 0)
        return;
    size_t v = (size_t)(topt.val_frac * (double)ndata), w = 4 * ((size_t)T + 1);
    if (v >= w && ndata - v > w)
        nval = v;
}

/* Validation batch number j: windows spread evenly over the held-out tokens, the same ones every time,
 * so the validation loss at different steps is comparable. */
void get_val_batch(int *x, int *y, int B, int T, int j)
{
    size_t base = ndata - nval, span = nval - (size_t)T - 1, W = (size_t)topt.val_batches * (size_t)B;
    size_t stride = span / W;
    if (!stride)
        stride = 1;
    for (int b = 0; b < B; b++)
    {
        size_t o = base + (((size_t)j * (size_t)B + (size_t)b) * stride) % span;
        for (int t = 0; t < T; t++)
        {
            x[b * T + t] = data[o + t];
            y[b * T + t] = data[o + t + 1];
            if (topt.mask_answers && dmask && !dmask[o + t + 1])
                y[b * T + t] = -1;
        }
    }
}
/* A model with a vocabulary above 256 but no merges yet learns its BPE merges from the first text it sees. */
int ensure_tokenizer(Model *M)
{
    if (M->c.V <= 256 || M->tok.nm > 0 || !nraw)
        return 0;
    tok_train(&M->tok, raw, nraw, M->c.V - 256, 1);
    return M->tok.nm > 0;
}
/* Fill x and y (each B*T ints) with B random windows; y is x shifted by one token (see the
 * header). Offsets are uniform in [0, ndata-T-2], so o+T+1 <= ndata-1 stays in range. Requires
 * ndata > T+1 (a smaller text would make the modulus 0 or wrap around). Sampling with
 * replacement and overlapping windows is fine: it is cheap and unbiased. */
void get_batch(int *x, int *y, int B, int T)
{
    /* curriculum: which tiers may be sampled now; the newest open tier counts double. A tier too short for a window is skipped. */
    size_t lo[MAXTIER], span[MAXTIER];
    int w[MAXTIER], nt = 0, wsum = 0;
    if (ntier > 1)
    {
        int open = data_tiers_open();
        for (int k = 0; k < open; k++)
        {
            size_t a = tier_tok[k], e = tier_tok[k + 1];
            if (k == ntier - 1 && e > ndata - nval)
                e = ndata - nval; /* never the validation tail */
            if (e < a + (size_t)T + 2)
                continue;
            lo[nt] = a;
            span[nt] = e - a - (size_t)T - 1;
            w[nt] = (k == open - 1) ? 2 : 1;
            wsum += w[nt];
            nt++;
        }
    }
    for (int b = 0; b < B; b++)
    {
        size_t o = rnd32() % (ndata - nval - T - 1); /* training windows never reach into the validation tail */
        if (nt)
        {
            int r = (int)(rnd32() % (unsigned)wsum), k = 0;
            while (r >= w[k])
                r -= w[k++];
            o = lo[k] + rnd32() % span[k];
        }
        for (int t = 0; t < T; t++)
        {
            x[b * T + t] = data[o + t];
            y[b * T + t] = data[o + t + 1];
            if (topt.mask_answers && dmask && !dmask[o + t + 1])
                y[b * T + t] = -1; /* not part of a reply: no loss here */
        }
    }
}
