/*
 * selftest.c - Self test: gradient checks, identity-init check, KV-cache check, tokenizer, sparse.
 * (part of the stacked GPT program; shared declarations are in sgpt.h)
 *
 * Run with `--selftest`. Hand-written backpropagation is easy to get subtly wrong and there is
 * no autograd to fall back on, so this file proves the pieces correct by comparing each
 * against an independent computation. A test that passes means the two ways of computing
 * the same quantity agree; it does not need any training data.
 *
 * THE GRADIENT CHECK (the core idea)
 * The analytic gradient from backward() claims dL/dw. The definition of a derivative gives
 * an independent estimate that needs only forward(): the central difference
 *      (L(w + h) - L(w - h)) / (2h)
 * Its error shrinks like h^2 (truncation) but rounding error grows like eps/h, so there is a
 * sweet spot. In float (about 7 digits) the best h is around 1e-2 and only ~2-3 digits of
 * agreement are possible, so tolerances are loose. In double (~16 digits) h = 1e-6 gives ~1e-9
 * agreement. That is why the test is meant to be built with -DUSE_DOUBLE (real = double):
 * the DBL macro below switches h and every tolerance. Relative error is |num-ana| /
 * (|num|+|ana|), with an absolute escape hatch for gradients that are essentially zero.
 *
 * All tests use tiny models (width 16, context 8) so they run in a second. Weights are
 * filled with random numbers because the identity init would make most gradients zero and
 * hide bugs. Every check is run for 4 variants: GELU or mixed activations, dense or sparse
 * attention.
 */
#include "sgpt.h"

/* ------------------------------------------------------------------ self test */
/* Loss of the current weights on (x, y): a thin wrapper so the gradient check reads naturally. */
static real loss_at(Model *M, Acts *a, const int *x, const int *y)
{
    return forward(M, a, x, y);
}
/* true when real is double: selects tight step sizes and tolerances (see header) */
#define DBL (sizeof(real) == 8)

/* Brute-force definition of the sparse attention rule: may query t see key j (j <= t)?
 * Yes if the window is off, j is within the last `win` positions, j is one of the first `sink`
 * positions, or the distance t-j is a multiple of `stride`. Written separately from
 * sparse_keys() on purpose, so the two can be compared. */
static int sk_allowed(int t, int j, int win, int stride, int sink)
{
    if (win <= 0 || t - j < win || j < sink)
        return 1;
    return stride > 0 && (t - j) % stride == 0;
}
/* SPARSE PATTERN: sparse_keys() must list exactly the keys sk_allowed() accepts, in increasing order,
 * ending with the query itself, and never more than the bound sparse_km() (used to size buffers).
 * Tried over 10 (win, stride, sink) settings, every context length 1..130 and every position. */
static int selftest_sparse(void)
{
    int cfg[][3] = {{0, 0, 0}, {4, 0, 0}, {4, 3, 0}, {5, 3, 2}, {1, 1, 1}, {8, 16, 3}, {3, 2, 7}, {50, 7, 4}, {16, 0, 3}, {2, 5, 0}};
    int idx[MAXT], bad = 0, checked = 0;
    for (int q = 0; q < 10; q++)
        for (int T = 1; T <= 130; T++)
        {
            int km = sparse_km(T, cfg[q][0], cfg[q][1], cfg[q][2]);
            for (int t = 0; t < T; t++)
            {
                int n = sparse_keys(t, cfg[q][0], cfg[q][1], cfg[q][2], idx), cnt = 0, same = 1;
                for (int j = 0; j <= t; j++)
                    if (sk_allowed(t, j, cfg[q][0], cfg[q][1], cfg[q][2]))
                    {
                        if (cnt >= n || idx[cnt] != j)
                            same = 0;
                        cnt++;
                    }
                if (!same || cnt != n || n > km || idx[n - 1] != t)
                    bad++;
                checked++;
            }
        }
    printf("sparse pattern: %d (query, config) cases against brute force, %d bad\n", checked, bad);
    return bad != 0;
}

/* TOKENIZER ROUND TRIP: encode then concatenate token strings must reproduce the input bytes
 * exactly (BPE is lossless), including non-ASCII, invalid UTF-8, a run longer than one chunk, and
 * 700 random bytes. Also checks merging really compresses (fewer than n/2 tokens), and that a
 * model file written to a buffer and read back keeps weights, config, tokenizer and encodes the same. */
static int selftest_tokenizer(void)
{
    char txt[8000];
    size_t n = 0;
    const char *wd[] = {"the", "cat", "sat", "on", "mat", "dog", "ran", "to", "a", "tree"};
    /* repetitive text with a tiny vocabulary of words, so merges are frequent and learnable */
    for (int i = 0; i < 400; i++)
        n += (size_t)sprintf(txt + n, "%s%s", wd[rnd32() % 10], i % 7 == 6 ? ".\n" : " ");
    n += (size_t)sprintf(txt + n, "caf\xc3\xa9 \xff\xfe       x ");
    for (int i = 0; i < 300; i++)
        txt[n++] = 'z'; /* longer than one chunk */
    Tokenizer tk;
    memset(&tk, 0, sizeof tk);
    tok_train(&tk, (unsigned char *)txt, n, 60, 0);
    int *ids = malloc((n + 700) * sizeof(int));
    int bad = 0;
    size_t nt = tok_encode(&tk, (unsigned char *)txt, n, ids), o = 0;
    unsigned char *dec = malloc(n + 700);
    for (size_t i = 0; i < nt; i++)
    {
        memcpy(dec + o, tk.str[ids[i]], (size_t)tk.slen[ids[i]]);
        o += (size_t)tk.slen[ids[i]];
    }
    if (o != n || memcmp(dec, txt, n))
        bad++;
    unsigned char rb[700];
    for (int i = 0; i < 700; i++)
        rb[i] = (unsigned char)rnd32(); /* arbitrary bytes still roundtrip */
    size_t nr = tok_encode(&tk, rb, 700, ids);
    o = 0;
    for (size_t i = 0; i < nr; i++)
    {
        memcpy(dec + o, tk.str[ids[i]], (size_t)tk.slen[ids[i]]);
        o += (size_t)tk.slen[ids[i]];
    }
    if (o != 700 || memcmp(dec, rb, 700))
        bad++;
    if (tk.nm < 10 || tk.nm > 60 || nt * 2 >= n)
        bad++;
    printf("tokenizer: %d merges, %zu bytes -> %zu tokens (%.2fx), roundtrip %s, %d bad\n", tk.nm, n, nt, (double)n / (double)nt, bad ? "FAILED" : "ok", bad);

    /* model file roundtrip keeps config, tokenizer and weights */
    Config c = {256 + tk.nm, 16, 16, 2, 2, 4, 3, 1};
    Model M, R;
    char err[128];
    model_init(&M, &c, 0.1);
    fill_normal(M.params, M.n, 0.1);
    set_act_mode(&M, 1);
    M.tok = tk;
    size_t len;
    unsigned char *buf = model_to_buf(&M, &len);
    int rc = model_from_buf(&R, buf, len, err, sizeof err), bad2 = rc != 0;
    if (!rc)
    {
        bad2 = memcmp(R.params, M.params, M.n * sizeof(real)) || R.c.win != 4 || R.c.stride != 3 || R.c.sink != 1 || R.mixed != 1 || R.tok.nm != M.tok.nm || memcmp(R.tok.ma, M.tok.ma, (size_t)M.tok.nm * sizeof(int)) || memcmp(R.tok.mb, M.tok.mb, (size_t)M.tok.nm * sizeof(int));
        size_t n2 = tok_encode(&R.tok, (unsigned char *)txt, n, ids);
        if (n2 != nt)
            bad2 = 1;
        model_free(&R);
    }
    printf("model file roundtrip (config + tokenizer + weights): %s\n", bad2 ? "FAILED" : "ok");
    free(buf);
    model_free(&M);
    free(ids);
    free(dec);
    return bad || bad2;
}

/* All model checks for one variant (mixed/gelu activations, sparse/dense attention). Returns 1 on failure.
 * Checks, in order: gradient, freeze, ablation, identity growth, RoPE, KV cache, rebase, window=T. */
static int selftest_one(int mixed, int sparse)
{
    char tag[24];
    snprintf(tag, sizeof tag, "%s/%s", mixed ? "mixed" : "gelu ", sparse ? "sparse" : "dense ");
    Config c = {32, 8, 16, 2, 4, sparse ? 3 : 0, sparse ? 2 : 0, sparse ? 1 : 0};
    Model M;
    model_init(&M, &c, 0.1);
    set_act_mode(&M, mixed);
    fill_normal(M.params, M.n, 0.1); /* nonzero everywhere */
    int B = 2, T = 8, x[16], y[16];
    for (int i = 0; i < 16; i++)
    {
        x[i] = rnd32() % 32;
        y[i] = rnd32() % 32;
        if (mixed && i % 3 == 0)
            y[i] = -1; /* the "mixed" variants also test answer-only loss: target -1 = no loss at that position */
    }
    Acts a;
    acts_alloc(&a, &c, B, T, 4, 0, 1);
    real base = loss_at(&M, &a, x, y);
    memset(M.grads, 0, M.n * sizeof(real));
    backward(&M, &a, x, y, 1, 1);
    /* 1. GRADIENT CHECK: finite differences against backward() for 90 random parameters */
    double eps = DBL ? 1e-6 : 1e-2, worst = 0;
    int bad = 0;
    /* spot-check params across the whole model, plus extra checks on the MLP and the qkv weights
     * (the qkv gradient goes through attention AND the rotary rotation) */
    for (int k = 0; k < 90; k++)
    {
        size_t j = rnd32() % M.n;
        if (k >= 50 && k < 70)
            j = (size_t)(M.P.l[k % 4].fcw - M.params) + rnd32() % (4 * 16 * 16);
        if (k >= 70)
            j = (size_t)(M.P.l[k % 4].qkvw - M.params) + rnd32() % (3 * 16 * 16);
        real keep = M.params[j];
        M.params[j] = keep + eps;
        real lp = loss_at(&M, &a, x, y);
        M.params[j] = keep - eps;
        real lm = loss_at(&M, &a, x, y);
        M.params[j] = keep;
        double num = (lp - lm) / (2 * eps), ana = M.grads[j];
        double rel = fabs(num - ana) / (fabs(num) + fabs(ana) + 1e-7);
        if (rel > worst)
            worst = rel;
        if (rel > (DBL ? 1e-5 : 5e-2) && fabs(num - ana) > (DBL ? 1e-9 : 1e-6))
            bad++;
    }
    printf("[%s] gradient check: worst relative error %.2e, %d/90 bad\n", tag, worst, bad);

    /* 2. FREEZE CHECK: with the first 2 layers (and embeddings) frozen, backward may skip them; the
     * gradients of the layers that stay trainable must be identical to the full backward pass. */
    real *full = malloc(M.n * sizeof(real));
    memcpy(full, M.grads, M.n * sizeof(real));
    Acts f;
    acts_alloc(&f, &c, B, T, 4, 2, 1); /* freeze layers 0,1 and embeddings */
    forward(&M, &f, x, y);
    memset(M.grads, 0, M.n * sizeof(real));
    backward(&M, &f, x, y, 0, 1);
    Range r[MAXR];
    int nr = trainable_ranges(&M, 2, 4, 0, r);
    double dmax = 0;
    for (int k = 0; k < nr; k++)
        for (size_t i = 0; i < r[k].len; i++)
        {
            double d = fabs(M.grads[r[k].off + i] - full[r[k].off + i]);
            if (d > dmax)
                dmax = d;
        }
    printf("[%s] freeze check:   max |grad difference| on trainable params %.2e (should be ~0)\n", tag, dmax);

    /* 3. ABLATION: silencing one hidden unit must change the loss, and removing the silence must
     * restore exactly the original loss (the hook leaves no residue). */
    M.abl_l = 1;
    M.abl_j = 3;
    real ablated = loss_at(&M, &a, x, y);
    M.abl_l = -1;
    real again = loss_at(&M, &a, x, y);
    printf("[%s] ablation check: loss %.6f -> %.6f when one unit is silenced, back to %.6f when restored\n", tag, (double)base, (double)ablated, (double)again);

    /* 4. IDENTITY GROWTH: layers 0,1 get random weights while layers 2,3 keep the identity init
     * (zero output projections). Running 4 layers must then give the same loss as running 2:
     * this is what lets a network grow without disturbing what it has learned. */
    Model N;
    model_init(&N, &c, 0.1);
    set_act_mode(&N, mixed);
    fill_normal(N.P.wte, (size_t)c.V * c.C, 0.1);
    for (int l = 0; l < 2; l++)
        fill_normal(N.P.l[l].ln1w, layer_size(&c), 0.1);
    Acts s2, s4;
    acts_alloc(&s2, &c, B, T, 2, 0, 0);
    acts_alloc(&s4, &c, B, T, 4, 0, 0);
    real l2 = forward(&N, &s2, x, y), l4 = forward(&N, &s4, x, y);
    printf("[%s] identity check: loss with 2 layers %.9f, after adding 2 zero-init layers %.9f\n", tag, (double)l2, (double)l4);

    /* 5. RoPE RELATIVE POSITION: rotate q and k by their own position angles; the dot product must depend
     * only on the distance. (3,1) and (7,5) are both distance 2, so the dots must match. This is why
     * a cached key, rotated once at its absolute position, stays valid for every later query. */
    int hs = c.C / c.NH, h2 = hs / 2;
    real q0[16], k0[16], q1[16], k1[16];
    for (int i = 0; i < hs; i++)
    {
        q0[i] = q1[i] = (real)rnd_normal();
        k0[i] = k1[i] = (real)rnd_normal();
    }
    rope_head(q0, hs, M.rcos + 3 * h2, M.rsin + 3 * h2, 1);
    rope_head(k0, hs, M.rcos + 1 * h2, M.rsin + 1 * h2, 1);
    rope_head(q1, hs, M.rcos + 7 * h2, M.rsin + 7 * h2, 1);
    rope_head(k1, hs, M.rcos + 5 * h2, M.rsin + 5 * h2, 1);
    double d0 = 0, d1 = 0;
    for (int i = 0; i < hs; i++)
    {
        d0 += q0[i] * k0[i];
        d1 += q1[i] * k1[i];
    }
    double rope_err = fabs(d0 - d1);
    printf("[%s] rope check:     dot(q@3,k@1) - dot(q@7,k@5) = %.2e (same distance, should be ~0)\n", tag, rope_err);

    /* 6. KV CACHE: pushing tokens one at a time must give, at every position, the same logits as one full
     * forward pass over the whole sequence (batch of 1, no targets). Compared relative to the largest logit. */
    Acts fa;
    acts_alloc(&fa, &c, 1, T, 4, 0, 0);
    forward(&M, &fa, x, NULL);
    KVCache kc;
    kv_init(&kc, &M);
    double kvd = 0, lmax = 1e-6;
    for (int t = 0; t < T; t++)
    {
        kv_push(&M, &kc, x[t], 1);
        for (int i = 0; i < c.V; i++)
        {
            double d = fabs((double)kc.logits[i] - (double)fa.logits[(size_t)t * c.V + i]);
            if (d > kvd)
                kvd = d;
            if (fabs((double)fa.logits[(size_t)t * c.V + i]) > lmax)
                lmax = fabs((double)fa.logits[(size_t)t * c.V + i]);
        }
    }
    kvd /= lmax;
    printf("[%s] kv-cache check: max relative logit difference vs full forward %.2e\n", tag, kvd);
    /* 7. REBASE: run past the context length: after the oldest half is dropped the cache must equal a fresh forward over what is left */
    kv_free(&kc);
    kv_init(&kc, &M);
    int z[11];
    for (int i = 0; i < 11; i++)
        z[i] = rnd32() % 32;
    for (int i = 0; i < 11; i++)
        kv_push(&M, &kc, z[i], i == 10);
    Acts fb;
    acts_alloc(&fb, &c, 1, kc.n, 4, 0, 0);
    forward(&M, &fb, kc.tok, NULL);
    double rbd = 0, rmax = 1e-6;
    for (int i = 0; i < c.V; i++)
    {
        double d = fabs((double)kc.logits[i] - (double)fb.logits[(size_t)(kc.n - 1) * c.V + i]);
        if (d > rbd)
            rbd = d;
        if (fabs((double)kc.logits[i]) > rmax)
            rmax = fabs((double)kc.logits[i]);
    }
    rbd /= rmax;
    printf("[%s] rebase check:   11 tokens through a context of %d (cache holds %d): relative logit difference %.2e\n", tag, T, kc.n, rbd);
    kv_free(&kc);
    acts_free(&fa);
    acts_free(&fb);

    /* 8. WINDOW = T: a window that covers the whole context must equal dense attention */
    double dens = 0;
    if (sparse)
    {
        Acts da;
        Config c0 = c;
        c0.win = 0;
        acts_alloc(&da, &c0, B, T, 4, 0, 0);
        M.c.win = 0;
        real ld = forward(&M, &da, x, y);
        M.c.win = T;
        real lw = forward(&M, &da, x, y);
        M.c.win = c.win;
        dens = fabs((double)ld - (double)lw);
        acts_free(&da);
        printf("[%s] window=T check: |dense loss - window=T loss| = %.2e\n", tag, dens);
    }
    /* overall verdict: every individual check must be inside its tolerance */
    int ok = bad == 0 && dmax < (DBL ? 1e-9 : 1e-4) && fabs(l2 - l4) < (DBL ? 1e-12 : 1e-5) && fabs((double)ablated - (double)base) > 1e-9 && fabs((double)again - (double)base) < 1e-12 && rope_err < (DBL ? 1e-9 : 1e-4) && kvd < (DBL ? 1e-9 : 1e-4) && rbd < (DBL ? 1e-9 : 1e-4) && dens < (DBL ? 1e-12 : 1e-5);
    free(full);
    acts_free(&a);
    acts_free(&f);
    acts_free(&s2);
    acts_free(&s4);
    model_free(&M);
    model_free(&N);
    return !ok;
}

/* TRAINING EXTRAS: (1) layer-wise learning rates give the top layer lrmul 1 and each layer below it
 * layer_decay times less; (2) the answer mask marks exactly the assistant replies (plus the "User:" label
 * that follows a reply, so the model learns where a reply ends), and nothing else. */
static int selftest_extras(void)
{
    int bad = 0;
    Config c = {32, 8, 16, 2, 4, 0, 0, 0};
    Model M;
    model_init(&M, &c, 0.1);
    topt.layer_decay = 0.5;
    Range r[MAXR];
    int nr = trainable_ranges(&M, 1, 4, 1, r);  /* wte, layers 1..3, final ln */
    double want[5] = {0.0625, 0.25, 0.5, 1, 1}; /* wte = 0.5^4, layer1 = 0.5^2, layer2 = 0.5, layer3 = 1, lnf = 1 */
    if (nr != 5)
        bad++;
    else
        for (int k = 0; k < 5; k++)
            if (fabs((double)r[k].lrmul - want[k]) > 1e-9)
                bad++;
    topt.layer_decay = 1.0;
    printf("layer-wise lr: multipliers %.4g %.4g %.4g %.4g %.4g (want 0.0625 0.25 0.5 1 1), %s\n",
           (double)r[0].lrmul, (double)r[1].lrmul, (double)r[2].lrmul, (double)r[3].lrmul, (double)r[4].lrmul, bad ? "FAILED" : "ok");
    const char *txt = "User: hi\nAssistant: yo\nUser: x\nAssistant: ok\n\nUser: z\n";
    size_t n = strlen(txt);
    unsigned char *copy = malloc(n);
    memcpy(copy, txt, n);
    raw_set(copy, n);
    Tokenizer tk;
    memset(&tk, 0, sizeof tk);
    tok_finalize(&tk); /* no merges: one token per byte */
    topt.mask_answers = 1;
    tokenize_data(&tk);
    topt.mask_answers = 0;
    int mb = 0;
    if (!dmask || ndata != n)
        mb++;
    else
    {
        const char *on[] = {" yo\nUser:", " ok\n\n"}, *off[] = {"User: hi\n", "Assistant:", "x\n", "User: z\n"};
        for (int k = 0; k < 2; k++)
        {
            const char *p = strstr(txt, on[k]);
            for (size_t i = 0; p && i < strlen(on[k]); i++)
                mb += !dmask[p - txt + (long)i];
            if (!p)
                mb++;
        }
        for (int k = 0; k < 4; k++)
        {
            const char *p = strstr(txt, off[k]);
            for (size_t i = 0; p && i < strlen(off[k]); i++)
                mb += dmask[p - txt + (long)i];
            if (!p)
                mb++;
        }
        mb += dmask[strstr(txt, "yo\nUser:") - txt + 8]; /* the byte after the label is not trained (": " then 'x' is the question) */
    }
    printf("answer mask: replies marked exactly, %d bad\n", mb);
    bad += mb;
    /* MUON: after orthogonalization every singular value of X should be near 1, i.e. |X^T v|^2 / |v|^2 lies in
     * about [0.4, 1.35] for any v (the Newton-Schulz iteration does not converge exactly; this is its design range).
     * A badly conditioned 6 x 20 matrix (one dominant direction) and a tall 20 x 6 one (the transposed path). */
    int ob = 0;
    for (int shape = 0; shape < 2; shape++)
    {
        int R = shape ? 20 : 6, Cc = shape ? 6 : 20;
        real X[120], v[20];
        for (int i = 0; i < R * Cc; i++)
            X[i] = (real)(rnd_normal() * ((i % Cc) == 0 ? 20.0 : 0.3));
        muon_orthogonalize(X, R, Cc);
        for (int trial = 0; trial < 20; trial++)
        {
            double vv = 0, ww = 0;
            if (shape == 0)
            {
                for (int i = 0; i < R; i++)
                {
                    v[i] = (real)rnd_normal();
                    vv += (double)v[i] * v[i];
                }
                for (int j = 0; j < Cc; j++)
                {
                    double s = 0;
                    for (int i = 0; i < R; i++)
                        s += (double)X[i * Cc + j] * v[i];
                    ww += s * s;
                }
            }
            else
            {
                for (int j = 0; j < Cc; j++)
                {
                    v[j] = (real)rnd_normal();
                    vv += (double)v[j] * v[j];
                }
                for (int i = 0; i < R; i++)
                {
                    double s = 0;
                    for (int j = 0; j < Cc; j++)
                        s += (double)X[i * Cc + j] * v[j];
                    ww += s * s;
                }
            }
            if (ww / vv < 0.4 || ww / vv > 1.35)
                ob++;
        }
    }
    printf("muon orthogonalization: singular values near 1 for a skewed wide and a tall matrix, %d bad\n", ob);
    bad += ob;
    free(dmask);
    dmask = NULL;
    tok_free(&tk);
    /* CHILDES: parent = User, child = Assistant. The transcript has a header, a dependent tier (%mor), timing marks, an
     * unintelligible word, a pause, a gesture, a sibling (skipped), a word marker, a continuation line, a child utterance
     * before any adult (dropped) and a final adult line the child never answers (dropped). */
    const char *cha =
        "@UTF8\n@Begin\n@Participants:\tCHI Ross Target_Child, MOT Mary Mother, SIB Amy Sibling\n"
        "*CHI:\thi .\n"
        "*MOT:\twhat do you want to eat ?\n%mor:\tpro:wh|what\n"
        "*CHI:\ti want juice xxx\n\tplease . \x15"
        "100_200\x15\n"
        "*MOT:\tokay .\n*MOT:\tlet's get some (.) juice !\n"
        "*SIB:\tme too\n"
        "*CHI:\t&=laughs thanks mommy@c +...\n"
        "*MOT:\tyou're welcome .\n@End\n";
    const char *expect = "User: What do you want to eat?\nAssistant: I want juice please.\n"
                         "User: Okay. Let's get some juice!\nAssistant: Thanks mommy.\n\n";
    char *got = cha_to_dialogue((const unsigned char *)cha, strlen(cha), 6, 0);
    int cb = strcmp(got, expect) != 0;
    printf("childes transcript -> User/Assistant: %s\n", cb ? "FAILED" : "ok");
    if (cb)
        printf("--- got:\n%s--- wanted:\n%s", got, expect);
    free(got);
    bad += cb;
    /* the same transcript with the roles reversed: the child's words open each pair, the parent answers, and the parent's
     * closing line is now answered... by nothing, so it becomes the last Assistant turn (the child spoke first) */
    const char *expect_rev = "User: Hi.\nAssistant: What do you want to eat?\n"
                             "User: I want juice please.\nAssistant: Okay. Let's get some juice!\n"
                             "User: Thanks mommy.\nAssistant: You're welcome.\n\n";
    got = cha_to_dialogue((const unsigned char *)cha, strlen(cha), 6, 1);
    int rb = strcmp(got, expect_rev) != 0;
    printf("childes transcript, roles reversed (child = User): %s\n", rb ? "FAILED" : "ok");
    if (rb)
        printf("--- got:\n%s--- wanted:\n%s", got, expect_rev);
    free(got);
    bad += rb;
    return bad != 0;
}

/* Entry point for --selftest. First checks the 6 activation derivatives by finite differences (they are
 * hand-coded too), then sparse pattern, tokenizer, and the four model variants. Returns 0 if all pass. */
int selftest(void)
{
    /* every activation's derivative against finite differences */
    double xs[] = {-3, -1, -0.3, 0.2, 0.7, 2.5}, worst = 0;
    int bad = 0;
    for (int k = 0; k < NACT; k++)
        for (int i = 0; i < 6; i++)
        {
            double e = DBL ? 1e-6 : 1e-2, num = ((double)act_f(k, (real)(xs[i] + e)) - (double)act_f(k, (real)(xs[i] - e))) / (2 * e);
            double ana = act_d(k, (real)xs[i]), rel = fabs(num - ana) / (fabs(num) + fabs(ana) + 1e-9);
            if (rel > worst)
                worst = rel;
            if (rel > (DBL ? 1e-6 : 2e-2))
            {
                bad++;
                printf("  bad: %s at %g: numeric %g, analytic %g\n", ACT_NAMES[k], xs[i], num, ana);
            }
        }
    printf("activation derivatives (%d types): worst relative error %.2e, %d bad\n", NACT, worst, bad);
    int r = bad != 0;
    r |= selftest_sparse();
    r |= selftest_tokenizer();
    r |= selftest_extras();
    r |= lora_selftest();
    r |= distill_selftest();
    r |= selftest_one(0, 0);
    r |= selftest_one(1, 0);
    r |= selftest_one(0, 1);
    r |= selftest_one(1, 1);
    printf(r ? "SELFTEST FAILED\n" : "SELFTEST PASSED\n");
    return r;
}
