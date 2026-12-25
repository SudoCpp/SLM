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
static real loss_at(Model *model, Acts *acts, const int *inputs, const int *targets)
{
    return forward(model, acts, inputs, targets);
}
/* true when real is double: selects tight step sizes and tolerances (see header) */
#define DBL (sizeof(real) == 8)

/* Brute-force definition of the sparse attention rule: may query t see key j (j <= t)?
 * Yes if the window is off, j is within the last `win` positions, j is one of the first `sink`
 * positions, or the distance t-j is a multiple of `stride`. Written separately from
 * sparse_keys() on purpose, so the two can be compared. */
static int sk_allowed(int position, int key_pos, int window, int stride, int sink_count)
{
    if (window <= 0 || position - key_pos < window || key_pos < sink_count)
        return 1;
    return stride > 0 && (position - key_pos) % stride == 0;
}
/* SPARSE PATTERN: sparse_keys() must list exactly the keys sk_allowed() accepts, in increasing order,
 * ending with the query itself, and never more than the bound sparse_km() (used to size buffers).
 * Tried over 10 (win, stride, sink) settings, every context length 1..130 and every position. */
static int selftest_sparse(void)
{
    int settings[][3] = {{0, 0, 0}, {4, 0, 0}, {4, 3, 0}, {5, 3, 2}, {1, 1, 1}, {8, 16, 3}, {3, 2, 7}, {50, 7, 4}, {16, 0, 3}, {2, 5, 0}};
    int key_indices[MAX_SEQ_LEN], failures = 0, checked = 0;
    for (int setting = 0; setting < 10; setting++)
        for (int seq_len = 1; seq_len <= 130; seq_len++)
        {
            int max_keys = sparse_km(seq_len, settings[setting][0], settings[setting][1], settings[setting][2]);
            for (int position = 0; position < seq_len; position++)
            {
                int num_keys = sparse_keys(position, settings[setting][0], settings[setting][1], settings[setting][2], key_indices), expected_count = 0, same = 1;
                for (int key_pos = 0; key_pos <= position; key_pos++)
                    if (sk_allowed(position, key_pos, settings[setting][0], settings[setting][1], settings[setting][2]))
                    {
                        if (expected_count >= num_keys || key_indices[expected_count] != key_pos)
                            same = 0;
                        expected_count++;
                    }
                if (!same || expected_count != num_keys || num_keys > max_keys || key_indices[num_keys - 1] != position)
                    failures++;
                checked++;
            }
        }
    printf("sparse pattern: %d (query, config) cases against brute force, %d bad\n", checked, failures);
    return failures != 0;
}

/* TOKENIZER ROUND TRIP: encode then concatenate token strings must reproduce the input bytes
 * exactly (BPE is lossless), including non-ASCII, invalid UTF-8, a run longer than one chunk, and
 * 700 random bytes. Also checks merging really compresses (fewer than n/2 tokens), and that a
 * model file written to a buffer and read back keeps weights, config, tokenizer and encodes the same. */
static int selftest_tokenizer(void)
{
    char text[8000];
    size_t length = 0;
    const char *words[] = {"the", "cat", "sat", "on", "mat", "dog", "ran", "to", "a", "tree"};
    /* repetitive text with a tiny vocabulary of words, so merges are frequent and learnable */
    for (int i = 0; i < 400; i++)
        length += (size_t)sprintf(text + length, "%s%s", words[rnd32() % 10], i % 7 == 6 ? ".\n" : " ");
    length += (size_t)sprintf(text + length, "caf\xc3\xa9 \xff\xfe       x ");
    for (int i = 0; i < 300; i++)
        text[length++] = 'z'; /* longer than one chunk */
    Tokenizer tokenizer;
    memset(&tokenizer, 0, sizeof tokenizer);
    tok_train(&tokenizer, (unsigned char *)text, length, 60, 0);
    int *ids = malloc((length + 700) * sizeof(int));
    int failures = 0;
    size_t num_tokens = tok_encode(&tokenizer, (unsigned char *)text, length, ids), decoded_length = 0;
    unsigned char *decoded = malloc(length + 700);
    for (size_t i = 0; i < num_tokens; i++)
    {
        memcpy(decoded + decoded_length, tokenizer.token_bytes[ids[i]], (size_t)tokenizer.token_length[ids[i]]);
        decoded_length += (size_t)tokenizer.token_length[ids[i]];
    }
    if (decoded_length != length || memcmp(decoded, text, length))
        failures++;
    unsigned char random_bytes[700];
    for (int i = 0; i < 700; i++)
        random_bytes[i] = (unsigned char)rnd32(); /* arbitrary bytes still roundtrip */
    size_t num_random_tokens = tok_encode(&tokenizer, random_bytes, 700, ids);
    decoded_length = 0;
    for (size_t i = 0; i < num_random_tokens; i++)
    {
        memcpy(decoded + decoded_length, tokenizer.token_bytes[ids[i]], (size_t)tokenizer.token_length[ids[i]]);
        decoded_length += (size_t)tokenizer.token_length[ids[i]];
    }
    if (decoded_length != 700 || memcmp(decoded, random_bytes, 700))
        failures++;
    if (tokenizer.num_merges < 10 || tokenizer.num_merges > 60 || num_tokens * 2 >= length)
        failures++;
    printf("tokenizer: %d merges, %zu bytes -> %zu tokens (%.2fx), roundtrip %s, %d bad\n", tokenizer.num_merges, length, num_tokens, (double)length / (double)num_tokens, failures ? "FAILED" : "ok", failures);

    /* model file roundtrip keeps config, tokenizer and weights */
    Config config = {256 + tokenizer.num_merges, 16, 16, 2, 2, 4, 3, 1};
    Model model, reloaded;
    char error[128];
    model_init(&model, &config, 0.1);
    fill_normal(model.params, model.param_count, 0.1);
    set_act_mode(&model, 1);
    model.tokenizer = tokenizer;
    size_t buffer_length;
    unsigned char *buffer = model_to_buf(&model, &buffer_length);
    int status = model_from_buf(&reloaded, buffer, buffer_length, error, sizeof error), bad2 = status != 0;
    if (!status)
    {
        bad2 = memcmp(reloaded.params, model.params, model.param_count * sizeof(real)) || reloaded.config.window != 4 || reloaded.config.stride != 3 || reloaded.config.sink_count != 1 || reloaded.activation_mode != 1 || reloaded.tokenizer.num_merges != model.tokenizer.num_merges || memcmp(reloaded.tokenizer.merge_left, model.tokenizer.merge_left, (size_t)model.tokenizer.num_merges * sizeof(int)) || memcmp(reloaded.tokenizer.merge_right, model.tokenizer.merge_right, (size_t)model.tokenizer.num_merges * sizeof(int));
        size_t num_reloaded_tokens = tok_encode(&reloaded.tokenizer, (unsigned char *)text, length, ids);
        if (num_reloaded_tokens != num_tokens)
            bad2 = 1;
        model_free(&reloaded);
    }
    printf("model file roundtrip (config + tokenizer + weights): %s\n", bad2 ? "FAILED" : "ok");
    free(buffer);
    model_free(&model);
    free(ids);
    free(decoded);
    return failures || bad2;
}

/* All model checks for one variant (mixed/gelu activations, sparse/dense attention). Returns 1 on failure.
 * Checks, in order: gradient, freeze, ablation, identity growth, RoPE, KV cache, rebase, window=T. */
static int selftest_one(int mixed, int sparse)
{
    char tag[24];
    snprintf(tag, sizeof tag, "%s/%s", mixed ? "mixed" : "gelu ", sparse ? "sparse" : "dense ");
    Config config = {32, 8, 16, 2, 4, sparse ? 3 : 0, sparse ? 2 : 0, sparse ? 1 : 0};
    Model model;
    model_init(&model, &config, 0.1);
    set_act_mode(&model, mixed);
    fill_normal(model.params, model.param_count, 0.1); /* nonzero everywhere */
    int batch_size = 2, seq_len = 8, inputs[16], targets[16];
    for (int i = 0; i < 16; i++)
    {
        inputs[i] = rnd32() % 32;
        targets[i] = rnd32() % 32;
        if (mixed && i % 3 == 0)
            targets[i] = -1; /* the "mixed" variants also test answer-only loss: target -1 = no loss at that position */
    }
    Acts acts;
    acts_alloc(&acts, &config, batch_size, seq_len, 4, 0, 1);
    real base = loss_at(&model, &acts, inputs, targets);
    memset(model.grads, 0, model.param_count * sizeof(real));
    backward(&model, &acts, inputs, targets, 1, 1);
    /* 1. GRADIENT CHECK: finite differences against backward() for 90 random parameters */
    double epsilon = DBL ? 1e-6 : 1e-2, worst = 0;
    int failures = 0;
    /* spot-check params across the whole model, plus extra checks on the MLP and the qkv weights
     * (the qkv gradient goes through attention AND the rotary rotation) */
    for (int check = 0; check < 90; check++)
    {
        size_t param = rnd32() % model.param_count;
        if (check >= 50 && check < 70)
            param = (size_t)(model.weights.layers[check % 4].mlp_up_weight - model.params) + rnd32() % (4 * 16 * 16);
        if (check >= 70)
            param = (size_t)(model.weights.layers[check % 4].qkv_weight - model.params) + rnd32() % (3 * 16 * 16);
        real keep = model.params[param];
        model.params[param] = keep + epsilon;
        real loss_plus = loss_at(&model, &acts, inputs, targets);
        model.params[param] = keep - epsilon;
        real loss_minus = loss_at(&model, &acts, inputs, targets);
        model.params[param] = keep;
        double numeric = (loss_plus - loss_minus) / (2 * epsilon), analytic = model.grads[param];
        double rel_error = fabs(numeric - analytic) / (fabs(numeric) + fabs(analytic) + 1e-7);
        if (rel_error > worst)
            worst = rel_error;
        if (rel_error > (DBL ? 1e-5 : 5e-2) && fabs(numeric - analytic) > (DBL ? 1e-9 : FLOAT_NOISE_FLOOR))
            failures++;
    }
    printf("[%s] gradient check: worst relative error %.2e, %d/90 bad\n", tag, worst, failures);

    /* 2. FREEZE CHECK: with the first 2 layers (and embeddings) frozen, backward may skip them; the
     * gradients of the layers that stay trainable must be identical to the full backward pass. */
    real *full = malloc(model.param_count * sizeof(real));
    memcpy(full, model.grads, model.param_count * sizeof(real));
    Acts frozen_acts;
    acts_alloc(&frozen_acts, &config, batch_size, seq_len, 4, 2, 1); /* freeze layers 0,1 and embeddings */
    forward(&model, &frozen_acts, inputs, targets);
    memset(model.grads, 0, model.param_count * sizeof(real));
    backward(&model, &frozen_acts, inputs, targets, 0, 1);
    Range ranges[MAX_RANGES];
    int num_ranges = trainable_ranges(&model, 2, 4, 0, ranges);
    double dmax = 0;
    for (int check = 0; check < num_ranges; check++)
        for (size_t i = 0; i < ranges[check].length; i++)
        {
            double d = fabs(model.grads[ranges[check].offset + i] - full[ranges[check].offset + i]);
            if (d > dmax)
                dmax = d;
        }
    printf("[%s] freeze check:   max |grad difference| on trainable params %.2e (should be ~0)\n", tag, dmax);

    /* 3. ABLATION: silencing one hidden unit must change the loss, and removing the silence must
     * restore exactly the original loss (the hook leaves no residue). */
    model.ablate_layer = 1;
    model.ablate_unit = 3;
    real ablated = loss_at(&model, &acts, inputs, targets);
    model.ablate_layer = -1;
    real again = loss_at(&model, &acts, inputs, targets);
    printf("[%s] ablation check: loss %.6f -> %.6f when one unit is silenced, back to %.6f when restored\n", tag, (double)base, (double)ablated, (double)again);

    /* 4. IDENTITY GROWTH: layers 0,1 get random weights while layers 2,3 keep the identity init
     * (zero output projections). Running 4 layers must then give the same loss as running 2:
     * this is what lets a network grow without disturbing what it has learned. */
    Model N;
    model_init(&N, &config, 0.1);
    set_act_mode(&N, mixed);
    fill_normal(N.weights.token_embedding, (size_t)config.vocab_size * config.embed_dim, 0.1);
    for (int l = 0; l < 2; l++)
        fill_normal(N.weights.layers[l].attn_norm_gain, layer_size(&config), 0.1);
    Acts s2, s4;
    acts_alloc(&s2, &config, batch_size, seq_len, 2, 0, 0);
    acts_alloc(&s4, &config, batch_size, seq_len, 4, 0, 0);
    real l2 = forward(&N, &s2, inputs, targets), l4 = forward(&N, &s4, inputs, targets);
    printf("[%s] identity check: loss with 2 layers %.9f, after adding 2 zero-init layers %.9f\n", tag, (double)l2, (double)l4);

    /* 5. RoPE RELATIVE POSITION: rotate q and k by their own position angles; the dot product must depend
     * only on the distance. (3,1) and (7,5) are both distance 2, so the dots must match. This is why
     * a cached key, rotated once at its absolute position, stays valid for every later query. */
    int hs = config.embed_dim / config.num_heads, h2 = hs / 2;
    real q0[16], k0[16], q1[16], k1[16];
    for (int i = 0; i < hs; i++)
    {
        q0[i] = q1[i] = (real)rnd_normal();
        k0[i] = k1[i] = (real)rnd_normal();
    }
    rope_head(q0, hs, model.rope_cos + 3 * h2, model.rope_sin + 3 * h2, 1);
    rope_head(k0, hs, model.rope_cos + 1 * h2, model.rope_sin + 1 * h2, 1);
    rope_head(q1, hs, model.rope_cos + 7 * h2, model.rope_sin + 7 * h2, 1);
    rope_head(k1, hs, model.rope_cos + 5 * h2, model.rope_sin + 5 * h2, 1);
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
    acts_alloc(&fa, &config, 1, seq_len, 4, 0, 0);
    forward(&model, &fa, inputs, NULL);
    KVCache kc;
    kv_init(&kc, &model);
    double kvd = 0, lmax = 1e-6;
    for (int t = 0; t < seq_len; t++)
    {
        kv_push(&model, &kc, inputs[t], 1);
        for (int i = 0; i < config.vocab_size; i++)
        {
            double d = fabs((double)kc.logits[i] - (double)fa.logits[(size_t)t * config.vocab_size + i]);
            if (d > kvd)
                kvd = d;
            if (fabs((double)fa.logits[(size_t)t * config.vocab_size + i]) > lmax)
                lmax = fabs((double)fa.logits[(size_t)t * config.vocab_size + i]);
        }
    }
    kvd /= lmax;
    printf("[%s] kv-cache check: max relative logit difference vs full forward %.2e\n", tag, kvd);
    /* 7. REBASE: run past the context length: after the oldest half is dropped the cache must equal a fresh forward over what is left */
    kv_free(&kc);
    kv_init(&kc, &model);
    int z[11];
    for (int i = 0; i < 11; i++)
        z[i] = rnd32() % 32;
    for (int i = 0; i < 11; i++)
        kv_push(&model, &kc, z[i], i == 10);
    Acts fb;
    acts_alloc(&fb, &config, 1, kc.count, 4, 0, 0);
    forward(&model, &fb, kc.tokens, NULL);
    double rbd = 0, rmax = 1e-6;
    for (int i = 0; i < config.vocab_size; i++)
    {
        double d = fabs((double)kc.logits[i] - (double)fb.logits[(size_t)(kc.count - 1) * config.vocab_size + i]);
        if (d > rbd)
            rbd = d;
        if (fabs((double)kc.logits[i]) > rmax)
            rmax = fabs((double)kc.logits[i]);
    }
    rbd /= rmax;
    printf("[%s] rebase check:   11 tokens through a context of %d (cache holds %d): relative logit difference %.2e\n", tag, seq_len, kc.count, rbd);
    kv_free(&kc);
    acts_free(&fa);
    acts_free(&fb);

    /* 8. WINDOW = T: a window that covers the whole context must equal dense attention */
    double dens = 0;
    if (sparse)
    {
        Acts da;
        Config c0 = config;
        c0.window = 0;
        acts_alloc(&da, &c0, batch_size, seq_len, 4, 0, 0);
        model.config.window = 0;
        real ld = forward(&model, &da, inputs, targets);
        model.config.window = seq_len;
        real lw = forward(&model, &da, inputs, targets);
        model.config.window = config.window;
        dens = fabs((double)ld - (double)lw);
        acts_free(&da);
        printf("[%s] window=T check: |dense loss - window=T loss| = %.2e\n", tag, dens);
    }
    /* overall verdict: every individual check must be inside its tolerance */
    int ok = failures == 0 && dmax < (DBL ? 1e-9 : 1e-4) && fabs(l2 - l4) < (DBL ? 1e-12 : 1e-5) && fabs((double)ablated - (double)base) > 1e-9 && fabs((double)again - (double)base) < 1e-12 && rope_err < (DBL ? 1e-9 : 1e-4) && kvd < (DBL ? 1e-9 : 1e-4) && rbd < (DBL ? 1e-9 : 1e-4) && dens < (DBL ? 1e-12 : 1e-5);
    free(full);
    acts_free(&acts);
    acts_free(&frozen_acts);
    acts_free(&s2);
    acts_free(&s4);
    model_free(&model);
    model_free(&N);
    return !ok;
}

/* TRAINING EXTRAS: (1) layer-wise learning rates give the top layer lr_multiplier 1 and each layer below it
 * layer_decay times less; (2) the answer mask marks exactly the assistant replies (plus the "User:" label
 * that follows a reply, so the model learns where a reply ends), and nothing else. */
static int selftest_extras(void)
{
    int failures = 0;
    Config config = {32, 8, 16, 2, 4, 0, 0, 0};
    Model model;
    model_init(&model, &config, 0.1);
    train_options.layer_decay = 0.5;
    Range ranges[MAX_RANGES];
    int num_ranges = trainable_ranges(&model, 1, 4, 1, ranges); /* token_embedding, layers 1..3, final ln */
    double want[5] = {0.0625, 0.25, 0.5, 1, 1};                 /* token_embedding = 0.5^4, layer1 = 0.5^2, layer2 = 0.5, layer3 = 1, lnf = 1 */
    if (num_ranges != 5)
        failures++;
    else
        for (int check = 0; check < 5; check++)
            if (fabs((double)ranges[check].lr_multiplier - want[check]) > 1e-9)
                failures++;
    train_options.layer_decay = 1.0;
    printf("layer-wise lr: multipliers %.4g %.4g %.4g %.4g %.4g (want 0.0625 0.25 0.5 1 1), %s\n",
           (double)ranges[0].lr_multiplier, (double)ranges[1].lr_multiplier, (double)ranges[2].lr_multiplier, (double)ranges[3].lr_multiplier, (double)ranges[4].lr_multiplier, failures ? "FAILED" : "ok");
    const char *text = "User: hi\nAssistant: yo\nUser: x\nAssistant: ok\n\nUser: z\n";
    size_t length = strlen(text);
    unsigned char *copy = malloc(length);
    memcpy(copy, text, length);
    raw_set(copy, length);
    Tokenizer tk;
    memset(&tk, 0, sizeof tk);
    tok_finalize(&tk); /* no merges: one token per byte */
    train_options.mask_answers = 1;
    tokenize_data(&tk);
    train_options.mask_answers = 0;
    int mask_bad = 0;
    if (!answer_mask || token_count != length)
        mask_bad++;
    else
    {
        const char *should_count[] = {" yo\nUser:", " ok\n\n"}, *should_skip[] = {"User: hi\n", "Assistant:", "x\n", "User: z\n"};
        for (int check = 0; check < 2; check++)
        {
            const char *p = strstr(text, should_count[check]);
            for (size_t i = 0; p && i < strlen(should_count[check]); i++)
                mask_bad += !answer_mask[p - text + (long)i];
            if (!p)
                mask_bad++;
        }
        for (int check = 0; check < 4; check++)
        {
            const char *p = strstr(text, should_skip[check]);
            for (size_t i = 0; p && i < strlen(should_skip[check]); i++)
                mask_bad += answer_mask[p - text + (long)i];
            if (!p)
                mask_bad++;
        }
        mask_bad += answer_mask[strstr(text, "yo\nUser:") - text + 8]; /* the byte after the label is not trained (": " then 'x' is the question) */
    }
    printf("answer mask: replies marked exactly, %d bad\n", mask_bad);
    failures += mask_bad;
    /* MUON: after orthogonalization every singular value of X should be near 1, i.e. |X^T v|^2 / |v|^2 lies in
     * about [0.4, 1.35] for any v (the Newton-Schulz iteration does not converge exactly; this is its design range).
     * A badly conditioned 6 x 20 matrix (one dominant direction) and a tall 20 x 6 one (the transposed path). */
    int ortho_bad = 0;
    for (int shape = 0; shape < 2; shape++)
    {
        int rows = shape ? 20 : 6, cols = shape ? 6 : 20;
        real matrix[120], probe[20];
        for (int i = 0; i < rows * cols; i++)
            matrix[i] = (real)(rnd_normal() * ((i % cols) == 0 ? 20.0 : 0.3));
        muon_orthogonalize(matrix, rows, cols);
        for (int trial = 0; trial < 20; trial++)
        {
            double probe_norm = 0, result_norm = 0;
            if (shape == 0)
            {
                for (int i = 0; i < rows; i++)
                {
                    probe[i] = (real)rnd_normal();
                    probe_norm += (double)probe[i] * probe[i];
                }
                for (int j = 0; j < cols; j++)
                {
                    double sum = 0;
                    for (int i = 0; i < rows; i++)
                        sum += (double)matrix[i * cols + j] * probe[i];
                    result_norm += sum * sum;
                }
            }
            else
            {
                for (int j = 0; j < cols; j++)
                {
                    probe[j] = (real)rnd_normal();
                    probe_norm += (double)probe[j] * probe[j];
                }
                for (int i = 0; i < rows; i++)
                {
                    double sum = 0;
                    for (int j = 0; j < cols; j++)
                        sum += (double)matrix[i * cols + j] * probe[j];
                    result_norm += sum * sum;
                }
            }
            if (result_norm / probe_norm < 0.4 || result_norm / probe_norm > 1.35)
                ortho_bad++;
        }
    }
    printf("muon orthogonalization: singular values near 1 for a skewed wide and a tall matrix, %d bad\n", ortho_bad);
    failures += ortho_bad;
    free(answer_mask);
    answer_mask = NULL;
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
    failures += cb;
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
    failures += rb;
    return failures != 0;
}

/* Entry point for --selftest. First checks the 6 activation derivatives by finite differences (they are
 * hand-coded too), then sparse pattern, tokenizer, and the four model variants. Returns 0 if all pass. */
/* The matrix multiplies group rows in fours for speed. Compare them with the plainest possible loops, on sizes that do
 * and do not divide by four, with and without the optional outputs. */
static int selftest_matmul(void)
{
    static const int sizes[][3] = {{1, 1, 1}, {3, 5, 2}, {4, 8, 4}, {7, 13, 9}, {9, 32, 6}, {16, 17, 11}}; /* rows, in, out */
    double tolerance = sizeof(real) == 8 ? 1e-9 : 1e-3;
    int failures = 0;
    for (int size = 0; size < 6; size++)
        for (int variant = 0; variant < 2; variant++)
        {
            int num_rows = sizes[size][0], in_dim = sizes[size][1], out_dim = sizes[size][2];
            real input[16 * 32], weight[32 * 32], bias[32], grad_out[16 * 32], out[16 * 32], grad_input[16 * 32], grad_weight[32 * 32], grad_bias[32];
            fill_normal(input, (size_t)num_rows * in_dim, 1);
            fill_normal(weight, (size_t)out_dim * in_dim, 1);
            fill_normal(bias, out_dim, 1);
            fill_normal(grad_out, (size_t)num_rows * out_dim, 1);
            memset(grad_input, 0, sizeof grad_input);
            memset(grad_weight, 0, sizeof grad_weight);
            memset(grad_bias, 0, sizeof grad_bias);
            matmul_forward(out, input, weight, variant ? NULL : bias, num_rows, in_dim, out_dim);
            matmul_backward(grad_input, variant ? NULL : grad_weight, grad_bias, grad_out, input, weight, num_rows, in_dim, out_dim);
            for (int row = 0; row < num_rows; row++)
                for (int out_col = 0; out_col < out_dim; out_col++)
                {
                    double expected = variant ? 0 : bias[out_col];
                    for (int i = 0; i < in_dim; i++)
                        expected += (double)input[row * in_dim + i] * weight[out_col * in_dim + i];
                    failures += fabs(expected - out[row * out_dim + out_col]) > tolerance;
                }
            for (int row = 0; row < num_rows; row++)
                for (int i = 0; i < in_dim; i++)
                {
                    double expected = 0;
                    for (int out_col = 0; out_col < out_dim; out_col++)
                        expected += (double)grad_out[row * out_dim + out_col] * weight[out_col * in_dim + i];
                    failures += fabs(expected - grad_input[row * in_dim + i]) > tolerance;
                }
            for (int out_col = 0; out_col < out_dim; out_col++)
            {
                double expected_bias = 0;
                for (int row = 0; row < num_rows; row++)
                    expected_bias += grad_out[row * out_dim + out_col];
                failures += fabs(expected_bias - grad_bias[out_col]) > tolerance;
                for (int i = 0; !variant && i < in_dim; i++)
                {
                    double expected = 0;
                    for (int row = 0; row < num_rows; row++)
                        expected += (double)grad_out[row * out_dim + out_col] * input[row * in_dim + i];
                    failures += fabs(expected - grad_weight[out_col * in_dim + i]) > tolerance;
                }
            }
        }
    printf("matrix multiply check (grouped rows against plain loops): %d values wrong\n", failures);
    return failures != 0;
}

/* Reading a prompt in chunks must give the same scores as one token at a time, for dense and sparse attention. */
static int selftest_prefill(void)
{
    int failures = 0;
    for (int sparse = 0; sparse < 2; sparse++)
    {
        Config config = {256, 96, 16, 2, 2, sparse ? 5 : 0, sparse ? 4 : 0, sparse ? 1 : 0};
        Model model;
        model_init(&model, &config, 0.1);
        fill_normal(model.params, model.param_count, 0.1);
        set_act_mode(&model, 1);
        int tokens[75];
        for (int i = 0; i < 75; i++)
            tokens[i] = rnd32() % 256;
        KVCache single, chunked;
        kv_init(&single, &model);
        kv_init(&chunked, &model);
        for (int i = 0; i < 75; i++)
            kv_push(&model, &single, tokens[i], 1);
        kv_prefill(&model, &chunked, tokens, 75);
        for (int i = 0; i < 256; i++)
            failures += fabs((double)single.logits[i] - (double)chunked.logits[i]) > (DBL ? 1e-9 : 1e-4);
        failures += single.count != chunked.count;
        kv_free(&single);
        kv_free(&chunked);
        model_free(&model);
    }
    printf("chunked prefill check (against one token at a time): %d differences\n", failures);
    return failures != 0;
}

int selftest(void)
{
    /* every activation's derivative against finite differences */
    double test_points[] = {-3, -1, -0.3, 0.2, 0.7, 2.5}, worst = 0;
    int failures = 0;
    for (int activation = 0; activation < NUM_ACTIVATIONS; activation++)
        for (int i = 0; i < 6; i++)
        {
            double epsilon = DBL ? 1e-6 : 1e-2, numeric = ((double)act_f(activation, (real)(test_points[i] + epsilon)) - (double)act_f(activation, (real)(test_points[i] - epsilon))) / (2 * epsilon);
            double analytic = act_d(activation, (real)test_points[i]), rel_error = fabs(numeric - analytic) / (fabs(numeric) + fabs(analytic) + 1e-9);
            if (rel_error > worst)
                worst = rel_error;
            if (rel_error > (DBL ? 1e-6 : 2e-2))
            {
                failures++;
                printf("  bad: %s at %g: numeric %g, analytic %g\n", ACT_NAMES[activation], test_points[i], numeric, analytic);
            }
        }
    printf("activation derivatives (%d types): worst relative error %.2e, %d bad\n", NUM_ACTIVATIONS, worst, failures);
    int failed = failures != 0;
    failed |= selftest_sparse();
    failed |= selftest_tokenizer();
    failed |= selftest_extras();
    failed |= lora_selftest();
    failed |= distill_selftest();
    failed |= auto_act_selftest();
    failed |= selftest_matmul();
    failed |= selftest_prefill();
    failed |= preference_selftest();
    failed |= selftest_one(0, 0);
    failed |= selftest_one(1, 0);
    failed |= selftest_one(0, 1);
    failed |= selftest_one(1, 1);
    printf(failed ? "SELFTEST FAILED\n" : "SELFTEST PASSED\n");
    return failed;
}
