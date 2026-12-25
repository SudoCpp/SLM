/* ------------------------------------------------------------------ PREFERENCE TRAINING (--prefer FILE, /prefer FILE)
 * Ordinary training says "copy this answer". Preference training says "THIS answer is better than THAT one".
 *
 * The file holds pairs, separated by blank lines:
 *     User: Are you human?
 *     Good: No. I am a computer program.
 *     Bad: Yes, I am a person.
 *
 * For each pair the model scores both replies: score = average log-probability per token of the reply (0 = certain,
 * very negative = surprised). A frozen copy of the model from before this run (the "reference") scores them too.
 *     margin = (score(good) - ref(good)) - (score(bad) - ref(bad))
 *     loss   = -log( sigmoid(beta * margin) )
 * The loss is small when the model has moved toward the good reply and away from the bad one, compared with where it
 * started. Comparing with the reference keeps the model from drifting further than needed. This is the idea behind
 * "Direct Preference Optimization" (DPO), here using per-token averages so long replies are not favoured or punished.
 *
 * THE GRADIENT needs no new backpropagation code. forward() already returns the average cross-entropy of a reply, which
 * is exactly -score. The chain rule gives d(loss)/d(score good) = -beta * (1 - sigmoid), so we call backward() on the
 * good reply with weight +beta*(1-sigmoid) and on the bad reply with weight -beta*(1-sigmoid).
 *
 * Preference training can wear away other skills. Give --data FILE as well and every step also does one ordinary
 * batch from it, which anchors the model to what it already knows. */
#include "sgpt.h"

#define ANCHOR_WINDOWS 8 /* windows of ordinary text per step */
typedef struct
{
    int *tokens, *good_targets;
} Example; /* one reply in its prompt, seq_len tokens long */
typedef struct
{
    Example good, bad;
    double reference_good, reference_bad;
} Pair;

/* Turn "User: question\nAssistant: reply\n" into tokens, with targets only on the reply. Returns 0 if it does not fit. */
static int make_example(const Model *model, const char *question, const char *reply, Example *example)
{
    int seq_len = model->config.seq_len;
    size_t capacity = strlen(question) + strlen(reply) + 32;
    char *text = malloc(capacity);
    size_t prompt_bytes = (size_t)snprintf(text, capacity, "User: %s\nAssistant:", question);
    snprintf(text + prompt_bytes, capacity - prompt_bytes, " %s\n", reply);
    int *ids = malloc((strlen(text) + 1) * sizeof(int));
    int count = (int)tok_encode(&model->tokenizer, (const unsigned char *)text, strlen(text), ids);
    int fits = count <= seq_len + 1 && count >= 2;
    if (fits)
    {
        example->tokens = calloc((size_t)seq_len, sizeof(int));
        example->good_targets = malloc((size_t)seq_len * sizeof(int));
        for (int i = 0; i < seq_len; i++)
            example->good_targets[i] = -1;
        size_t byte = (size_t)model->tokenizer.token_length[ids[0]];
        for (int i = 0; i + 1 < count; i++)
        {
            example->tokens[i] = ids[i];
            size_t next_length = (size_t)model->tokenizer.token_length[ids[i + 1]];
            if (byte + next_length > prompt_bytes)
                example->good_targets[i] = ids[i + 1]; /* the next token belongs to the reply */
            byte += next_length;
        }
    }
    free(ids);
    free(text);
    return fits;
}

/* Read the pairs file. Returns the number of usable pairs; *pairs_out is allocated here. */
static int load_pairs(const Model *model, const char *path, Pair **pairs_out)
{
    FILE *file = fopen(path, "r");
    if (!file)
    {
        fprintf(stderr, "cannot read preference file %s\n", path);
        return 0;
    }
    char line[4096], question[4096] = "", good[4096] = "", bad[4096] = "";
    Pair *pairs = NULL;
    int count = 0, capacity = 0, skipped = 0, more = 1;
    while (more)
    {
        more = fgets(line, sizeof line, file) != NULL;
        if (more)
            line[strcspn(line, "\r\n")] = 0;
        else
            line[0] = 0;
        if (!strncmp(line, "User: ", 6))
            snprintf(question, sizeof question, "%s", line + 6);
        else if (!strncmp(line, "Good: ", 6))
            snprintf(good, sizeof good, "%s", line + 6);
        else if (!strncmp(line, "Bad: ", 5))
            snprintf(bad, sizeof bad, "%s", line + 5);
        else if (!line[0] && (question[0] || good[0] || bad[0])) /* end of a block */
        {
            Pair pair = {{NULL, NULL}, {NULL, NULL}, 0, 0};
            if (question[0] && good[0] && bad[0] && make_example(model, question, good, &pair.good) && make_example(model, question, bad, &pair.bad))
            {
                if (count == capacity)
                {
                    capacity = capacity ? 2 * capacity : 64;
                    pairs = realloc(pairs, (size_t)capacity * sizeof(Pair));
                }
                pairs[count++] = pair;
            }
            else
            {
                skipped++;
                free(pair.good.tokens);
                free(pair.good.good_targets);
            }
            question[0] = good[0] = bad[0] = 0;
        }
    }
    fclose(file);
    if (skipped)
        printf("preference: skipped %d block(s) that were incomplete or longer than the context\n", skipped);
    *pairs_out = pairs;
    return count;
}

static void free_pairs(Pair *pairs, int count)
{
    for (int i = 0; i < count; i++)
    {
        free(pairs[i].good.tokens);
        free(pairs[i].good.good_targets);
        free(pairs[i].bad.tokens);
        free(pairs[i].bad.good_targets);
    }
    free(pairs);
}

/* average log-probability per token of the reply */
static double score(Model *model, Acts *acts, const Example *example) { return -(double)forward(model, acts, example->tokens, example->good_targets); }

/* Add the gradient of one pair's loss to model->grads (scaled by `weight`) and return that loss. */
static double pair_gradient(Model *model, Acts *acts, const Pair *pair, double beta, double weight)
{
    double good = score(model, acts, &pair->good), bad = score(model, acts, &pair->bad);
    double margin = (good - pair->reference_good) - (bad - pair->reference_bad);
    double sigmoid = 1.0 / (1.0 + exp(-beta * margin)), pull = beta * (1.0 - sigmoid) * weight;
    forward(model, acts, pair->good.tokens, pair->good.good_targets);
    backward(model, acts, pair->good.tokens, pair->good.good_targets, 1, (real)pull);
    forward(model, acts, pair->bad.tokens, pair->bad.good_targets);
    backward(model, acts, pair->bad.tokens, pair->bad.good_targets, 1, (real)-pull);
    return -log(sigmoid + 1e-300);
}

static int count_preferred(Model *model, Acts *acts, const Pair *pairs, int count)
{
    int preferred = 0;
    for (int i = 0; i < count; i++)
        preferred += score(model, acts, &pairs[i].good) > score(model, acts, &pairs[i].bad);
    return preferred;
}

/* Which anchor tokens count? In dialogue text only the Assistant's replies (as with --answer-only), so that anchoring
 * does not spend effort on imitating the user. In other text, every token. */
static char *reply_mask(const Model *model, const unsigned char *text, size_t length, const int *tokens, int count)
{
    char *in_reply = calloc(length + 1, 1), *scored = malloc((size_t)count + 1);
    int found = 0, inside = 0;
    for (size_t i = 0; i < length; i++)
    {
        if (i + 10 <= length && !memcmp(text + i, "Assistant:", 10))
        {
            inside = found = 1;
            i += 9;
            continue;
        }
        if (inside && text[i] == '\n' && (i + 1 >= length || text[i + 1] == '\n' || (i + 6 <= length && !memcmp(text + i + 1, "User:", 5))))
        {
            in_reply[i] = 1;
            inside = 0;
            continue; /* the newline that ends a reply is learned too */
        }
        in_reply[i] = (char)inside;
    }
    size_t byte = 0;
    for (int t = 0; t < count; t++)
    {
        scored[t] = (char)(!found || (byte < length && in_reply[byte]));
        byte += (size_t)model->tokenizer.token_length[tokens[t]];
    }
    free(in_reply);
    return scored;
}

/* Train on the pairs in pairs_path for `steps` steps. anchor_path (may be NULL) is ordinary training text mixed in.
 * Returns 0 on success. */
int preference_train(Model *model, const char *pairs_path, const char *anchor_path, int steps, double learning_rate, double beta)
{
    if (model->lora)
    {
        printf("preference training does not work with LoRA on\n");
        return 1;
    }
    if (!model->tokenizer.token_length)
        tok_finalize(&model->tokenizer);
    Pair *pairs = NULL;
    int count = load_pairs(model, pairs_path, &pairs);
    if (!count)
    {
        printf("preference: no usable pairs in %s\n", pairs_path);
        return 1;
    }

    int seq_len = model->config.seq_len, num_layers = model->config.num_layers, batch = count < 4 ? count : 4;
    Acts acts;
    acts_alloc(&acts, &model->config, 1, seq_len, num_layers, 0, 1);

    /* the anchor text, cut into windows of seq_len tokens */
    int *anchor = NULL, anchor_count = 0;
    char *scored = NULL;
    int *anchor_tokens = malloc((size_t)seq_len * sizeof(int)), *anchor_targets = malloc((size_t)seq_len * sizeof(int));
    if (anchor_path)
    {
        FILE *file = fopen(anchor_path, "rb");
        if (file)
        {
            fseek(file, 0, SEEK_END);
            long size = ftell(file);
            fseek(file, 0, SEEK_SET);
            unsigned char *text = malloc((size_t)(size > 0 ? size : 1));
            anchor = malloc((size_t)(size > 0 ? size : 1) * sizeof(int));
            size_t read = fread(text, 1, (size_t)(size > 0 ? size : 0), file);
            anchor_count = (int)tok_encode(&model->tokenizer, text, read, anchor);
            scored = reply_mask(model, text, read, anchor, anchor_count);
            free(text);
            fclose(file);
        }
        if (anchor_count < seq_len + 2)
        {
            printf("preference: %s is missing or too short to anchor with\n", anchor_path);
            anchor_count = 0;
        }
    }

    /* the reference scores are those of the model as it is now, so they only need computing once */
    for (int i = 0; i < count; i++)
    {
        pairs[i].reference_good = score(model, &acts, &pairs[i].good);
        pairs[i].reference_bad = score(model, &acts, &pairs[i].bad);
    }
    printf("preference training: %d pairs, %d steps, lr %g, beta %g%s\n", count, steps, learning_rate, beta, anchor_count ? ", anchored with ordinary text" : "");
    printf("  before: the good reply scores higher in %d of %d pairs\n", count_preferred(model, &acts, pairs, count), count);

    memset(model->adam_mean, 0, model->param_count * sizeof(real));
    memset(model->adam_variance, 0, model->param_count * sizeof(real));
    model->adam_steps = 0;
    Range ranges[MAX_RANGES];
    int num_ranges = trainable_ranges(model, 0, num_layers, 1, ranges);
    for (int step = 0; step < steps; step++)
    {
        memset(model->grads, 0, model->param_count * sizeof(real));
        double loss = 0;
        for (int i = 0; i < batch; i++)
            loss += pair_gradient(model, &acts, &pairs[rnd32() % (uint32_t)count], beta, 1.0 / batch) / batch;
        for (int window = 0; anchor_count && window < ANCHOR_WINDOWS; window++)
        {
            int start = (int)(rnd32() % (uint32_t)(anchor_count - seq_len - 1));
            for (int i = 0; i < seq_len; i++)
            {
                anchor_tokens[i] = anchor[start + i];
                anchor_targets[i] = scored[start + i + 1] ? anchor[start + i + 1] : -1;
            }
            forward(model, &acts, anchor_tokens, anchor_targets);
            backward(model, &acts, anchor_tokens, anchor_targets, 1, (real)(1.0 / ANCHOR_WINDOWS));
        }
        adamw_step(model, ranges, num_ranges, (real)learning_rate, step + 1, 0, 1.0);
        if (step == 0 || (step + 1) % 25 == 0 || step + 1 == steps)
            printf("  step %d/%d  preference loss %.4f\n", step + 1, steps, loss);
    }
    printf("  after:  the good reply scores higher in %d of %d pairs\n", count_preferred(model, &acts, pairs, count), count);

    free(scored);
    free(anchor);
    free(anchor_tokens);
    free(anchor_targets);
    acts_free(&acts);
    free_pairs(pairs, count);
    return 0;
}

/* Self-test: the gradient built from two backward() calls must match finite differences of the pair loss. */
int preference_selftest(void)
{
    Config config = {256, 32, 16, 2, 2, 0, 0, 0}; /* 32: the byte-level example is about 23 tokens */
    Model model;
    model_init(&model, &config, 0.1);
    fill_normal(model.params, model.param_count, 0.1);
    tok_finalize(&model.tokenizer);
    Pair pair;
    if (!make_example(&model, "a", "yes", &pair.good) || !make_example(&model, "a", "no", &pair.bad))
        return 1;
    pair.reference_good = -5;
    pair.reference_bad = -6;
    Acts acts;
    acts_alloc(&acts, &config, 1, 32, 2, 0, 1);
    int failures = 0;
    double beta = 1.5;
    memset(model.grads, 0, model.param_count * sizeof(real));
    pair_gradient(&model, &acts, &pair, beta, 1.0);
    real *analytic = malloc(model.param_count * sizeof(real));
    memcpy(analytic, model.grads, model.param_count * sizeof(real));
    double epsilon = sizeof(real) == 8 ? 1e-6 : 1e-2;
    for (int check = 0; check < 30; check++)
    {
        size_t param = rnd32() % model.param_count;
        real keep = model.params[param];
        double loss[2];
        for (int side = 0; side < 2; side++)
        {
            model.params[param] = keep + (real)(side ? -epsilon : epsilon);
            double margin = (score(&model, &acts, &pair.good) - pair.reference_good) - (score(&model, &acts, &pair.bad) - pair.reference_bad);
            loss[side] = log(1.0 + exp(-beta * margin));
        }
        model.params[param] = keep;
        double numeric = (loss[0] - loss[1]) / (2 * epsilon), difference = fabs(numeric - analytic[param]);
        if (sizeof(real) == 8 ? difference / (fabs(numeric) + fabs((double)analytic[param]) + 1e-5) > 1e-4
                              : difference > FLOAT_NOISE_FLOOR + 0.05 * fabs(numeric))
            failures++;
    }
    printf("  preference gradient check: %d of 30 bad\n", failures);
    free(analytic);
    free(pair.good.tokens);
    free(pair.good.good_targets);
    free(pair.bad.tokens);
    free(pair.bad.good_targets);
    acts_free(&acts);
    model_free(&model);
    return failures != 0;
}
