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
unsigned char *text_bytes;
size_t text_length;
int *token_ids;
size_t token_count;
size_t val_token_count;     /* tokens [token_count - val_token_count, token_count) are held out for validation (never trained on) */
unsigned char *answer_mask; /* per token: 1 = inside an assistant reply; used when train_options.mask_answers is set */
/* ---- CURRICULUM (coarse to fine) ----
 * The text can be given as several TIERS, ordered from simple/coarse to detailed/fine (--curriculum a.txt,b.txt,c.txt, /curriculum).
 * They are stored one after another in raw/data; tier k covers tokens [tier_start[k], tier_start[k+1]). Early in a run get_batch()
 * samples only from the first tier; later tiers are unlocked one by one (data_set_progress) and EARLIER TIERS KEEP BEING SAMPLED,
 * so simple material is rehearsed while the detail is added. Why: a child learns "a cow is an animal" before "a cow has four
 * stomachs"; a small model that first sees only short, regular text fits its basic structure quickly, and the later, harder
 * text builds on it instead of competing with it. */
#define MAX_TIERS 8
int tier_count; /* 0 or 1 = no curriculum */
static size_t tier_byte[MAX_TIERS + 1], tier_start[MAX_TIERS + 1];
static double progress; /* where we are in the run, 0..1 (set by train_steps) */
/* Replace the training text. The old token stream is dropped because it no longer matches. */
void raw_set(unsigned char *buffer, size_t length)
{ /* takes ownership of b; drops stale tokens */
    free(text_bytes);
    free(token_ids);
    token_ids = NULL;
    token_count = 0;
    text_bytes = buffer;
    text_length = length;
    tier_count = 0;
}
/* Load several files as curriculum tiers, coarse first. Returns 0, or -1 if a file cannot be read (nothing changed). */
int data_load_tiers(char **paths, int num_files)
{
    if (num_files < 1 || num_files > MAX_TIERS)
        return -1;
    unsigned char *joined = NULL;
    size_t length = 0, starts[MAX_TIERS + 1];
    for (int file_num = 0; file_num < num_files; file_num++)
    {
        FILE *file = fopen(paths[file_num], "rb");
        if (!file)
        {
            free(joined);
            return -1;
        }
        fseek(file, 0, SEEK_END);
        long size = ftell(file);
        fseek(file, 0, SEEK_SET);
        if (size <= 0)
        {
            fclose(file);
            free(joined);
            return -1;
        }
        joined = realloc(joined, length + (size_t)size + 3);
        starts[file_num] = length;
        if (fread(joined + length, 1, (size_t)size, file) != (size_t)size)
        {
            fclose(file);
            free(joined);
            return -1;
        }
        fclose(file);
        length += (size_t)size;
        if (joined[length - 1] != '\n')
            joined[length++] = '\n';
        joined[length++] = '\n'; /* a blank line between tiers = a conversation boundary */
    }
    raw_set(joined, length);
    tier_count = num_files;
    for (int file_num = 0; file_num < num_files; file_num++)
        tier_byte[file_num] = starts[file_num];
    tier_byte[num_files] = length;
    printf("curriculum: %d tiers, coarse to fine:", num_files);
    for (int file_num = 0; file_num < num_files; file_num++)
        printf(" %s (%zu KB)", paths[file_num], (tier_byte[file_num + 1] - tier_byte[file_num]) / 1024);
    printf("\n");
    return 0;
}
void data_set_progress(double fraction) { progress = fraction < 0 ? 0 : fraction > 1 ? 1
                                                                                     : fraction; }
/* Tier k is unlocked at progress k/K * ramp (default ramp 0.6: with 3 tiers they open at 0%, 20% and 40% of the run, and the last
 * 60% sees everything). Returns how many tiers are open now. */
int data_tiers_open(void)
{
    if (tier_count < 2)
        return tier_count;
    double ramp = train_options.curr_ramp > 0 ? train_options.curr_ramp : 0.6;
    int open = 1;
    for (int tier = 1; tier < tier_count; tier++)
        if (progress >= ramp * tier / tier_count)
            open = tier + 1;
    return open;
}
/* Tiny fake corpus of simple "subject verb object." sentences, for demos and tests without a
 * data file. Highly repetitive, so a small model can nearly solve it. n = approx. bytes
 * (+128 slack in the buffer covers the last sentence, at most ~60 bytes). */
void make_synthetic(size_t wanted)
{
    const char *subjects[] = {"the cat", "a dog", "the bird", "a fox", "my friend", "the old man"};
    const char *verbs[] = {"sat on", "ran to", "looked at", "jumped on", "walked past", "slept near"};
    const char *endings[] = {"the mat.", "a tree.", "the sun.", "a hill.", "the river.", "an old house."};
    unsigned char *buffer = malloc(wanted + 128);
    size_t length = 0;
    while (length < wanted)
        length += (size_t)sprintf((char *)buffer + length, "%s %s %s ", subjects[rnd32() % 6], verbs[rnd32() % 6], endings[rnd32() % 6]);
    raw_set(buffer, length);
}
/* Read a whole file into raw. Does not exit on failure, so callers (e.g. the UI) can recover. */
int try_load_file(const char *path)
{ /* 0 = ok, -1 = failed (nothing changed) */
    struct stat st;
    if (stat(path, &st) == 0 && S_ISDIR(st.st_mode)) /* a folder: convert every document in it (doc2txt.c) */
    {
        size_t length;
        unsigned char *buffer = corpus_from_dir(path, &length);
        if (!buffer)
            return -1;
        raw_set(buffer, length);
        return 0;
    }
    FILE *file = fopen(path, "rb");
    if (!file)
        return -1;
    fseek(file, 0, SEEK_END);
    long length = ftell(file);
    fseek(file, 0, SEEK_SET);
    if (length <= 0)
    {
        fclose(file);
        return -1;
    }
    unsigned char *buffer = malloc((size_t)length);
    if (fread(buffer, 1, (size_t)length, file) != (size_t)length)
    {
        fclose(file);
        free(buffer);
        return -1;
    }
    fclose(file);
    raw_set(buffer, (size_t)length);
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
/* raw -> data. A token covers >= 1 byte, so text_length ints always suffice for the output.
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
    free(answer_mask);
    answer_mask = NULL;
    unsigned char *byte_mask = calloc(text_length + 1, 1);
    size_t replies = 0;
    for (size_t i = 0; i + 10 <= text_length; i++)
    {
        if (memcmp(text_bytes + i, "Assistant:", 10))
            continue;
        size_t reply_start = i + 10, reply_end = reply_start;
        /* END MARKER: if "<end>" appears before the next user turn, the reply runs up to it, blank lines included */
        int has_marker = 0; /* search by position: text_bytes is not NUL-terminated */
        for (size_t at = reply_start; at + 5 <= text_length; at++)
        {
            if (!memcmp(text_bytes + at, "<end>", 5))
            {
                has_marker = 1;
                reply_end = at + 5;
                break;
            }
            if (at + 6 <= text_length && !memcmp(text_bytes + at, "\nUser:", 6))
                break;
        }
        /* a reply may have several lines (code, lists). It ends at the last line before a blank line or the next label. */
        while (!has_marker && reply_end < text_length)
        {
            if (text_bytes[reply_end] == '\n')
            {
                const unsigned char *next = (const unsigned char *)text_bytes + reply_end + 1;
                size_t left = text_length - reply_end - 1;
                if (!left || next[0] == '\n' || (left >= 5 && !memcmp(next, "User:", 5)) || (left >= 10 && !memcmp(next, "Assistant:", 10)) ||
                    (left >= 6 && !memcmp(next, "Facts:", 6)))
                    break;
            }
            reply_end++;
        }
        if (reply_end < text_length)
        {
            reply_end++;
            if (reply_end < text_length && text_bytes[reply_end] == '\n')
                reply_end++; /* blank line: the conversation ends here */
            else if (reply_end + 5 <= text_length && !memcmp(text_bytes + reply_end, "User:", 5))
                reply_end += 5; /* the next turn's label */
        }
        memset(byte_mask + reply_start, 1, reply_end - reply_start);
        replies++;
        i = reply_end - 1;
    }
    if (!replies)
    {
        printf("answer-only loss: no \"Assistant:\" found in this text, training on everything\n");
        free(byte_mask);
        return;
    }
    answer_mask = malloc(token_count + 1);
    size_t pos = 0, num_on = 0;
    for (size_t token_num = 0; token_num < token_count; token_num++)
    {
        answer_mask[token_num] = pos < text_length ? byte_mask[pos] : 0;
        num_on += answer_mask[token_num];
        pos += (size_t)tk->token_length[token_ids[token_num]];
    }
    printf("answer-only loss: %zu replies, %.1f%% of the tokens are trained on\n", replies, token_count ? 100.0 * (double)num_on / (double)token_count : 0.0);
    free(byte_mask);
}

void tokenize_data(const Tokenizer *tk)
{
    free(token_ids);
    token_ids = malloc((text_length ? text_length : 1) * sizeof(int));
    token_count = tok_encode(tk, text_bytes, text_length, token_ids);
    printf("tokenized %zu bytes into %zu tokens (%.2f bytes/token)\n", text_length, token_count, token_count ? (double)text_length / (double)token_count : 0.0);
    free(answer_mask);
    answer_mask = NULL;
    if (tier_count > 1) /* byte offsets of the tiers -> token offsets (a token covers slen[] bytes) */
    {
        size_t pos = 0, tier = 0;
        int num_tokens = 0;
        for (; tier < token_count && num_tokens < tier_count; tier++)
        {
            while (num_tokens < tier_count && pos >= tier_byte[num_tokens])
                tier_start[num_tokens++] = tier;
            pos += (size_t)tk->token_length[token_ids[tier]];
        }
        while (num_tokens <= tier_count)
            tier_start[num_tokens++] = token_count;
        tier_start[tier_count] = token_count;
        printf("curriculum tiers in tokens:");
        for (int tier = 0; tier < tier_count; tier++)
            printf(" %zu", tier_start[tier + 1] - tier_start[tier]);
        printf("\n");
    }
    if (train_options.mask_answers)
        build_answer_mask(tk);
}

/* Hold out the last train_options.val_frac of the tokens for validation (needs enough tokens for a few windows;
 * otherwise there is no validation set). Called at the start of every training run. */
void data_split(int seq_len)
{
    val_token_count = 0;
    if (train_options.val_frac <= 0 || train_options.val_batches <= 0)
        return;
    size_t wanted = (size_t)(train_options.val_frac * (double)token_count), minimum = 4 * ((size_t)seq_len + 1);
    if (wanted >= minimum && token_count - wanted > minimum)
        val_token_count = wanted;
}

/* Validation batch number j: windows spread evenly over the held-out tokens, the same ones every time,
 * so the validation loss at different steps is comparable. */
void get_val_batch(int *inputs, int *targets, int batch_size, int seq_len, int batch_num)
{
    size_t base = token_count - val_token_count, span = val_token_count - (size_t)seq_len - 1, num_windows = (size_t)train_options.val_batches * (size_t)batch_size;
    size_t stride = span / num_windows;
    if (!stride)
        stride = 1;
    for (int row = 0; row < batch_size; row++)
    {
        size_t start = base + (((size_t)batch_num * (size_t)batch_size + (size_t)row) * stride) % span;
        for (int position = 0; position < seq_len; position++)
        {
            inputs[row * seq_len + position] = token_ids[start + position];
            targets[row * seq_len + position] = token_ids[start + position + 1];
            if (train_options.mask_answers && answer_mask && !answer_mask[start + position + 1])
                targets[row * seq_len + position] = -1;
        }
    }
}
/* A model with a vocabulary above 256 but no merges yet learns its BPE merges from the first text it sees. */
int ensure_tokenizer(Model *model)
{
    if (model->config.vocab_size <= 256 || model->tokenizer.num_merges > 0 || !text_length)
        return 0;
    tok_train(&model->tokenizer, text_bytes, text_length, model->config.vocab_size - 256, 1);
    return model->tokenizer.num_merges > 0;
}
/* Fill x and y (each B*T ints) with B random windows; y is x shifted by one token (see the
 * header). Offsets are uniform in [0, token_count-T-2], so o+T+1 <= token_count-1 stays in range. Requires
 * token_count > T+1 (a smaller text would make the modulus 0 or wrap around). Sampling with
 * replacement and overlapping windows is fine: it is cheap and unbiased. */
void get_batch(int *inputs, int *targets, int batch_size, int seq_len)
{
    /* curriculum: which tiers may be sampled now; the newest open tier counts double. A tier too short for a window is skipped. */
    size_t tier_begin[MAX_TIERS], tier_span[MAX_TIERS];
    int tier_weight[MAX_TIERS], num_open = 0, weight_total = 0;
    if (tier_count > 1)
    {
        int open = data_tiers_open();
        for (int tier = 0; tier < open; tier++)
        {
            size_t begin = tier_start[tier], end = tier_start[tier + 1];
            if (tier == tier_count - 1 && end > token_count - val_token_count)
                end = token_count - val_token_count; /* never the validation tail */
            if (end < begin + (size_t)seq_len + 2)
                continue;
            tier_begin[num_open] = begin;
            tier_span[num_open] = end - begin - (size_t)seq_len - 1;
            tier_weight[num_open] = (tier == open - 1) ? 2 : 1;
            weight_total += tier_weight[num_open];
            num_open++;
        }
    }
    for (int row = 0; row < batch_size; row++)
    {
        size_t start = rnd32() % (token_count - val_token_count - seq_len - 1); /* training windows never reach into the validation tail */
        if (num_open)
        {
            int pick = (int)(rnd32() % (unsigned)weight_total), tier = 0;
            while (pick >= tier_weight[tier])
                pick -= tier_weight[tier++];
            start = tier_begin[tier] + rnd32() % tier_span[tier];
        }
        for (int position = 0; position < seq_len; position++)
        {
            inputs[row * seq_len + position] = token_ids[start + position];
            targets[row * seq_len + position] = token_ids[start + position + 1];
            if (train_options.mask_answers && answer_mask && !answer_mask[start + position + 1])
                targets[row * seq_len + position] = -1; /* not part of a reply: no loss here */
        }
    }
}
