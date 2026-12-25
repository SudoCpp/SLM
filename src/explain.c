/* ------------------------------------------------------------------ SHOW YOUR WORK (--explain TEXT, /explain TEXT)
 * Runs the model once over a piece of text and prints what happens inside:
 *   1. how the text is cut into tokens,
 *   2. which earlier tokens the last token pays attention to, layer by layer,
 *   3. what the model would guess if it stopped after each layer,
 *   4. the most likely next tokens at the end.
 * It only reads the model; nothing is changed or trained. */
#include "sgpt.h"

#define SHOW_TOP 5 /* how many entries each list shows */

/* Print one token in quotes, with spaces kept and unprintable bytes shown as escapes. */
static void print_token(const Model *model, int token)
{
    putchar('\'');
    for (int i = 0; i < model->tokenizer.token_length[token]; i++)
    {
        unsigned char byte = model->tokenizer.token_bytes[token][i];
        if (byte == '\n')
            printf("\\n");
        else if (byte == '\t')
            printf("\\t");
        else if (byte >= 32 && byte < 127)
            putchar(byte);
        else
            printf("\\x%02x", byte);
    }
    putchar('\'');
}

/* Indices of the `wanted` largest values, biggest first. Returns how many were written. */
static int largest(const double *values, int count, int *best, int wanted)
{
    int found = 0;
    for (int i = 0; i < count; i++)
    {
        int slot = found < wanted ? found : wanted;
        while (slot > 0 && values[best[slot - 1]] < values[i])
        {
            if (slot < wanted)
                best[slot] = best[slot - 1];
            slot--;
        }
        if (slot < wanted)
        {
            best[slot] = i;
            if (found < wanted)
                found++;
        }
    }
    return found;
}

/* softmax with temperature over `count` scores */
static void to_probabilities(const real *scores, int count, double temperature, double *probabilities)
{
    double highest = scores[0], total = 0;
    for (int i = 1; i < count; i++)
        if (scores[i] > highest)
            highest = scores[i];
    for (int i = 0; i < count; i++)
    {
        probabilities[i] = exp((scores[i] - highest) / temperature);
        total += probabilities[i];
    }
    for (int i = 0; i < count; i++)
        probabilities[i] /= total;
}

void explain_text(Model *model, const char *text, double temperature)
{
    if (!model->tokenizer.token_length)
        tok_finalize(&model->tokenizer);
    const Config *config = &model->config;
    int embed_dim = config->embed_dim, num_layers = config->num_layers, num_heads = config->num_heads;
    int num_valid = 256 + model->tokenizer.num_merges;
    if (num_valid > config->vocab_size)
        num_valid = config->vocab_size;
    size_t text_length = strlen(text);
    if (!text_length)
    {
        printf("explain: give some text\n");
        return;
    }
    int *tokens = malloc((text_length + 1) * sizeof(int));
    int num_tokens = (int)tok_encode(&model->tokenizer, (const unsigned char *)text, text_length, tokens);
    int first = num_tokens > config->seq_len ? num_tokens - config->seq_len : 0, length = num_tokens - first, last = length - 1;
    const int *window = tokens + first;

    printf("\n1. TOKENS (%zu characters became %d tokens%s)\n", text_length, num_tokens, first ? "; only the newest fit in the context" : "");
    for (int i = 0; i < length; i++)
    {
        printf("   %3d  id %-5d ", i, window[i]);
        print_token(model, window[i]);
        printf("\n");
    }

    Acts acts;
    acts_alloc(&acts, config, 1, length, num_layers, 0, 0); /* every layer keeps its own values */
    forward(model, &acts, window, NULL);
    double *probabilities = malloc((size_t)num_valid * sizeof(double)), *weights = malloc((size_t)length * sizeof(double));
    int *key_indices = malloc((size_t)config->seq_len * sizeof(int));
    int best[SHOW_TOP];

    printf("\n2. ATTENTION: what the last token (");
    print_token(model, window[last]);
    printf(") looks at, averaged over %d heads\n", num_heads);
    int num_keys = sparse_keys(last, config->window, config->stride, config->sink_count, key_indices);
    for (int layer = 0; layer < num_layers; layer++)
    {
        for (int i = 0; i < length; i++)
            weights[i] = 0;
        for (int head = 0; head < num_heads; head++)
        {
            const real *head_probs = acts.layer[layer]->attn_probs + ((size_t)head * length + last) * acts.max_keys;
            for (int key_num = 0; key_num < num_keys; key_num++)
                weights[key_indices[key_num]] += head_probs[key_num] / num_heads;
        }
        int found = largest(weights, length, best, SHOW_TOP);
        printf("   layer %-2d", layer + 1);
        for (int i = 0; i < found && weights[best[i]] > 0; i++)
        {
            printf("  ");
            print_token(model, window[best[i]]);
            printf("@%d %.0f%%", best[i], 100 * weights[best[i]]);
        }
        printf("\n");
    }

    printf("\n3. GUESS AFTER EACH LAYER (as if the model ended there)\n");
    real *normed = malloc((size_t)embed_dim * sizeof(real)), *scores = malloc((size_t)config->vocab_size * sizeof(real)), mean, inv_std;
    for (int layer = 0; layer < num_layers; layer++)
    {
        layernorm_forward(normed, &mean, &inv_std, acts.layer[layer]->block_out + (size_t)last * embed_dim,
                          model->weights.final_norm_gain, model->weights.final_norm_bias, 1, embed_dim);
        matmul_forward(scores, normed, model->weights.token_embedding, NULL, 1, embed_dim, config->vocab_size);
        to_probabilities(scores, num_valid, 1.0, probabilities);
        int found = largest(probabilities, num_valid, best, 3);
        printf("   layer %-2d", layer + 1);
        for (int i = 0; i < found; i++)
        {
            printf("  ");
            print_token(model, best[i]);
            printf(" %.1f%%", 100 * probabilities[best[i]]);
        }
        printf("\n");
    }

    const real *final_scores = acts.logits + (size_t)last * config->vocab_size;
    to_probabilities(final_scores, num_valid, 1.0, probabilities);
    int found = largest(probabilities, num_valid, best, SHOW_TOP);
    double *at_temperature = malloc((size_t)num_valid * sizeof(double));
    if (temperature > 0)
        to_probabilities(final_scores, num_valid, temperature, at_temperature);
    printf("\n4. NEXT TOKEN\n   %-18s %8s %12s", "token", "score", "probability");
    if (temperature > 0)
        printf("   at temp %.2g", temperature);
    printf("\n");
    for (int i = 0; i < found; i++)
    {
        printf("   ");
        print_token(model, best[i]);
        int padding = 16 - model->tokenizer.token_length[best[i]];
        printf("%*s", padding > 1 ? padding : 1, "");
        printf(" %8.2f %11.1f%%", (double)final_scores[best[i]], 100 * probabilities[best[i]]);
        if (temperature > 0)
            printf("   %9.1f%%", 100 * at_temperature[best[i]]);
        printf("\n");
    }
    free(at_temperature);
    free(normed);
    free(scores);
    free(key_indices);
    free(weights);
    free(probabilities);
    free(tokens);
    acts_free(&acts);
}

/* ------------------------------------------------------------------ the same information as data (--explain-json) */
#define JSON_MAX_TOKENS 64 /* a bigger attention picture is unreadable, so only the newest tokens are saved */

static void json_token(FILE *file, const Model *model, int token)
{
    fputc('"', file);
    for (int i = 0; i < model->tokenizer.token_length[token]; i++)
    {
        unsigned char byte = model->tokenizer.token_bytes[token][i];
        if (byte == '"' || byte == '\\')
            fprintf(file, "\\%c", byte);
        else if (byte == '\n')
            fputs("\\\\n", file); /* show the two characters \n */
        else if (byte >= 32 && byte < 127)
            fputc(byte, file);
        else
            fprintf(file, "\\\\x%02x", byte);
    }
    fputc('"', file);
}

/* The `wanted` likeliest tokens as [[token, score, probability], ...] */
static void json_top(FILE *file, const Model *model, const real *scores, int num_valid, int wanted, double *probabilities)
{
    int best[10];
    to_probabilities(scores, num_valid, 1.0, probabilities);
    int found = largest(probabilities, num_valid, best, wanted > 10 ? 10 : wanted);
    fputc('[', file);
    for (int i = 0; i < found; i++)
    {
        fprintf(file, "%s[", i ? "," : "");
        json_token(file, model, best[i]);
        fprintf(file, ",%.4f,%.6f]", (double)scores[best[i]], probabilities[best[i]]);
    }
    fputc(']', file);
}

/* Write tokens, every layer's and head's attention, per-layer guesses and next-token odds to a JSON file.
 * tools/learn_report.py draws it. Returns 0 on success. */
int explain_write_json(Model *model, const char *text, const char *path)
{
    if (!model->tokenizer.token_length)
        tok_finalize(&model->tokenizer);
    const Config *config = &model->config;
    int embed_dim = config->embed_dim, num_layers = config->num_layers, num_heads = config->num_heads;
    int num_valid = 256 + model->tokenizer.num_merges;
    if (num_valid > config->vocab_size)
        num_valid = config->vocab_size;
    size_t text_length = strlen(text);
    if (!text_length)
    {
        printf("explain: give some text\n");
        return 1;
    }
    FILE *file = fopen(path, "w");
    if (!file)
    {
        printf("cannot write %s\n", path);
        return 1;
    }

    int *tokens = malloc((text_length + 1) * sizeof(int));
    int num_tokens = (int)tok_encode(&model->tokenizer, (const unsigned char *)text, text_length, tokens);
    int limit = config->seq_len < JSON_MAX_TOKENS ? config->seq_len : JSON_MAX_TOKENS;
    int length = num_tokens > limit ? limit : num_tokens, last = length - 1;
    const int *window = tokens + num_tokens - length;

    Acts acts;
    acts_alloc(&acts, config, 1, length, num_layers, 0, 0);
    forward(model, &acts, window, NULL);
    double *probabilities = malloc((size_t)num_valid * sizeof(double)), *picture = malloc((size_t)length * length * sizeof(double));
    int *key_indices = malloc((size_t)config->seq_len * sizeof(int));

    fprintf(file, "{\"tokens\":[");
    for (int i = 0; i < length; i++)
    {
        if (i)
            fputc(',', file);
        json_token(file, model, window[i]);
    }
    fprintf(file, "],\n\"attention\":["); /* [layer][head][row][column] */
    for (int layer = 0; layer < num_layers; layer++)
    {
        fprintf(file, "%s[", layer ? ",\n" : "");
        for (int head = 0; head < num_heads; head++)
        {
            for (int i = 0; i < length * length; i++)
                picture[i] = 0;
            for (int position = 0; position < length; position++)
            {
                int num_keys = sparse_keys(position, config->window, config->stride, config->sink_count, key_indices);
                const real *probs = acts.layer[layer]->attn_probs + ((size_t)head * length + position) * acts.max_keys;
                for (int key_num = 0; key_num < num_keys; key_num++)
                    picture[position * length + key_indices[key_num]] = probs[key_num];
            }
            fprintf(file, "%s[", head ? "," : "");
            for (int row = 0; row < length; row++)
            {
                fprintf(file, "%s[", row ? "," : "");
                for (int column = 0; column < length; column++)
                    fprintf(file, "%s%.3g", column ? "," : "", picture[row * length + column]);
                fputc(']', file);
            }
            fputc(']', file);
        }
        fputc(']', file);
    }
    fprintf(file, "],\n\"layers\":[");
    real *normed = malloc((size_t)embed_dim * sizeof(real)), *scores = malloc((size_t)config->vocab_size * sizeof(real)), mean, inv_std;
    for (int layer = 0; layer < num_layers; layer++)
    {
        layernorm_forward(normed, &mean, &inv_std, acts.layer[layer]->block_out + (size_t)last * embed_dim,
                          model->weights.final_norm_gain, model->weights.final_norm_bias, 1, embed_dim);
        matmul_forward(scores, normed, model->weights.token_embedding, NULL, 1, embed_dim, config->vocab_size);
        if (layer)
            fputc(',', file);
        json_top(file, model, scores, num_valid, 3, probabilities);
    }
    fprintf(file, "],\n\"next\":");
    json_top(file, model, acts.logits + (size_t)last * config->vocab_size, num_valid, 10, probabilities);
    fprintf(file, "}\n");

    free(normed);
    free(scores);
    free(key_indices);
    free(picture);
    free(probabilities);
    free(tokens);
    acts_free(&acts);
    if (fclose(file))
    {
        printf("cannot write %s\n", path);
        return 1;
    }
    printf("wrote %s (%d tokens). Make the page with: python3 tools/learn_report.py --explain %s\n", path, length, path);
    return 0;
}
