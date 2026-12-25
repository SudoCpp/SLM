/*
 * model_io.c - Serialize a model to / from a byte buffer.
 * (part of the stacked GPT program; shared declarations are in sgpt.h)
 *
 * A model is turned into one byte buffer, which save_load.c writes to a file and database.c
 * can compress and store. Only what is needed to rebuild the model is stored: configuration,
 * activation mode, tokenizer merges and the parameters. Gradients and Adam moments are not
 * stored (training state restarts at load), and the RoPE tables / token strings / hash
 * table are recomputed on load.
 *
 * BUFFER FORMAT (native byte order, so files are not portable between machines of different
 * endianness; real may be float or double, recorded in the header)
 *   offset 0    8 bytes   magic "SGPT3" padded with zeros
 *   offset 8    11 ints   header h[0..10]:
 *                           0 V       vocabulary size (256 + merges, or more if not yet trained)
 *                           1 T       context length
 *                           2 C       width
 *                           3 NH      attention heads
 *                           4 L       number of layers
 *                           5 sizeof(real)   4 or 8; must match this build
 *                           6 flags   bit 0: mixed activations; bit 1: optimizer is Muon (older files: 0 = AdamW)
 *                           7 win     sparse attention window (0 = dense)
 *                           8 stride  sparse attention stride
 *                           9 sink    number of attention sink tokens
 *                          10 nm      number of BPE merges
 *   then        2*nm ints  merge list: (a, b) for merge 0, merge 1, ...
 *   then        n reals    all parameters, in layout() order (see model.c)
 * The header size is therefore variable (depends on nm) and the data size is fully
 * determined by the config, which lets us validate the total length exactly.
 */
#include "sgpt.h"

/* ------------------------------------------------------------------ model <-> bytes */
#define HEADER_INTS 11 /* number of ints in the fixed header */
/* Header size in bytes = magic (8) + fixed ints + merge list. Parameters start right after. */
size_t model_hdr_bytes(const Model *model)
{
    return 8 + HEADER_INTS * sizeof(int) + 2 * (size_t)model->tokenizer.num_merges * sizeof(int);
}
/* Free every buffer the model owns (including the tokenizer) and zero the struct. */
void model_free(Model *model)
{
    lora_free(model);
    free(model->params);
    free(model->grads);
    free(model->adam_mean);
    free(model->adam_variance);
    free(model->activation_ids);
    free(model->rope_cos);
    free(model->rope_sin);
    tok_free(&model->tokenizer);
    memset(model, 0, sizeof *model);
}
/* Serialize M into a freshly malloc'ed buffer (caller frees); *len gets its size. */
unsigned char *model_to_buf(const Model *model, size_t *length)
{
    size_t param_bytes = model->param_count * sizeof(real), header_bytes = model_hdr_bytes(model);
    /* per-node models append one activation id byte per node after the weights */
    size_t act_bytes = model->activation_mode == ACT_MODE_PER_NODE ? (size_t)model->config.num_layers * 4 * model->config.embed_dim : 0;
    unsigned char *buffer = malloc(header_bytes + param_bytes + act_bytes);
    if (!buffer)
        return NULL;
    int header[HEADER_INTS] = {model->config.vocab_size, model->config.seq_len, model->config.embed_dim, model->config.num_heads, model->config.num_layers, (int)sizeof(real), (model->activation_mode == ACT_MODE_MIXED) | model->optimizer << 1 | (model->activation_mode == ACT_MODE_PER_NODE) << 2,
                               model->config.window, model->config.stride, model->config.sink_count, model->tokenizer.num_merges};
    memcpy(buffer, "SGPT3\0\0\0", 8);
    memcpy(buffer + 8, header, sizeof header);
    for (int merge = 0; merge < model->tokenizer.num_merges; merge++)
    {
        int pair[2] = {model->tokenizer.merge_left[merge], model->tokenizer.merge_right[merge]};
        memcpy(buffer + 8 + sizeof header + (size_t)merge * sizeof pair, pair, sizeof pair);
    }
    memcpy(buffer + header_bytes, model->params, param_bytes);
    memcpy(buffer + header_bytes + param_bytes, model->activation_ids, act_bytes);
    *length = header_bytes + param_bytes + act_bytes;
    return buffer;
}
/* Size of the header of a model buffer, or 0 if it is not a valid SGPT3 buffer. Checks the
 * magic and that the declared merge list fits inside the buffer, before anything is trusted. */
size_t buf_hdr_bytes(const unsigned char *buffer, size_t length)
{
    size_t fixed = 8 + HEADER_INTS * sizeof(int);
    if (length < fixed || memcmp(buffer, "SGPT3", 5))
        return 0;
    int num_merges;
    memcpy(&num_merges, buffer + 8 + (HEADER_INTS - 1) * sizeof(int), sizeof num_merges);
    if (num_merges < 0 || num_merges > MAX_VOCAB)
        return 0;
    size_t header_bytes = fixed + 2 * (size_t)num_merges * sizeof(int);
    return header_bytes <= length ? header_bytes : 0;
}
/* Rebuild a model from a buffer. Returns 0 on success; on failure writes a message to err
 * and returns -1 (never exits, so the UI can show it). The buffer comes from outside, so every
 * field is validated before it is used for an allocation or an index: a corrupt file must
 * produce an error, not a crash. M is only touched when everything is valid. */
int model_from_buf(Model *model, const unsigned char *buffer, size_t length, char *error, size_t error_size)
{
    if (length >= 5 && (!memcmp(buffer, "SGPT1", 5) || !memcmp(buffer, "SGPT2", 5)))
    {
        snprintf(error, error_size, "saved by an older version (byte-level, learned positions); it cannot be loaded, please retrain");
        return -1;
    }
    size_t header_bytes = buf_hdr_bytes(buffer, length);
    if (!header_bytes)
    {
        snprintf(error, error_size, "not a model from this program, or truncated");
        return -1;
    }
    int header[HEADER_INTS];
    memcpy(header, buffer + 8, sizeof header);
    if (header[5] != (int)sizeof(real))
    {
        snprintf(error, error_size, "saved with a different float size");
        return -1;
    }
    /* sanity limits; head size must be even because RoPE rotates pairs of values */
    Config config = {header[0], header[1], header[2], header[3], header[4], header[7], header[8], header[9]};
    int num_merges = header[10];
    if (config.vocab_size < 256 || config.vocab_size > MAX_VOCAB || config.seq_len < 2 || config.seq_len > MAX_SEQ_LEN || config.embed_dim < 1 || config.embed_dim > 4096 || config.num_heads < 1 || config.embed_dim % config.num_heads || (config.embed_dim / config.num_heads) % 2 ||
        config.num_layers < 1 || config.num_layers > MAX_LAYERS || config.window < 0 || config.stride < 0 || config.sink_count < 0 || num_merges > config.vocab_size - 256)
    {
        snprintf(error, error_size, "model header is invalid");
        return -1;
    }
    Ptrs ptrs;
    size_t param_count = layout(&ptrs, &config, NULL); /* expected parameter count for this config */
    int per_node = header[6] >> 2 & 1;
    size_t act_bytes = per_node ? (size_t)config.num_layers * 4 * config.embed_dim : 0;
    int bad_activation = 0;
    if (length == header_bytes + param_count * sizeof(real) + act_bytes)
        for (size_t i = length - act_bytes; i < length; i++)
            bad_activation |= buffer[i] >= NUM_ACTIVATIONS;
    if (length != header_bytes + param_count * sizeof(real) + act_bytes || bad_activation)
    {
        snprintf(error, error_size, "model data has the wrong size");
        return -1;
    }
    Tokenizer tokenizer;
    memset(&tokenizer, 0, sizeof tokenizer);
    tokenizer.num_merges = num_merges;
    if (num_merges)
    {
        tokenizer.merge_left = malloc((size_t)num_merges * sizeof(int));
        tokenizer.merge_right = malloc((size_t)num_merges * sizeof(int));
        for (int merge = 0; merge < num_merges; merge++)
        {
            int pair[2];
            memcpy(pair, buffer + 8 + sizeof header + (size_t)merge * sizeof pair, sizeof pair);
            tokenizer.merge_left[merge] = pair[0];
            tokenizer.merge_right[merge] = pair[1];
        }
    }
    if (tok_finalize(&tokenizer))
    {
        free(tokenizer.merge_left);
        free(tokenizer.merge_right);
        snprintf(error, error_size, "the stored tokenizer is invalid");
        return -1;
    }
    /* the init values are random but are overwritten right away; model_init also sets up RoPE */
    model_init(model, &config, 0.02);
    set_act_mode(model, header[6] & 1);
    model->optimizer = header[6] >> 1 & 1;
    memcpy(model->params, buffer + header_bytes, param_count * sizeof(real));
    if (per_node)
    {
        model->activation_mode = ACT_MODE_PER_NODE;
        memcpy(model->activation_ids, buffer + header_bytes + param_count * sizeof(real), act_bytes);
    }
    model->tokenizer = tokenizer;
    return 0;
}
