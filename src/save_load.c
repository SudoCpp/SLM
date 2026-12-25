/*
 * save_load.c - Save / load model files and resize the layer count.
 * (part of the stacked GPT program; shared declarations are in sgpt.h)
 *
 * A model file is exactly the byte buffer described in model_io.c, written with no extra
 * framing. These functions are the command-line level: any I/O error prints a message and
 * exits. (The UI uses model_from_buf directly to survive errors.)
 *
 * model_resize is the building block of progressive stacking: it moves a trained model into
 * a deeper one (e.g. 2 -> 4 layers) without changing what it computes.
 */
#include "sgpt.h"
#include <sys/stat.h>

/* ------------------------------------------------------------------ save / load / generate / chat */
/* Write b to "path.tmp", then rename it over path, so a failed or interrupted write (full disk, power cut) never leaves a
 * half-written model and the previous file stays intact. Returns 0 on success, -1 on failure (the temporary file is removed). */
int write_file_atomic(const char *path, const unsigned char *buffer, size_t length)
{
    struct stat file_info;
    int exists = stat(path, &file_info) == 0;
    if (exists && !S_ISREG(file_info.st_mode)) /* a device or pipe: write straight to it, never rename over it */
    {
        FILE *device = fopen(path, "wb");
        if (!device)
            return -1;
        int good = fwrite(buffer, 1, length, device) == length;
        if (fclose(device) != 0)
            good = 0;
        return good ? 0 : -1;
    }
    char *target = exists ? realpath(path, NULL) : NULL; /* a symlink keeps pointing at the (updated) model */
    if (target)
        path = target;
    size_t tmp_size = strlen(path) + 5;
    char *tmp_path = malloc(tmp_size);
    if (!tmp_path)
    {
        free(target);
        return -1;
    }
    snprintf(tmp_path, tmp_size, "%s.tmp", path);
    FILE *file = fopen(tmp_path, "wb");
    int ok = 0;
    if (file)
    {
        ok = fwrite(buffer, 1, length, file) == length;
        if (fclose(file) != 0)
            ok = 0; /* exactly one fclose per successful fopen */
        if (ok && rename(tmp_path, path) != 0)
            ok = 0;
        if (!ok)
            remove(tmp_path);
    }
    free(tmp_path);
    free(target);
    return ok ? 0 : -1;
}
/* Write M to path (see model_io.c for the format). Exits on failure. */
void save_model(const Model *model, const char *path)
{
    size_t length;
    unsigned char *buffer = model_to_buf(model, &length);
    if (!buffer || write_file_atomic(path, buffer, length))
    {
        fprintf(stderr, "cannot save %s\n", path);
        exit(1);
    }
    free(buffer);
    printf("saved %s (%.1f MB)\n", path, model->param_count * sizeof(real) / 1e6);
}
/* Read the whole file, then rebuild M from it. Exits with a message on any problem. */
void load_model(Model *model, const char *path)
{
    FILE *file = fopen(path, "rb");
    if (!file)
    {
        perror(path);
        exit(1);
    }
    fseek(file, 0, SEEK_END);
    long file_size = ftell(file);
    fseek(file, 0, SEEK_SET);
    unsigned char *buffer = malloc(file_size > 0 ? (size_t)file_size : 1);
    char error[128];
    if (file_size <= 0 || !buffer || fread(buffer, 1, (size_t)file_size, file) != (size_t)file_size)
    {
        fprintf(stderr, "cannot read %s\n", path);
        exit(1);
    }
    fclose(file);
    if (model_from_buf(model, buffer, (size_t)file_size, error, sizeof error))
    {
        fprintf(stderr, "%s: %s\n", path, error);
        exit(1);
    }
    free(buffer);
}
/* Make room for more layers: new model with newL layers, old weights copied in,
 * new layers start as identity blocks (zero output projections). The tokenizer moves over.
 * Because identity blocks add nothing to the residual stream, the output of the resized
 * model equals the old one (see model.c). Gradients and Adam moments are NOT carried over:
 * they restart at zero for the new, larger model. Assumes newL >= M->c.L. */
void model_resize(Model *model, int new_layers)
{
    if (new_layers < model->config.num_layers || new_layers > MAX_LAYERS)
    {
        fprintf(stderr, "model_resize: invalid depth %d (current %d, max %d)\n", new_layers, model->config.num_layers, MAX_LAYERS);
        exit(1);
    }
    if (model->lora)
    {
        printf("note: LoRA adapter merged into the weights before growing\n");
        lora_merge(model);
    }
    Model resized;
    Config config = model->config;
    config.num_layers = new_layers;
    model_init(&resized, &config, 0.02);
    set_act_mode(&resized, model->activation_mode);
    resized.optimizer = model->optimizer;
    size_t embed_dim = config.embed_dim, layer_params = layer_size(&config);
    /* token_embedding, then the old layers (one memcpy each, a layer is contiguous), then the final layernorm
     * (final_norm_gain and final_norm_bias are adjacent). The new layers l >= old L keep their identity init.
     * Old layers keep their index; the new identity layers sit on top, just before lnf. */
    memcpy(resized.activation_ids, model->activation_ids, (size_t)model->config.num_layers * 4 * embed_dim); /* per-node choices stay */
    memcpy(resized.weights.token_embedding, model->weights.token_embedding, (size_t)config.vocab_size * embed_dim * sizeof(real));
    for (int layer = 0; layer < model->config.num_layers; layer++)
        memcpy(resized.weights.layers[layer].attn_norm_gain, model->weights.layers[layer].attn_norm_gain, layer_params * sizeof(real));
    memcpy(resized.weights.final_norm_gain, model->weights.final_norm_gain, 2 * embed_dim * sizeof(real));
    resized.tokenizer = model->tokenizer; /* ownership moves; clear the old pointers */
    memset(&model->tokenizer, 0, sizeof model->tokenizer);
    /* release the old model's buffers (its tokenizer already moved) and take over the new one */
    free(model->params);
    free(model->grads);
    free(model->adam_mean);
    free(model->adam_variance);
    free(model->activation_ids);
    free(model->rope_cos);
    free(model->rope_sin);
    *model = resized;
}
