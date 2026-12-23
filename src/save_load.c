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
int write_file_atomic(const char *path, const unsigned char *b, size_t len)
{
    struct stat st;
    int exists = stat(path, &st) == 0;
    if (exists && !S_ISREG(st.st_mode)) /* a device or pipe: write straight to it, never rename over it */
    {
        FILE *d = fopen(path, "wb");
        if (!d)
            return -1;
        int good = fwrite(b, 1, len, d) == len;
        if (fclose(d) != 0)
            good = 0;
        return good ? 0 : -1;
    }
    char *target = exists ? realpath(path, NULL) : NULL; /* a symlink keeps pointing at the (updated) model */
    if (target)
        path = target;
    size_t tn = strlen(path) + 5;
    char *tmp = malloc(tn);
    if (!tmp)
    {
        free(target);
        return -1;
    }
    snprintf(tmp, tn, "%s.tmp", path);
    FILE *f = fopen(tmp, "wb");
    int ok = 0;
    if (f)
    {
        ok = fwrite(b, 1, len, f) == len;
        if (fclose(f) != 0)
            ok = 0; /* exactly one fclose per successful fopen */
        if (ok && rename(tmp, path) != 0)
            ok = 0;
        if (!ok)
            remove(tmp);
    }
    free(tmp);
    free(target);
    return ok ? 0 : -1;
}
/* Write M to path (see model_io.c for the format). Exits on failure. */
void save_model(const Model *M, const char *path)
{
    size_t len;
    unsigned char *b = model_to_buf(M, &len);
    if (!b || write_file_atomic(path, b, len))
    {
        fprintf(stderr, "cannot save %s\n", path);
        exit(1);
    }
    free(b);
    printf("saved %s (%.1f MB)\n", path, M->n * sizeof(real) / 1e6);
}
/* Read the whole file, then rebuild M from it. Exits with a message on any problem. */
void load_model(Model *M, const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f)
    {
        perror(path);
        exit(1);
    }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(n > 0 ? (size_t)n : 1);
    char err[128];
    if (n <= 0 || !b || fread(b, 1, (size_t)n, f) != (size_t)n)
    {
        fprintf(stderr, "cannot read %s\n", path);
        exit(1);
    }
    fclose(f);
    if (model_from_buf(M, b, (size_t)n, err, sizeof err))
    {
        fprintf(stderr, "%s: %s\n", path, err);
        exit(1);
    }
    free(b);
}
/* Make room for more layers: new model with newL layers, old weights copied in,
 * new layers start as identity blocks (zero output projections). The tokenizer moves over.
 * Because identity blocks add nothing to the residual stream, the output of the resized
 * model equals the old one (see model.c). Gradients and Adam moments are NOT carried over:
 * they restart at zero for the new, larger model. Assumes newL >= M->c.L. */
void model_resize(Model *M, int newL)
{
    if (newL < M->c.L || newL > MAXL)
    {
        fprintf(stderr, "model_resize: invalid depth %d (current %d, max %d)\n", newL, M->c.L, MAXL);
        exit(1);
    }
    if (M->lora)
    {
        printf("note: LoRA adapter merged into the weights before growing\n");
        lora_merge(M);
    }
    Model N;
    Config c = M->c;
    c.L = newL;
    model_init(&N, &c, 0.02);
    set_act_mode(&N, M->mixed);
    N.optim = M->optim;
    size_t C = c.C, ls = layer_size(&c);
    /* wte, then the old layers (one memcpy each, a layer is contiguous), then the final layernorm
     * (lnfw and lnfb are adjacent). The new layers l >= old L keep their identity init.
     * Old layers keep their index; the new identity layers sit on top, just before lnf. */
    memcpy(N.P.wte, M->P.wte, (size_t)c.V * C * sizeof(real));
    for (int l = 0; l < M->c.L; l++)
        memcpy(N.P.l[l].ln1w, M->P.l[l].ln1w, ls * sizeof(real));
    memcpy(N.P.lnfw, M->P.lnfw, 2 * C * sizeof(real));
    N.tok = M->tok; /* ownership moves; clear the old pointers */
    memset(&M->tok, 0, sizeof M->tok);
    /* release the old model's buffers (its tokenizer already moved) and take over the new one */
    free(M->params);
    free(M->grads);
    free(M->m);
    free(M->v);
    free(M->act);
    free(M->rcos);
    free(M->rsin);
    *M = N;
}
