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
#define NHDR 11 /* number of ints in the fixed header */
/* Header size in bytes = magic (8) + fixed ints + merge list. Parameters start right after. */
size_t model_hdr_bytes(const Model *M)
{
    return 8 + NHDR * sizeof(int) + 2 * (size_t)M->tok.nm * sizeof(int);
}
/* Free every buffer the model owns (including the tokenizer) and zero the struct. */
void model_free(Model *M)
{
    lora_free(M);
    free(M->params);
    free(M->grads);
    free(M->m);
    free(M->v);
    free(M->act);
    free(M->rcos);
    free(M->rsin);
    tok_free(&M->tok);
    memset(M, 0, sizeof *M);
}
/* Serialize M into a freshly malloc'ed buffer (caller frees); *len gets its size. */
unsigned char *model_to_buf(const Model *M, size_t *len)
{
    size_t pb = M->n * sizeof(real), hb = model_hdr_bytes(M);
    unsigned char *b = malloc(hb + pb);
    if (!b)
        return NULL;
    int h[NHDR] = {M->c.V, M->c.T, M->c.C, M->c.NH, M->c.L, (int)sizeof(real), M->mixed | M->optim << 1,
                   M->c.win, M->c.stride, M->c.sink, M->tok.nm};
    memcpy(b, "SGPT3\0\0\0", 8);
    memcpy(b + 8, h, sizeof h);
    for (int m = 0; m < M->tok.nm; m++)
    {
        int ab[2] = {M->tok.ma[m], M->tok.mb[m]};
        memcpy(b + 8 + sizeof h + (size_t)m * sizeof ab, ab, sizeof ab);
    }
    memcpy(b + hb, M->params, pb);
    *len = hb + pb;
    return b;
}
/* Size of the header of a model buffer, or 0 if it is not a valid SGPT3 buffer. Checks the
 * magic and that the declared merge list fits inside the buffer, before anything is trusted. */
size_t buf_hdr_bytes(const unsigned char *b, size_t len)
{
    size_t fixed = 8 + NHDR * sizeof(int);
    if (len < fixed || memcmp(b, "SGPT3", 5))
        return 0;
    int nm;
    memcpy(&nm, b + 8 + (NHDR - 1) * sizeof(int), sizeof nm);
    if (nm < 0 || nm > MAXV)
        return 0;
    size_t hb = fixed + 2 * (size_t)nm * sizeof(int);
    return hb <= len ? hb : 0;
}
/* Rebuild a model from a buffer. Returns 0 on success; on failure writes a message to err
 * and returns -1 (never exits, so the UI can show it). The buffer comes from outside, so every
 * field is validated before it is used for an allocation or an index: a corrupt file must
 * produce an error, not a crash. M is only touched when everything is valid. */
int model_from_buf(Model *M, const unsigned char *b, size_t len, char *err, size_t en)
{
    if (len >= 5 && (!memcmp(b, "SGPT1", 5) || !memcmp(b, "SGPT2", 5)))
    {
        snprintf(err, en, "saved by an older version (byte-level, learned positions); it cannot be loaded, please retrain");
        return -1;
    }
    size_t hb = buf_hdr_bytes(b, len);
    if (!hb)
    {
        snprintf(err, en, "not a model from this program, or truncated");
        return -1;
    }
    int h[NHDR];
    memcpy(h, b + 8, sizeof h);
    if (h[5] != (int)sizeof(real))
    {
        snprintf(err, en, "saved with a different float size");
        return -1;
    }
    /* sanity limits; head size must be even because RoPE rotates pairs of values */
    Config c = {h[0], h[1], h[2], h[3], h[4], h[7], h[8], h[9]};
    int nm = h[10];
    if (c.V < 256 || c.V > MAXV || c.T < 2 || c.T > MAXT || c.C < 1 || c.C > 4096 || c.NH < 1 || c.C % c.NH || (c.C / c.NH) % 2 ||
        c.L < 1 || c.L > MAXL || c.win < 0 || c.stride < 0 || c.sink < 0 || nm > c.V - 256)
    {
        snprintf(err, en, "model header is invalid");
        return -1;
    }
    Ptrs tmp;
    size_t n = layout(&tmp, &c, NULL); /* expected parameter count for this config */
    if (len != hb + n * sizeof(real))
    {
        snprintf(err, en, "model data has the wrong size");
        return -1;
    }
    Tokenizer tk;
    memset(&tk, 0, sizeof tk);
    tk.nm = nm;
    if (nm)
    {
        tk.ma = malloc((size_t)nm * sizeof(int));
        tk.mb = malloc((size_t)nm * sizeof(int));
        for (int m = 0; m < nm; m++)
        {
            int ab[2];
            memcpy(ab, b + 8 + sizeof h + (size_t)m * sizeof ab, sizeof ab);
            tk.ma[m] = ab[0];
            tk.mb[m] = ab[1];
        }
    }
    if (tok_finalize(&tk))
    {
        free(tk.ma);
        free(tk.mb);
        snprintf(err, en, "the stored tokenizer is invalid");
        return -1;
    }
    /* the init values are random but are overwritten right away; model_init also sets up RoPE */
    model_init(M, &c, 0.02);
    set_act_mode(M, h[6] & 1);
    M->optim = h[6] >> 1 & 1;
    memcpy(M->params, b + hb, n * sizeof(real));
    M->tok = tk;
    return 0;
}
