/*
 * sgpt.h - shared declarations for the stacked GPT program.
 *
 * The original single file stacked_gpt.c was split into one .c file per task.
 * This header holds what they share: includes, constants, the data types
 * (Tokenizer, Config, Model, Acts, KVCache ...) and the function prototypes,
 * listed in the same order as the .c files appear in the pipeline.
 */
#ifndef SGPT_H
#define SGPT_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <ctype.h>
#include <signal.h>
#include <strings.h>
#include <unistd.h>
#include <time.h>
#ifdef HAVE_DB
#include <sqlite3.h>
#include <zstd.h>
#endif
#include <tgmath.h>   /* type-generic sqrt/exp/tanh, so the same code builds as float or double */

#ifdef HAVE_DB
#define DB_ON 1
#else
#define DB_ON 0
typedef void sqlite3;   /* placeholder type so the signatures below still compile */
#endif

/* ---- constants and the real type ---- */
# ifdef USE_FLOAT32  /* Force FP32: no floating-point conversions during training */
typedef float real;
# else /* Training in FP32 by default (no double) */
typedef double real;
# endif

#ifndef MAXL          /* most layers a model can have; CMake sets it with -DMAX_LAYERS=N */
#define MAXL 256
#endif
#define MAXT 4096
#define MAXV 65536
#define NACT 6        /* number of per-unit activation types */
#define PI_ 3.14159265358979323846
#define ROPE_BASE 10000.0
#define MAXCHUNK 128             /* longest pre-token chunk, in bytes */
#define BPE_SAMPLE (4u << 20)    /* the tokenizer is trained on at most this many bytes of text */

/* ---- types ---- */

/* Tokenizer: byte-level BPE (byte pair encoding).
 * Token ids 0..255 are single bytes. Merge m joins tokens ma[m] and mb[m] into token 256+m;
 * a lower m means the merge was more frequent and is applied first. So the vocabulary size is
 * 256 + nm. Encoding starts from raw bytes and repeatedly applies the lowest-ranked merge that
 * is present, which is why a fast (a,b) -> rank lookup (hk/hv) is kept. */
typedef struct
{
    int nm;                                  /* number of learned merges */
    int *ma, *mb;                            /* the two parent tokens of merge m */
    unsigned char **str; int *slen;          /* byte string of every token (256 + nm entries), used to decode */
    uint64_t *hk; int *hv; size_t hcap;      /* (a,b) -> merge rank, open addressing hash table of capacity hcap */
} Tokenizer;

/* Config: the hyper-parameters that fix the shape of every tensor.
 *   V       vocabulary size (rows of the embedding table, columns of the logits)
 *   T       maximum sequence length (context length); also the RoPE table length
 *   C       model width ("channels", n_embd); every residual-stream vector has C numbers
 *   NH      number of attention heads; head size is C / NH
 *   L       maximum number of layers (blocks) the parameter array has room for. The model is
 *           allocated once at the FINAL depth; progressive stacking just activates more of it.
 *   win     sparse attention: each query sees the last `win` keys (0 = dense causal attention)
 *   stride  sparse attention: additionally sees every stride-th earlier position (0 = off)
 *   sink    sparse attention: always sees the first `sink` positions ("attention sinks") */
typedef struct
{
    int V, T, C, NH, L, win, stride, sink;
} Config;

/* Ptrs: named views into the single flat parameter array (or the gradient array, which has
 * the identical layout). Nothing is allocated here; each pointer is base + offset, set by layout().
 * Keeping everything in ONE contiguous array lets the optimizer, saving and growing treat all
 * parameters uniformly (e.g. adamw_step just walks index ranges).
 *   wte         token embedding [V][C]; also reused as the output projection (weight tying)
 *   lnfw, lnfb  final layernorm gain and bias [C]
 *   l[i]        the 12 tensors of block i, stored contiguously in this order:
 *     ln1w, ln1b   layernorm before attention, gain/bias [C]
 *     qkvw, qkvb   query/key/value projection [3C][C] and [3C]
 *     apw, apb     attention output projection [C][C] and [C]
 *     ln2w, ln2b   layernorm before the MLP [C]
 *     fcw, fcb     MLP up-projection ("fully connected") [4C][C] and [4C]
 *     fpw, fpb     MLP down-projection ("projection") [C][4C] and [C]
 * Matrices are stored [out][in] (row-major), so y = x W^T + b. */
typedef struct
{
    real *wte, *lnfw, *lnfb;
    struct
    {
        real *ln1w, *ln1b, *qkvw, *qkvb, *apw, *apb, *ln2w, *ln2b, *fcw, *fcb, *fpw, *fpb;
    } l[MAXL];
} Ptrs;

/* Model: everything that is learned plus the small tables needed to run it.
 *   c        the Config
 *   n        total number of parameters (length of the four flat arrays below)
 *   params   the weights
 *   grads    gradient of the loss w.r.t. each weight; backward() ACCUMULATES (+=) into it,
 *            so it must be zeroed before each optimizer step
 *   m, v     AdamW first and second moment estimates, one per parameter
 *   P, G     named pointers into params and grads (same layout)
 * The rest is described per field. */
typedef struct Lora Lora;                      /* LoRA adapter state, private to lora.c */
typedef struct
{
    Config c; size_t n; real *params, *grads, *m, *v; Ptrs P, G;
    Lora *lora;             /* NULL = off; else params hold W0 + B*A for the big matrices and only A, B train (lora.c) */
    int mixed;              /* 1 = hidden unit j uses activation j % NACT, 0 = every unit is GELU */
    int optim;              /* optimizer for the 2-D weight matrices: 0 = AdamW, 1 = Muon (chosen when the model is created, saved in the file) */
    unsigned char *act;     /* activation id per hidden unit (4*C entries), shared by all layers */
    int abl_l, abl_j;       /* analysis hook: silence hidden unit abl_j of layer abl_l (abl_l = -1: off) */
    real *rcos, *rsin;      /* RoPE tables, [T][head_size/2]: cos and sin of position * base^(-2i/head_size) */
    Tokenizer tok;
} Model;

/* Sparse: the attention pattern, passed by value to the attention kernels.
 * win/stride/sink are copied from Config; km is how many key slots per query row the
 * attention buffer reserves (the worst case over all positions), so att is [B][NH][T][km]
 * instead of [B][NH][T][T] when the pattern is sparse. */
typedef struct
{
    int win, stride, sink, km;
} Sparse;     /* km = most keys any one query can have */

/* LayerActs: every intermediate tensor of ONE block that backward needs again.
 * N = B*T rows (batch * sequence); shapes are [N][...]:
 *   ln1   output of layernorm 1 [N][C];   ln1m, ln1r its mean and 1/std per row [N]
 *   qkv   q,k,v concatenated [N][3C] (q and k are stored AFTER RoPE rotation)
 *   atty  attention output (weighted sum of values) before projection [N][C]
 *   att   attention probabilities [B][NH][T][km]
 *   ap    attention output after projection [N][C]
 *   res2  residual stream after attention: input + ap [N][C]
 *   ln2, ln2m, ln2r   layernorm 2 output, mean, rstd
 *   fch   MLP pre-activation [N][4C];  fchg  after activation (the "g" is for gelu/activation) [N][4C]
 *   fp    MLP output after down-projection [N][C]
 *   res3  residual stream after the MLP = block output = next block's input [N][C] */
typedef struct
{
    real *ln1, *ln1m, *ln1r, *qkv, *atty, *att, *ap, *res2, *ln2, *ln2m, *ln2r, *fch, *fchg, *fp, *res3;
} LayerActs;

/* Acts: all activation memory for one (B, T) batch shape.
 *   B, T       batch size and sequence length
 *   n_act      number of layers actually run (the current depth)
 *   first_train  first layer that receives gradients; layers below are frozen
 *   km         attention slots per query (see Sparse)
 *   bytes      total memory allocated, for reporting
 *   enc        embedding lookup output [B*T][C], input of layer 0
 *   last       pointer to the last layer's res3 (input of the final layernorm)
 *   lnf, lnfm, lnfr   final layernorm output, mean, rstd
 *   logits     [B*T][V] unnormalized scores;  probs  softmax(logits), later overwritten by dlogits
 *   dres ... dln1  gradient scratch buffers, REUSED for every layer (only one layer's gradient
 *              is live at a time): dres is the gradient flowing along the residual stream;
 *              the others are gradients of the matching forward tensors. Only allocated when training.
 *   scratch    one LayerActs shared by ALL frozen layers (l < first_train): they never run
 *              backward, so each may overwrite the previous one's activations. Saves memory.
 *   own[l]     private LayerActs of each trainable layer, which backward needs intact
 *   la[l]      pointer used by forward/backward: &scratch for frozen layers, &own[l] otherwise
 *   blocks, nb every malloc'd block, so acts_free can release them */
typedef struct
{
    int B, T, n_act, first_train, km; size_t bytes;
    real *enc, *last, *lnf, *lnfm, *lnfr, *logits, *probs;
    real *dres, *dlnf, *dfchg, *dfch, *dln2, *datty, *dqkv, *dln1;
    LayerActs scratch, own[MAXL], *la[MAXL];
    void *blocks[16 * MAXL + 64]; int nb;   /* 15 allocations per layer plus the network-level ones */
    /* self-distillation (distill.c): when tq is set, backward() also pulls the student's probabilities toward the teacher's
     * tq [B*T][V] with weight lam, on rows >= lam_row0 (the rows below are a "lesson" that must be allowed to differ). */
    const real *tq; real lam; int lam_row0;
} Acts;

/* Range: a contiguous slice [off, off+len) of the flat parameter array; the optimizer
 * updates a list of these (the trainable ones) and skips everything else.
 * lrmul scales the learning rate for this slice only (layer-wise learning rates, see TrainOpts). */
typedef struct
{
    size_t off, len;
    real lrmul;
    int rows, cols;      /* rows > 0: this slice is a rows x cols weight matrix updated by Muon; 0: updated by AdamW */
} Range;
#define MAXR (9 * MAXL + 4)   /* most ranges trainable_ranges can return: 9 per layer (Muon splits a layer) + wte + final LN */

/* Training options shared by the command line and the TUI (one global, `topt`, defined in train.c).
 *   layer_decay  Layer-wise learning rates. Layer l (of `depth` active layers) is trained with
 *                lr * layer_decay^(depth-1-l): the top layer gets the full lr, each layer below it
 *                a factor layer_decay less, the embeddings the least. 1.0 = every layer the same.
 *                Typical 0.7..0.9. Older layers then adapt gently after a stage change instead of
 *                being frozen (freezing saves compute; this does not, but it trains everything).
 *   ckpt_every   Save the model every this many steps (0 = never) to ckpt_path, so a long run that is
 *                stopped can continue with --load (the Adam state restarts; the weights do not).
 *   val_frac     Fraction of the tokens (taken from the END of the text) never used for training.
 *   val_batches  How many held-out batches make one validation loss (0 = no validation).
 *   mask_answers Train only on the assistant's replies of "User: ...\nAssistant: ..." text.
 *   seconds      Timed training: keep going (many passes over the text) until this much time has passed, ignoring the
 *                step count; the learning rate decays with elapsed TIME instead of with steps. 0 = normal. */
typedef struct
{
    double layer_decay;
    int ckpt_every; const char *ckpt_path;
    double val_frac; int val_batches;
    int mask_answers;
    double seconds;      /* > 0: train for this many seconds instead of a number of steps (set by /train "file" HOURS) */
    int reverse_roles;   /* CHILDES transcripts: 0 = adult is User, child is Assistant; 1 = child is User, adult is Assistant */
    double start_frac;   /* 0..<1: begin the cosine learning-rate decay this far along (0 = at the top). Resume a stopped run without
                          * going back to the full rate: the log prints "sched X%", use start_frac = X/100. */
    double distill;      /* > 0: self-distillation weight lambda (distill.c): stay close to the model as it was when training began (0 = off) */
    double curr_ramp;    /* curriculum (data.c): fraction of the run over which the tiers are introduced, 0 = default 0.6 */
    int opt_state;       /* --opt-state: write "<model>.opt" (AdamW averages) with every checkpoint and at the end of a run */
    const char *opt_load;/* model file whose .opt to restore at the start of the first run (NULL = none) */
} TrainOpts;
extern TrainOpts topt;

/* KVCache: state for fast token-by-token generation. Keys and values of past positions are
 * stored so each new token costs one position of work instead of recomputing the whole prefix. */
typedef struct
{
    int T, n;                 /* capacity (= the context length) and number of cached positions */
    real *k, *v;              /* [layer][T][C]; k is stored AFTER the rotary rotation */
    int *tok;                 /* the tokens in the cache (needed to rebuild it when it is full) */
    int *idx;                 /* scratch list of the key positions a query may attend to (sparse attention) */
    real *x, *h, *qkv, *y, *hid, *hidg, *sc, *logits;   /* single-position scratch: residual, layernorm out, qkv, attn out, MLP pre/post activation, scores, logits */
} KVCache;

/* ---- globals (defined in data.c / train.c / activations.c) ---- */
extern unsigned char *raw; extern size_t nraw;   /* text as bytes */
extern int *data; extern size_t ndata;             /* text as token ids (training data; get_batch samples windows from it) */
extern size_t nval;                                 /* the last nval tokens are held out for validation (data_split) */
extern unsigned char *dmask;                        /* per token: 1 = part of an assistant reply (answer-only loss), or NULL */
extern volatile sig_atomic_t g_stop;                /* set by Ctrl-C in the TUI; train_steps polls it and stops early */
extern const char *ACT_NAMES[NACT];                 /* printable names of the NACT activation functions */
extern uint64_t rng_state;                          /* state of the random generator in rng.c (seed it for reproducibility) */

/* ---- function prototypes, grouped by the file that defines them ---- */
/* rng.c */
uint32_t rnd32(void);
double rnd_uniform(void);
double rnd_normal(void);
uint64_t fnv1a(const unsigned char *p, size_t n);

/* tokenizer.c */
void tok_free(Tokenizer *t);
int tok_finalize(Tokenizer *t);
void tok_train(Tokenizer *tk, const unsigned char *txt, size_t n, int max_merges, int verbose);
size_t tok_encode(const Tokenizer *t, const unsigned char *s, size_t n, int *out);

/* model.c */
size_t layout(Ptrs *p, const Config *c, real *base);
size_t layer_size(const Config *c);
void fill_normal(real *p, size_t n, double sd);
void model_init(Model *M, const Config *c, double sd);
void set_act_mode(Model *M, int mixed);

/* sparse_attention.c */
int sparse_km(int T, int win, int stride, int sink);
int sparse_keys(int t, int win, int stride, int sink, int *idx);

/* activations.c */
real act_f(int a, real x);
real act_d(int a, real x);

/* kernels_forward.c */
void encoder_forward(real *out, const int *tok, const real *wte, int B, int T, int C);
void rope_head(real *x, int hs, const real *cs, const real *sn, real sgn);
void rope_rows(real *qkv, int B, int T, int C, int NH, const real *cs, const real *sn, real sgn);
void layernorm_forward(real *out, real *mean, real *rstd, const real *inp, const real *w, const real *b, int N, int C);
void matmul_forward(real *out, const real *inp, const real *W, const real *bias, int N, int Ci, int Co);
void attention_forward(real *out, real *att, const real *qkv, int B, int T, int C, int NH, Sparse sp);
void act_forward(real *out, const real *inp, int rows, int H, const unsigned char *act);
void residual_forward(real *out, const real *a, const real *b, size_t N);

/* kernels_backward.c */
void encoder_backward(real *dwte, const real *dout, const int *tok, int B, int T, int C);
void layernorm_backward(real *dinp, real *dw, real *db, const real *dout, const real *inp, const real *w, const real *mean, const real *rstd, int N, int C);
void matmul_backward(real *dinp, real *dW, real *dB, const real *dout, const real *inp, const real *W, int N, int Ci, int Co);
void attention_backward(real *dqkv, const real *dout, const real *qkv, const real *att, int B, int T, int C, int NH, Sparse sp);
void act_backward(real *dinp, const real *inp, const real *dout, int rows, int H, const unsigned char *act);

/* acts_memory.c */
void acts_alloc(Acts *a, const Config *c, int B, int T, int n_act, int first_train, int training);
void acts_free(Acts *a);

/* forward_backward.c */
real forward(Model *M, Acts *a, const int *tok, const int *tgt);
void backward(Model *M, Acts *a, const int *tok, const int *tgt, int train_emb, real gscale);

/* optimizer.c */
int trainable_ranges(Model *M, int ft, int n_act, int train_emb, Range *r);
void data_split(int T);
void get_val_batch(int *x, int *y, int B, int T, int j);
extern double opt_gnorm, opt_gmax; extern long opt_clipped, opt_steps;   /* gradient-norm measurements (optimizer.c) */
void adamw_step(Model *M, const Range *r, int nr, real lr, int t, real wd, real clip);
void muon_orthogonalize(real *X, int rows, int cols);

/* stacking.c */
void grow_copy(Model *M, int old, int new_);

/* data.c */
void raw_set(unsigned char *b, size_t n);
void make_synthetic(size_t n);
int try_load_file(const char *path);
void load_file(const char *path);
void tokenize_data(const Tokenizer *tk);
int ensure_tokenizer(Model *M);
void get_batch(int *x, int *y, int B, int T);

/* model_io.c */
size_t model_hdr_bytes(const Model *M);
void model_free(Model *M);
unsigned char *model_to_buf(const Model *M, size_t *len);
size_t buf_hdr_bytes(const unsigned char *b, size_t len);
int model_from_buf(Model *M, const unsigned char *b, size_t len, char *err, size_t en);

/* database.c */
void db_unavailable(void);
sqlite3 *db_open(const char *path);
void db_ingest(const char *dbpath, char **files, int nf, int level);
void db_stats(const char *dbpath);
int db_load_text(const char *dbpath);
void db_export(const char *dbpath, const char *outpath);
long long mdb_next_id(sqlite3 *db);
int mdb_name(sqlite3 *db, long long id, char *name, size_t nn);
int mdb_save(sqlite3 *db, long long id, const char *name_in, const Model *M, char *name_out, size_t nn);
int mdb_load(sqlite3 *db, long long id, Model *out, char *name, size_t nn, char *err, size_t en);
int mdb_delete(sqlite3 *db, long long id);
int mdb_list(sqlite3 *db);

/* distill.c: self-distillation (a frozen snapshot of the model is the teacher) */
typedef struct Teacher Teacher;
Teacher *teacher_new(Model *M, int B, int T, int depth);
void teacher_apply(Teacher *t, Acts *student, const int *x, const int *y, double lam, int row0);
double teacher_kl(const Acts *student, const int *y, int V, int row0);
void teacher_free(Teacher *t);
int distill_selftest(void);

/* data.c curriculum: tiers of text from coarse (simple) to fine (detailed) */
int data_load_tiers(char **paths, int n);
void data_set_progress(double p);
int data_tiers_open(void);
extern int ntier;

/* facts.c: retrieval of facts from SQLite into the talk prompt */
void facts_use(sqlite3 *db);
void facts_enable(int on);
int facts_enabled(void);
int facts_set(const char *key, const char *value, const char *kw);
int facts_del(const char *key);
int facts_clear(void);
int facts_list(void);
int facts_select(const char *q1, const char *q2, char *out, size_t outn);

/* lora.c */
int lora_enable(Model *M, int r, double alpha);
void lora_step(Model *M, real lr, int t, real clip);
void lora_grads(Model *M);
void lora_apply(Model *M);
void lora_reset_opt(Model *M);
void lora_merge(Model *M);
void lora_disable(Model *M);
void lora_free(Model *M);
size_t lora_params(const Model *M);
int lora_rank(const Model *M);
int lora_save(const Model *M, const char *path);
int lora_selftest(void);
int lora_load(Model *M, const char *path, char *err, size_t errn);

/* save_load.c */
int write_file_atomic(const char *path, const unsigned char *b, size_t len);
void save_model(const Model *M, const char *path);
void load_model(Model *M, const char *path);
void model_resize(Model *M, int newL);

/* kv_generate.c */
void kv_init(KVCache *kc, const Model *M);
void kv_free(KVCache *kc);
void kv_push(const Model *M, KVCache *kc, int token, int want_logits);
void generate(Model *M, const char *prompt, int n_tokens, double temp, int echo);
void chat_loop(Model *M, double temp, int len);
char *generate_ex(Model *M, const char *prompt, int n_tokens, double temp, int echo, const char *const *stops);
void talk_turn(Model *M, char **hist, const char *user, int n_tokens, double temp);
void talk_loop(Model *M, double temp, int len);

/* train.c */
int train_steps(Model *M, int depth, int ft, int train_emb, int steps, int B, int accum, double lr, const char *label);
int teach_pair(Model *M, const char *q, const char *a, int steps, double lr, double *loss_first, double *loss_last);

/* analyze.c */
void analyze(Model *M, int Be);
void ensure_data(const char *datafile, int use_db, const char *dbpath);

/* selftest.c */
int selftest(void);

/* tui.c */
int tui(const char *dbpath, int B, int accum, double lr, double temp, int len, const char *script);

/* doc2txt.c */
int convert_tree(const char *src, const char *dst, const char *combine, int min_chars, int boiler);
unsigned char *corpus_from_dir(const char *dir, size_t *n);

/* childes.c */
char *cha_to_dialogue(const unsigned char *data, size_t n, int per_block, int reverse);

#endif /* SGPT_H */
