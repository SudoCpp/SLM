/* ---- SHORTHAND USED IN COMMENTS AND FORMULAS ----
 * Variables have long names; comments keep the usual maths letters so that formulas stay readable:
 *   B = batch_size      T = seq_len          C = embed_dim        V = vocab_size
 *   NH = num_heads      L = num_layers       H = hidden_dim (4*C) N = num_rows
 *   inp = input         out = output         W = weight           Ci, Co = in_dim, out_dim
 *   P = model->weights  G = model->weight_grads
 *   LoRA: A = down, B = up (so the adapted table is base_weight + scale * up * down)
 */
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
#include <tgmath.h> /* type-generic sqrt/exp/tanh, so the same code builds as float or double */

#ifdef HAVE_DB
#define DB_ON 1
#else
#define DB_ON 0
typedef void sqlite3; /* placeholder type so the signatures below still compile */
#endif

/* ---- constants and the real type ---- */
#ifdef USE_FLOAT32 /* Force FP32: no floating-point conversions during training */
typedef float real;
#else /* Training in FP32 by default (no double) */
typedef double real;
#endif

#ifndef MAX_LAYERS /* most layers a model can have; CMake sets it with -DMAX_LAYERS=N */
#define MAX_LAYERS 256
#endif
#define MAX_SEQ_LEN 4096
#define MAX_VOCAB 65536
#define NUM_ACTIVATIONS 6 /* number of per-unit activation types */
#define PI_ 3.14159265358979323846
#define ROPE_BASE 10000.0
#define MAX_CHUNK 128         /* longest pre-token chunk, in bytes */
#define BPE_SAMPLE (4u << 20) /* the tokenizer is trained on at most this many bytes of text */

/* ---- types ---- */

/* Tokenizer: byte-level BPE (byte pair encoding).
 * Token ids 0..255 are single bytes. Merge m joins tokens ma[m] and mb[m] into token 256+m;
 * a lower m means the merge was more frequent and is applied first. So the vocabulary size is
 * 256 + nm. Encoding starts from raw bytes and repeatedly applies the lowest-ranked merge that
 * is present, which is why a fast (a,b) -> rank lookup (hk/hv) is kept. */
typedef struct
{
    int num_merges;                /* number of learned merges */
    int *merge_left, *merge_right; /* the two parent tokens of merge m */
    unsigned char **token_bytes;
    int *token_length; /* byte string of every token (256 + nm entries), used to decode */
    uint64_t *pair_keys;
    int *pair_ranks;
    size_t pair_table_size; /* (a,b) -> merge rank, open addressing hash table of capacity hcap */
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
    int vocab_size, seq_len, embed_dim, num_heads, num_layers, window, stride, sink_count;
} Config;

/* Ptrs: named views into the single flat parameter array (or the gradient array, which has
 * the identical layout). Nothing is allocated here; each pointer is base + offset, set by layout().
 * Keeping everything in ONE contiguous array lets the optimizer, saving and growing treat all
 * parameters uniformly (e.g. adamw_step just walks index ranges).
 *   token_embedding         token embedding [V][C]; also reused as the output projection (weight tying)
 *   final_norm_gain, final_norm_bias  final layernorm gain and bias [C]
 *   l[i]        the 12 tensors of block i, stored contiguously in this order:
 *     attn_norm_gain, attn_norm_bias   layernorm before attention, gain/bias [C]
 *     qkv_weight, qkv_bias   query/key/value projection [3C][C] and [3C]
 *     attn_proj_weight, attn_proj_bias     attention output projection [C][C] and [C]
 *     mlp_norm_gain, mlp_norm_bias   layernorm before the MLP [C]
 *     mlp_up_weight, mlp_up_bias     MLP up-projection ("fully connected") [4C][C] and [4C]
 *     mlp_down_weight, mlp_down_bias     MLP down-projection ("projection") [C][4C] and [C]
 * Matrices are stored [out][in] (row-major), so y = x W^T + b. */
typedef struct
{
    real *token_embedding, *final_norm_gain, *final_norm_bias;
    struct
    {
        real *attn_norm_gain, *attn_norm_bias, *qkv_weight, *qkv_bias, *attn_proj_weight, *attn_proj_bias, *mlp_norm_gain, *mlp_norm_bias, *mlp_up_weight, *mlp_up_bias, *mlp_down_weight, *mlp_down_bias;
    } layers[MAX_LAYERS];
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
/* how the activation functions of the hidden nodes are chosen */
#define ROWS_PER_PASS 4        /* rows the matrix multiplies handle together; the loops are written out for exactly 4 */
#define PREFILL_CHUNK 32       /* prompt tokens processed together when reading a prompt (kv_prefill) */
#define FLOAT_NOISE_FLOOR 3e-4 /* 32-bit builds: gradient differences below this are rounding noise in the self-test */
#define ACT_MODE_GELU 0        /* every node is GELU */
#define ACT_MODE_MIXED 1       /* node j uses activation j % NUM_ACTIVATIONS, the same in every layer */
#define ACT_MODE_PER_NODE 2    /* every node of every layer has its own, stored in the model file (auto_act.c) */
typedef struct Lora Lora;      /* LoRA adapter state, private to lora.c */
typedef struct
{
    Config config;
    size_t param_count;
    real *params, *grads, *adam_mean, *adam_variance;
    Ptrs weights, weight_grads;
    long adam_steps;               /* optimizer steps behind adam_mean / adam_variance (0 = none yet); used by --opt-state */
    Lora *lora;                    /* NULL = off; else params hold W0 + B*A for the big matrices and only A, B train (lora.c) */
    int activation_mode;           /* ACT_MODE_GELU, ACT_MODE_MIXED or ACT_MODE_PER_NODE (below) */
    int optimizer;                 /* optimizer for the 2-D weight matrices: 0 = AdamW, 1 = Muon (chosen when the model is created, saved in the file) */
    unsigned char *activation_ids; /* activation id of every node: [layer * 4*C + unit], see auto_act.c */
    int ablate_layer, ablate_unit; /* analysis hook: silence hidden unit ablate_unit of layer ablate_layer (ablate_layer = -1: off) */
    real *rope_cos, *rope_sin;     /* RoPE tables, [T][head_size/2]: cos and sin of position * base^(-2i/head_size) */
    Tokenizer tokenizer;
} Model;

/* Sparse: the attention pattern, passed by value to the attention kernels.
 * win/stride/sink are copied from Config; km is how many key slots per query row the
 * attention buffer reserves (the worst case over all positions), so att is [B][NH][T][km]
 * instead of [B][NH][T][T] when the pattern is sparse. */
typedef struct
{
    int window, stride, sink_count, max_keys;
} Sparse; /* km = most keys any one query can have */

/* LayerActs: every intermediate tensor of ONE block that backward needs again.
 * N = B*T rows (batch * sequence); shapes are [N][...]:
 *   ln1   output of layernorm 1 [N][C];   attn_norm_mean, attn_norm_inv_std its mean and 1/std per row [N]
 *   qkv   q,k,v concatenated [N][3C] (q and k are stored AFTER RoPE rotation)
 *   attn_mix  attention output (weighted sum of values) before projection [N][C]
 *   att   attention probabilities [B][NH][T][km]
 *   ap    attention output after projection [N][C]
 *   after_attn  residual stream after attention: input + ap [N][C]
 *   ln2, mlp_norm_mean, mlp_norm_inv_std   layernorm 2 output, mean, rstd
 *   mlp_hidden   MLP pre-activation [N][4C];  mlp_activated  after activation (the "g" is for gelu/activation) [N][4C]
 *   fp    MLP output after down-projection [N][C]
 *   block_out  residual stream after the MLP = block output = next block's input [N][C] */
typedef struct
{
    real *attn_norm_out, *attn_norm_mean, *attn_norm_inv_std, *qkv, *attn_mix, *attn_probs, *attn_proj_out, *after_attn, *mlp_norm_out, *mlp_norm_mean, *mlp_norm_inv_std, *mlp_hidden, *mlp_activated, *mlp_out, *block_out;
} LayerActs;

/* Acts: all activation memory for one (B, T) batch shape.
 *   B, T       batch size and sequence length
 *   active_layers      number of layers actually run (the current depth)
 *   first_trained_layer  first layer that receives gradients; layers below are frozen
 *   km         attention slots per query (see Sparse)
 *   bytes      total memory allocated, for reporting
 *   enc        embedding lookup output [B*T][C], input of layer 0
 *   last       pointer to the last layer's block_out (input of the final layernorm)
 *   lnf, final_norm_mean, final_norm_inv_std   final layernorm output, mean, rstd
 *   logits     [B*T][V] unnormalized scores;  probs  softmax(logits), later overwritten by dlogits
 *   grad_residual ... grad_attn_norm  gradient scratch buffers, REUSED for every layer (only one layer's gradient
 *              is live at a time): grad_residual is the gradient flowing along the residual stream;
 *              the others are gradients of the matching forward tensors. Only allocated when training.
 *   scratch    one LayerActs shared by ALL frozen layers (l < first_trained_layer): they never run
 *              backward, so each may overwrite the previous one's activations. Saves memory.
 *   own[l]     private LayerActs of each trainable layer, which backward needs intact
 *   la[l]      pointer used by forward/backward: &scratch for frozen layers, &own[l] otherwise
 *   blocks, nb every malloc'd block, so acts_free can release them */
typedef struct
{
    int batch_size, seq_len, active_layers, first_trained_layer, max_keys;
    size_t bytes;
    real *embedded, *last_block_out, *final_norm_out, *final_norm_mean, *final_norm_inv_std, *logits, *probs;
    real *grad_residual, *grad_final_norm, *grad_mlp_activated, *grad_mlp_hidden, *grad_mlp_norm, *grad_attn_mix, *grad_qkv, *grad_attn_norm;
    LayerActs scratch, trained_layer[MAX_LAYERS], *layer[MAX_LAYERS];
    void *blocks[16 * MAX_LAYERS + 64];
    int num_blocks; /* 15 allocations per layer plus the network-level ones */
    /* self-distillation (distill.c): when teacher_probs is set, backward() also pulls the student's probabilities toward the teacher's
     * teacher_probs [B*T][V] with weight lam, on rows >= distill_first_row (the rows below are a "lesson" that must be allowed to differ). */
    const real *teacher_probs;
    real distill_weight;
    int distill_first_row;
    double *swap_scores; /* non-NULL only during an activation selection pass: [layer][node][activation][2] */
} Acts;

/* Range: a contiguous slice [off, off+len) of the flat parameter array; the optimizer
 * updates a list of these (the trainable ones) and skips everything else.
 * lr_multiplier scales the learning rate for this slice only (layer-wise learning rates, see TrainOpts). */
typedef struct
{
    size_t offset, length;
    real lr_multiplier;
    int rows, cols; /* rows > 0: this slice is a rows x cols weight matrix updated by Muon; 0: updated by AdamW */
} Range;
#define MAX_RANGES (9 * MAX_LAYERS + 4) /* most ranges trainable_ranges can return: 9 per layer (Muon splits a layer) + token_embedding + final LN */

/* Training options shared by the command line and the TUI (one global, `train_options`, defined in train.c).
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
    int ckpt_every;
    const char *ckpt_path;
    double val_frac;
    int val_batches;
    int mask_answers;
    double seconds;       /* > 0: train for this many seconds instead of a number of steps (set by /train "file" HOURS) */
    int reverse_roles;    /* CHILDES transcripts: 0 = adult is User, child is Assistant; 1 = child is User, adult is Assistant */
    double start_frac;    /* 0..<1: begin the cosine learning-rate decay this far along (0 = at the top). Resume a stopped run without
                           * going back to the full rate: the log prints "sched X%", use start_frac = X/100. */
    double distill;       /* > 0: self-distillation weight lambda (distill.c): stay close to the model as it was when training began (0 = off) */
    double curr_ramp;     /* curriculum (data.c): fraction of the run over which the tiers are introduced, 0 = default 0.6 */
    int opt_state;        /* --opt-state: write "<model>.opt" (AdamW averages) with every checkpoint and at the end of a run */
    const char *opt_load; /* model file whose .opt to restore at the start of the first run (NULL = none) */
    int auto_act_every;   /* --auto-act N: every N training steps, re-pick activation functions node by node (0 = off) */
} TrainOpts;
extern TrainOpts train_options;

/* KVCache: state for fast token-by-token generation. Keys and values of past positions are
 * stored so each new token costs one position of work instead of recomputing the whole prefix. */
typedef struct
{
    int capacity, count;                                                                            /* capacity (= the context length) and number of cached positions */
    real *keys, *values;                                                                            /* [layer][T][C]; k is stored AFTER the rotary rotation */
    int *tokens;                                                                                    /* the tokens in the cache (needed to rebuild it when it is full) */
    int *key_indices;                                                                               /* scratch list of the key positions a query may attend to (sparse attention) */
    real *residual, *norm_out, *qkv, *attn_out, *mlp_hidden, *mlp_activated, *attn_scores, *logits; /* single-position scratch: residual, layernorm out, qkv, attn out, MLP pre/post activation, scores, logits */
} KVCache;

/* ---- globals (defined in data.c / train.c / activations.c) ---- */
extern unsigned char *text_bytes;
extern size_t text_length; /* text as bytes */
extern int *token_ids;
extern size_t token_count;                     /* text as token ids (training data; get_batch samples windows from it) */
extern size_t val_token_count;                 /* the last val_token_count tokens are held out for validation (data_split) */
extern unsigned char *answer_mask;             /* per token: 1 = part of an assistant reply (answer-only loss), or NULL */
extern volatile sig_atomic_t g_stop;           /* set by Ctrl-C in the TUI; train_steps polls it and stops early */
extern const char *ACT_NAMES[NUM_ACTIVATIONS]; /* printable names of the NUM_ACTIVATIONS activation functions */
extern uint64_t rng_state;                     /* state of the random generator in rng.c (seed it for reproducibility) */

/* ---- function prototypes, grouped by the file that defines them ---- */
/* rng.c */
uint32_t rnd32(void);
double rnd_uniform(void);
double rnd_normal(void);
uint64_t fnv1a(const unsigned char *bytes, size_t length);

/* tokenizer.c */
void tok_free(Tokenizer *tokenizer);
int tok_finalize(Tokenizer *tokenizer);
void tok_train(Tokenizer *tokenizer, const unsigned char *text, size_t length, int max_merges, int verbose);
size_t tok_encode(const Tokenizer *tokenizer, const unsigned char *text, size_t length, int *out);

/* model.c */
size_t layout(Ptrs *ptrs, const Config *config, real *base);
size_t layer_size(const Config *config);
void fill_normal(real *values, size_t count, double std_dev);
void model_init(Model *model, const Config *config, double std_dev);
void act_score_swaps(double *scores, const real *mlp_hidden, const real *grad_activated, int num_positions, int hidden_dim, const unsigned char *activation_ids);
int auto_act_pass(Model *model, Acts *acts, const int *inputs, const int *targets, int num_batches, double *loss_before, double *loss_after);
const char *act_mode_name(const Model *model);
void act_print_summary(const Model *model, int num_layers);
int auto_act_selftest(void);
/* how generation picks the next token (--top-k, --top-p, --repeat-penalty, --repeat-last) */
typedef struct
{
    int top_k;             /* only the k most likely tokens can be picked (0 = no limit) */
    double top_p;          /* only the most likely tokens adding up to this probability (1 = no limit) */
    double repeat_penalty; /* above 1: tokens already in this reply become less likely (1 = off) */
    int repeat_last;       /* how many recent reply tokens the penalty looks at */
} SampleOptions;
extern SampleOptions sample_options;
void kv_prefill(const Model *model, KVCache *cache, const int *tokens, int count);
void explain_text(Model *model, const char *text, double temperature);
int explain_write_json(Model *model, const char *text, const char *path);
void opt_state_save(const Model *model, const char *model_path, long step);
#define MAX_STOPS 8
/* stop rules: where a reply ends (--stop TEXT, --keep-blank-lines; TUI /stop) */
typedef struct
{
    int count; /* extra stop strings */
    char text[MAX_STOPS][65];
    int keep_blank_lines; /* 1 = a blank line does not end a reply */
} StopRules;
extern StopRules stop_rules;
int stop_rules_add(const char *text);      /* \n and \t are understood; returns 0 if it cannot be added */
void seed_random(unsigned long long seed); /* --seed N */
int preference_train(Model *model, const char *pairs_path, const char *anchor_path, int steps, double learning_rate, double beta);
int preference_selftest(void);
void set_act_mode(Model *model, int mixed);

/* sparse_attention.c */
int sparse_km(int seq_len, int window, int stride, int sink_count);
int sparse_keys(int position, int window, int stride, int sink_count, int *key_indices);

/* activations.c */
real act_f(int activation, real x);
real act_d(int activation, real x);

/* kernels_forward.c */
void encoder_forward(real *out, const int *tokens, const real *token_embedding, int batch_size, int seq_len, int embed_dim);
void rope_head(real *vec, int head_size, const real *cos_table, const real *sin_table, real direction);
void rope_rows(real *qkv, int batch_size, int seq_len, int embed_dim, int num_heads, const real *cos_table, const real *sin_table, real direction);
void layernorm_forward(real *out, real *mean_out, real *inv_std_out, const real *input, const real *gain, const real *bias, int num_rows, int embed_dim);
void matmul_forward(real *out, const real *input, const real *weight, const real *bias, int num_rows, int in_dim, int out_dim);
void attention_forward(real *out, real *attn_probs, const real *qkv, int batch_size, int seq_len, int embed_dim, int num_heads, Sparse sparse);
void act_forward(real *out, const real *input, int rows, int hidden_dim, const unsigned char *activation_ids);
void residual_forward(real *out, const real *first, const real *second, size_t count);

/* kernels_backward.c */
void encoder_backward(real *grad_embedding, const real *grad_out, const int *tokens, int batch_size, int seq_len, int embed_dim);
void layernorm_backward(real *grad_input, real *grad_gain, real *grad_bias, const real *grad_out, const real *input, const real *gain, const real *mean, const real *inv_std, int num_rows, int embed_dim);
void matmul_backward(real *grad_input, real *grad_weight, real *grad_bias, const real *grad_out, const real *input, const real *weight, int num_rows, int in_dim, int out_dim);
void attention_backward(real *grad_qkv, const real *grad_out, const real *qkv, const real *attn_probs, int batch_size, int seq_len, int embed_dim, int num_heads, Sparse sparse);
void act_backward(real *grad_input, const real *input, const real *grad_out, int rows, int hidden_dim, const unsigned char *activation_ids);

/* acts_memory.c */
void acts_alloc(Acts *acts, const Config *config, int batch_size, int seq_len, int active_layers, int first_trained_layer, int training);
void acts_free(Acts *acts);

/* forward_backward.c */
real forward(Model *model, Acts *acts, const int *tokens, const int *targets);
void backward(Model *model, Acts *acts, const int *tokens, const int *targets, int train_embedding, real grad_scale);

/* optimizer.c */
int trainable_ranges(Model *model, int first_trained, int active_layers, int train_embedding, Range *ranges);
void data_split(int seq_len);
void get_val_batch(int *inputs, int *targets, int batch_size, int seq_len, int batch_num);
extern double opt_gnorm, opt_gmax;
extern long opt_clipped, opt_steps; /* gradient-norm measurements (optimizer.c) */
void adamw_step(Model *model, const Range *ranges, int num_ranges, real lr, int step, real weight_decay, real max_norm);
void muon_orthogonalize(real *grad, int rows, int cols);

/* stacking.c */
void grow_copy(Model *model, int old_layers, int new_layers);

/* data.c */
void raw_set(unsigned char *buffer, size_t length);
void make_synthetic(size_t wanted);
int try_load_file(const char *path);
void load_file(const char *path);
void tokenize_data(const Tokenizer *tk);
int ensure_tokenizer(Model *model);
void get_batch(int *inputs, int *targets, int batch_size, int seq_len);

/* model_io.c */
size_t model_hdr_bytes(const Model *model);
void model_free(Model *model);
unsigned char *model_to_buf(const Model *model, size_t *length);
size_t buf_hdr_bytes(const unsigned char *buffer, size_t length);
int model_from_buf(Model *model, const unsigned char *buffer, size_t length, char *error, size_t error_size);

/* database.c */
void db_unavailable(void);
sqlite3 *db_open(const char *path);
void db_ingest(const char *dbpath, char **files, int num_files, int level);
void db_stats(const char *dbpath);
int db_load_text(const char *dbpath);
void db_export(const char *dbpath, const char *outpath);
long long mdb_next_id(sqlite3 *db);
int mdb_name(sqlite3 *db, long long id, char *name, size_t name_size);
int mdb_save(sqlite3 *db, long long id, const char *name_in, const Model *model, char *name_out, size_t name_size);
int mdb_load(sqlite3 *db, long long id, Model *out, char *name, size_t name_size, char *err, size_t error_size);
int mdb_delete(sqlite3 *db, long long id);
int mdb_list(sqlite3 *db);

/* distill.c: self-distillation (a frozen snapshot of the model is the teacher) */
typedef struct Teacher Teacher;
Teacher *teacher_new(Model *model, int batch_size, int seq_len, int num_layers);
void teacher_apply(Teacher *teacher, Acts *student, const int *inputs, const int *targets, double weight, int first_row);
double teacher_kl(const Acts *student, const int *targets, int vocab_size, int first_row);
void teacher_free(Teacher *t);
int distill_selftest(void);

/* data.c curriculum: tiers of text from coarse (simple) to fine (detailed) */
int data_load_tiers(char **paths, int num_files);
void data_set_progress(double fraction);
int data_tiers_open(void);
extern int tier_count;

/* facts.c: retrieval of facts from SQLite into the talk prompt */
void facts_use(sqlite3 *db);
void facts_enable(int on);
int facts_enabled(void);
int facts_set(const char *key, const char *value, const char *keywords);
int facts_del(const char *key);
int facts_clear(void);
int facts_list(void);
int facts_select(const char *question, const char *previous_question, char *out, size_t capacity);

/* lora.c */
int lora_enable(Model *model, int rank, double alpha);
void lora_step(Model *model, real lr, int step, real max_norm);
void lora_grads(Model *model);
void lora_apply(Model *model);
void lora_reset_opt(Model *model);
void lora_merge(Model *model);
void lora_disable(Model *model);
void lora_free(Model *model);
size_t lora_params(const Model *model);
int lora_rank(const Model *model);
int lora_save(const Model *model, const char *path);
int lora_selftest(void);
int lora_load(Model *model, const char *path, char *error, size_t error_size);

/* save_load.c */
int write_file_atomic(const char *path, const unsigned char *buffer, size_t length);
void save_model(const Model *model, const char *path);
void load_model(Model *model, const char *path);
void model_resize(Model *model, int new_layers);

/* kv_generate.c */
void kv_init(KVCache *cache, const Model *model);
void kv_free(KVCache *kc);
void kv_push(const Model *model, KVCache *cache, int token, int want_logits);
void generate(Model *model, const char *prompt, int max_tokens, double temperature, int echo);
void chat_loop(Model *model, double temperature, int max_tokens);
char *generate_ex(Model *model, const char *prompt, int max_tokens, double temperature, int echo, const char *const *stops);
void talk_turn(Model *model, char **history, const char *user, int max_tokens, double temperature);
void talk_loop(Model *model, double temperature, int max_tokens);

/* train.c */
int train_steps(Model *model, int depth, int first_trained, int train_emb, int steps, int batch_size, int accum, double lr, const char *label);
int teach_pair(Model *model, const char *question, const char *answer, int steps, double lr, double *loss_first, double *loss_last);

/* analyze.c */
void analyze(Model *model, int num_batches);
void ensure_data(const char *datafile, int use_db, const char *dbpath);

/* selftest.c */
int selftest(void);

/* tui.c */
int tui(const char *dbpath, int batch_size, int accumulate, double lr, double temp, int reply_length, const char *script);

/* doc2txt.c */
int convert_tree(const char *src, const char *dst, const char *combine, int min_chars, int boiler);
unsigned char *corpus_from_dir(const char *dir, size_t *n);

/* childes.c */
char *cha_to_dialogue(const unsigned char *token_ids, size_t n, int per_block, int reverse);

#endif /* SGPT_H */
