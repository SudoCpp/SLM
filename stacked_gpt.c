/*
 * stacked_gpt.c - a small GPT trained with PROGRESSIVE STACKING, in plain C.
 *
 *   gcc -O3 -march=native -fopenmp stacked_gpt.c -o stacked_gpt -lm
 *   ./stacked_gpt                                  # synthetic text, 2 -> 4 -> 8 layers
 *   ./stacked_gpt --data input.txt --embd 128 --heads 4 --stages 2,4,8 --steps 400,400,800
 *   ./stacked_gpt --data input.txt --vocab 1024 --seq 256 --window 64 --stride 16 --sink 4
 *   ./stacked_gpt --window 0                       # dense attention (every token sees every earlier token)
 *   ./stacked_gpt --vocab 256                      # no BPE: plain bytes, like the first version
 *   ./stacked_gpt --freeze-old --init copy         # greedy layer-wise / copy-stacking variants
 *   gcc -O1 -DUSE_DOUBLE stacked_gpt.c -o selftest -lm -fopenmp && ./selftest --selftest
 *
 *   ./stacked_gpt --tui                    interactive text UI: /list-models /load /train /save /chat ...
 *
 * Optional extras (see the end of this comment for build flags):
 *   --mixed-act        each hidden unit gets one of 6 activations (gelu relu2 tanh silu linear sigmoid)
 *   --analyze          after training/loading: ablate every unit, report which activation the model relies on
 *   --db corpus.db --ingest a.txt b.txt     store text in a zstd-compressed SQLite database
 *   --db corpus.db --db-stats | --db-export out.txt | --use-db (train from the database)
 *   Database support build:  gcc -O3 -march=native -fopenmp -DHAVE_DB stacked_gpt.c -o stacked_gpt -lm -lsqlite3 -lzstd
 *   (needs: sudo apt install libsqlite3-dev libzstd-dev)
 *
 * How the stacking works
 *   - Parameters for ALL layers are allocated once. A stage activates the first N layers.
 *   - Identity init: each block's output projections start at zero, so a new block is a no-op
 *     and the loss does not jump when a layer is added (the selftest checks this).
 *   - Copy init: new block i starts as a copy of block i-old (Gong et al. 2019).
 *   - --freeze-old: old blocks and the token embeddings are frozen. The backward pass
 *     stops at the first new block, and frozen blocks share ONE scratch activation buffer, so
 *     activation memory no longer grows with the frozen depth.
 *   - Adam state is reset at each stage (fresh optimizer), like base_train_stacked.py.
 *
 * Tokens (BPE)
 *   The model predicts the next TOKEN, not the next byte. Tokens come from a byte-level BPE
 *   tokenizer trained by this program on your text (ids 0..255 are raw bytes, 256.. are merges),
 *   so any input can be encoded and nothing is "unknown". --vocab N sets the vocabulary size
 *   (default 512; 256 = plain bytes). Text is first split into word-like chunks (a word keeps its
 *   leading space), and merges never cross chunk borders. The merge table is stored inside the
 *   model file / database entry. --seq, --len and the context window are all counted in tokens.
 *
 * Rotary position embeddings (RoPE)
 *   There is no learned position table any more. Queries and keys are rotated by an angle that
 *   grows with position (pairs of dimensions, base 10000), so q.k depends only on the RELATIVE
 *   distance of two tokens. Values are not rotated.
 *
 * Sparse attention
 *   Instead of every query attending to every earlier token, query t attends only to
 *     - the last --window tokens        (local detail),
 *     - the first --sink tokens         (a stable anchor that soaks up spare attention),
 *     - every --stride-th token back    (positions t-S, t-2S, ... : a coarse view of the far past).
 *   Cost per query is about window + sink + T/stride instead of T, for compute AND for the stored
 *   attention rows. --window 0 turns it off (dense). The pattern is part of the model (saved in
 *   the file) because the weights are trained with it.
 *
 * KV cache (generation)
 *   Generating a token runs ONE position through the network, reading the cached keys (already
 *   rotated) and values of earlier positions, instead of re-running the whole context each time.
 *   When the context is full, the oldest half is dropped and the kept half is re-encoded from
 *   position 0, so the model always sees contexts like the ones it was trained on. The selftest
 *   checks that cached decoding gives the same logits as the full forward pass.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <ctype.h>
#include <signal.h>
#include <strings.h>
#include <unistd.h>
#ifdef HAVE_DB
#include <sqlite3.h>
#include <zstd.h>
#endif
#include <tgmath.h>   /* type-generic sqrt/exp/tanh, so the same code builds as float or double */

#ifdef USE_DOUBLE
typedef double real;
#else
typedef float real;
#endif

#define MAXL 64
#define MAXT 4096
#define MAXV 65536
#define NACT 6        /* number of per-unit activation types */
#define PI_ 3.14159265358979323846
#define ROPE_BASE 10000.0
#define MAXCHUNK 128             /* longest pre-token chunk, in bytes */
#define BPE_SAMPLE (4u << 20)    /* the tokenizer is trained on at most this many bytes of text */

/* ------------------------------------------------------------------ rng */
static uint64_t rng_state = 1337;
static uint32_t rnd32(void) {
    rng_state ^= rng_state >> 12; rng_state ^= rng_state << 25; rng_state ^= rng_state >> 27;
    return (uint32_t)((rng_state * 0x2545F4914F6CDD1DULL) >> 32);
}
static double rnd_uniform(void) { return (rnd32() + 1.0) / 4294967297.0; }
static double rnd_normal(void) { return sqrt(-2.0 * log(rnd_uniform())) * cos(2.0 * PI_ * rnd_uniform()); }

static uint64_t fnv1a(const unsigned char *p, size_t n) {
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < n; i++) { h ^= p[i]; h *= 1099511628211ULL; }
    return h;
}

/* ------------------------------------------------------------------ BPE tokenizer */
/* Token ids 0..255 are single bytes. Merge m joins tokens ma[m] and mb[m] into token 256+m;
 * a lower m means the merge was more frequent and is applied first. */
typedef struct {
    int nm; int *ma, *mb;
    unsigned char **str; int *slen;          /* byte string of every token (256 + nm entries) */
    uint64_t *hk; int *hv; size_t hcap;      /* (a,b) -> merge rank, open addressing */
} Tokenizer;

static void tok_free(Tokenizer *t) {
    if (t->str) for (int i = 0; i < 256 + t->nm; i++) free(t->str[i]);
    free(t->str); free(t->slen); free(t->ma); free(t->mb); free(t->hk); free(t->hv);
    memset(t, 0, sizeof *t);
}
static uint64_t pair_key(int a, int b) { return ((uint64_t)(uint32_t)a << 32) | (uint32_t)b; }
static size_t pair_hash(uint64_t k) { k *= 0x9E3779B97F4A7C15ULL; k ^= k >> 32; return (size_t)k; }

/* Build the token strings and the lookup table from ma/mb. 0 = ok, -1 = merge list is invalid. */
static int tok_finalize(Tokenizer *t) {
    int n = 256 + t->nm;
    for (int m = 0; m < t->nm; m++)
        if (t->ma[m] < 0 || t->ma[m] >= 256 + m || t->mb[m] < 0 || t->mb[m] >= 256 + m) return -1;
    t->str = calloc((size_t)n, sizeof *t->str); t->slen = calloc((size_t)n, sizeof(int));
    for (int i = 0; i < 256; i++) { t->str[i] = malloc(1); t->str[i][0] = (unsigned char)i; t->slen[i] = 1; }
    for (int m = 0; m < t->nm; m++) {
        int id = 256 + m, a = t->ma[m], b = t->mb[m], la = t->slen[a], lb = t->slen[b];
        t->str[id] = malloc((size_t)la + lb); memcpy(t->str[id], t->str[a], la); memcpy(t->str[id] + la, t->str[b], lb);
        t->slen[id] = la + lb;
    }
    t->hcap = 16; while (t->hcap < 2 * (size_t)t->nm + 2) t->hcap <<= 1;
    t->hk = malloc(t->hcap * sizeof *t->hk); t->hv = malloc(t->hcap * sizeof *t->hv);
    memset(t->hk, 0xFF, t->hcap * sizeof *t->hk);
    for (int m = 0; m < t->nm; m++) {
        uint64_t key = pair_key(t->ma[m], t->mb[m]); size_t mask = t->hcap - 1, s = pair_hash(key) & mask;
        while (t->hk[s] != ~0ULL && t->hk[s] != key) s = (s + 1) & mask;
        if (t->hk[s] == ~0ULL) { t->hk[s] = key; t->hv[s] = m; }
    }
    return 0;
}
static int tok_rank(const Tokenizer *t, int a, int b) {        /* merge rank of the pair, or -1 */
    if (!t->hcap) return -1;
    uint64_t key = pair_key(a, b); size_t mask = t->hcap - 1, s = pair_hash(key) & mask;
    while (t->hk[s] != ~0ULL) { if (t->hk[s] == key) return t->hv[s]; s = (s + 1) & mask; }
    return -1;
}

/* Pre-tokenizer: split text into chunks of letters/digits, of punctuation, or of whitespace.
 * A single space in front of a word or punctuation run stays attached to it (" the", " (").
 * BPE merges happen inside a chunk only. */
static int cclass(unsigned char c) {
    if (c == ' ' || c == '\n' || c == '\t' || c == '\r') return 2;
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c >= 128) return 0;
    return 1;
}
static size_t chunk_end(const unsigned char *s, size_t n, size_t i) {
    size_t j = i;
    if (s[j] == ' ' && j + 1 < n && cclass(s[j + 1]) != 2) j++;
    if (cclass(s[j]) == 2) {
        while (j < n && cclass(s[j]) == 2) j++;
        if (j < n && s[j - 1] == ' ' && j - 1 > i) j--;           /* leave the last space for the next word */
    } else { int cl = cclass(s[j]); while (j < n && cclass(s[j]) == cl) j++; }
    if (j - i > MAXCHUNK) j = i + MAXCHUNK;
    return j;
}

/* Readable form of a token for messages: printable ASCII as is, \n, and \xNN for everything else. */
static void tok_show(const Tokenizer *t, int id, char *out, size_t cap) {
    size_t o = 0; out[0] = 0;
    for (int i = 0; i < t->slen[id] && o + 6 < cap; i++) {
        unsigned char c = t->str[id][i];
        if (c == '\n') { out[o++] = '\\'; out[o++] = 'n'; }
        else if (c >= 32 && c < 127) out[o++] = (char)c;
        else o += (size_t)snprintf(out + o, cap - o, "\\x%02x", c);
    }
    out[o] = 0;
}

typedef struct { size_t off; int len; long long cnt; int *sym; } Word;

/* Learn up to max_merges merges from txt. Works on the DISTINCT chunks with counts, so the cost
 * depends on the number of distinct words, not on the size of the text. */
static void tok_train(Tokenizer *tk, const unsigned char *txt, size_t n, int max_merges, int verbose) {
    tok_free(tk);
    if (n > BPE_SAMPLE) n = BPE_SAMPLE;
    if (max_merges <= 0 || n == 0) { tok_finalize(tk); return; }
    size_t cap = 1 << 14, nw = 0, wcap = 1024;
    int *tab = calloc(cap, sizeof(int)); Word *w = malloc(wcap * sizeof *w);
    for (size_t i = 0; i < n; ) {                                    /* 1. count distinct chunks */
        size_t e = chunk_end(txt, n, i); int len = (int)(e - i);
        size_t s = fnv1a(txt + i, (size_t)len) & (cap - 1);
        while (tab[s]) { Word *x = &w[tab[s] - 1]; if (x->len == len && !memcmp(txt + x->off, txt + i, (size_t)len)) break; s = (s + 1) & (cap - 1); }
        if (tab[s]) w[tab[s] - 1].cnt++;
        else {
            if (nw == wcap) { wcap *= 2; w = realloc(w, wcap * sizeof *w); }
            w[nw] = (Word){ i, len, 1, NULL }; tab[s] = (int)++nw;
            if (nw * 2 > cap) {
                cap *= 2; free(tab); tab = calloc(cap, sizeof(int));
                for (size_t k = 0; k < nw; k++) {
                    size_t s2 = fnv1a(txt + w[k].off, (size_t)w[k].len) & (cap - 1);
                    while (tab[s2]) s2 = (s2 + 1) & (cap - 1);
                    tab[s2] = (int)k + 1;
                }
            }
        }
        i = e;
    }
    free(tab);
    size_t tot = 0;
    for (size_t k = 0; k < nw; k++) {
        w[k].sym = malloc((size_t)w[k].len * sizeof(int));
        for (int j = 0; j < w[k].len; j++) w[k].sym[j] = txt[w[k].off + (size_t)j];
        tot += (size_t)w[k].len;
    }
    size_t pcap = 1024; while (pcap < 2 * tot + 16) pcap <<= 1;
    uint64_t *pk = malloc(pcap * sizeof *pk); long long *pc = malloc(pcap * sizeof *pc);
    int *ma = malloc((size_t)max_merges * sizeof(int)), *mb = malloc((size_t)max_merges * sizeof(int)), nm = 0;
    for (int m = 0; m < max_merges; m++) {                           /* 2. repeatedly merge the commonest pair */
        memset(pk, 0xFF, pcap * sizeof *pk);
        for (size_t k = 0; k < nw; k++) for (int j = 0; j + 1 < w[k].len; j++) {
            uint64_t key = pair_key(w[k].sym[j], w[k].sym[j + 1]); size_t s = pair_hash(key) & (pcap - 1);
            while (pk[s] != ~0ULL && pk[s] != key) s = (s + 1) & (pcap - 1);
            if (pk[s] == ~0ULL) { pk[s] = key; pc[s] = 0; }
            pc[s] += w[k].cnt;
        }
        uint64_t bk = ~0ULL; long long bc = 0;
        for (size_t s = 0; s < pcap; s++)
            if (pk[s] != ~0ULL && (pc[s] > bc || (pc[s] == bc && pk[s] < bk))) { bc = pc[s]; bk = pk[s]; }
        if (bc < 2) break;                                           /* nothing left that repeats */
        int a = (int)(bk >> 32), b = (int)(bk & 0xFFFFFFFFu), id = 256 + m;
        ma[m] = a; mb[m] = b; nm++;
        for (size_t k = 0; k < nw; k++) {
            int *sy = w[k].sym, L = w[k].len, o = 0;
            for (int j = 0; j < L; ) {
                if (j + 1 < L && sy[j] == a && sy[j + 1] == b) { sy[o++] = id; j += 2; } else sy[o++] = sy[j++];
            }
            w[k].len = o;
        }
    }
    if (nm) { tk->nm = nm; tk->ma = ma; tk->mb = mb; } else { free(ma); free(mb); }
    tok_finalize(tk);
    if (verbose) {
        printf("bpe: learned %d merges (vocab %d) from %zu bytes, %zu distinct chunks%s\n", nm, 256 + nm, n, nw,
               nm < max_merges ? " (ran out of repeating pairs)" : "");
        printf("bpe: first merges:");
        for (int m = 0; m < nm && m < 8; m++) { char s[48]; tok_show(tk, 256 + m, s, sizeof s); printf(" \"%s\"", s); }
        printf("\n");
    }
    for (size_t k = 0; k < nw; k++) free(w[k].sym);
    free(w); free(pk); free(pc);
}

/* Encode s[0..n) into out (capacity >= n). Returns the number of tokens. */
static size_t tok_encode(const Tokenizer *t, const unsigned char *s, size_t n, int *out) {
    size_t no = 0; int buf[MAXCHUNK];
    for (size_t i = 0; i < n; ) {
        size_t e = chunk_end(s, n, i); int len = (int)(e - i);
        for (int k = 0; k < len; k++) buf[k] = s[i + (size_t)k];
        while (t->nm && len > 1) {                                   /* apply the lowest-rank merge present */
            int best = -1, bi = -1;
            for (int k = 0; k + 1 < len; k++) {
                int r = tok_rank(t, buf[k], buf[k + 1]);
                if (r >= 0 && (best < 0 || r < best)) { best = r; bi = k; }
            }
            if (bi < 0) break;
            buf[bi] = 256 + best; memmove(buf + bi + 1, buf + bi + 2, (size_t)(len - bi - 2) * sizeof(int)); len--;
        }
        for (int k = 0; k < len; k++) out[no++] = buf[k];
        i = e;
    }
    return no;
}

/* ------------------------------------------------------------------ model layout */
/* vocab, max seq, width, heads, max layers; sparse attention: window (0 = dense), stride (0 = off), sink */
typedef struct { int V, T, C, NH, L, win, stride, sink; } Config;

typedef struct {
    real *wte, *lnfw, *lnfb;
    struct { real *ln1w, *ln1b, *qkvw, *qkvb, *apw, *apb, *ln2w, *ln2b, *fcw, *fcb, *fpw, *fpb; } l[MAXL];
} Ptrs;

/* Walk the parameter layout. With base == NULL it only counts. Layer tensors are contiguous. */
static size_t layout(Ptrs *p, const Config *c, real *base) {
    size_t n = 0, C = c->C;
#define TAKE(ptr, len) do { if (base) (ptr) = base + n; n += (len); } while (0)
    TAKE(p->wte, (size_t)c->V * C);
    for (int l = 0; l < c->L; l++) {
        TAKE(p->l[l].ln1w, C);       TAKE(p->l[l].ln1b, C);
        TAKE(p->l[l].qkvw, 3 * C * C); TAKE(p->l[l].qkvb, 3 * C);
        TAKE(p->l[l].apw, C * C);    TAKE(p->l[l].apb, C);
        TAKE(p->l[l].ln2w, C);       TAKE(p->l[l].ln2b, C);
        TAKE(p->l[l].fcw, 4 * C * C); TAKE(p->l[l].fcb, 4 * C);
        TAKE(p->l[l].fpw, 4 * C * C); TAKE(p->l[l].fpb, C);
    }
    TAKE(p->lnfw, C); TAKE(p->lnfb, C);
#undef TAKE
    return n;
}
static size_t layer_size(const Config *c) { size_t C = c->C; return 12 * C * C + 13 * C; }

typedef struct {
    Config c; size_t n; real *params, *grads, *m, *v; Ptrs P, G;
    int mixed;              /* 1 = hidden unit j uses activation j % NACT, 0 = every unit is GELU */
    unsigned char *act;     /* activation id per hidden unit (4*C entries), shared by all layers */
    int abl_l, abl_j;       /* analysis hook: silence hidden unit abl_j of layer abl_l (abl_l = -1: off) */
    real *rcos, *rsin;      /* RoPE tables, [T][head_size/2] */
    Tokenizer tok;
} Model;

static void fill_normal(real *p, size_t n, double sd) { for (size_t i = 0; i < n; i++) p[i] = (real)(sd * rnd_normal()); }
static void fill_const(real *p, size_t n, double x) { for (size_t i = 0; i < n; i++) p[i] = (real)x; }

static void model_init(Model *M, const Config *c, double sd) {
    M->c = *c; M->mixed = 0; M->abl_l = -1; M->abl_j = 0; M->act = calloc((size_t)4 * c->C, 1);
    memset(&M->tok, 0, sizeof M->tok);
    M->n = layout(&M->P, c, NULL);
    M->params = calloc(M->n, sizeof(real)); M->grads = calloc(M->n, sizeof(real));
    M->m = calloc(M->n, sizeof(real));      M->v = calloc(M->n, sizeof(real));
    layout(&M->P, c, M->params); layout(&M->G, c, M->grads);
    size_t C = c->C;
    fill_normal(M->P.wte, (size_t)c->V * C, sd);
    for (int l = 0; l < c->L; l++) {
        fill_const(M->P.l[l].ln1w, C, 1); fill_const(M->P.l[l].ln2w, C, 1);
        fill_normal(M->P.l[l].qkvw, 3 * C * C, sd);
        fill_normal(M->P.l[l].fcw, 4 * C * C, sd);
        /* apw, fpw, and all biases stay 0: every block starts as the identity function */
    }
    fill_const(M->P.lnfw, C, 1);
    int hs = c->C / c->NH, h2 = hs / 2;                         /* rotary tables: angle = pos * base^(-2i/hs) */
    M->rcos = malloc(((size_t)c->T * h2 + 1) * sizeof(real)); M->rsin = malloc(((size_t)c->T * h2 + 1) * sizeof(real));
    for (int t = 0; t < c->T; t++) for (int i = 0; i < h2; i++) {
        double ang = t * pow(ROPE_BASE, -2.0 * i / hs);
        M->rcos[(size_t)t * h2 + i] = (real)cos(ang); M->rsin[(size_t)t * h2 + i] = (real)sin(ang);
    }
}

static void set_act_mode(Model *M, int mixed) {
    M->mixed = mixed;
    for (int j = 0; j < 4 * M->c.C; j++) M->act[j] = mixed ? (unsigned char)(j % NACT) : 0;
}

/* ------------------------------------------------------------------ sparse attention pattern */
/* Query t may attend to key j <= t when: it is within the last `win` tokens, or among the first
 * `sink` tokens, or (t - j) is a multiple of `stride`. win <= 0 means dense. */
typedef struct { int win, stride, sink, km; } Sparse;     /* km = most keys any one query can have */

static int sparse_km(int T, int win, int stride, int sink) {
    if (win <= 0 || win >= T) return T;
    int k = win + sink + (stride > 0 ? T / stride : 0) + 1;
    return k < T ? k : T;
}
/* Write the allowed keys of query t into idx in increasing order; returns how many.
 * Costs O(number of keys), not O(t). */
static int sparse_keys(int t, int win, int stride, int sink, int *idx) {
    int n = 0;
    if (win <= 0 || t < win) { for (int j = 0; j <= t; j++) idx[n++] = j; return n; }
    int lo = t - win + 1;                                      /* the window is [lo, t], lo >= 1 here */
    for (int j = 0; j < sink && j < lo; j++) idx[n++] = j;     /* sinks below the window */
    if (stride > 0) {                                          /* t - k*stride, in [sink, lo) */
        int kmin = (t - lo) / stride + 1, kmax = t >= sink ? (t - sink) / stride : -1;
        for (int k = kmax; k >= kmin; k--) idx[n++] = t - k * stride;
    }
    for (int j = lo; j <= t; j++) idx[n++] = j;
    return n;
}

/* ------------------------------------------------------------------ per-unit activation functions */
static const char *ACT_NAMES[NACT] = { "gelu", "relu2", "tanh", "silu", "linear", "sigmoid" };

static real act_f(int a, real x) {
    switch (a) {
    case 0: return (real)0.5 * x * (1 + tanh((real)0.7978845608028654 * (x + (real)0.044715 * x * x * x)));
    case 1: return x > 0 ? x * x : 0;                                  /* squared ReLU */
    case 2: return tanh(x);
    case 3: return x / (1 + exp(-x));                                  /* SiLU / swish */
    case 4: return x;                                                  /* linear */
    default: return 1 / (1 + exp(-x));                                 /* sigmoid */
    }
}
static real act_d(int a, real x) {                                     /* derivative wrt x */
    switch (a) {
    case 0: { real th = tanh((real)0.7978845608028654 * (x + (real)0.044715 * x * x * x));
              return (real)0.5 * (1 + th) + x * (real)0.5 * (1 - th * th) * (real)0.7978845608028654
                     * (1 + 3 * (real)0.044715 * x * x); }
    case 1: return x > 0 ? 2 * x : 0;
    case 2: { real t = tanh(x); return 1 - t * t; }
    case 3: { real sg = 1 / (1 + exp(-x)); return sg * (1 + x * (1 - sg)); }
    case 4: return 1;
    default: { real sg = 1 / (1 + exp(-x)); return sg * (1 - sg); }
    }
}

/* ------------------------------------------------------------------ kernels (forward) */
static void encoder_forward(real *out, const int *tok, const real *wte, int B, int T, int C) {
    for (int b = 0; b < B; b++) for (int t = 0; t < T; t++) {
        real *o = out + ((size_t)b * T + t) * C; const real *e = wte + (size_t)tok[b * T + t] * C;
        for (int i = 0; i < C; i++) o[i] = e[i];
    }
}
/* Rotate one head vector (hs dims = hs/2 pairs, split-half layout) by the angle in cs/sn.
 * sgn = +1 rotates forward, -1 undoes it (used on gradients: the inverse of a rotation is its transpose). */
static void rope_head(real *x, int hs, const real *cs, const real *sn, real sgn) {
    int h2 = hs / 2;
    for (int i = 0; i < h2; i++) {
        real a = x[i], b = x[i + h2], c = cs[i], s = sgn * sn[i];
        x[i] = a * c - b * s; x[i + h2] = a * s + b * c;
    }
}
/* Rotate the q and k parts of every row of a (B,T,3C) qkv buffer, in place. */
static void rope_rows(real *qkv, int B, int T, int C, int NH, const real *cs, const real *sn, real sgn) {
    int hs = C / NH, h2 = hs / 2;
    #pragma omp parallel for collapse(2)
    for (int b = 0; b < B; b++) for (int t = 0; t < T; t++) {
        real *row = qkv + ((size_t)b * T + t) * 3 * C;
        for (int h = 0; h < NH; h++) {
            rope_head(row + h * hs, hs, cs + (size_t)t * h2, sn + (size_t)t * h2, sgn);
            rope_head(row + C + h * hs, hs, cs + (size_t)t * h2, sn + (size_t)t * h2, sgn);
        }
    }
}
static void layernorm_forward(real *out, real *mean, real *rstd, const real *inp, const real *w, const real *b, int N, int C) {
    #pragma omp parallel for
    for (int n = 0; n < N; n++) {
        const real *x = inp + (size_t)n * C; real m = 0, v = 0;
        for (int i = 0; i < C; i++) m += x[i];
        m /= C;
        for (int i = 0; i < C; i++) v += (x[i] - m) * (x[i] - m);
        real s = 1 / sqrt(v / C + (real)1e-5);
        real *o = out + (size_t)n * C;
        for (int i = 0; i < C; i++) o[i] = (x[i] - m) * s * w[i] + b[i];
        mean[n] = m; rstd[n] = s;
    }
}
/* out[n,j] = sum_i inp[n,i] * W[j,i] + bias[j]      (W is stored (Cout, Cin)) */
static void matmul_forward(real *out, const real *inp, const real *W, const real *bias, int N, int Ci, int Co) {
    #pragma omp parallel for
    for (int n = 0; n < N; n++) {
        const real *x = inp + (size_t)n * Ci; real *o = out + (size_t)n * Co;
        for (int j = 0; j < Co; j++) {
            const real *w = W + (size_t)j * Ci; real s = bias ? bias[j] : 0;
            #pragma omp simd reduction(+:s)
            for (int i = 0; i < Ci; i++) s += x[i] * w[i];
            o[j] = s;
        }
    }
}
/* Sparse causal attention. att holds, for every (b, head, t), the softmax weights of that query's
 * selected keys only: row length sp.km instead of T (n <= km entries are used). */
static void attention_forward(real *out, real *att, const real *qkv, int B, int T, int C, int NH, Sparse sp) {
    int hs = C / NH; real scale = 1 / sqrt((real)hs);
    #pragma omp parallel for collapse(3)
    for (int b = 0; b < B; b++) for (int t = 0; t < T; t++) for (int h = 0; h < NH; h++) {
        int idx[MAXT]; int n = sparse_keys(t, sp.win, sp.stride, sp.sink, idx);
        const real *q = qkv + ((size_t)b * T + t) * 3 * C + h * hs;
        real *a = att + (((size_t)b * NH + h) * T + t) * sp.km;
        real mx = -1e30;
        for (int ci = 0; ci < n; ci++) {
            const real *k = qkv + ((size_t)b * T + idx[ci]) * 3 * C + C + h * hs; real s = 0;
            for (int i = 0; i < hs; i++) s += q[i] * k[i];
            a[ci] = s * scale; if (a[ci] > mx) mx = a[ci];
        }
        real sum = 0;
        for (int ci = 0; ci < n; ci++) { a[ci] = exp(a[ci] - mx); sum += a[ci]; }
        for (int ci = 0; ci < n; ci++) a[ci] /= sum;
        real *o = out + ((size_t)b * T + t) * C + h * hs;
        for (int i = 0; i < hs; i++) o[i] = 0;
        for (int ci = 0; ci < n; ci++) {
            const real *v = qkv + ((size_t)b * T + idx[ci]) * 3 * C + 2 * C + h * hs;
            for (int i = 0; i < hs; i++) o[i] += a[ci] * v[i];
        }
    }
}
static void act_forward(real *out, const real *inp, int rows, int H, const unsigned char *act) {
    #pragma omp parallel for
    for (int r = 0; r < rows; r++) {
        const real *x = inp + (size_t)r * H; real *o = out + (size_t)r * H;
        for (int j = 0; j < H; j++) o[j] = act_f(act[j], x[j]);
    }
}
static void residual_forward(real *out, const real *a, const real *b, size_t N) { for (size_t i = 0; i < N; i++) out[i] = a[i] + b[i]; }

/* ------------------------------------------------------------------ kernels (backward) */
static void encoder_backward(real *dwte, const real *dout, const int *tok, int B, int T, int C) {
    for (int b = 0; b < B; b++) for (int t = 0; t < T; t++) {
        const real *d = dout + ((size_t)b * T + t) * C; real *e = dwte + (size_t)tok[b * T + t] * C;
        for (int i = 0; i < C; i++) e[i] += d[i];
    }
}
static void layernorm_backward(real *dinp, real *dw, real *db, const real *dout, const real *inp,
                               const real *w, const real *mean, const real *rstd, int N, int C) {
    for (int n = 0; n < N; n++) {
        const real *d = dout + (size_t)n * C, *x = inp + (size_t)n * C; real *di = dinp + (size_t)n * C;
        real m = mean[n], s = rstd[n], a = 0, b = 0;
        for (int i = 0; i < C; i++) { real nm = (x[i] - m) * s, dn = w[i] * d[i]; a += dn; b += dn * nm; }
        a /= C; b /= C;
        for (int i = 0; i < C; i++) {
            real nm = (x[i] - m) * s, dn = w[i] * d[i];
            db[i] += d[i]; dw[i] += nm * d[i];
            di[i] += (dn - a - nm * b) * s;
        }
    }
}
/* dW or dB may be NULL (frozen); dinp may be NULL. Everything accumulates (+=). */
static void matmul_backward(real *dinp, real *dW, real *dB, const real *dout, const real *inp, const real *W,
                            int N, int Ci, int Co) {
    if (dinp) {
        #pragma omp parallel for
        for (int n = 0; n < N; n++) {
            real *di = dinp + (size_t)n * Ci;
            for (int j = 0; j < Co; j++) {
                real g = dout[(size_t)n * Co + j]; const real *w = W + (size_t)j * Ci;
                for (int i = 0; i < Ci; i++) di[i] += g * w[i];
            }
        }
    }
    if (dW || dB) {
        #pragma omp parallel for
        for (int j = 0; j < Co; j++) {
            real *dw = dW ? dW + (size_t)j * Ci : NULL, db = 0;
            for (int n = 0; n < N; n++) {
                real g = dout[(size_t)n * Co + j]; db += g;
                if (dw) { const real *x = inp + (size_t)n * Ci; for (int i = 0; i < Ci; i++) dw[i] += g * x[i]; }
            }
            if (dB) dB[j] += db;
        }
    }
}
/* Gradient w.r.t. the (already rotated) q, k and v. The caller undoes the rotation on dq, dk. */
static void attention_backward(real *dqkv, const real *dout, const real *qkv, const real *att, int B, int T, int C, int NH, Sparse sp) {
    int hs = C / NH; real scale = 1 / sqrt((real)hs);
    #pragma omp parallel for collapse(2)
    for (int b = 0; b < B; b++) for (int h = 0; h < NH; h++) {
        real datt[MAXT]; int idx[MAXT];
        for (int t = 0; t < T; t++) {
            int n = sparse_keys(t, sp.win, sp.stride, sp.sink, idx);
            const real *a = att + (((size_t)b * NH + h) * T + t) * sp.km;
            const real *d = dout + ((size_t)b * T + t) * C + h * hs;
            const real *q = qkv + ((size_t)b * T + t) * 3 * C + h * hs;
            real *dq = dqkv + ((size_t)b * T + t) * 3 * C + h * hs;
            real dot = 0;
            for (int ci = 0; ci < n; ci++) {
                const real *v = qkv + ((size_t)b * T + idx[ci]) * 3 * C + 2 * C + h * hs;
                real *dv = dqkv + ((size_t)b * T + idx[ci]) * 3 * C + 2 * C + h * hs;
                real s = 0;
                for (int i = 0; i < hs; i++) { s += d[i] * v[i]; dv[i] += a[ci] * d[i]; }
                datt[ci] = s; dot += a[ci] * s;
            }
            for (int ci = 0; ci < n; ci++) {
                const real *k = qkv + ((size_t)b * T + idx[ci]) * 3 * C + C + h * hs;
                real *dk = dqkv + ((size_t)b * T + idx[ci]) * 3 * C + C + h * hs;
                real g = a[ci] * (datt[ci] - dot) * scale;      /* softmax backward, then scale */
                for (int i = 0; i < hs; i++) { dq[i] += g * k[i]; dk[i] += g * q[i]; }
            }
        }
    }
}
static void act_backward(real *dinp, const real *inp, const real *dout, int rows, int H, const unsigned char *act) {
    #pragma omp parallel for
    for (int r = 0; r < rows; r++) {
        size_t o = (size_t)r * H;
        for (int j = 0; j < H; j++) dinp[o + j] += act_d(act[j], inp[o + j]) * dout[o + j];
    }
}

/* ------------------------------------------------------------------ activations */
typedef struct { real *ln1, *ln1m, *ln1r, *qkv, *atty, *att, *ap, *res2, *ln2, *ln2m, *ln2r, *fch, *fchg, *fp, *res3; } LayerActs;
typedef struct {
    int B, T, n_act, first_train, km; size_t bytes;
    real *enc, *last, *lnf, *lnfm, *lnfr, *logits, *probs;
    real *dres, *dlnf, *dfchg, *dfch, *dln2, *datty, *dqkv, *dln1;
    LayerActs scratch, own[MAXL], *la[MAXL];
    void *blocks[4096]; int nb;
} Acts;

static real *aalloc(Acts *a, size_t n) { real *p = calloc(n, sizeof(real)); a->blocks[a->nb++] = p; a->bytes += n * sizeof(real); return p; }
static void layer_alloc(Acts *a, LayerActs *L, const Config *c) {
    size_t BT = (size_t)a->B * a->T, C = c->C, NH = c->NH, T = a->T;
    L->ln1 = aalloc(a, BT * C); L->ln1m = aalloc(a, BT); L->ln1r = aalloc(a, BT);
    L->qkv = aalloc(a, BT * 3 * C); L->atty = aalloc(a, BT * C);
    L->att = aalloc(a, (size_t)a->B * NH * T * a->km);          /* km < T when attention is sparse */
    L->ap = aalloc(a, BT * C); L->res2 = aalloc(a, BT * C);
    L->ln2 = aalloc(a, BT * C); L->ln2m = aalloc(a, BT); L->ln2r = aalloc(a, BT);
    L->fch = aalloc(a, BT * 4 * C); L->fchg = aalloc(a, BT * 4 * C); L->fp = aalloc(a, BT * C); L->res3 = aalloc(a, BT * C);
}
/* Layers below first_train share one scratch buffer (their activations are never needed again). */
static void acts_alloc(Acts *a, const Config *c, int B, int T, int n_act, int first_train, int training) {
    memset(a, 0, sizeof(*a));
    a->B = B; a->T = T; a->n_act = n_act; a->first_train = first_train;
    a->km = sparse_km(T, c->win, c->stride, c->sink);
    size_t BT = (size_t)B * T, C = c->C, V = c->V;
    a->enc = aalloc(a, BT * C); a->lnf = aalloc(a, BT * C); a->lnfm = aalloc(a, BT); a->lnfr = aalloc(a, BT);
    a->logits = aalloc(a, BT * V); a->probs = aalloc(a, BT * V);
    layer_alloc(a, &a->scratch, c);
    for (int l = 0; l < n_act; l++) {
        if (l < first_train) a->la[l] = &a->scratch;
        else { layer_alloc(a, &a->own[l], c); a->la[l] = &a->own[l]; }
    }
    if (training) {
        a->dres = aalloc(a, BT * C); a->dlnf = aalloc(a, BT * C); a->dfchg = aalloc(a, BT * 4 * C);
        a->dfch = aalloc(a, BT * 4 * C); a->dln2 = aalloc(a, BT * C); a->datty = aalloc(a, BT * C);
        a->dqkv = aalloc(a, BT * 3 * C); a->dln1 = aalloc(a, BT * C);
    }
}
static void acts_free(Acts *a) { for (int i = 0; i < a->nb; i++) free(a->blocks[i]); a->nb = 0; }

/* ------------------------------------------------------------------ forward / backward */
static Sparse sparse_of(const Config *c, const Acts *a) {
    Sparse sp = { c->win, c->stride, c->sink, a->km };
    if (a->km < sparse_km(a->T, c->win, c->stride, c->sink)) {      /* attention rows would overflow */
        fprintf(stderr, "internal error: activation buffers were allocated for a different attention pattern\n"); abort(); }
    return sp;
}
static real forward(Model *M, Acts *a, const int *tok, const int *tgt) {
    const Config *c = &M->c; const Ptrs *P = &M->P;
    int B = a->B, T = a->T, C = c->C, V = c->V, NH = c->NH, BT = B * T;
    Sparse sp = sparse_of(c, a);
    encoder_forward(a->enc, tok, P->wte, B, T, C);
    real *inp = a->enc;
    for (int l = 0; l < a->n_act; l++) {
        LayerActs *L = a->la[l];
        layernorm_forward(L->ln1, L->ln1m, L->ln1r, inp, P->l[l].ln1w, P->l[l].ln1b, BT, C);
        matmul_forward(L->qkv, L->ln1, P->l[l].qkvw, P->l[l].qkvb, BT, C, 3 * C);
        rope_rows(L->qkv, B, T, C, NH, M->rcos, M->rsin, 1);       /* q and k now carry their position */
        attention_forward(L->atty, L->att, L->qkv, B, T, C, NH, sp);
        matmul_forward(L->ap, L->atty, P->l[l].apw, P->l[l].apb, BT, C, C);
        residual_forward(L->res2, inp, L->ap, (size_t)BT * C);   /* last use of inp: scratch aliasing is safe */
        layernorm_forward(L->ln2, L->ln2m, L->ln2r, L->res2, P->l[l].ln2w, P->l[l].ln2b, BT, C);
        matmul_forward(L->fch, L->ln2, P->l[l].fcw, P->l[l].fcb, BT, C, 4 * C);
        act_forward(L->fchg, L->fch, BT, 4 * C, M->act);
        if (M->abl_l == l)                                   /* analysis: silence one hidden unit */
            for (int n = 0; n < BT; n++) L->fchg[(size_t)n * 4 * C + M->abl_j] = 0;
        matmul_forward(L->fp, L->fchg, P->l[l].fpw, P->l[l].fpb, BT, 4 * C, C);
        residual_forward(L->res3, L->res2, L->fp, (size_t)BT * C);
        inp = L->res3;
    }
    a->last = inp;
    layernorm_forward(a->lnf, a->lnfm, a->lnfr, inp, P->lnfw, P->lnfb, BT, C);
    matmul_forward(a->logits, a->lnf, P->wte, NULL, BT, C, V);     /* tied output head */
    if (!tgt) return 0;
    real loss = 0;
    for (int n = 0; n < BT; n++) {
        const real *x = a->logits + (size_t)n * V; real *pr = a->probs + (size_t)n * V, mx = x[0], sum = 0;
        for (int i = 1; i < V; i++) if (x[i] > mx) mx = x[i];
        for (int i = 0; i < V; i++) { pr[i] = exp(x[i] - mx); sum += pr[i]; }
        for (int i = 0; i < V; i++) pr[i] /= sum;
        loss -= log(pr[tgt[n]]);
    }
    return loss / BT;
}

/* Gradients accumulate into M->grads. Stops at layer first_train; embeddings only if train_emb. */
static void backward(Model *M, Acts *a, const int *tok, const int *tgt, int train_emb, real gscale) {
    const Config *c = &M->c; const Ptrs *P = &M->P, *G = &M->G;
    int B = a->B, T = a->T, C = c->C, V = c->V, NH = c->NH, BT = B * T, ft = a->first_train;
    Sparse sp = sparse_of(c, a);
    for (int n = 0; n < BT; n++) {                                   /* dlogits = (p - onehot) / BT */
        real *pr = a->probs + (size_t)n * V;
        for (int i = 0; i < V; i++) pr[i] *= gscale / BT;
        pr[tgt[n]] -= gscale / BT;
    }
    memset(a->dlnf, 0, sizeof(real) * BT * C); memset(a->dres, 0, sizeof(real) * BT * C);
    matmul_backward(a->dlnf, train_emb ? G->wte : NULL, NULL, a->probs, a->lnf, P->wte, BT, C, V);
    layernorm_backward(a->dres, G->lnfw, G->lnfb, a->dlnf, a->last, P->lnfw, a->lnfm, a->lnfr, BT, C);
    for (int l = a->n_act - 1; l >= ft; l--) {
        LayerActs *L = a->la[l]; real *inp = (l == 0) ? a->enc : a->la[l - 1]->res3;
        memset(a->dfchg, 0, sizeof(real) * BT * 4 * C); memset(a->dln2, 0, sizeof(real) * BT * C);
        matmul_backward(a->dfchg, G->l[l].fpw, G->l[l].fpb, a->dres, L->fchg, P->l[l].fpw, BT, 4 * C, C);
        memset(a->dfch, 0, sizeof(real) * BT * 4 * C);
        act_backward(a->dfch, L->fch, a->dfchg, BT, 4 * C, M->act);
        matmul_backward(a->dln2, G->l[l].fcw, G->l[l].fcb, a->dfch, L->ln2, P->l[l].fcw, BT, C, 4 * C);
        layernorm_backward(a->dres, G->l[l].ln2w, G->l[l].ln2b, a->dln2, L->res2, P->l[l].ln2w, L->ln2m, L->ln2r, BT, C);
        memset(a->datty, 0, sizeof(real) * BT * C); memset(a->dqkv, 0, sizeof(real) * BT * 3 * C);
        memset(a->dln1, 0, sizeof(real) * BT * C);
        matmul_backward(a->datty, G->l[l].apw, G->l[l].apb, a->dres, L->atty, P->l[l].apw, BT, C, C);
        attention_backward(a->dqkv, a->datty, L->qkv, L->att, B, T, C, NH, sp);
        rope_rows(a->dqkv, B, T, C, NH, M->rcos, M->rsin, -1);     /* undo the rotation on dq, dk */
        matmul_backward(a->dln1, G->l[l].qkvw, G->l[l].qkvb, a->dqkv, L->ln1, P->l[l].qkvw, BT, C, 3 * C);
        layernorm_backward(a->dres, G->l[l].ln1w, G->l[l].ln1b, a->dln1, inp, P->l[l].ln1w, L->ln1m, L->ln1r, BT, C);
    }
    if (train_emb) encoder_backward(G->wte, a->dres, tok, B, T, C);
}

/* ------------------------------------------------------------------ optimizer */
typedef struct { size_t off, len; } Range;
static int trainable_ranges(Model *M, int ft, int n_act, int train_emb, Range *r) {
    int n = 0; const Config *c = &M->c; real *base = M->params;
    if (train_emb) r[n++] = (Range){ (size_t)(M->P.wte - base), (size_t)c->V * c->C };
    for (int l = ft; l < n_act; l++) r[n++] = (Range){ (size_t)(M->P.l[l].ln1w - base), layer_size(c) };
    r[n++] = (Range){ (size_t)(M->P.lnfw - base), (size_t)2 * c->C };
    return n;
}
static void adamw_step(Model *M, const Range *r, int nr, real lr, int t, real wd, real clip) {
    double sq = 0;
    for (int k = 0; k < nr; k++) for (size_t i = 0; i < r[k].len; i++) { double g = M->grads[r[k].off + i]; sq += g * g; }
    real norm = sqrt((real)sq), coef = (clip > 0 && norm > clip) ? clip / norm : 1;
    const real b1 = 0.9, b2 = 0.95, eps = 1e-8;
    real c1 = 1 - pow(b1, t), c2 = 1 - pow(b2, t);
    for (int k = 0; k < nr; k++) for (size_t i = 0; i < r[k].len; i++) {
        size_t j = r[k].off + i; real g = M->grads[j] * coef;
        M->m[j] = b1 * M->m[j] + (1 - b1) * g; M->v[j] = b2 * M->v[j] + (1 - b2) * g * g;
        M->params[j] -= lr * ((M->m[j] / c1) / (sqrt(M->v[j] / c2) + eps) + wd * M->params[j]);
    }
}

/* ------------------------------------------------------------------ stacking */
static void grow_copy(Model *M, int old, int new_) {
    size_t ls = layer_size(&M->c);
    for (int i = old; i < new_; i++) memcpy(M->P.l[i].ln1w, M->P.l[i - old].ln1w, ls * sizeof(real));
}

/* ------------------------------------------------------------------ data */
/* raw = the text as bytes; data = the same text as token ids (made by tokenize_data) */
static unsigned char *raw; static size_t nraw;
static int *data; static size_t ndata;
static void raw_set(unsigned char *b, size_t n) {          /* takes ownership of b; drops stale tokens */
    free(raw); free(data); data = NULL; ndata = 0; raw = b; nraw = n;
}
static void make_synthetic(size_t n) {
    const char *S[] = {"the cat", "a dog", "the bird", "a fox", "my friend", "the old man"};
    const char *Vb[] = {"sat on", "ran to", "looked at", "jumped on", "walked past", "slept near"};
    const char *O[] = {"the mat.", "a tree.", "the sun.", "a hill.", "the river.", "an old house."};
    unsigned char *buf = malloc(n + 128); size_t len = 0;
    while (len < n) len += (size_t)sprintf((char *)buf + len, "%s %s %s ", S[rnd32() % 6], Vb[rnd32() % 6], O[rnd32() % 6]);
    raw_set(buf, len);
}
static int try_load_file(const char *path) {                 /* 0 = ok, -1 = failed (nothing changed) */
    FILE *f = fopen(path, "rb"); if (!f) return -1;
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    if (n <= 0) { fclose(f); return -1; }
    unsigned char *b = malloc((size_t)n);
    if (fread(b, 1, (size_t)n, f) != (size_t)n) { fclose(f); free(b); return -1; }
    fclose(f);
    raw_set(b, (size_t)n); return 0;
}
static void load_file(const char *path) {
    if (try_load_file(path)) { fprintf(stderr, "cannot read %s (missing or empty)\n", path); exit(1); }
}
static void tokenize_data(const Tokenizer *tk) {
    free(data); data = malloc((nraw ? nraw : 1) * sizeof(int));
    ndata = tok_encode(tk, raw, nraw, data);
    printf("tokenized %zu bytes into %zu tokens (%.2f bytes/token)\n", nraw, ndata, ndata ? (double)nraw / (double)ndata : 0.0);
}
/* A model with a vocabulary above 256 but no merges yet learns its BPE merges from the first text it sees. */
static int ensure_tokenizer(Model *M) {
    if (M->c.V <= 256 || M->tok.nm > 0 || !nraw) return 0;
    tok_train(&M->tok, raw, nraw, M->c.V - 256, 1);
    return M->tok.nm > 0;
}
static void get_batch(int *x, int *y, int B, int T) {
    for (int b = 0; b < B; b++) {
        size_t o = rnd32() % (ndata - T - 1);
        for (int t = 0; t < T; t++) { x[b * T + t] = data[o + t]; y[b * T + t] = data[o + t + 1]; }
    }
}

/* ------------------------------------------------------------------ model <-> bytes */
/* file = "SGPT3" + 11 ints + 2*nmerges ints (the tokenizer) + parameters */
#define NHDR 11
static size_t model_hdr_bytes(const Model *M) { return 8 + NHDR * sizeof(int) + 2 * (size_t)M->tok.nm * sizeof(int); }
static void model_free(Model *M) {
    free(M->params); free(M->grads); free(M->m); free(M->v); free(M->act); free(M->rcos); free(M->rsin);
    tok_free(&M->tok); memset(M, 0, sizeof *M);
}
static unsigned char *model_to_buf(const Model *M, size_t *len) {
    size_t pb = M->n * sizeof(real), hb = model_hdr_bytes(M);
    unsigned char *b = malloc(hb + pb);
    int h[NHDR] = { M->c.V, M->c.T, M->c.C, M->c.NH, M->c.L, (int)sizeof(real), M->mixed,
                    M->c.win, M->c.stride, M->c.sink, M->tok.nm };
    memcpy(b, "SGPT3\0\0\0", 8); memcpy(b + 8, h, sizeof h);
    for (int m = 0; m < M->tok.nm; m++) {
        int ab[2] = { M->tok.ma[m], M->tok.mb[m] };
        memcpy(b + 8 + sizeof h + (size_t)m * sizeof ab, ab, sizeof ab);
    }
    memcpy(b + hb, M->params, pb);
    *len = hb + pb; return b;
}
/* Size of the header of a model buffer, or 0 if it is not a valid SGPT3 buffer. */
static size_t buf_hdr_bytes(const unsigned char *b, size_t len) {
    size_t fixed = 8 + NHDR * sizeof(int);
    if (len < fixed || memcmp(b, "SGPT3", 5)) return 0;
    int nm; memcpy(&nm, b + 8 + (NHDR - 1) * sizeof(int), sizeof nm);
    if (nm < 0 || nm > MAXV) return 0;
    size_t hb = fixed + 2 * (size_t)nm * sizeof(int);
    return hb <= len ? hb : 0;
}
/* Returns 0 on success; on failure writes a message to err and returns -1 (never exits). */
static int model_from_buf(Model *M, const unsigned char *b, size_t len, char *err, size_t en) {
    if (len >= 5 && (!memcmp(b, "SGPT1", 5) || !memcmp(b, "SGPT2", 5))) {
        snprintf(err, en, "saved by an older version (byte-level, learned positions); it cannot be loaded, please retrain"); return -1; }
    size_t hb = buf_hdr_bytes(b, len);
    if (!hb) { snprintf(err, en, "not a model from this program, or truncated"); return -1; }
    int h[NHDR]; memcpy(h, b + 8, sizeof h);
    if (h[5] != (int)sizeof(real)) { snprintf(err, en, "saved with a different float size"); return -1; }
    Config c = { h[0], h[1], h[2], h[3], h[4], h[7], h[8], h[9] };
    int nm = h[10];
    if (c.V < 256 || c.V > MAXV || c.T < 2 || c.T > MAXT || c.C < 1 || c.C > 4096 || c.NH < 1 || c.C % c.NH || (c.C / c.NH) % 2 ||
        c.L < 1 || c.L > MAXL || c.win < 0 || c.stride < 0 || c.sink < 0 || nm > c.V - 256) {
        snprintf(err, en, "model header is invalid"); return -1; }
    Ptrs tmp; size_t n = layout(&tmp, &c, NULL);
    if (len != hb + n * sizeof(real)) { snprintf(err, en, "model data has the wrong size"); return -1; }
    Tokenizer tk; memset(&tk, 0, sizeof tk); tk.nm = nm;
    if (nm) {
        tk.ma = malloc((size_t)nm * sizeof(int)); tk.mb = malloc((size_t)nm * sizeof(int));
        for (int m = 0; m < nm; m++) {
            int ab[2]; memcpy(ab, b + 8 + sizeof h + (size_t)m * sizeof ab, sizeof ab); tk.ma[m] = ab[0]; tk.mb[m] = ab[1];
        }
    }
    if (tok_finalize(&tk)) { free(tk.ma); free(tk.mb); snprintf(err, en, "the stored tokenizer is invalid"); return -1; }
    model_init(M, &c, 0.02); set_act_mode(M, h[6]); memcpy(M->params, b + hb, n * sizeof(real));
    M->tok = tk;
    return 0;
}

/* ------------------------------------------------------------------ text + model database (SQLite + zstd) */
static void db_unavailable(void) {
    fprintf(stderr, "this build has no database support. Install libsqlite3-dev and libzstd-dev, then rebuild\n"
                    "with -DHAVE_DB and -lsqlite3 -lzstd (the CMake build does this automatically).\n");
}
#ifdef HAVE_DB
/* Table docs(...): training text, zstd chunks of ~1 MiB, de-duplicated by hash.
 * Table models(...): whole models, zstd-compressed after a byte-plane shuffle of the float weights. */
#define DB_CHUNK (1 << 20)
#define MODEL_ZLEVEL 6
static const int DB_ON = 1;
static sqlite3 *db_open(const char *path) {
    sqlite3 *db = NULL; char *err = NULL;
    if (sqlite3_open(path, &db) != SQLITE_OK) { fprintf(stderr, "cannot open database %s: %s\n", path, sqlite3_errmsg(db)); exit(1); }
    if (sqlite3_exec(db, "CREATE TABLE IF NOT EXISTS docs (id INTEGER PRIMARY KEY, name TEXT NOT NULL, "
                         "hash INTEGER NOT NULL UNIQUE, raw_bytes INTEGER NOT NULL, "
                         "added TEXT DEFAULT CURRENT_TIMESTAMP, data BLOB NOT NULL);"
                         "CREATE TABLE IF NOT EXISTS models (id INTEGER PRIMARY KEY, name TEXT NOT NULL, "
                         "layers INTEGER, width INTEGER, heads INTEGER, ctx INTEGER, mixed INTEGER, "
                         "raw_bytes INTEGER NOT NULL, saved TEXT DEFAULT CURRENT_TIMESTAMP, data BLOB NOT NULL);",
                     NULL, NULL, &err) != SQLITE_OK) { fprintf(stderr, "database error: %s\n", err); exit(1); }
    return db;
}
static sqlite3_stmt *db_prepare(sqlite3 *db, const char *sql) {
    sqlite3_stmt *st = NULL;
    if (sqlite3_prepare_v2(db, sql, -1, &st, NULL) != SQLITE_OK) { fprintf(stderr, "database error: %s\n", sqlite3_errmsg(db)); exit(1); }
    return st;
}
static void db_ingest(const char *dbpath, char **files, int nf, int level) {
    sqlite3 *db = db_open(dbpath);
    sqlite3_stmt *st = db_prepare(db, "INSERT OR IGNORE INTO docs(name, hash, raw_bytes, data) VALUES(?,?,?,?)");
    sqlite3_exec(db, "BEGIN", NULL, NULL, NULL);
    for (int i = 0; i < nf; i++) {
        FILE *f = fopen(files[i], "rb"); if (!f) { perror(files[i]); continue; }
        fseek(f, 0, SEEK_END); long fsz = ftell(f); fseek(f, 0, SEEK_SET);
        unsigned char *buf = malloc((size_t)fsz + 2); size_t n = fread(buf, 1, (size_t)fsz, f); fclose(f);
        if (n && buf[n - 1] != '\n') buf[n++] = '\n';          /* so chunks always end on a line boundary */
        size_t pos = 0, raw_tot = 0, comp_tot = 0; int chunk = 0, added = 0, skipped = 0;
        while (pos < n) {
            size_t len = n - pos > DB_CHUNK ? DB_CHUNK : n - pos, back = 0;
            if (pos + len < n) {                               /* not the last chunk: end it just after a newline */
                while (back < 4096 && back + 1 < len && buf[pos + len - 1 - back] != '\n') back++;
                if (buf[pos + len - 1 - back] == '\n') len -= back;
            }
            size_t cap = ZSTD_compressBound(len); unsigned char *z = malloc(cap);
            size_t zn = ZSTD_compress(z, cap, buf + pos, len, level);
            if (ZSTD_isError(zn)) { fprintf(stderr, "zstd error: %s\n", ZSTD_getErrorName(zn)); exit(1); }
            char name[512]; snprintf(name, sizeof name, "%s#%d", files[i], chunk++);
            sqlite3_reset(st);
            sqlite3_bind_text(st, 1, name, -1, SQLITE_TRANSIENT);
            sqlite3_bind_int64(st, 2, (sqlite3_int64)fnv1a(buf + pos, len));
            sqlite3_bind_int64(st, 3, (sqlite3_int64)len);
            sqlite3_bind_blob(st, 4, z, (int)zn, SQLITE_TRANSIENT);
            if (sqlite3_step(st) != SQLITE_DONE) { fprintf(stderr, "database error: %s\n", sqlite3_errmsg(db)); exit(1); }
            if (sqlite3_changes(db) > 0) { added++; raw_tot += len; comp_tot += zn; } else skipped++;
            free(z); pos += len;
        }
        printf("%s: %d chunk(s) added, %d duplicate(s) skipped; %.1f KB -> %.1f KB%s\n", files[i], added, skipped,
               raw_tot / 1e3, comp_tot / 1e3, comp_tot ? "" : " (nothing new)");
        free(buf);
    }
    sqlite3_exec(db, "COMMIT", NULL, NULL, NULL); sqlite3_finalize(st); sqlite3_close(db);
}
static void db_stats(const char *dbpath) {
    sqlite3 *db = db_open(dbpath);
    sqlite3_stmt *st = db_prepare(db, "SELECT COUNT(*), COALESCE(SUM(raw_bytes),0), COALESCE(SUM(LENGTH(data)),0) FROM docs");
    if (sqlite3_step(st) == SQLITE_ROW) {
        double raw = (double)sqlite3_column_int64(st, 1), comp = (double)sqlite3_column_int64(st, 2);
        printf("%s: %lld chunk(s), %.2f MB of text stored in %.2f MB (%.1fx smaller)\n", dbpath,
               (long long)sqlite3_column_int64(st, 0), raw / 1e6, comp / 1e6, comp > 0 ? raw / comp : 0.0);
    }
    sqlite3_finalize(st);
    st = db_prepare(db, "SELECT name, raw_bytes, LENGTH(data) FROM docs ORDER BY id LIMIT 20");
    while (sqlite3_step(st) == SQLITE_ROW)
        printf("  %-40s %9lld -> %8lld bytes\n", (const char *)sqlite3_column_text(st, 0),
               (long long)sqlite3_column_int64(st, 1), (long long)sqlite3_column_int64(st, 2));
    sqlite3_finalize(st); sqlite3_close(db);
}
/* Step to the next stored chunk and decompress it. Returns 0 when there are no more. */
static int db_next(sqlite3_stmt *st, unsigned char **out, size_t *len) {
    if (sqlite3_step(st) != SQLITE_ROW) return 0;
    size_t raw = (size_t)sqlite3_column_int64(st, 0);
    const void *blob = sqlite3_column_blob(st, 1); int bn = sqlite3_column_bytes(st, 1);
    *out = malloc(raw ? raw : 1);
    size_t got = ZSTD_decompress(*out, raw, blob, (size_t)bn);
    if (ZSTD_isError(got) || got != raw) { fprintf(stderr, "corrupt chunk in database\n"); exit(1); }
    *len = raw; return 1;
}
static int db_load_text(const char *dbpath) {                 /* 0 = ok, -1 = no text (message printed) */
    sqlite3 *db = db_open(dbpath);
    sqlite3_stmt *st = db_prepare(db, "SELECT COALESCE(SUM(raw_bytes),0), COUNT(*) FROM docs");
    sqlite3_step(st); size_t total = (size_t)sqlite3_column_int64(st, 0); long long nd = sqlite3_column_int64(st, 1);
    sqlite3_finalize(st);
    if (!total) { fprintf(stderr, "database %s has no training text; add some with --ingest (or /ingest)\n", dbpath); sqlite3_close(db); return -1; }
    unsigned char *tmp = malloc(total ? total : 1); size_t got = 0;
    st = db_prepare(db, "SELECT raw_bytes, data FROM docs ORDER BY id");
    unsigned char *buf; size_t len;
    while (db_next(st, &buf, &len)) {
        for (size_t i = 0; i < len && got < total; i++) tmp[got++] = buf[i];
        free(buf);
    }
    sqlite3_finalize(st); sqlite3_close(db);
    raw_set(tmp, got); printf("loaded %zu bytes of text from %lld chunk(s) in %s\n", got, nd, dbpath);
    return 0;
}
static void db_export(const char *dbpath, const char *outpath) {
    sqlite3 *db = db_open(dbpath); FILE *f = fopen(outpath, "wb"); if (!f) { perror(outpath); exit(1); }
    sqlite3_stmt *st = db_prepare(db, "SELECT raw_bytes, data FROM docs ORDER BY id");
    unsigned char *buf; size_t len, total = 0;
    while (db_next(st, &buf, &len)) { fwrite(buf, 1, len, f); total += len; free(buf); }
    fclose(f); sqlite3_finalize(st); sqlite3_close(db);
    printf("wrote %zu bytes to %s\n", total, outpath);
}

/* ---- stored models ---- */
/* Group the same byte of every float together (all exponent bytes, then all mantissa bytes...).
 * Lossless, and zstd then finds more repetition: ~93% -> ~85% of original size in my measurement. */
static void shuffle_planes(unsigned char *dst, const unsigned char *src, size_t n, size_t es) {
    for (size_t i = 0; i < n; i++) for (size_t p = 0; p < es; p++) dst[p * n + i] = src[i * es + p];
}
static void unshuffle_planes(unsigned char *dst, const unsigned char *src, size_t n, size_t es) {
    for (size_t i = 0; i < n; i++) for (size_t p = 0; p < es; p++) dst[i * es + p] = src[p * n + i];
}
static long long mdb_next_id(sqlite3 *db) {
    sqlite3_stmt *st = db_prepare(db, "SELECT COALESCE(MAX(id),0)+1 FROM models"); long long id = 1;
    if (sqlite3_step(st) == SQLITE_ROW) id = sqlite3_column_int64(st, 0);
    sqlite3_finalize(st); return id;
}
static int mdb_name(sqlite3 *db, long long id, char *name, size_t nn) {      /* 1 if the model exists */
    sqlite3_stmt *st = db_prepare(db, "SELECT name FROM models WHERE id=?"); int found = 0;
    sqlite3_bind_int64(st, 1, id);
    if (sqlite3_step(st) == SQLITE_ROW) { found = 1; snprintf(name, nn, "%s", (const char *)sqlite3_column_text(st, 0)); }
    sqlite3_finalize(st); return found;
}
static int mdb_save(sqlite3 *db, long long id, const char *name_in, const Model *M, char *name_out, size_t nn) {
    size_t len; unsigned char *raw = model_to_buf(M, &len), *sh = malloc(len);
    size_t hb = model_hdr_bytes(M); memcpy(sh, raw, hb); shuffle_planes(sh + hb, raw + hb, M->n, sizeof(real));
    size_t cap = ZSTD_compressBound(len); unsigned char *z = malloc(cap);
    size_t zn = ZSTD_compress(z, cap, sh, len, MODEL_ZLEVEL);
    int rc = -1;
    if (ZSTD_isError(zn)) fprintf(stderr, "zstd error: %s\n", ZSTD_getErrorName(zn));
    else {
        char name[128];
        if (name_in && *name_in) snprintf(name, sizeof name, "%s", name_in);
        else if (!mdb_name(db, id, name, sizeof name)) snprintf(name, sizeof name, "model-%lld", id);
        sqlite3_stmt *st = db_prepare(db, "INSERT OR REPLACE INTO models(id,name,layers,width,heads,ctx,mixed,raw_bytes,data) VALUES(?,?,?,?,?,?,?,?,?)");
        sqlite3_bind_int64(st, 1, id); sqlite3_bind_text(st, 2, name, -1, SQLITE_TRANSIENT);
        sqlite3_bind_int64(st, 3, M->c.L); sqlite3_bind_int64(st, 4, M->c.C); sqlite3_bind_int64(st, 5, M->c.NH);
        sqlite3_bind_int64(st, 6, M->c.T); sqlite3_bind_int64(st, 7, M->mixed); sqlite3_bind_int64(st, 8, (sqlite3_int64)len);
        sqlite3_bind_blob(st, 9, z, (int)zn, SQLITE_TRANSIENT);
        if (sqlite3_step(st) == SQLITE_DONE) {
            rc = 0; snprintf(name_out, nn, "%s", name);
            printf("saved as #%lld '%s': %.2f MB -> %.2f MB stored (%.0f%% of original)\n", id, name, len / 1e6, zn / 1e6, 100.0 * zn / len);
        } else fprintf(stderr, "database error: %s\n", sqlite3_errmsg(db));
        sqlite3_finalize(st);
    }
    free(raw); free(sh); free(z); return rc;
}
static int mdb_load(sqlite3 *db, long long id, Model *out, char *name, size_t nn, char *err, size_t en) {
    sqlite3_stmt *st = db_prepare(db, "SELECT name, raw_bytes, data FROM models WHERE id=?");
    sqlite3_bind_int64(st, 1, id);
    if (sqlite3_step(st) != SQLITE_ROW) { sqlite3_finalize(st); snprintf(err, en, "no model with id %lld (see /list-models)", id); return -1; }
    snprintf(name, nn, "%s", (const char *)sqlite3_column_text(st, 0));
    size_t raw = (size_t)sqlite3_column_int64(st, 1); const void *blob = sqlite3_column_blob(st, 2); int bn = sqlite3_column_bytes(st, 2);
    unsigned char *sh = malloc(raw ? raw : 1), *buf = malloc(raw ? raw : 1);
    size_t got = ZSTD_decompress(sh, raw, blob, (size_t)bn);
    sqlite3_finalize(st);
    int rc = -1;
    size_t hb = (!ZSTD_isError(got) && got == raw) ? buf_hdr_bytes(sh, raw) : 0;
    if (!hb) snprintf(err, en, "the stored model is corrupt, or was saved by an older version (byte-level, learned positions) and cannot be loaded");
    else {
        memcpy(buf, sh, hb);
        unshuffle_planes(buf + hb, sh + hb, (raw - hb) / sizeof(real), sizeof(real));
        rc = model_from_buf(out, buf, raw, err, en);
    }
    free(sh); free(buf); return rc;
}
static int mdb_delete(sqlite3 *db, long long id) {
    sqlite3_stmt *st = db_prepare(db, "DELETE FROM models WHERE id=?"); sqlite3_bind_int64(st, 1, id);
    sqlite3_step(st); int n = sqlite3_changes(db); sqlite3_finalize(st); return n;
}
static int mdb_list(sqlite3 *db) {
    sqlite3_stmt *st = db_prepare(db, "SELECT id, name, layers, width, heads, ctx, mixed, raw_bytes, LENGTH(data), saved FROM models ORDER BY id");
    int n = 0;
    while (sqlite3_step(st) == SQLITE_ROW) {
        if (!n++) printf("%4s  %-22s %6s %5s %5s %4s %-6s %10s  %s\n", "id", "name", "layers", "width", "heads", "ctx", "acts", "stored", "saved");
        printf("%4lld  %-22.22s %6lld %5lld %5lld %4lld %-6s %7.2f MB  %s\n", (long long)sqlite3_column_int64(st, 0),
               (const char *)sqlite3_column_text(st, 1), (long long)sqlite3_column_int64(st, 2), (long long)sqlite3_column_int64(st, 3),
               (long long)sqlite3_column_int64(st, 4), (long long)sqlite3_column_int64(st, 5),
               sqlite3_column_int64(st, 6) ? "mixed" : "gelu", sqlite3_column_int64(st, 8) / 1e6,
               (const char *)sqlite3_column_text(st, 9));
    }
    sqlite3_finalize(st); return n;
}
#else
typedef void sqlite3;
static const int DB_ON = 0;
static sqlite3 *db_open(const char *p) { (void)p; return NULL; }
static void db_ingest(const char *p, char **f, int n, int lvl) { (void)p; (void)f; (void)n; (void)lvl; db_unavailable(); exit(1); }
static void db_stats(const char *p) { (void)p; db_unavailable(); exit(1); }
static void db_export(const char *p, const char *o) { (void)p; (void)o; db_unavailable(); exit(1); }
static int db_load_text(const char *p) { (void)p; db_unavailable(); return -1; }
static long long mdb_next_id(sqlite3 *d) { (void)d; return 1; }
static int mdb_name(sqlite3 *d, long long i, char *n, size_t nn) { (void)d; (void)i; (void)n; (void)nn; return 0; }
static int mdb_save(sqlite3 *d, long long i, const char *ni, const Model *M, char *no, size_t nn) {
    (void)d; (void)i; (void)ni; (void)M; (void)no; (void)nn; db_unavailable(); return -1; }
static int mdb_load(sqlite3 *d, long long i, Model *o, char *n, size_t nn, char *e, size_t en) {
    (void)d; (void)i; (void)o; (void)n; (void)nn; (void)e; (void)en; db_unavailable(); return -1; }
static int mdb_delete(sqlite3 *d, long long i) { (void)d; (void)i; return 0; }
static int mdb_list(sqlite3 *d) { (void)d; db_unavailable(); return 0; }
#endif

/* ------------------------------------------------------------------ save / load / generate / chat */
static void save_model(const Model *M, const char *path) {
    size_t len; unsigned char *b = model_to_buf(M, &len);
    FILE *f = fopen(path, "wb"); if (!f) { perror(path); exit(1); }
    fwrite(b, 1, len, f); fclose(f); free(b);
    printf("saved %s (%.1f MB)\n", path, M->n * sizeof(real) / 1e6);
}
static void load_model(Model *M, const char *path) {
    FILE *f = fopen(path, "rb"); if (!f) { perror(path); exit(1); }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(n > 0 ? (size_t)n : 1); char err[128];
    if (n <= 0 || fread(b, 1, (size_t)n, f) != (size_t)n) { fprintf(stderr, "cannot read %s\n", path); exit(1); }
    fclose(f);
    if (model_from_buf(M, b, (size_t)n, err, sizeof err)) { fprintf(stderr, "%s: %s\n", path, err); exit(1); }
    free(b);
}
/* Make room for more layers: new model with newL layers, old weights copied in,
 * new layers start as identity blocks (zero output projections). The tokenizer moves over. */
static void model_resize(Model *M, int newL) {
    Model N; Config c = M->c; c.L = newL; model_init(&N, &c, 0.02); set_act_mode(&N, M->mixed);
    size_t C = c.C, ls = layer_size(&c);
    memcpy(N.P.wte, M->P.wte, (size_t)c.V * C * sizeof(real));
    for (int l = 0; l < M->c.L; l++) memcpy(N.P.l[l].ln1w, M->P.l[l].ln1w, ls * sizeof(real));
    memcpy(N.P.lnfw, M->P.lnfw, 2 * C * sizeof(real));
    N.tok = M->tok; memset(&M->tok, 0, sizeof M->tok);
    free(M->params); free(M->grads); free(M->m); free(M->v); free(M->act); free(M->rcos); free(M->rsin);
    *M = N;
}

/* ------------------------------------------------------------------ KV cache + one-position decoding */
/* Layer norm of a single row (same arithmetic as layernorm_forward). */
static void ln_row(real *out, const real *x, const real *w, const real *b, int C) {
    real m = 0, v = 0;
    for (int i = 0; i < C; i++) m += x[i];
    m /= C;
    for (int i = 0; i < C; i++) v += (x[i] - m) * (x[i] - m);
    real s = 1 / sqrt(v / C + (real)1e-5);
    for (int i = 0; i < C; i++) out[i] = (x[i] - m) * s * w[i] + (b ? b[i] : 0);
}
/* o = W x + bias for ONE row. Parallel over outputs (a 1-row matmul has no rows to split). */
static void matvec(real *o, const real *x, const real *W, const real *bias, int Ci, int Co) {
    #pragma omp parallel for if((size_t)Ci * Co > 65536)
    for (int j = 0; j < Co; j++) {
        const real *w = W + (size_t)j * Ci; real s = bias ? bias[j] : 0;
        #pragma omp simd reduction(+:s)
        for (int i = 0; i < Ci; i++) s += x[i] * w[i];
        o[j] = s;
    }
}

typedef struct {
    int T, n;                 /* capacity (= the context length) and number of cached positions */
    real *k, *v;              /* [layer][T][C]; k is stored AFTER the rotary rotation */
    int *tok;                 /* the tokens in the cache (needed to rebuild it when it is full) */
    int *idx;
    real *x, *h, *qkv, *y, *hid, *hidg, *sc, *logits;
} KVCache;

static void kv_init(KVCache *kc, const Model *M) {
    const Config *c = &M->c; size_t C = (size_t)c->C;
    memset(kc, 0, sizeof *kc); kc->T = c->T;
    kc->k = calloc((size_t)c->L * c->T * C, sizeof(real)); kc->v = calloc((size_t)c->L * c->T * C, sizeof(real));
    kc->tok = calloc((size_t)c->T, sizeof(int)); kc->idx = calloc((size_t)c->T, sizeof(int));
    kc->x = calloc(C, sizeof(real)); kc->h = calloc(C, sizeof(real)); kc->qkv = calloc(3 * C, sizeof(real));
    kc->y = calloc(C, sizeof(real)); kc->hid = calloc(4 * C, sizeof(real)); kc->hidg = calloc(4 * C, sizeof(real));
    kc->sc = calloc((size_t)c->T, sizeof(real)); kc->logits = calloc((size_t)c->V, sizeof(real));
}
static void kv_free(KVCache *kc) {
    free(kc->k); free(kc->v); free(kc->tok); free(kc->idx); free(kc->x); free(kc->h); free(kc->qkv);
    free(kc->y); free(kc->hid); free(kc->hidg); free(kc->sc); free(kc->logits); memset(kc, 0, sizeof *kc);
}

/* Run ONE token through all layers at position kc->n (must be < T). Keys/values of the earlier
 * positions come from the cache; only this position's q/k/v are computed. */
static void kv_step(const Model *M, KVCache *kc, int token, int want_logits) {
    const Config *c = &M->c; const Ptrs *P = &M->P;
    int C = c->C, NH = c->NH, hs = C / NH, h2 = hs / 2, V = c->V, T = c->T, pos = kc->n;
    real scale = 1 / sqrt((real)hs);
    memcpy(kc->x, P->wte + (size_t)token * C, (size_t)C * sizeof(real));
    for (int l = 0; l < c->L; l++) {
        ln_row(kc->h, kc->x, P->l[l].ln1w, P->l[l].ln1b, C);
        matvec(kc->qkv, kc->h, P->l[l].qkvw, P->l[l].qkvb, C, 3 * C);
        for (int h = 0; h < NH; h++) {
            rope_head(kc->qkv + h * hs, hs, M->rcos + (size_t)pos * h2, M->rsin + (size_t)pos * h2, 1);
            rope_head(kc->qkv + C + h * hs, hs, M->rcos + (size_t)pos * h2, M->rsin + (size_t)pos * h2, 1);
        }
        real *kl = kc->k + (size_t)l * T * C, *vl = kc->v + (size_t)l * T * C;
        memcpy(kl + (size_t)pos * C, kc->qkv + C, (size_t)C * sizeof(real));
        memcpy(vl + (size_t)pos * C, kc->qkv + 2 * C, (size_t)C * sizeof(real));
        int n = sparse_keys(pos, c->win, c->stride, c->sink, kc->idx);
        for (int h = 0; h < NH; h++) {
            const real *q = kc->qkv + h * hs; real mx = -1e30, sum = 0;
            for (int ci = 0; ci < n; ci++) {
                const real *k = kl + (size_t)kc->idx[ci] * C + h * hs; real s = 0;
                for (int i = 0; i < hs; i++) s += q[i] * k[i];
                kc->sc[ci] = s * scale; if (kc->sc[ci] > mx) mx = kc->sc[ci];
            }
            for (int ci = 0; ci < n; ci++) { kc->sc[ci] = exp(kc->sc[ci] - mx); sum += kc->sc[ci]; }
            for (int ci = 0; ci < n; ci++) kc->sc[ci] /= sum;
            real *o = kc->y + h * hs;
            for (int i = 0; i < hs; i++) o[i] = 0;
            for (int ci = 0; ci < n; ci++) {
                const real *v = vl + (size_t)kc->idx[ci] * C + h * hs;
                for (int i = 0; i < hs; i++) o[i] += kc->sc[ci] * v[i];
            }
        }
        matvec(kc->h, kc->y, P->l[l].apw, P->l[l].apb, C, C);
        for (int i = 0; i < C; i++) kc->x[i] += kc->h[i];
        ln_row(kc->h, kc->x, P->l[l].ln2w, P->l[l].ln2b, C);
        matvec(kc->hid, kc->h, P->l[l].fcw, P->l[l].fcb, C, 4 * C);
        act_forward(kc->hidg, kc->hid, 1, 4 * C, M->act);
        matvec(kc->h, kc->hidg, P->l[l].fpw, P->l[l].fpb, 4 * C, C);
        for (int i = 0; i < C; i++) kc->x[i] += kc->h[i];
    }
    if (want_logits) {
        ln_row(kc->h, kc->x, P->lnfw, P->lnfb, C);
        matvec(kc->logits, kc->h, P->wte, NULL, C, V);
    }
    kc->tok[pos] = token; kc->n++;
}
/* Append a token. If the cache is full, drop the oldest half and re-encode the rest from
 * position 0 first, so positions and contexts always look like they did in training. */
static void kv_push(const Model *M, KVCache *kc, int token, int want_logits) {
    if (kc->n >= kc->T) {
        int keep = kc->T / 2; if (keep < 1) keep = 1;
        int *tmp = malloc((size_t)keep * sizeof(int));
        memcpy(tmp, kc->tok + (kc->T - keep), (size_t)keep * sizeof(int));
        kc->n = 0;
        for (int i = 0; i < keep; i++) kv_step(M, kc, tmp[i], 0);
        free(tmp);
    }
    kv_step(M, kc, token, want_logits);
}

/* Terminal-safe output of generated bytes. A token can end in the middle of a multi-byte UTF-8
 * character (and an untrained model can emit broken sequences), so bytes are checked as they stream:
 * complete valid sequences pass through, anything else is shown as '?'. */
typedef struct { unsigned char b[4]; int have, need; unsigned char lo, hi; } U8Out;   /* lo..hi: allowed range of the next byte */
static void u8_put(U8Out *u, unsigned char c) {
    if (u->need) {
        if (c >= u->lo && c <= u->hi) {
            u->b[u->have++] = c; u->lo = 0x80; u->hi = 0xBF;
            if (--u->need == 0) { fwrite(u->b, 1, (size_t)u->have, stdout); u->have = 0; }
            return;
        }
        putchar('?'); u->need = 0; u->have = 0;                    /* broken sequence; c is handled fresh below */
    }
    if (c == '\n' || c == '\t' || (c >= 32 && c < 127)) putchar(c);
    else if (c >= 0xC2 && c <= 0xF4) {
        u->b[0] = c; u->have = 1; u->need = c >= 0xF0 ? 3 : c >= 0xE0 ? 2 : 1;
        u->lo = 0x80; u->hi = 0xBF;                                /* Unicode rules for the 2nd byte: no overlongs, surrogates or > U+10FFFF */
        if (c == 0xE0) u->lo = 0xA0; else if (c == 0xED) u->hi = 0x9F;
        else if (c == 0xF0) u->lo = 0x90; else if (c == 0xF4) u->hi = 0x8F;
    }
    else putchar('?');
}
static void u8_flush(U8Out *u) { if (u->need) putchar('?'); u->need = 0; u->have = 0; }

/* Continue `prompt` by n_tokens tokens. temp < 1 = safer, > 1 = wilder. */
static void generate(Model *M, const char *prompt, int n_tokens, double temp, int echo) {
    int T = M->c.T, V = M->c.V, nvalid = 256 + M->tok.nm; if (nvalid > V) nvalid = V;
    size_t plen = strlen(prompt); if (plen == 0) { prompt = " "; plen = 1; }
    int *pt = malloc((plen + 1) * sizeof(int));
    int np = (int)tok_encode(&M->tok, (const unsigned char *)prompt, plen, pt);
    KVCache kc; kv_init(&kc, M);
    real *pr = malloc((size_t)nvalid * sizeof(real)); U8Out u8; memset(&u8, 0, sizeof u8);
    if (echo) printf("%s", prompt);
    for (int i = np > T ? np - T : 0; i < np; i++) kv_push(M, &kc, pt[i], i == np - 1);
    for (int k = 0; k < n_tokens; k++) {
        const real *x = kc.logits; real mx = x[0], sum = 0;
        for (int i = 1; i < nvalid; i++) if (x[i] > mx) mx = x[i];       /* ids without a string are never picked */
        for (int i = 0; i < nvalid; i++) { pr[i] = exp((x[i] - mx) / (real)temp); sum += pr[i]; }
        double u = rnd_uniform() * sum, acc = 0; int pick = nvalid - 1;
        for (int i = 0; i < nvalid; i++) { acc += pr[i]; if (acc >= u) { pick = i; break; } }
        for (int i = 0; i < M->tok.slen[pick]; i++) u8_put(&u8, M->tok.str[pick][i]);
        fflush(stdout);
        if (k + 1 < n_tokens) kv_push(M, &kc, pick, 1);
    }
    u8_flush(&u8); printf("\n"); kv_free(&kc); free(pr); free(pt);
}
static void chat_loop(Model *M, double temp, int len) {
    char line[4096];
    printf("Type some text and press Enter; the model continues it. Ctrl-D quits.\n");
    for (;;) {
        printf("> "); fflush(stdout);
        if (!fgets(line, sizeof line, stdin)) break;
        line[strcspn(line, "\n")] = 0;
        generate(M, line, len, temp, 0);
    }
    printf("\n");
}

/* ------------------------------------------------------------------ one training run */
static volatile sig_atomic_t g_stop = 0;      /* set by Ctrl-C in the TUI to stop training early */

/* Train layers [ft, depth) for `steps` steps with a fresh AdamW. Returns the steps actually done. */
static int train_steps(Model *M, int depth, int ft, int train_emb, int steps, int B, int accum, double lr, const char *label) {
    const Config *c = &M->c; int T = c->T, done = 0;
    int *x = malloc(sizeof(int) * B * T), *y = malloc(sizeof(int) * B * T); Range r[MAXL + 4];
    memset(M->m, 0, M->n * sizeof(real)); memset(M->v, 0, M->n * sizeof(real));         /* fresh optimizer */
    Acts a; acts_alloc(&a, c, B, T, depth, ft, 1); g_stop = 0;
    int nr = trainable_ranges(M, ft, depth, train_emb, r); size_t ntrain = 0;
    for (int k = 0; k < nr; k++) ntrain += r[k].len;
    printf("=== %s: %d layers active, %.2fM trainable params, %.1f MB activations ===\n", label, depth, ntrain / 1e6, a.bytes / 1e6);
    int warmup = steps < 100 ? steps / 4 + 1 : 50;
    for (int step = 0; step < steps; step++) {
        if (g_stop) { printf("  stopped early at step %d\n", step); break; }
        double warm = (step + 1.0) / warmup; if (warm > 1) warm = 1;
        double cs = 0.1 + 0.9 * 0.5 * (1 + cos(PI_ * step / steps));
        memset(M->grads, 0, M->n * sizeof(real)); real loss = 0;
        for (int k = 0; k < accum; k++) {
            get_batch(x, y, B, T); loss = forward(M, &a, x, y); backward(M, &a, x, y, train_emb, (real)1 / accum);
        }
        adamw_step(M, r, nr, (real)(lr * warm * cs), step + 1, 0, 1.0);
        done++;
        if (step % 50 == 0 || step == steps - 1) { printf("  [d%d] step %d/%d loss %.4f\n", depth, step + 1, steps, (double)loss); fflush(stdout); }
    }
    acts_free(&a); free(x); free(y); return done;
}

/* ------------------------------------------------------------------ activation analysis */
/* Silence every hidden unit in turn (output set to 0) and record how much the loss rises.
 * Units are grouped by activation type, so the table shows which activations the model relies on. */
static void analyze(Model *M, int Be) {
    if (!M->mixed) { printf("analyze: every unit uses gelu in this model; train with --mixed-act to compare activations\n"); return; }
    int T = M->c.T, H = 4 * M->c.C, L = M->c.L; if (Be < 1) Be = 1;
    int *x = malloc(sizeof(int) * Be * T), *y = malloc(sizeof(int) * Be * T);
    get_batch(x, y, Be, T);
    Acts a; acts_alloc(&a, &M->c, Be, T, L, L, 0);
    M->abl_l = -1; double base = forward(M, &a, x, y);
    static double sum[MAXL][NACT]; static int cnt[NACT]; memset(sum, 0, sizeof sum); memset(cnt, 0, sizeof cnt);
    for (int j = 0; j < H; j++) cnt[M->act[j]]++;
    printf("analyzing %d layers x %d units on %d sequences of %d tokens (%d forward passes)...\n", L, H, Be, T, L * H);
    for (int l = 0; l < L; l++) {
        for (int j = 0; j < H; j++) { M->abl_l = l; M->abl_j = j; sum[l][M->act[j]] += (double)forward(M, &a, x, y) - base; }
        printf("  layer %d/%d done\n", l + 1, L); fflush(stdout);
    }
    M->abl_l = -1;
    printf("\nbaseline loss %.4f. Mean loss increase per silenced unit, in milli-nats (higher = model relies on it more):\n", base);
    printf("%-7s", "layer"); for (int k = 0; k < NACT; k++) printf("%9s", ACT_NAMES[k]); printf("   most relied on\n");
    double tot[NACT] = { 0 };
    for (int l = 0; l <= L; l++) {
        double v[NACT]; int best = 0;
        for (int k = 0; k < NACT; k++) {
            v[k] = l < L ? sum[l][k] : tot[k] / L;
            if (l < L) { v[k] = v[k] / cnt[k]; tot[k] += v[k]; }
            if (v[k] > v[best]) best = k;
        }
        if (l < L) printf("%-7d", l + 1); else printf("%-7s", "all");
        for (int k = 0; k < NACT; k++) printf("%9.2f", v[k] * 1000);
        printf("   %s\n", ACT_NAMES[best]);
    }
    printf("(units per activation: "); for (int k = 0; k < NACT; k++) printf("%s=%d ", ACT_NAMES[k], cnt[k]); printf(")\n");
    printf("Note: this measures reliance, not optimality, and a few sequences are noisy. Use --eval-seqs 16 or more for a firmer read.\n");
    acts_free(&a); free(x); free(y);
}
static void ensure_data(const char *datafile, int use_db, const char *dbpath) {
    if (nraw) return;
    if (use_db) { if (db_load_text(dbpath)) exit(1); } else if (datafile) load_file(datafile); else make_synthetic(300000);
}

/* ------------------------------------------------------------------ self test */
static real loss_at(Model *M, Acts *a, const int *x, const int *y) { return forward(M, a, x, y); }
#define DBL (sizeof(real) == 8)

static int sk_allowed(int t, int j, int win, int stride, int sink) {
    if (win <= 0 || t - j < win || j < sink) return 1;
    return stride > 0 && (t - j) % stride == 0;
}
/* sparse_keys must list exactly the allowed keys, in order, never more than sparse_km. */
static int selftest_sparse(void) {
    int cfg[][3] = { {0,0,0}, {4,0,0}, {4,3,0}, {5,3,2}, {1,1,1}, {8,16,3}, {3,2,7}, {50,7,4}, {16,0,3}, {2,5,0} };
    int idx[MAXT], bad = 0, checked = 0;
    for (int q = 0; q < 10; q++) for (int T = 1; T <= 130; T++) {
        int km = sparse_km(T, cfg[q][0], cfg[q][1], cfg[q][2]);
        for (int t = 0; t < T; t++) {
            int n = sparse_keys(t, cfg[q][0], cfg[q][1], cfg[q][2], idx), cnt = 0, same = 1;
            for (int j = 0; j <= t; j++) if (sk_allowed(t, j, cfg[q][0], cfg[q][1], cfg[q][2])) { if (cnt >= n || idx[cnt] != j) same = 0; cnt++; }
            if (!same || cnt != n || n > km || idx[n - 1] != t) bad++;
            checked++;
        }
    }
    printf("sparse pattern: %d (query, config) cases against brute force, %d bad\n", checked, bad);
    return bad != 0;
}

static int selftest_tokenizer(void) {
    char txt[8000]; size_t n = 0;
    const char *wd[] = {"the", "cat", "sat", "on", "mat", "dog", "ran", "to", "a", "tree"};
    for (int i = 0; i < 400; i++) n += (size_t)sprintf(txt + n, "%s%s", wd[rnd32() % 10], i % 7 == 6 ? ".\n" : " ");
    n += (size_t)sprintf(txt + n, "caf\xc3\xa9 \xff\xfe       x ");
    for (int i = 0; i < 300; i++) txt[n++] = 'z';                            /* longer than one chunk */
    Tokenizer tk; memset(&tk, 0, sizeof tk); tok_train(&tk, (unsigned char *)txt, n, 60, 0);
    int *ids = malloc((n + 700) * sizeof(int)); int bad = 0;
    size_t nt = tok_encode(&tk, (unsigned char *)txt, n, ids), o = 0; unsigned char *dec = malloc(n + 700);
    for (size_t i = 0; i < nt; i++) { memcpy(dec + o, tk.str[ids[i]], (size_t)tk.slen[ids[i]]); o += (size_t)tk.slen[ids[i]]; }
    if (o != n || memcmp(dec, txt, n)) bad++;
    unsigned char rb[700]; for (int i = 0; i < 700; i++) rb[i] = (unsigned char)rnd32();   /* arbitrary bytes still roundtrip */
    size_t nr = tok_encode(&tk, rb, 700, ids); o = 0;
    for (size_t i = 0; i < nr; i++) { memcpy(dec + o, tk.str[ids[i]], (size_t)tk.slen[ids[i]]); o += (size_t)tk.slen[ids[i]]; }
    if (o != 700 || memcmp(dec, rb, 700)) bad++;
    if (tk.nm < 10 || tk.nm > 60 || nt * 2 >= n) bad++;
    printf("tokenizer: %d merges, %zu bytes -> %zu tokens (%.2fx), roundtrip %s, %d bad\n", tk.nm, n, nt, (double)n / (double)nt, bad ? "FAILED" : "ok", bad);

    /* model file roundtrip keeps config, tokenizer and weights */
    Config c = { 256 + tk.nm, 16, 16, 2, 2, 4, 3, 1 }; Model M, R; char err[128];
    model_init(&M, &c, 0.1); fill_normal(M.params, M.n, 0.1); set_act_mode(&M, 1); M.tok = tk;
    size_t len; unsigned char *buf = model_to_buf(&M, &len); int rc = model_from_buf(&R, buf, len, err, sizeof err), bad2 = rc != 0;
    if (!rc) {
        bad2 = memcmp(R.params, M.params, M.n * sizeof(real)) || R.c.win != 4 || R.c.stride != 3 || R.c.sink != 1 || R.mixed != 1
               || R.tok.nm != M.tok.nm || memcmp(R.tok.ma, M.tok.ma, (size_t)M.tok.nm * sizeof(int)) || memcmp(R.tok.mb, M.tok.mb, (size_t)M.tok.nm * sizeof(int));
        size_t n2 = tok_encode(&R.tok, (unsigned char *)txt, n, ids); if (n2 != nt) bad2 = 1;
        model_free(&R);
    }
    printf("model file roundtrip (config + tokenizer + weights): %s\n", bad2 ? "FAILED" : "ok");
    free(buf); model_free(&M); free(ids); free(dec);
    return bad || bad2;
}

static int selftest_one(int mixed, int sparse) {
    char tag[24]; snprintf(tag, sizeof tag, "%s/%s", mixed ? "mixed" : "gelu ", sparse ? "sparse" : "dense ");
    Config c = { 32, 8, 16, 2, 4, sparse ? 3 : 0, sparse ? 2 : 0, sparse ? 1 : 0 };
    Model M; model_init(&M, &c, 0.1); set_act_mode(&M, mixed);
    fill_normal(M.params, M.n, 0.1);                                  /* nonzero everywhere */
    int B = 2, T = 8, x[16], y[16];
    for (int i = 0; i < 16; i++) { x[i] = rnd32() % 32; y[i] = rnd32() % 32; }
    Acts a; acts_alloc(&a, &c, B, T, 4, 0, 1);
    real base = loss_at(&M, &a, x, y); memset(M.grads, 0, M.n * sizeof(real)); backward(&M, &a, x, y, 1, 1);
    double eps = DBL ? 1e-6 : 1e-2, worst = 0; int bad = 0;
    /* spot-check params across the whole model, plus extra checks on the MLP and the qkv weights
     * (the qkv gradient goes through attention AND the rotary rotation) */
    for (int k = 0; k < 90; k++) {
        size_t j = rnd32() % M.n;
        if (k >= 50 && k < 70) j = (size_t)(M.P.l[k % 4].fcw - M.params) + rnd32() % (4 * 16 * 16);
        if (k >= 70) j = (size_t)(M.P.l[k % 4].qkvw - M.params) + rnd32() % (3 * 16 * 16);
        real keep = M.params[j];
        M.params[j] = keep + eps; real lp = loss_at(&M, &a, x, y);
        M.params[j] = keep - eps; real lm = loss_at(&M, &a, x, y); M.params[j] = keep;
        double num = (lp - lm) / (2 * eps), ana = M.grads[j];
        double rel = fabs(num - ana) / (fabs(num) + fabs(ana) + 1e-7);
        if (rel > worst) worst = rel;
        if (rel > (DBL ? 1e-5 : 5e-2) && fabs(num - ana) > (DBL ? 1e-9 : 1e-6)) bad++;
    }
    printf("[%s] gradient check: worst relative error %.2e, %d/90 bad\n", tag, worst, bad);

    real *full = malloc(M.n * sizeof(real)); memcpy(full, M.grads, M.n * sizeof(real));
    Acts f; acts_alloc(&f, &c, B, T, 4, 2, 1);                         /* freeze layers 0,1 and embeddings */
    forward(&M, &f, x, y); memset(M.grads, 0, M.n * sizeof(real)); backward(&M, &f, x, y, 0, 1);
    Range r[MAXL + 4]; int nr = trainable_ranges(&M, 2, 4, 0, r); double dmax = 0;
    for (int k = 0; k < nr; k++) for (size_t i = 0; i < r[k].len; i++) {
        double d = fabs(M.grads[r[k].off + i] - full[r[k].off + i]); if (d > dmax) dmax = d; }
    printf("[%s] freeze check:   max |grad difference| on trainable params %.2e (should be ~0)\n", tag, dmax);

    M.abl_l = 1; M.abl_j = 3; real ablated = loss_at(&M, &a, x, y); M.abl_l = -1; real again = loss_at(&M, &a, x, y);
    printf("[%s] ablation check: loss %.6f -> %.6f when one unit is silenced, back to %.6f when restored\n", tag, (double)base, (double)ablated, (double)again);

    Model N; model_init(&N, &c, 0.1); set_act_mode(&N, mixed);         /* identity growth check */
    fill_normal(N.P.wte, (size_t)c.V * c.C, 0.1);
    for (int l = 0; l < 2; l++) fill_normal(N.P.l[l].ln1w, layer_size(&c), 0.1);
    Acts s2, s4; acts_alloc(&s2, &c, B, T, 2, 0, 0); acts_alloc(&s4, &c, B, T, 4, 0, 0);
    real l2 = forward(&N, &s2, x, y), l4 = forward(&N, &s4, x, y);
    printf("[%s] identity check: loss with 2 layers %.9f, after adding 2 zero-init layers %.9f\n", tag, (double)l2, (double)l4);

    /* RoPE: q.k depends only on the distance between the two positions */
    int hs = c.C / c.NH, h2 = hs / 2; real q0[16], k0[16], q1[16], k1[16];
    for (int i = 0; i < hs; i++) { q0[i] = q1[i] = (real)rnd_normal(); k0[i] = k1[i] = (real)rnd_normal(); }
    rope_head(q0, hs, M.rcos + 3 * h2, M.rsin + 3 * h2, 1); rope_head(k0, hs, M.rcos + 1 * h2, M.rsin + 1 * h2, 1);
    rope_head(q1, hs, M.rcos + 7 * h2, M.rsin + 7 * h2, 1); rope_head(k1, hs, M.rcos + 5 * h2, M.rsin + 5 * h2, 1);
    double d0 = 0, d1 = 0; for (int i = 0; i < hs; i++) { d0 += q0[i] * k0[i]; d1 += q1[i] * k1[i]; }
    double rope_err = fabs(d0 - d1);
    printf("[%s] rope check:     dot(q@3,k@1) - dot(q@7,k@5) = %.2e (same distance, should be ~0)\n", tag, rope_err);

    /* KV cache: decoding one token at a time must give the logits of the full forward pass */
    Acts fa; acts_alloc(&fa, &c, 1, T, 4, 0, 0); forward(&M, &fa, x, NULL);
    KVCache kc; kv_init(&kc, &M); double kvd = 0, lmax = 1e-6;
    for (int t = 0; t < T; t++) {
        kv_push(&M, &kc, x[t], 1);
        for (int i = 0; i < c.V; i++) {
            double d = fabs((double)kc.logits[i] - (double)fa.logits[(size_t)t * c.V + i]); if (d > kvd) kvd = d;
            if (fabs((double)fa.logits[(size_t)t * c.V + i]) > lmax) lmax = fabs((double)fa.logits[(size_t)t * c.V + i]);
        }
    }
    kvd /= lmax;
    printf("[%s] kv-cache check: max relative logit difference vs full forward %.2e\n", tag, kvd);
    /* run past the context length: after the oldest half is dropped the cache must equal a fresh forward over what is left */
    kv_free(&kc); kv_init(&kc, &M); int z[11]; for (int i = 0; i < 11; i++) z[i] = rnd32() % 32;
    for (int i = 0; i < 11; i++) kv_push(&M, &kc, z[i], i == 10);
    Acts fb; acts_alloc(&fb, &c, 1, kc.n, 4, 0, 0); forward(&M, &fb, kc.tok, NULL);
    double rbd = 0, rmax = 1e-6;
    for (int i = 0; i < c.V; i++) {
        double d = fabs((double)kc.logits[i] - (double)fb.logits[(size_t)(kc.n - 1) * c.V + i]); if (d > rbd) rbd = d;
        if (fabs((double)kc.logits[i]) > rmax) rmax = fabs((double)kc.logits[i]);
    }
    rbd /= rmax;
    printf("[%s] rebase check:   11 tokens through a context of %d (cache holds %d): relative logit difference %.2e\n", tag, T, kc.n, rbd);
    kv_free(&kc); acts_free(&fa); acts_free(&fb);

    /* a window that covers the whole context must equal dense attention */
    double dens = 0;
    if (sparse) {
        Acts da; Config c0 = c; c0.win = 0; acts_alloc(&da, &c0, B, T, 4, 0, 0);
        M.c.win = 0; real ld = forward(&M, &da, x, y); M.c.win = T; real lw = forward(&M, &da, x, y); M.c.win = c.win;
        dens = fabs((double)ld - (double)lw); acts_free(&da);
        printf("[%s] window=T check: |dense loss - window=T loss| = %.2e\n", tag, dens);
    }
    int ok = bad == 0 && dmax < (DBL ? 1e-9 : 1e-4) && fabs(l2 - l4) < (DBL ? 1e-12 : 1e-5)
             && fabs((double)ablated - (double)base) > 1e-9 && fabs((double)again - (double)base) < 1e-12
             && rope_err < (DBL ? 1e-9 : 1e-4) && kvd < (DBL ? 1e-9 : 1e-4) && rbd < (DBL ? 1e-9 : 1e-4) && dens < (DBL ? 1e-12 : 1e-5);
    free(full); acts_free(&a); acts_free(&f); acts_free(&s2); acts_free(&s4); model_free(&M); model_free(&N);
    return !ok;
}

static int selftest(void) {
    /* every activation's derivative against finite differences */
    double xs[] = { -3, -1, -0.3, 0.2, 0.7, 2.5 }, worst = 0; int bad = 0;
    for (int k = 0; k < NACT; k++) for (int i = 0; i < 6; i++) {
        double e = DBL ? 1e-6 : 1e-2, num = ((double)act_f(k, (real)(xs[i] + e)) - (double)act_f(k, (real)(xs[i] - e))) / (2 * e);
        double ana = act_d(k, (real)xs[i]), rel = fabs(num - ana) / (fabs(num) + fabs(ana) + 1e-9);
        if (rel > worst) worst = rel;
        if (rel > (DBL ? 1e-6 : 2e-2)) { bad++; printf("  bad: %s at %g: numeric %g, analytic %g\n", ACT_NAMES[k], xs[i], num, ana); }
    }
    printf("activation derivatives (%d types): worst relative error %.2e, %d bad\n", NACT, worst, bad);
    int r = bad != 0;
    r |= selftest_sparse(); r |= selftest_tokenizer();
    r |= selftest_one(0, 0); r |= selftest_one(1, 0); r |= selftest_one(0, 1); r |= selftest_one(1, 1);
    printf(r ? "SELFTEST FAILED\n" : "SELFTEST PASSED\n"); return r;
}

/* ------------------------------------------------------------------ interactive text UI */
typedef struct {
    sqlite3 *db; const char *dbpath;
    Model M; int have, dirty, mode;                  /* mode: 0 = idle, 1 = chat, 2 = train */
    long long cur_id; char cur_name[128];
    int steps, B, accum, len; double lr, temp;
} Tui;

static void on_sigint(int sig) {
    (void)sig; g_stop = 1;
    static const char msg[] = "\n(Ctrl-C stops training. Use /quit to exit.)\n";
    if (write(1, msg, sizeof msg - 1)) { }
}
static int confirm(const char *q) {
    char buf[64]; printf("%s (y/N) ", q); fflush(stdout);
    if (!fgets(buf, sizeof buf, stdin)) return 0;
    return buf[0] == 'y' || buf[0] == 'Y';
}
static char *trim(char *s) {
    while (*s && isspace((unsigned char)*s)) s++;
    size_t n = strlen(s); while (n && isspace((unsigned char)s[n - 1])) s[--n] = 0;
    return s;
}
static char *unquote(char *s) {
    size_t n = strlen(s);
    if (n >= 2 && (s[0] == '"' || s[0] == '\'') && s[n - 1] == s[0]) { s[n - 1] = 0; return s + 1; }
    return s;
}
static void tui_help(void) {
    printf("  /list-models             list models saved in the database\n"
           "  /load <id>               load a saved model (decompresses it)\n"
           "  /save [id] [name]        save the current model, compressed (new id if none given)\n"
           "  /delete-model <id>       delete a saved model\n"
           "  /new [layers=4 embd=64 heads=4 seq=64 mixed=on vocab=512 window=32 stride=8 sink=2]  fresh model\n"
           "  /grow <layers> [copy]    add layers (new ones start as no-ops, or as copies with 'copy')\n"
           "  /train [file]            training mode; with a file, train on it now ('db' = text stored by /ingest)\n"
           "  /chat                    chat mode: type text, the model continues it\n"
           "  /ingest <files>          add text files to the compressed corpus in the database\n"
           "  /set <steps|lr|batch|temp|len> <value>\n"
           "  /status   /help   /quit\n");
}
static void tui_status(Tui *t) {
    printf("database: %s%s\n", t->dbpath, DB_ON ? "" : " (not available in this build)");
    if (!t->have) printf("model: none (use /new or /load <id>)\n");
    else {
        printf("model: %d layers, width %d, %d heads, context %d tokens, activations %s, %.2fM params\n", t->M.c.L, t->M.c.C, t->M.c.NH,
               t->M.c.T, t->M.mixed ? "mixed" : "gelu", t->M.n / 1e6);
        printf("tokens: vocab %d, %d BPE merges%s\n", t->M.c.V, t->M.tok.nm, (t->M.c.V > 256 && !t->M.tok.nm) ? " (learned from the first text you /train on)" : "");
        if (t->M.c.win > 0) printf("attention: sparse, window %d + sink %d + every %d-th token\n", t->M.c.win, t->M.c.sink, t->M.c.stride);
        else printf("attention: dense\n");
        if (t->cur_id > 0) printf("saved as: #%lld '%s'%s\n", t->cur_id, t->cur_name, t->dirty ? " (changed since saving)" : "");
        else printf("saved as: not saved yet\n");
    }
    printf("mode: %s\nsettings: steps=%d lr=%g batch=%d temp=%g len=%d\n",
           t->mode == 1 ? "chat" : t->mode == 2 ? "train" : "command", t->steps, t->lr, t->B, t->temp, t->len);
}
static int tui_guard(Tui *t, const char *action) {          /* ok to discard the current model? */
    char q[200];
    if (!t->have || !t->dirty) return 1;
    snprintf(q, sizeof q, "The current model has unsaved changes that %s will discard. Continue?", action);
    return confirm(q);
}
static void tui_train(Tui *t, char *arg) {
    int T = t->M.c.T; arg = unquote(trim(arg));
    if (!strcasecmp(arg, "db")) {
        if (!DB_ON) { db_unavailable(); return; }
        if (db_load_text(t->dbpath)) return;
    } else if (try_load_file(arg)) { printf("cannot read '%s' (missing, unreadable or empty)\n", arg); return; }
    if (ensure_tokenizer(&t->M)) t->dirty = 1;               /* first text for a fresh model: learn its BPE merges */
    tokenize_data(&t->M.tok);
    if (ndata < (size_t)T + 2) { printf("that text is too short: need more than %d tokens, got %zu\n", T + 1, ndata); return; }
    printf("training on %zu tokens for %d steps (Ctrl-C stops early)...\n", ndata, t->steps);
    int done = train_steps(&t->M, t->M.c.L, 0, 1, t->steps, t->B, t->accum, t->lr, "train");
    if (done > 0) t->dirty = 1;
    printf("trained %d steps. %s\n", done, t->cur_id > 0 ? "Use /save to update the stored model." : "Use /save to keep this model.");
}

/* returns 1 to quit */
static int tui_command(Tui *t, char *line) {
    char *cmd = line, *sp = line;
    while (*sp && !isspace((unsigned char)*sp)) sp++;
    char *args = sp; if (*sp) { *sp = 0; args = trim(sp + 1); }
    for (char *p = cmd; *p; p++) *p = (char)tolower((unsigned char)*p);     /* commands are case-insensitive */

    if (!strcmp(cmd, "/help") || !strcmp(cmd, "/?")) tui_help();
    else if (!strcmp(cmd, "/quit") || !strcmp(cmd, "/exit")) { if (tui_guard(t, "quitting")) return 1; printf("cancelled\n"); }
    else if (!strcmp(cmd, "/status")) tui_status(t);
    else if (!strcmp(cmd, "/list-models") || !strcmp(cmd, "/list") || !strcmp(cmd, "/models")) {
        if (!DB_ON) db_unavailable();
        else if (!mdb_list(t->db)) printf("(no saved models yet: /new, /train something, then /save)\n");
    }
    else if (!strcmp(cmd, "/load")) {
        char *end; long long id = strtoll(args, &end, 10);
        if (!DB_ON) { db_unavailable(); return 0; }
        if (end == args) { printf("usage: /load <id>   (see /list-models)\n"); return 0; }
        if (!tui_guard(t, "loading another model")) { printf("cancelled\n"); return 0; }
        Model N; char name[128], err[160];
        if (mdb_load(t->db, id, &N, name, sizeof name, err, sizeof err)) { printf("cannot load: %s\n", err); return 0; }
        if (t->have) model_free(&t->M);
        t->M = N; t->have = 1; t->dirty = 0; t->cur_id = id; snprintf(t->cur_name, sizeof t->cur_name, "%s", name);
        printf("loaded #%lld '%s': %d layers, width %d, context %d, activations %s\n", id, name, N.c.L, N.c.C, N.c.T, N.mixed ? "mixed" : "gelu");
    }
    else if (!strcmp(cmd, "/save")) {
        if (!DB_ON) { db_unavailable(); return 0; }
        if (!t->have) { printf("no model to save: /new or /load first\n"); return 0; }
        char *end; long long id = strtoll(args, &end, 10); char *name = args;
        if (end == args) id = 0; else name = trim(end);
        if (id < 0) { printf("ids start at 1\n"); return 0; }
        if (id == 0) id = t->cur_id > 0 ? t->cur_id : mdb_next_id(t->db);
        char old[128];
        if (id != t->cur_id && mdb_name(t->db, id, old, sizeof old)) {
            char q[220]; snprintf(q, sizeof q, "Model #%lld '%s' already exists. Overwrite it?", id, old);
            if (!confirm(q)) { printf("cancelled\n"); return 0; }
        }
        const char *use_name = name;                           /* empty = keep the existing name, or "model-<id>" */
        if (!*use_name && id == t->cur_id) use_name = t->cur_name;
        char final_name[128];
        if (!mdb_save(t->db, id, use_name, &t->M, final_name, sizeof final_name)) {
            t->cur_id = id; snprintf(t->cur_name, sizeof t->cur_name, "%s", final_name); t->dirty = 0;
        }
    }
    else if (!strcmp(cmd, "/delete-model") || !strcmp(cmd, "/delete")) {
        char *end; long long id = strtoll(args, &end, 10); char nm[128];
        if (!DB_ON) { db_unavailable(); return 0; }
        if (end == args) { printf("usage: /delete-model <id>   (see /list-models)\n"); return 0; }
        if (!mdb_name(t->db, id, nm, sizeof nm)) { printf("no model with id %lld\n", id); return 0; }
        char q[200]; snprintf(q, sizeof q, "Permanently delete model #%lld '%s'?", id, nm);
        if (!confirm(q)) { printf("cancelled\n"); return 0; }
        mdb_delete(t->db, id); printf("deleted #%lld '%s'\n", id, nm);
        if (id == t->cur_id && t->have) { t->cur_id = 0; t->dirty = 1; printf("(the copy in memory is kept, but it is no longer saved)\n"); }
    }
    else if (!strcmp(cmd, "/new")) {
        int layers = 4, embd = 64, heads = 4, seq = 64, mixed = 0, bad = 0, vocab = 512, win = 32, stride = 8, sink = 2;
        for (char *tok = strtok(args, " \t"); tok; tok = strtok(NULL, " \t")) {
            char *eq = strchr(tok, '='); if (!eq) { bad = 1; break; }
            *eq = 0; int v = atoi(eq + 1);
            if (!strcmp(tok, "layers")) layers = v; else if (!strcmp(tok, "embd")) embd = v;
            else if (!strcmp(tok, "heads")) heads = v; else if (!strcmp(tok, "seq")) seq = v;
            else if (!strcmp(tok, "vocab")) vocab = v; else if (!strcmp(tok, "window")) win = v;
            else if (!strcmp(tok, "stride")) stride = v; else if (!strcmp(tok, "sink")) sink = v;
            else if (!strcmp(tok, "mixed")) mixed = !strcmp(eq + 1, "on") || !strcmp(eq + 1, "yes") || v == 1;
            else { bad = 1; break; }
        }
        if (bad || layers < 1 || layers > MAXL || heads < 1 || embd < 8 || embd % heads || (embd / heads) % 2 || seq < 2 || seq > MAXT ||
            vocab < 256 || vocab > MAXV || win < 0 || stride < 0 || sink < 0) {
            printf("usage: /new [layers=4 embd=64 heads=4 seq=64 mixed=on vocab=512 window=32 stride=8 sink=2]\n"
                   "  embd must divide by heads and embd/heads must be even (RoPE); layers <= %d, seq <= %d, vocab 256..%d;\n"
                   "  window=0 gives dense attention; vocab=256 means plain bytes\n", MAXL, MAXT, MAXV);
            return 0; }
        if ((double)layers * 12.0 * embd * embd + (double)vocab * embd > 5e7) { printf("that model is too large for this program (limit about 50M parameters)\n"); return 0; }
        if (!tui_guard(t, "creating a new model")) { printf("cancelled\n"); return 0; }
        Config c = { vocab, seq, embd, heads, layers, win, stride, sink }; if (t->have) model_free(&t->M);
        model_init(&t->M, &c, 0.02); set_act_mode(&t->M, mixed);
        t->have = 1; t->dirty = 1; t->cur_id = 0; t->cur_name[0] = 0;
        printf("new model: %d layers, width %d, %d heads, context %d tokens, vocab %d, %s attention, activations %s, %.2fM params.\n",
               layers, embd, heads, seq, vocab, win > 0 ? "sparse" : "dense", mixed ? "mixed" : "gelu", t->M.n / 1e6);
        if (vocab > 256) printf("BPE merges are learned from the first text you /train on. /train it, then /save.\n");
        else printf("/train it, then /save.\n");
    }
    else if (!strcmp(cmd, "/grow")) {
        if (!t->have) { printf("no model: /new or /load first\n"); return 0; }
        int copy = strstr(args, "copy") != NULL, n = atoi(args), old = t->M.c.L;
        if (n <= old || n > MAXL) { printf("usage: /grow <layers> [copy]   (more than the current %d, at most %d)\n", old, MAXL); return 0; }
        model_resize(&t->M, n); if (copy) grow_copy(&t->M, old, n);
        t->dirty = 1; printf("grew from %d to %d layers (%s). /train to teach the new layers.\n", old, n, copy ? "copies of existing layers" : "new layers start as no-ops");
    }
    else if (!strcmp(cmd, "/train")) {
        if (!t->have) { printf("no model: /new or /load first\n"); return 0; }
        t->mode = 2;
        if (*args) tui_train(t, args);
        else printf("training mode: type a file path to train on it ('db' for stored text), /chat to talk, /set steps N to change length.\n");
    }
    else if (!strcmp(cmd, "/chat")) {
        if (!t->have) { printf("no model: /new or /load first\n"); return 0; }
        t->mode = 1; printf("chat mode: type some text and the model continues it. /train to switch back.\n");
    }
    else if (!strcmp(cmd, "/ingest")) {
        if (!DB_ON) { db_unavailable(); return 0; }
        char *files[64]; int nf = 0;
        for (char *tok = strtok(args, " \t"); tok && nf < 64; tok = strtok(NULL, " \t")) files[nf++] = unquote(tok);
        if (!nf) { printf("usage: /ingest <file> [file...]\n"); return 0; }
        db_ingest(t->dbpath, files, nf, 10);
    }
    else if (!strcmp(cmd, "/set")) {
        char key[32] = ""; double v = 0;
        if (sscanf(args, "%31s %lf", key, &v) != 2) { printf("usage: /set <steps|lr|batch|temp|len> <value>\n"); return 0; }
        if (!strcmp(key, "steps") && v >= 1) t->steps = (int)v;
        else if (!strcmp(key, "lr") && v > 0) t->lr = v;
        else if (!strcmp(key, "batch") && v >= 1 && v <= 256) t->B = (int)v;
        else if (!strcmp(key, "temp") && v > 0) t->temp = v;
        else if (!strcmp(key, "len") && v >= 1 && v <= 5000) t->len = (int)v;
        else { printf("cannot set '%s' to %g\n", key, v); return 0; }
        printf("%s = %g\n", key, v);
    }
    else printf("unknown command %s (try /help)\n", cmd);
    return 0;
}

static int tui(const char *dbpath, int B, int accum, double lr, double temp, int len) {
    Tui t; memset(&t, 0, sizeof t);
    t.dbpath = dbpath; t.steps = 300; t.B = B; t.accum = accum; t.lr = lr; t.temp = temp; t.len = len;
    if (DB_ON) t.db = db_open(dbpath);
    signal(SIGINT, on_sigint);
    printf("stacked_gpt text UI. Models are stored compressed in %s. Type /help for commands.\n", dbpath);
    if (!DB_ON) printf("(built without database support: /save, /load etc. are unavailable)\n");
    char line[4096], tag[200];
    for (;;) {
        if (!t.have) snprintf(tag, sizeof tag, "no model");
        else if (t.cur_id > 0) snprintf(tag, sizeof tag, "#%lld %.40s%s", t.cur_id, t.cur_name, t.dirty ? "*" : "");
        else snprintf(tag, sizeof tag, "unsaved*");
        printf("[%s | %s] > ", t.mode == 1 ? "chat" : t.mode == 2 ? "train" : "cmd", tag); fflush(stdout);
        if (!fgets(line, sizeof line, stdin)) { printf("\n"); break; }
        char *in = trim(line); if (!*in) continue;
        if (in[0] == '/') { if (tui_command(&t, in)) break; }
        else if (t.mode == 1) generate(&t.M, in, t.len, t.temp, 0);
        else if (t.mode == 2) tui_train(&t, in);
        else printf("Type a command (try /help). Use /chat to talk to the model or /train to teach it.\n");
    }
    if (t.have) model_free(&t.M);
    return 0;
}

/* ------------------------------------------------------------------ main */
static int parse_list(const char *s, int *out) {
    int n = 0; char buf[256]; strncpy(buf, s, 255); buf[255] = 0;
    for (char *t = strtok(buf, ","); t; t = strtok(NULL, ",")) out[n++] = atoi(t);
    return n;
}

int main(int argc, char **argv) {
    const char *datafile = NULL, *stages_s = NULL, *steps_s = NULL, *savefile = NULL, *loadfile = NULL;
    const char *dbpath = NULL, *exportfile = NULL; char **ingest = malloc(sizeof(char *) * (size_t)argc); int nif = 0;
    int copy = 0, freeze = 0, chat = 0, genlen = 200, B = 8, T = 64, C = 64, NH = 4, accum = 1;
    int mixed = 0, do_analyze = 0, eval_seqs = 4, use_db = 0, db_stats_flag = 0, zlevel = 10, tui_flag = 0;
    int vocab = 512, win = 32, stride = 8, sink = 2, attn_given = 0;
    double lr = 3e-3, temp = 0.8;
    for (int i = 1; i < argc; i++) {
        const char *k = argv[i]; int more = i + 1 < argc;
        if (!strcmp(k, "--selftest")) return selftest();
        else if (!strcmp(k, "--freeze-old")) freeze = 1;
        else if (!strcmp(k, "--chat")) chat = 1;
        else if (!strcmp(k, "--tui")) tui_flag = 1;
        else if (!strcmp(k, "--mixed-act")) mixed = 1;
        else if (!strcmp(k, "--analyze")) do_analyze = 1;
        else if (!strcmp(k, "--use-db")) use_db = 1;
        else if (!strcmp(k, "--db-stats")) db_stats_flag = 1;
        else if (!strcmp(k, "--dense")) { win = 0; attn_given = 1; }
        else if (!strcmp(k, "--ingest")) { while (i + 1 < argc && strncmp(argv[i + 1], "--", 2)) ingest[nif++] = argv[++i]; }
        else if (more && !strcmp(k, "--db")) dbpath = argv[++i];
        else if (more && !strcmp(k, "--db-export")) exportfile = argv[++i];
        else if (more && !strcmp(k, "--zstd-level")) zlevel = atoi(argv[++i]);
        else if (more && !strcmp(k, "--eval-seqs")) eval_seqs = atoi(argv[++i]);
        else if (more && !strcmp(k, "--init")) copy = !strcmp(argv[++i], "copy");
        else if (more && !strcmp(k, "--data")) datafile = argv[++i];
        else if (more && !strcmp(k, "--save")) savefile = argv[++i];
        else if (more && !strcmp(k, "--load")) loadfile = argv[++i];
        else if (more && !strcmp(k, "--stages")) stages_s = argv[++i];
        else if (more && !strcmp(k, "--steps")) steps_s = argv[++i];
        else if (more && !strcmp(k, "--batch")) B = atoi(argv[++i]);
        else if (more && !strcmp(k, "--seq")) T = atoi(argv[++i]);
        else if (more && !strcmp(k, "--embd")) C = atoi(argv[++i]);
        else if (more && !strcmp(k, "--heads")) NH = atoi(argv[++i]);
        else if (more && !strcmp(k, "--vocab")) vocab = atoi(argv[++i]);
        else if (more && !strcmp(k, "--window")) { win = atoi(argv[++i]); attn_given = 1; }
        else if (more && !strcmp(k, "--stride")) { stride = atoi(argv[++i]); attn_given = 1; }
        else if (more && !strcmp(k, "--sink")) { sink = atoi(argv[++i]); attn_given = 1; }
        else if (more && !strcmp(k, "--accum")) accum = atoi(argv[++i]);
        else if (more && !strcmp(k, "--lr")) lr = atof(argv[++i]);
        else if (more && !strcmp(k, "--temp")) temp = atof(argv[++i]);
        else if (more && !strcmp(k, "--len")) genlen = atoi(argv[++i]);
        else { fprintf(stderr, "unknown or incomplete argument: %s\n", k); return 1; }
    }

    if (tui_flag) return tui(dbpath ? dbpath : "stacked_gpt.db", B, accum, lr, temp, genlen);

    /* ---- database commands (act, then exit unless --use-db is also given) ---- */
    if (nif || db_stats_flag || exportfile || use_db) {
        if (!dbpath) { fprintf(stderr, "database options need --db FILE\n"); return 1; }
        if (zlevel < 1 || zlevel > 22) { fprintf(stderr, "--zstd-level must be 1..22\n"); return 1; }
        if (nif) db_ingest(dbpath, ingest, nif, zlevel);
        if (db_stats_flag) db_stats(dbpath);
        if (exportfile) db_export(dbpath, exportfile);
        if (!use_db) return 0;
    }

    Model M; int stages[MAXL], steps[MAXL], ns = 0, prev = 0, do_train = 1;
    if (loadfile) {
        load_model(&M, loadfile); prev = M.c.L; T = M.c.T;
        printf("loaded %s: %d layers, width %d, context %d, vocab %d\n", loadfile, M.c.L, M.c.C, M.c.T, M.c.V);
        if (mixed && !M.mixed) printf("note: this model was trained with plain gelu, so --mixed-act is ignored\n");
        if (attn_given) printf("note: the attention pattern is part of the model file, so --window/--stride/--sink/--dense are ignored\n");
        do_train = stages_s || steps_s;                       /* load alone = just chat/sample/analyze */
        if (do_train) {
            if (!steps_s) { fprintf(stderr, "--stages needs --steps too\n"); return 1; }
            if (!stages_s) { stages[0] = M.c.L; ns = 1; } else ns = parse_list(stages_s, stages);
        }
    } else {
        if (!stages_s) stages_s = "2,4,8";
        if (!steps_s) steps_s = "300,300,600";
        ns = parse_list(stages_s, stages);
        if (T < 2 || T > MAXT || C % NH || NH < 1 || (C / NH) % 2) {
            fprintf(stderr, "bad config (seq 2..%d; embd must be divisible by heads, and embd/heads must be even for RoPE)\n", MAXT); return 1; }
        if (vocab < 256 || vocab > MAXV) { fprintf(stderr, "--vocab must be 256..%d (256 = plain bytes)\n", MAXV); return 1; }
        if (win < 0 || stride < 0 || sink < 0) { fprintf(stderr, "--window, --stride and --sink must not be negative\n"); return 1; }
        ensure_data(datafile, use_db, dbpath);               /* the tokenizer is learned from the text, so load it first */
        Tokenizer tk; memset(&tk, 0, sizeof tk);
        tok_train(&tk, raw, nraw, vocab - 256, 1);
        Config c = { 256 + tk.nm, T, C, NH, stages[ns - 1], win, stride, sink };
        model_init(&M, &c, 0.02); M.tok = tk; set_act_mode(&M, mixed);
    }
    printf("activations: %s\n", M.mixed ? "mixed per unit (gelu relu2 tanh silu linear sigmoid)" : "gelu");
    if (M.c.win > 0) printf("attention: sparse (last %d tokens + first %d + every %d-th back), at most %d of %d keys per query\n",
                            M.c.win, M.c.sink, M.c.stride, sparse_km(M.c.T, M.c.win, M.c.stride, M.c.sink), M.c.T);
    else printf("attention: dense (every token sees every earlier token in the context)\n");

    if (do_train) {
        int nt = parse_list(steps_s, steps);
        if (ns != nt || ns < 1) { fprintf(stderr, "--stages and --steps need the same number of entries\n"); return 1; }
        for (int s = 0; s < ns; s++)
            if (stages[s] < (s ? stages[s - 1] : prev) || stages[s] > MAXL) {
                fprintf(stderr, "stages must not shrink the model (it has %d layers) and be <= %d\n", prev, MAXL); return 1; }
        if (stages[ns - 1] > M.c.L) { model_resize(&M, stages[ns - 1]); printf("grew model to %d layers\n", M.c.L); }
        ensure_data(datafile, use_db, dbpath);
        ensure_tokenizer(&M);                                 /* only acts on a loaded model that never saw text */
        tokenize_data(&M.tok);
        if (ndata < (size_t)T + 2) { fprintf(stderr, "training text is too short (need more than %d tokens, got %zu)\n", T + 1, ndata); return 1; }
        const Config *c = &M.c;
        printf("model: %d layers max, width %d, vocab %d, %.2fM params, %zu tokens of data\n", c->L, c->C, c->V, M.n / 1e6, ndata);
        for (int s = 0; s < ns; s++) {
            int depth = stages[s], grows = depth > prev;
            int ft = (freeze && prev && grows) ? prev : 0;
            if (grows && prev && copy) grow_copy(&M, prev, depth);
            char label[32]; snprintf(label, sizeof label, "stage %d", s + 1);
            train_steps(&M, depth, ft, ft == 0, steps[s], B, accum, lr, label);
            prev = depth;
        }
    }
    if (savefile) save_model(&M, savefile);
    if (do_analyze) {
        ensure_data(datafile, use_db, dbpath);
        ensure_tokenizer(&M);
        if (!ndata) tokenize_data(&M.tok);
        if (ndata < (size_t)M.c.T + 2) { fprintf(stderr, "need more text to analyze (pass the same --data you trained on)\n"); return 1; }
        analyze(&M, eval_seqs);
    }
    if (chat) chat_loop(&M, temp, genlen);
    else if (!do_analyze) { printf("sample: "); generate(&M, "the ", genlen, temp, 1); }
    return 0;
}
