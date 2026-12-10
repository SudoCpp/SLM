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
/* Line 77: Begin defining a type alias or structure used by the model. */
typedef double real;
#else
/* Line 79: Begin defining a type alias or structure used by the model. */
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
/* Line 92: Perform this operation as part of the current algorithm step. */
static uint64_t rng_state = 1337;
/* Line 93: Declare this file-local function; its parameters define the inputs it receives. */
static uint32_t rnd32(void) {
    /* Line 94: Perform this operation as part of the current algorithm step. */
    rng_state ^= rng_state >> 12; rng_state ^= rng_state << 25; rng_state ^= rng_state >> 27;
    /* Line 95: Return this value to the caller and finish the current function. */
    return (uint32_t)((rng_state * 0x2545F4914F6CDD1DULL) >> 32);
}
/* Line 97: Perform this operation as part of the current algorithm step. */
static double rnd_uniform(void) { return (rnd32() + 1.0) / 4294967297.0; }
/* Line 98: Perform this operation as part of the current algorithm step. */
static double rnd_normal(void) { return sqrt(-2.0 * log(rnd_uniform())) * cos(2.0 * PI_ * rnd_uniform()); }

/* Line 100: Declare this file-local function; its parameters define the inputs it receives. */
static uint64_t fnv1a(const unsigned char *p, size_t n) {
    /* Line 101: Declare the variable(s) used by the following computation and establish their types. */
    uint64_t h = 1469598103934665603ULL;
    /* Line 102: Run the following loop for each item in the range or sequence specified here. */
    for (size_t i = 0; i < n; i++) { h ^= p[i]; h *= 1099511628211ULL; }
    /* Line 103: Return this value to the caller and finish the current function. */
    return h;
}

/* ------------------------------------------------------------------ BPE tokenizer */
/* Token ids 0..255 are single bytes. Merge m joins tokens ma[m] and mb[m] into token 256+m;
 * a lower m means the merge was more frequent and is applied first. */
/* Line 109: Begin defining a type alias or structure used by the model. */
typedef struct {
    /* Line 110: Declare the variable(s) used by the following computation and establish their types. */
    int nm; int *ma, *mb;
    /* Line 111: Declare the variable(s) used by the following computation and establish their types. */
    unsigned char **str; int *slen;          /* byte string of every token (256 + nm entries) */
    /* Line 112: Declare the variable(s) used by the following computation and establish their types. */
    uint64_t *hk; int *hv; size_t hcap;      /* (a,b) -> merge rank, open addressing */
} Tokenizer;

/* Line 115: Declare this file-local function; its parameters define the inputs it receives. */
static void tok_free(Tokenizer *t) {
    /* Line 116: Check this condition before executing the associated branch: t->str) for (int i = 0; i < 256 + t->nm; i++) free(t->str[i]. */
    if (t->str) for (int i = 0; i < 256 + t->nm; i++) free(t->str[i]);
    /* Line 117: Release previously allocated memory so it is not leaked. */
    free(t->str); free(t->slen); free(t->ma); free(t->mb); free(t->hk); free(t->hv);
    /* Line 118: Initialize a memory region with the specified byte value. */
    memset(t, 0, sizeof *t);
}
/* Line 120: Perform this operation as part of the current algorithm step. */
static uint64_t pair_key(int a, int b) { return ((uint64_t)(uint32_t)a << 32) | (uint32_t)b; }
/* Line 121: Perform this operation as part of the current algorithm step. */
static size_t pair_hash(uint64_t k) { k *= 0x9E3779B97F4A7C15ULL; k ^= k >> 32; return (size_t)k; }

/* Build the token strings and the lookup table from ma/mb. 0 = ok, -1 = merge list is invalid. */
/* Line 124: Declare this file-local function; its parameters define the inputs it receives. */
static int tok_finalize(Tokenizer *t) {
    /* Line 125: Declare the variable(s) used by the following computation and establish their types. */
    int n = 256 + t->nm;
    /* Line 126: Run the following loop for each item in the range or sequence specified here. */
    for (int m = 0; m < t->nm; m++)
        /* Line 127: Check this condition before executing the associated branch: t->ma[m] < 0 || t->ma[m] >= 256 + m || t->mb[m] < 0 || t->mb[m] >= 256 + m. */
        if (t->ma[m] < 0 || t->ma[m] >= 256 + m || t->mb[m] < 0 || t->mb[m] >= 256 + m) return -1;
    /* Line 128: Allocate or resize memory for the data structure described by this assignment. */
    t->str = calloc((size_t)n, sizeof *t->str); t->slen = calloc((size_t)n, sizeof(int));
    /* Line 129: Run the following loop for each item in the range or sequence specified here. */
    for (int i = 0; i < 256; i++) { t->str[i] = malloc(1); t->str[i][0] = (unsigned char)i; t->slen[i] = 1; }
    /* Line 130: Run the following loop for each item in the range or sequence specified here. */
    for (int m = 0; m < t->nm; m++) {
        /* Line 131: Declare the variable(s) used by the following computation and establish their types. */
        int id = 256 + m, a = t->ma[m], b = t->mb[m], la = t->slen[a], lb = t->slen[b];
        /* Line 132: Allocate or resize memory for the data structure described by this assignment. */
        t->str[id] = malloc((size_t)la + lb); memcpy(t->str[id], t->str[a], la); memcpy(t->str[id] + la, t->str[b], lb);
        /* Line 133: Update `t->slen[id]` using the expression on this line. */
        t->slen[id] = la + lb;
    }
    /* Line 135: Update `t->hcap` using the expression on this line. */
    t->hcap = 16; while (t->hcap < 2 * (size_t)t->nm + 2) t->hcap <<= 1;
    /* Line 136: Allocate or resize memory for the data structure described by this assignment. */
    t->hk = malloc(t->hcap * sizeof *t->hk); t->hv = malloc(t->hcap * sizeof *t->hv);
    /* Line 137: Initialize a memory region with the specified byte value. */
    memset(t->hk, 0xFF, t->hcap * sizeof *t->hk);
    /* Line 138: Run the following loop for each item in the range or sequence specified here. */
    for (int m = 0; m < t->nm; m++) {
        /* Line 139: Declare the variable(s) used by the following computation and establish their types. */
        uint64_t key = pair_key(t->ma[m], t->mb[m]); size_t mask = t->hcap - 1, s = pair_hash(key) & mask;
        /* Line 140: Repeat the following block while this condition remains true. */
        while (t->hk[s] != ~0ULL && t->hk[s] != key) s = (s + 1) & mask;
        /* Line 141: Check this condition before executing the associated branch: t->hk[s] == ~0ULL. */
        if (t->hk[s] == ~0ULL) { t->hk[s] = key; t->hv[s] = m; }
    }
    /* Line 143: Return this value to the caller and finish the current function. */
    return 0;
}
/* Line 145: Perform this operation as part of the current algorithm step. */
static int tok_rank(const Tokenizer *t, int a, int b) {        /* merge rank of the pair, or -1 */
    /* Line 146: Check this condition before executing the associated branch: !t->hcap. */
    if (!t->hcap) return -1;
    /* Line 147: Declare the variable(s) used by the following computation and establish their types. */
    uint64_t key = pair_key(a, b); size_t mask = t->hcap - 1, s = pair_hash(key) & mask;
    /* Line 148: Repeat the following block while this condition remains true. */
    while (t->hk[s] != ~0ULL) { if (t->hk[s] == key) return t->hv[s]; s = (s + 1) & mask; }
    /* Line 149: Return this value to the caller and finish the current function. */
    return -1;
}

/* Pre-tokenizer: split text into chunks of letters/digits, of punctuation, or of whitespace.
 * A single space in front of a word or punctuation run stays attached to it (" the", " (").
 * BPE merges happen inside a chunk only. */
/* Line 155: Declare this file-local function; its parameters define the inputs it receives. */
static int cclass(unsigned char c) {
    /* Line 156: Check this condition before executing the associated branch: c == ' ' || c == '\n' || c == '\t' || c == '\r'. */
    if (c == ' ' || c == '\n' || c == '\t' || c == '\r') return 2;
    /* Line 157: Check this condition before executing the associated branch: (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c >= 128. */
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c >= 128) return 0;
    /* Line 158: Return this value to the caller and finish the current function. */
    return 1;
}
/* Line 160: Declare this file-local function; its parameters define the inputs it receives. */
static size_t chunk_end(const unsigned char *s, size_t n, size_t i) {
    /* Line 161: Declare the variable(s) used by the following computation and establish their types. */
    size_t j = i;
    /* Line 162: Check this condition before executing the associated branch: s[j] == ' ' && j + 1 < n && cclass(s[j + 1]) != 2. */
    if (s[j] == ' ' && j + 1 < n && cclass(s[j + 1]) != 2) j++;
    /* Line 163: Check this condition before executing the associated branch: cclass(s[j]) == 2. */
    if (cclass(s[j]) == 2) {
        /* Line 164: Repeat the following block while this condition remains true. */
        while (j < n && cclass(s[j]) == 2) j++;
        /* Line 165: Check this condition before executing the associated branch: j < n && s[j - 1] == ' ' && j - 1 > i. */
        if (j < n && s[j - 1] == ' ' && j - 1 > i) j--;           /* leave the last space for the next word */
    } else { int cl = cclass(s[j]); while (j < n && cclass(s[j]) == cl) j++; }
    /* Line 167: Check this condition before executing the associated branch: j - i > MAXCHUNK. */
    if (j - i > MAXCHUNK) j = i + MAXCHUNK;
    /* Line 168: Return this value to the caller and finish the current function. */
    return j;
}

/* Readable form of a token for messages: printable ASCII as is, \n, and \xNN for everything else. */
/* Line 172: Declare this file-local function; its parameters define the inputs it receives. */
static void tok_show(const Tokenizer *t, int id, char *out, size_t cap) {
    /* Line 173: Declare the variable(s) used by the following computation and establish their types. */
    size_t o = 0; out[0] = 0;
    /* Line 174: Run the following loop for each item in the range or sequence specified here. */
    for (int i = 0; i < t->slen[id] && o + 6 < cap; i++) {
        /* Line 175: Declare the variable(s) used by the following computation and establish their types. */
        unsigned char c = t->str[id][i];
        /* Line 176: Check this condition before executing the associated branch: c == '\n'. */
        if (c == '\n') { out[o++] = '\\'; out[o++] = 'n'; }
        /* Line 177: Handle the alternative branch when the preceding condition was false. */
        else if (c >= 32 && c < 127) out[o++] = (char)c;
        /* Line 178: Handle the alternative branch when the preceding condition was false. */
        else o += (size_t)snprintf(out + o, cap - o, "\\x%02x", c);
    }
    /* Line 180: Update `out[o]` using the expression on this line. */
    out[o] = 0;
}

/* Line 183: Begin defining a type alias or structure used by the model. */
typedef struct { size_t off; int len; long long cnt; int *sym; } Word;

/* Learn up to max_merges merges from txt. Works on the DISTINCT chunks with counts, so the cost
 * depends on the number of distinct words, not on the size of the text. */
/* Line 187: Declare this file-local function; its parameters define the inputs it receives. */
static void tok_train(Tokenizer *tk, const unsigned char *txt, size_t n, int max_merges, int verbose) {
    /* Line 188: Release previously allocated memory so it is not leaked. */
    tok_free(tk);
    /* Line 189: Check this condition before executing the associated branch: n > BPE_SAMPLE. */
    if (n > BPE_SAMPLE) n = BPE_SAMPLE;
    /* Line 190: Check this condition before executing the associated branch: max_merges <= 0 || n == 0) { tok_finalize(tk. */
    if (max_merges <= 0 || n == 0) { tok_finalize(tk); return; }
    /* Line 191: Declare the variable(s) used by the following computation and establish their types. */
    size_t cap = 1 << 14, nw = 0, wcap = 1024;
    /* Line 192: Allocate or resize memory for the data structure described by this assignment. */
    int *tab = calloc(cap, sizeof(int)); Word *w = malloc(wcap * sizeof *w);
    /* Line 193: Run the following loop for each item in the range or sequence specified here. */
    for (size_t i = 0; i < n; ) {                                    /* 1. count distinct chunks */
        /* Line 194: Declare the variable(s) used by the following computation and establish their types. */
        size_t e = chunk_end(txt, n, i); int len = (int)(e - i);
        /* Line 195: Declare the variable(s) used by the following computation and establish their types. */
        size_t s = fnv1a(txt + i, (size_t)len) & (cap - 1);
        /* Line 196: Repeat the following block while this condition remains true. */
        while (tab[s]) { Word *x = &w[tab[s] - 1]; if (x->len == len && !memcmp(txt + x->off, txt + i, (size_t)len)) break; s = (s + 1) & (cap - 1); }
        /* Line 197: Check this condition before executing the associated branch: tab[s]. */
        if (tab[s]) w[tab[s] - 1].cnt++;
        /* Line 198: Handle the alternative branch when the preceding condition was false. */
        else {
            /* Line 199: Check this condition before executing the associated branch: nw == wcap) { wcap *= 2; w = realloc(w, wcap * sizeof *w. */
            if (nw == wcap) { wcap *= 2; w = realloc(w, wcap * sizeof *w); }
            /* Line 200: Update `w[nw]` using the expression on this line. */
            w[nw] = (Word){ i, len, 1, NULL }; tab[s] = (int)++nw;
            /* Line 201: Check this condition before executing the associated branch: nw * 2 > cap. */
            if (nw * 2 > cap) {
                /* Line 202: Allocate or resize memory for the data structure described by this assignment. */
                cap *= 2; free(tab); tab = calloc(cap, sizeof(int));
                /* Line 203: Run the following loop for each item in the range or sequence specified here. */
                for (size_t k = 0; k < nw; k++) {
                    /* Line 204: Declare the variable(s) used by the following computation and establish their types. */
                    size_t s2 = fnv1a(txt + w[k].off, (size_t)w[k].len) & (cap - 1);
                    /* Line 205: Repeat the following block while this condition remains true. */
                    while (tab[s2]) s2 = (s2 + 1) & (cap - 1);
                    /* Line 206: Update `tab[s2]` using the expression on this line. */
                    tab[s2] = (int)k + 1;
                }
            }
        }
        /* Line 210: Update `i` using the expression on this line. */
        i = e;
    }
    /* Line 212: Release previously allocated memory so it is not leaked. */
    free(tab);
    /* Line 213: Declare the variable(s) used by the following computation and establish their types. */
    size_t tot = 0;
    /* Line 214: Run the following loop for each item in the range or sequence specified here. */
    for (size_t k = 0; k < nw; k++) {
        /* Line 215: Allocate or resize memory for the data structure described by this assignment. */
        w[k].sym = malloc((size_t)w[k].len * sizeof(int));
        /* Line 216: Run the following loop for each item in the range or sequence specified here. */
        for (int j = 0; j < w[k].len; j++) w[k].sym[j] = txt[w[k].off + (size_t)j];
        /* Line 217: Update `tot` using the expression on this line. */
        tot += (size_t)w[k].len;
    }
    /* Line 219: Declare the variable(s) used by the following computation and establish their types. */
    size_t pcap = 1024; while (pcap < 2 * tot + 16) pcap <<= 1;
    /* Line 220: Allocate or resize memory for the data structure described by this assignment. */
    uint64_t *pk = malloc(pcap * sizeof *pk); long long *pc = malloc(pcap * sizeof *pc);
    /* Line 221: Allocate or resize memory for the data structure described by this assignment. */
    int *ma = malloc((size_t)max_merges * sizeof(int)), *mb = malloc((size_t)max_merges * sizeof(int)), nm = 0;
    /* Line 222: Run the following loop for each item in the range or sequence specified here. */
    for (int m = 0; m < max_merges; m++) {                           /* 2. repeatedly merge the commonest pair */
        /* Line 223: Initialize a memory region with the specified byte value. */
        memset(pk, 0xFF, pcap * sizeof *pk);
        /* Line 224: Run the following loop for each item in the range or sequence specified here. */
        for (size_t k = 0; k < nw; k++) for (int j = 0; j + 1 < w[k].len; j++) {
            /* Line 225: Declare the variable(s) used by the following computation and establish their types. */
            uint64_t key = pair_key(w[k].sym[j], w[k].sym[j + 1]); size_t s = pair_hash(key) & (pcap - 1);
            /* Line 226: Repeat the following block while this condition remains true. */
            while (pk[s] != ~0ULL && pk[s] != key) s = (s + 1) & (pcap - 1);
            /* Line 227: Check this condition before executing the associated branch: pk[s] == ~0ULL. */
            if (pk[s] == ~0ULL) { pk[s] = key; pc[s] = 0; }
            /* Line 228: Update `pc[s]` using the expression on this line. */
            pc[s] += w[k].cnt;
        }
        /* Line 230: Declare the variable(s) used by the following computation and establish their types. */
        uint64_t bk = ~0ULL; long long bc = 0;
        /* Line 231: Run the following loop for each item in the range or sequence specified here. */
        for (size_t s = 0; s < pcap; s++)
            /* Line 232: Check this condition before executing the associated branch: pk[s] != ~0ULL && (pc[s] > bc || (pc[s] == bc && pk[s] < bk)). */
            if (pk[s] != ~0ULL && (pc[s] > bc || (pc[s] == bc && pk[s] < bk))) { bc = pc[s]; bk = pk[s]; }
        /* Line 233: Check this condition before executing the associated branch: bc < 2. */
        if (bc < 2) break;                                           /* nothing left that repeats */
        /* Line 234: Declare the variable(s) used by the following computation and establish their types. */
        int a = (int)(bk >> 32), b = (int)(bk & 0xFFFFFFFFu), id = 256 + m;
        /* Line 235: Update `ma[m]` using the expression on this line. */
        ma[m] = a; mb[m] = b; nm++;
        /* Line 236: Run the following loop for each item in the range or sequence specified here. */
        for (size_t k = 0; k < nw; k++) {
            /* Line 237: Declare the variable(s) used by the following computation and establish their types. */
            int *sy = w[k].sym, L = w[k].len, o = 0;
            /* Line 238: Run the following loop for each item in the range or sequence specified here. */
            for (int j = 0; j < L; ) {
                /* Line 239: Check this condition before executing the associated branch: j + 1 < L && sy[j] == a && sy[j + 1] == b. */
                if (j + 1 < L && sy[j] == a && sy[j + 1] == b) { sy[o++] = id; j += 2; } else sy[o++] = sy[j++];
            }
            /* Line 241: Update `w[k].len` using the expression on this line. */
            w[k].len = o;
        }
    }
    /* Line 244: Check this condition before executing the associated branch: nm) { tk->nm = nm; tk->ma = ma; tk->mb = mb; } else { free(ma); free(mb. */
    if (nm) { tk->nm = nm; tk->ma = ma; tk->mb = mb; } else { free(ma); free(mb); }
    /* Line 245: Perform this operation as part of the current algorithm step. */
    tok_finalize(tk);
    /* Line 246: Check this condition before executing the associated branch: verbose. */
    if (verbose) {
        /* Line 247: Format and write diagnostic or user-facing text. */
        printf("bpe: learned %d merges (vocab %d) from %zu bytes, %zu distinct chunks%s\n", nm, 256 + nm, n, nw,
               /* Line 248: Perform this operation as part of the current algorithm step. */
               nm < max_merges ? " (ran out of repeating pairs)" : "");
        /* Line 249: Format and write diagnostic or user-facing text. */
        printf("bpe: first merges:");
        /* Line 250: Run the following loop for each item in the range or sequence specified here. */
        for (int m = 0; m < nm && m < 8; m++) { char s[48]; tok_show(tk, 256 + m, s, sizeof s); printf(" \"%s\"", s); }
        /* Line 251: Format and write diagnostic or user-facing text. */
        printf("\n");
    }
    /* Line 253: Run the following loop for each item in the range or sequence specified here. */
    for (size_t k = 0; k < nw; k++) free(w[k].sym);
    /* Line 254: Release previously allocated memory so it is not leaked. */
    free(w); free(pk); free(pc);
}

/* Encode s[0..n) into out (capacity >= n). Returns the number of tokens. */
/* Line 258: Declare this file-local function; its parameters define the inputs it receives. */
static size_t tok_encode(const Tokenizer *t, const unsigned char *s, size_t n, int *out) {
    /* Line 259: Declare the variable(s) used by the following computation and establish their types. */
    size_t no = 0; int buf[MAXCHUNK];
    /* Line 260: Run the following loop for each item in the range or sequence specified here. */
    for (size_t i = 0; i < n; ) {
        /* Line 261: Declare the variable(s) used by the following computation and establish their types. */
        size_t e = chunk_end(s, n, i); int len = (int)(e - i);
        /* Line 262: Run the following loop for each item in the range or sequence specified here. */
        for (int k = 0; k < len; k++) buf[k] = s[i + (size_t)k];
        /* Line 263: Repeat the following block while this condition remains true. */
        while (t->nm && len > 1) {                                   /* apply the lowest-rank merge present */
            /* Line 264: Declare the variable(s) used by the following computation and establish their types. */
            int best = -1, bi = -1;
            /* Line 265: Run the following loop for each item in the range or sequence specified here. */
            for (int k = 0; k + 1 < len; k++) {
                /* Line 266: Declare the variable(s) used by the following computation and establish their types. */
                int r = tok_rank(t, buf[k], buf[k + 1]);
                /* Line 267: Check this condition before executing the associated branch: r >= 0 && (best < 0 || r < best). */
                if (r >= 0 && (best < 0 || r < best)) { best = r; bi = k; }
            }
            /* Line 269: Check this condition before executing the associated branch: bi < 0. */
            if (bi < 0) break;
            /* Line 270: Move a block of bytes safely, allowing the source and destination regions to overlap. */
            buf[bi] = 256 + best; memmove(buf + bi + 1, buf + bi + 2, (size_t)(len - bi - 2) * sizeof(int)); len--;
        }
        /* Line 272: Run the following loop for each item in the range or sequence specified here. */
        for (int k = 0; k < len; k++) out[no++] = buf[k];
        /* Line 273: Update `i` using the expression on this line. */
        i = e;
    }
    /* Line 275: Return this value to the caller and finish the current function. */
    return no;
}

/* ------------------------------------------------------------------ model layout */
/* vocab, max seq, width, heads, max layers; sparse attention: window (0 = dense), stride (0 = off), sink */
/* Line 280: Begin defining a type alias or structure used by the model. */
typedef struct { int V, T, C, NH, L, win, stride, sink; } Config;

/* Line 282: Begin defining a type alias or structure used by the model. */
typedef struct {
    /* Line 283: Declare the variable(s) used by the following computation and establish their types. */
    real *wte, *lnfw, *lnfb;
    /* Line 284: Perform this operation as part of the current algorithm step. */
    struct { real *ln1w, *ln1b, *qkvw, *qkvb, *apw, *apb, *ln2w, *ln2b, *fcw, *fcb, *fpw, *fpb; } l[MAXL];
} Ptrs;

/* Walk the parameter layout. With base == NULL it only counts. Layer tensors are contiguous. */
/* Line 288: Declare this file-local function; its parameters define the inputs it receives. */
static size_t layout(Ptrs *p, const Config *c, real *base) {
    /* Line 289: Declare the variable(s) used by the following computation and establish their types. */
    size_t n = 0, C = c->C;
#define TAKE(ptr, len) do { if (base) (ptr) = base + n; n += (len); } while (0)
    /* Line 291: Perform this operation as part of the current algorithm step. */
    TAKE(p->wte, (size_t)c->V * C);
    /* Line 292: Run the following loop for each item in the range or sequence specified here. */
    for (int l = 0; l < c->L; l++) {
        /* Line 293: Perform this operation as part of the current algorithm step. */
        TAKE(p->l[l].ln1w, C);       TAKE(p->l[l].ln1b, C);
        /* Line 294: Perform this operation as part of the current algorithm step. */
        TAKE(p->l[l].qkvw, 3 * C * C); TAKE(p->l[l].qkvb, 3 * C);
        /* Line 295: Perform this operation as part of the current algorithm step. */
        TAKE(p->l[l].apw, C * C);    TAKE(p->l[l].apb, C);
        /* Line 296: Perform this operation as part of the current algorithm step. */
        TAKE(p->l[l].ln2w, C);       TAKE(p->l[l].ln2b, C);
        /* Line 297: Perform this operation as part of the current algorithm step. */
        TAKE(p->l[l].fcw, 4 * C * C); TAKE(p->l[l].fcb, 4 * C);
        /* Line 298: Perform this operation as part of the current algorithm step. */
        TAKE(p->l[l].fpw, 4 * C * C); TAKE(p->l[l].fpb, C);
    }
    /* Line 300: Perform this operation as part of the current algorithm step. */
    TAKE(p->lnfw, C); TAKE(p->lnfb, C);
#undef TAKE
    /* Line 302: Return this value to the caller and finish the current function. */
    return n;
}
/* Line 304: Perform this operation as part of the current algorithm step. */
static size_t layer_size(const Config *c) { size_t C = c->C; return 12 * C * C + 13 * C; }

/* Line 306: Begin defining a type alias or structure used by the model. */
typedef struct {
    /* Line 307: Declare the variable(s) used by the following computation and establish their types. */
    Config c; size_t n; real *params, *grads, *m, *v; Ptrs P, G;
    /* Line 308: Declare the variable(s) used by the following computation and establish their types. */
    int mixed;              /* 1 = hidden unit j uses activation j % NACT, 0 = every unit is GELU */
    /* Line 309: Declare the variable(s) used by the following computation and establish their types. */
    unsigned char *act;     /* activation id per hidden unit (4*C entries), shared by all layers */
    /* Line 310: Declare the variable(s) used by the following computation and establish their types. */
    int abl_l, abl_j;       /* analysis hook: silence hidden unit abl_j of layer abl_l (abl_l = -1: off) */
    /* Line 311: Declare the variable(s) used by the following computation and establish their types. */
    real *rcos, *rsin;      /* RoPE tables, [T][head_size/2] */
    /* Line 312: Declare the variable(s) used by the following computation and establish their types. */
    Tokenizer tok;
} Model;

/* Line 315: Perform this operation as part of the current algorithm step. */
static void fill_normal(real *p, size_t n, double sd) { for (size_t i = 0; i < n; i++) p[i] = (real)(sd * rnd_normal()); }
/* Line 316: Perform this operation as part of the current algorithm step. */
static void fill_const(real *p, size_t n, double x) { for (size_t i = 0; i < n; i++) p[i] = (real)x; }

/* Line 318: Declare this file-local function; its parameters define the inputs it receives. */
static void model_init(Model *M, const Config *c, double sd) {
    /* Line 319: Allocate or resize memory for the data structure described by this assignment. */
    M->c = *c; M->mixed = 0; M->abl_l = -1; M->abl_j = 0; M->act = calloc((size_t)4 * c->C, 1);
    /* Line 320: Initialize a memory region with the specified byte value. */
    memset(&M->tok, 0, sizeof M->tok);
    /* Line 321: Update `M->n` using the expression on this line. */
    M->n = layout(&M->P, c, NULL);
    /* Line 322: Allocate or resize memory for the data structure described by this assignment. */
    M->params = calloc(M->n, sizeof(real)); M->grads = calloc(M->n, sizeof(real));
    /* Line 323: Allocate or resize memory for the data structure described by this assignment. */
    M->m = calloc(M->n, sizeof(real));      M->v = calloc(M->n, sizeof(real));
    /* Line 324: Perform this operation as part of the current algorithm step. */
    layout(&M->P, c, M->params); layout(&M->G, c, M->grads);
    /* Line 325: Declare the variable(s) used by the following computation and establish their types. */
    size_t C = c->C;
    /* Line 326: Perform this operation as part of the current algorithm step. */
    fill_normal(M->P.wte, (size_t)c->V * C, sd);
    /* Line 327: Run the following loop for each item in the range or sequence specified here. */
    for (int l = 0; l < c->L; l++) {
        /* Line 328: Perform this operation as part of the current algorithm step. */
        fill_const(M->P.l[l].ln1w, C, 1); fill_const(M->P.l[l].ln2w, C, 1);
        /* Line 329: Perform this operation as part of the current algorithm step. */
        fill_normal(M->P.l[l].qkvw, 3 * C * C, sd);
        /* Line 330: Perform this operation as part of the current algorithm step. */
        fill_normal(M->P.l[l].fcw, 4 * C * C, sd);
        /* apw, fpw, and all biases stay 0: every block starts as the identity function */
    }
    /* Line 333: Perform this operation as part of the current algorithm step. */
    fill_const(M->P.lnfw, C, 1);
    /* Line 334: Declare the variable(s) used by the following computation and establish their types. */
    int hs = c->C / c->NH, h2 = hs / 2;                         /* rotary tables: angle = pos * base^(-2i/hs) */
    /* Line 335: Allocate or resize memory for the data structure described by this assignment. */
    M->rcos = malloc(((size_t)c->T * h2 + 1) * sizeof(real)); M->rsin = malloc(((size_t)c->T * h2 + 1) * sizeof(real));
    /* Line 336: Run the following loop for each item in the range or sequence specified here. */
    for (int t = 0; t < c->T; t++) for (int i = 0; i < h2; i++) {
        /* Line 337: Declare the variable(s) used by the following computation and establish their types. */
        double ang = t * pow(ROPE_BASE, -2.0 * i / hs);
        /* Line 338: Perform this operation as part of the current algorithm step. */
        M->rcos[(size_t)t * h2 + i] = (real)cos(ang); M->rsin[(size_t)t * h2 + i] = (real)sin(ang);
    }
}

/* Line 342: Declare this file-local function; its parameters define the inputs it receives. */
static void set_act_mode(Model *M, int mixed) {
    /* Line 343: Update `M->mixed` using the expression on this line. */
    M->mixed = mixed;
    /* Line 344: Run the following loop for each item in the range or sequence specified here. */
    for (int j = 0; j < 4 * M->c.C; j++) M->act[j] = mixed ? (unsigned char)(j % NACT) : 0;
}

/* ------------------------------------------------------------------ sparse attention pattern */
/* Query t may attend to key j <= t when: it is within the last `win` tokens, or among the first
 * `sink` tokens, or (t - j) is a multiple of `stride`. win <= 0 means dense. */
/* Line 350: Begin defining a type alias or structure used by the model. */
typedef struct { int win, stride, sink, km; } Sparse;     /* km = most keys any one query can have */

/* Line 352: Declare this file-local function; its parameters define the inputs it receives. */
static int sparse_km(int T, int win, int stride, int sink) {
    /* Line 353: Check this condition before executing the associated branch: win <= 0 || win >= T. */
    if (win <= 0 || win >= T) return T;
    /* Line 354: Declare the variable(s) used by the following computation and establish their types. */
    int k = win + sink + (stride > 0 ? T / stride : 0) + 1;
    /* Line 355: Return this value to the caller and finish the current function. */
    return k < T ? k : T;
}
/* Write the allowed keys of query t into idx in increasing order; returns how many.
 * Costs O(number of keys), not O(t). */
/* Line 359: Declare this file-local function; its parameters define the inputs it receives. */
static int sparse_keys(int t, int win, int stride, int sink, int *idx) {
    /* Line 360: Declare the variable(s) used by the following computation and establish their types. */
    int n = 0;
    /* Line 361: Check this condition before executing the associated branch: win <= 0 || t < win) { for (int j = 0; j <= t; j++. */
    if (win <= 0 || t < win) { for (int j = 0; j <= t; j++) idx[n++] = j; return n; }
    /* Line 362: Declare the variable(s) used by the following computation and establish their types. */
    int lo = t - win + 1;                                      /* the window is [lo, t], lo >= 1 here */
    /* Line 363: Run the following loop for each item in the range or sequence specified here. */
    for (int j = 0; j < sink && j < lo; j++) idx[n++] = j;     /* sinks below the window */
    /* Line 364: Check this condition before executing the associated branch: stride > 0) {                                          /* t - k*stride, in [sink, lo. */
    if (stride > 0) {                                          /* t - k*stride, in [sink, lo) */
        /* Line 365: Declare the variable(s) used by the following computation and establish their types. */
        int kmin = (t - lo) / stride + 1, kmax = t >= sink ? (t - sink) / stride : -1;
        /* Line 366: Run the following loop for each item in the range or sequence specified here. */
        for (int k = kmax; k >= kmin; k--) idx[n++] = t - k * stride;
    }
    /* Line 368: Run the following loop for each item in the range or sequence specified here. */
    for (int j = lo; j <= t; j++) idx[n++] = j;
    /* Line 369: Return this value to the caller and finish the current function. */
    return n;
}

/* ------------------------------------------------------------------ per-unit activation functions */
/* Line 373: Perform this operation as part of the current algorithm step. */
static const char *ACT_NAMES[NACT] = { "gelu", "relu2", "tanh", "silu", "linear", "sigmoid" };

/* Line 375: Declare this file-local function; its parameters define the inputs it receives. */
static real act_f(int a, real x) {
    /* Line 376: Choose the operation below according to the activation/type value. */
    switch (a) {
    /* Line 377: Select this switch branch for the matching value. */
    case 0: return (real)0.5 * x * (1 + tanh((real)0.7978845608028654 * (x + (real)0.044715 * x * x * x)));
    /* Line 378: Select this switch branch for the matching value. */
    case 1: return x > 0 ? x * x : 0;                                  /* squared ReLU */
    /* Line 379: Select this switch branch for the matching value. */
    case 2: return tanh(x);
    /* Line 380: Select this switch branch for the matching value. */
    case 3: return x / (1 + exp(-x));                                  /* SiLU / swish */
    /* Line 381: Select this switch branch for the matching value. */
    case 4: return x;                                                  /* linear */
    /* Line 382: Select this switch branch for the matching value. */
    default: return 1 / (1 + exp(-x));                                 /* sigmoid */
    }
}
/* Line 385: Perform this operation as part of the current algorithm step. */
static real act_d(int a, real x) {                                     /* derivative wrt x */
    /* Line 386: Choose the operation below according to the activation/type value. */
    switch (a) {
    /* Line 387: Select this switch branch for the matching value. */
    case 0: { real th = tanh((real)0.7978845608028654 * (x + (real)0.044715 * x * x * x));
              /* Line 388: Return this value to the caller and finish the current function. */
              return (real)0.5 * (1 + th) + x * (real)0.5 * (1 - th * th) * (real)0.7978845608028654
                     * (1 + 3 * (real)0.044715 * x * x); }
    /* Line 390: Select this switch branch for the matching value. */
    case 1: return x > 0 ? 2 * x : 0;
    /* Line 391: Select this switch branch for the matching value. */
    case 2: { real t = tanh(x); return 1 - t * t; }
    /* Line 392: Select this switch branch for the matching value. */
    case 3: { real sg = 1 / (1 + exp(-x)); return sg * (1 + x * (1 - sg)); }
    /* Line 393: Select this switch branch for the matching value. */
    case 4: return 1;
    /* Line 394: Select this switch branch for the matching value. */
    default: { real sg = 1 / (1 + exp(-x)); return sg * (1 - sg); }
    }
}

/* ------------------------------------------------------------------ kernels (forward) */
/* Line 399: Declare this file-local function; its parameters define the inputs it receives. */
static void encoder_forward(real *out, const int *tok, const real *wte, int B, int T, int C) {
    /* Line 400: Run the following loop for each item in the range or sequence specified here. */
    for (int b = 0; b < B; b++) for (int t = 0; t < T; t++) {
        /* Line 401: Declare the variable(s) used by the following computation and establish their types. */
        real *o = out + ((size_t)b * T + t) * C; const real *e = wte + (size_t)tok[b * T + t] * C;
        /* Line 402: Run the following loop for each item in the range or sequence specified here. */
        for (int i = 0; i < C; i++) o[i] = e[i];
    }
}
/* Rotate one head vector (hs dims = hs/2 pairs, split-half layout) by the angle in cs/sn.
 * sgn = +1 rotates forward, -1 undoes it (used on gradients: the inverse of a rotation is its transpose). */
/* Line 407: Declare this file-local function; its parameters define the inputs it receives. */
static void rope_head(real *x, int hs, const real *cs, const real *sn, real sgn) {
    /* Line 408: Declare the variable(s) used by the following computation and establish their types. */
    int h2 = hs / 2;
    /* Line 409: Run the following loop for each item in the range or sequence specified here. */
    for (int i = 0; i < h2; i++) {
        /* Line 410: Declare the variable(s) used by the following computation and establish their types. */
        real a = x[i], b = x[i + h2], c = cs[i], s = sgn * sn[i];
        /* Line 411: Update `x[i]` using the expression on this line. */
        x[i] = a * c - b * s; x[i + h2] = a * s + b * c;
    }
}
/* Rotate the q and k parts of every row of a (B,T,3C) qkv buffer, in place. */
/* Line 415: Declare this file-local function; its parameters define the inputs it receives. */
static void rope_rows(real *qkv, int B, int T, int C, int NH, const real *cs, const real *sn, real sgn) {
    /* Line 416: Declare the variable(s) used by the following computation and establish their types. */
    int hs = C / NH, h2 = hs / 2;
    #pragma omp parallel for collapse(2)
    /* Line 418: Run the following loop for each item in the range or sequence specified here. */
    for (int b = 0; b < B; b++) for (int t = 0; t < T; t++) {
        /* Line 419: Declare the variable(s) used by the following computation and establish their types. */
        real *row = qkv + ((size_t)b * T + t) * 3 * C;
        /* Line 420: Run the following loop for each item in the range or sequence specified here. */
        for (int h = 0; h < NH; h++) {
            /* Line 421: Perform this operation as part of the current algorithm step. */
            rope_head(row + h * hs, hs, cs + (size_t)t * h2, sn + (size_t)t * h2, sgn);
            /* Line 422: Perform this operation as part of the current algorithm step. */
            rope_head(row + C + h * hs, hs, cs + (size_t)t * h2, sn + (size_t)t * h2, sgn);
        }
    }
}
/* Line 426: Declare this file-local function; its parameters define the inputs it receives. */
static void layernorm_forward(real *out, real *mean, real *rstd, const real *inp, const real *w, const real *b, int N, int C) {
    #pragma omp parallel for
    /* Line 428: Run the following loop for each item in the range or sequence specified here. */
    for (int n = 0; n < N; n++) {
        /* Line 429: Declare the variable(s) used by the following computation and establish their types. */
        const real *x = inp + (size_t)n * C; real m = 0, v = 0;
        /* Line 430: Run the following loop for each item in the range or sequence specified here. */
        for (int i = 0; i < C; i++) m += x[i];
        /* Line 431: Update `m` using the expression on this line. */
        m /= C;
        /* Line 432: Run the following loop for each item in the range or sequence specified here. */
        for (int i = 0; i < C; i++) v += (x[i] - m) * (x[i] - m);
        /* Line 433: Declare the variable(s) used by the following computation and establish their types. */
        real s = 1 / sqrt(v / C + (real)1e-5);
        /* Line 434: Declare the variable(s) used by the following computation and establish their types. */
        real *o = out + (size_t)n * C;
        /* Line 435: Run the following loop for each item in the range or sequence specified here. */
        for (int i = 0; i < C; i++) o[i] = (x[i] - m) * s * w[i] + b[i];
        /* Line 436: Update `mean[n]` using the expression on this line. */
        mean[n] = m; rstd[n] = s;
    }
}
/* out[n,j] = sum_i inp[n,i] * W[j,i] + bias[j]      (W is stored (Cout, Cin)) */
/* Line 440: Declare this file-local function; its parameters define the inputs it receives. */
static void matmul_forward(real *out, const real *inp, const real *W, const real *bias, int N, int Ci, int Co) {
    #pragma omp parallel for
    /* Line 442: Run the following loop for each item in the range or sequence specified here. */
    for (int n = 0; n < N; n++) {
        /* Line 443: Declare the variable(s) used by the following computation and establish their types. */
        const real *x = inp + (size_t)n * Ci; real *o = out + (size_t)n * Co;
        /* Line 444: Run the following loop for each item in the range or sequence specified here. */
        for (int j = 0; j < Co; j++) {
            /* Line 445: Declare the variable(s) used by the following computation and establish their types. */
            const real *w = W + (size_t)j * Ci; real s = bias ? bias[j] : 0;
            #pragma omp simd reduction(+:s)
            /* Line 447: Run the following loop for each item in the range or sequence specified here. */
            for (int i = 0; i < Ci; i++) s += x[i] * w[i];
            /* Line 448: Update `o[j]` using the expression on this line. */
            o[j] = s;
        }
    }
}
/* Sparse causal attention. att holds, for every (b, head, t), the softmax weights of that query's
 * selected keys only: row length sp.km instead of T (n <= km entries are used). */
/* Line 454: Declare this file-local function; its parameters define the inputs it receives. */
static void attention_forward(real *out, real *att, const real *qkv, int B, int T, int C, int NH, Sparse sp) {
    /* Line 455: Declare the variable(s) used by the following computation and establish their types. */
    int hs = C / NH; real scale = 1 / sqrt((real)hs);
    #pragma omp parallel for collapse(3)
    /* Line 457: Run the following loop for each item in the range or sequence specified here. */
    for (int b = 0; b < B; b++) for (int t = 0; t < T; t++) for (int h = 0; h < NH; h++) {
        /* Line 458: Declare the variable(s) used by the following computation and establish their types. */
        int idx[MAXT]; int n = sparse_keys(t, sp.win, sp.stride, sp.sink, idx);
        /* Line 459: Declare the variable(s) used by the following computation and establish their types. */
        const real *q = qkv + ((size_t)b * T + t) * 3 * C + h * hs;
        /* Line 460: Declare the variable(s) used by the following computation and establish their types. */
        real *a = att + (((size_t)b * NH + h) * T + t) * sp.km;
        /* Line 461: Declare the variable(s) used by the following computation and establish their types. */
        real mx = -1e30;
        /* Line 462: Run the following loop for each item in the range or sequence specified here. */
        for (int ci = 0; ci < n; ci++) {
            /* Line 463: Declare the variable(s) used by the following computation and establish their types. */
            const real *k = qkv + ((size_t)b * T + idx[ci]) * 3 * C + C + h * hs; real s = 0;
            /* Line 464: Run the following loop for each item in the range or sequence specified here. */
            for (int i = 0; i < hs; i++) s += q[i] * k[i];
            /* Line 465: Update `a[ci]` using the expression on this line. */
            a[ci] = s * scale; if (a[ci] > mx) mx = a[ci];
        }
        /* Line 467: Declare the variable(s) used by the following computation and establish their types. */
        real sum = 0;
        /* Line 468: Run the following loop for each item in the range or sequence specified here. */
        for (int ci = 0; ci < n; ci++) { a[ci] = exp(a[ci] - mx); sum += a[ci]; }
        /* Line 469: Run the following loop for each item in the range or sequence specified here. */
        for (int ci = 0; ci < n; ci++) a[ci] /= sum;
        /* Line 470: Declare the variable(s) used by the following computation and establish their types. */
        real *o = out + ((size_t)b * T + t) * C + h * hs;
        /* Line 471: Run the following loop for each item in the range or sequence specified here. */
        for (int i = 0; i < hs; i++) o[i] = 0;
        /* Line 472: Run the following loop for each item in the range or sequence specified here. */
        for (int ci = 0; ci < n; ci++) {
            /* Line 473: Declare the variable(s) used by the following computation and establish their types. */
            const real *v = qkv + ((size_t)b * T + idx[ci]) * 3 * C + 2 * C + h * hs;
            /* Line 474: Run the following loop for each item in the range or sequence specified here. */
            for (int i = 0; i < hs; i++) o[i] += a[ci] * v[i];
        }
    }
}
/* Line 478: Declare this file-local function; its parameters define the inputs it receives. */
static void act_forward(real *out, const real *inp, int rows, int H, const unsigned char *act) {
    #pragma omp parallel for
    /* Line 480: Run the following loop for each item in the range or sequence specified here. */
    for (int r = 0; r < rows; r++) {
        /* Line 481: Declare the variable(s) used by the following computation and establish their types. */
        const real *x = inp + (size_t)r * H; real *o = out + (size_t)r * H;
        /* Line 482: Run the following loop for each item in the range or sequence specified here. */
        for (int j = 0; j < H; j++) o[j] = act_f(act[j], x[j]);
    }
}
/* Line 485: Perform this operation as part of the current algorithm step. */
static void residual_forward(real *out, const real *a, const real *b, size_t N) { for (size_t i = 0; i < N; i++) out[i] = a[i] + b[i]; }

/* ------------------------------------------------------------------ kernels (backward) */
/* Line 488: Declare this file-local function; its parameters define the inputs it receives. */
static void encoder_backward(real *dwte, const real *dout, const int *tok, int B, int T, int C) {
    /* Line 489: Run the following loop for each item in the range or sequence specified here. */
    for (int b = 0; b < B; b++) for (int t = 0; t < T; t++) {
        /* Line 490: Declare the variable(s) used by the following computation and establish their types. */
        const real *d = dout + ((size_t)b * T + t) * C; real *e = dwte + (size_t)tok[b * T + t] * C;
        /* Line 491: Run the following loop for each item in the range or sequence specified here. */
        for (int i = 0; i < C; i++) e[i] += d[i];
    }
}
/* Line 494: Perform this operation as part of the current algorithm step. */
static void layernorm_backward(real *dinp, real *dw, real *db, const real *dout, const real *inp,
                               /* Line 495: Declare the variable(s) used by the following computation and establish their types. */
                               const real *w, const real *mean, const real *rstd, int N, int C) {
    /* Line 496: Run the following loop for each item in the range or sequence specified here. */
    for (int n = 0; n < N; n++) {
        /* Line 497: Declare the variable(s) used by the following computation and establish their types. */
        const real *d = dout + (size_t)n * C, *x = inp + (size_t)n * C; real *di = dinp + (size_t)n * C;
        /* Line 498: Declare the variable(s) used by the following computation and establish their types. */
        real m = mean[n], s = rstd[n], a = 0, b = 0;
        /* Line 499: Run the following loop for each item in the range or sequence specified here. */
        for (int i = 0; i < C; i++) { real nm = (x[i] - m) * s, dn = w[i] * d[i]; a += dn; b += dn * nm; }
        /* Line 500: Update `a` using the expression on this line. */
        a /= C; b /= C;
        /* Line 501: Run the following loop for each item in the range or sequence specified here. */
        for (int i = 0; i < C; i++) {
            /* Line 502: Declare the variable(s) used by the following computation and establish their types. */
            real nm = (x[i] - m) * s, dn = w[i] * d[i];
            /* Line 503: Update `db[i]` using the expression on this line. */
            db[i] += d[i]; dw[i] += nm * d[i];
            /* Line 504: Update `di[i]` using the expression on this line. */
            di[i] += (dn - a - nm * b) * s;
        }
    }
}
/* dW or dB may be NULL (frozen); dinp may be NULL. Everything accumulates (+=). */
/* Line 509: Perform this operation as part of the current algorithm step. */
static void matmul_backward(real *dinp, real *dW, real *dB, const real *dout, const real *inp, const real *W,
                            /* Line 510: Declare the variable(s) used by the following computation and establish their types. */
                            int N, int Ci, int Co) {
    /* Line 511: Check this condition before executing the associated branch: dinp. */
    if (dinp) {
        #pragma omp parallel for
        /* Line 513: Run the following loop for each item in the range or sequence specified here. */
        for (int n = 0; n < N; n++) {
            /* Line 514: Declare the variable(s) used by the following computation and establish their types. */
            real *di = dinp + (size_t)n * Ci;
            /* Line 515: Run the following loop for each item in the range or sequence specified here. */
            for (int j = 0; j < Co; j++) {
                /* Line 516: Declare the variable(s) used by the following computation and establish their types. */
                real g = dout[(size_t)n * Co + j]; const real *w = W + (size_t)j * Ci;
                /* Line 517: Run the following loop for each item in the range or sequence specified here. */
                for (int i = 0; i < Ci; i++) di[i] += g * w[i];
            }
        }
    }
    /* Line 521: Check this condition before executing the associated branch: dW || dB. */
    if (dW || dB) {
        #pragma omp parallel for
        /* Line 523: Run the following loop for each item in the range or sequence specified here. */
        for (int j = 0; j < Co; j++) {
            /* Line 524: Declare the variable(s) used by the following computation and establish their types. */
            real *dw = dW ? dW + (size_t)j * Ci : NULL, db = 0;
            /* Line 525: Run the following loop for each item in the range or sequence specified here. */
            for (int n = 0; n < N; n++) {
                /* Line 526: Declare the variable(s) used by the following computation and establish their types. */
                real g = dout[(size_t)n * Co + j]; db += g;
                /* Line 527: Check this condition before executing the associated branch: dw) { const real *x = inp + (size_t)n * Ci; for (int i = 0; i < Ci; i++. */
                if (dw) { const real *x = inp + (size_t)n * Ci; for (int i = 0; i < Ci; i++) dw[i] += g * x[i]; }
            }
            /* Line 529: Check this condition before executing the associated branch: dB. */
            if (dB) dB[j] += db;
        }
    }
}
/* Gradient w.r.t. the (already rotated) q, k and v. The caller undoes the rotation on dq, dk. */
/* Line 534: Declare this file-local function; its parameters define the inputs it receives. */
static void attention_backward(real *dqkv, const real *dout, const real *qkv, const real *att, int B, int T, int C, int NH, Sparse sp) {
    /* Line 535: Declare the variable(s) used by the following computation and establish their types. */
    int hs = C / NH; real scale = 1 / sqrt((real)hs);
    #pragma omp parallel for collapse(2)
    /* Line 537: Run the following loop for each item in the range or sequence specified here. */
    for (int b = 0; b < B; b++) for (int h = 0; h < NH; h++) {
        /* Line 538: Declare the variable(s) used by the following computation and establish their types. */
        real datt[MAXT]; int idx[MAXT];
        /* Line 539: Run the following loop for each item in the range or sequence specified here. */
        for (int t = 0; t < T; t++) {
            /* Line 540: Declare the variable(s) used by the following computation and establish their types. */
            int n = sparse_keys(t, sp.win, sp.stride, sp.sink, idx);
            /* Line 541: Declare the variable(s) used by the following computation and establish their types. */
            const real *a = att + (((size_t)b * NH + h) * T + t) * sp.km;
            /* Line 542: Declare the variable(s) used by the following computation and establish their types. */
            const real *d = dout + ((size_t)b * T + t) * C + h * hs;
            /* Line 543: Declare the variable(s) used by the following computation and establish their types. */
            const real *q = qkv + ((size_t)b * T + t) * 3 * C + h * hs;
            /* Line 544: Declare the variable(s) used by the following computation and establish their types. */
            real *dq = dqkv + ((size_t)b * T + t) * 3 * C + h * hs;
            /* Line 545: Declare the variable(s) used by the following computation and establish their types. */
            real dot = 0;
            /* Line 546: Run the following loop for each item in the range or sequence specified here. */
            for (int ci = 0; ci < n; ci++) {
                /* Line 547: Declare the variable(s) used by the following computation and establish their types. */
                const real *v = qkv + ((size_t)b * T + idx[ci]) * 3 * C + 2 * C + h * hs;
                /* Line 548: Declare the variable(s) used by the following computation and establish their types. */
                real *dv = dqkv + ((size_t)b * T + idx[ci]) * 3 * C + 2 * C + h * hs;
                /* Line 549: Declare the variable(s) used by the following computation and establish their types. */
                real s = 0;
                /* Line 550: Run the following loop for each item in the range or sequence specified here. */
                for (int i = 0; i < hs; i++) { s += d[i] * v[i]; dv[i] += a[ci] * d[i]; }
                /* Line 551: Update `datt[ci]` using the expression on this line. */
                datt[ci] = s; dot += a[ci] * s;
            }
            /* Line 553: Run the following loop for each item in the range or sequence specified here. */
            for (int ci = 0; ci < n; ci++) {
                /* Line 554: Declare the variable(s) used by the following computation and establish their types. */
                const real *k = qkv + ((size_t)b * T + idx[ci]) * 3 * C + C + h * hs;
                /* Line 555: Declare the variable(s) used by the following computation and establish their types. */
                real *dk = dqkv + ((size_t)b * T + idx[ci]) * 3 * C + C + h * hs;
                /* Line 556: Declare the variable(s) used by the following computation and establish their types. */
                real g = a[ci] * (datt[ci] - dot) * scale;      /* softmax backward, then scale */
                /* Line 557: Run the following loop for each item in the range or sequence specified here. */
                for (int i = 0; i < hs; i++) { dq[i] += g * k[i]; dk[i] += g * q[i]; }
            }
        }
    }
}
/* Line 562: Declare this file-local function; its parameters define the inputs it receives. */
static void act_backward(real *dinp, const real *inp, const real *dout, int rows, int H, const unsigned char *act) {
    #pragma omp parallel for
    /* Line 564: Run the following loop for each item in the range or sequence specified here. */
    for (int r = 0; r < rows; r++) {
        /* Line 565: Declare the variable(s) used by the following computation and establish their types. */
        size_t o = (size_t)r * H;
        /* Line 566: Run the following loop for each item in the range or sequence specified here. */
        for (int j = 0; j < H; j++) dinp[o + j] += act_d(act[j], inp[o + j]) * dout[o + j];
    }
}

/* ------------------------------------------------------------------ activations */
/* Line 571: Begin defining a type alias or structure used by the model. */
typedef struct { real *ln1, *ln1m, *ln1r, *qkv, *atty, *att, *ap, *res2, *ln2, *ln2m, *ln2r, *fch, *fchg, *fp, *res3; } LayerActs;
/* Line 572: Begin defining a type alias or structure used by the model. */
typedef struct {
    /* Line 573: Declare the variable(s) used by the following computation and establish their types. */
    int B, T, n_act, first_train, km; size_t bytes;
    /* Line 574: Declare the variable(s) used by the following computation and establish their types. */
    real *enc, *last, *lnf, *lnfm, *lnfr, *logits, *probs;
    /* Line 575: Declare the variable(s) used by the following computation and establish their types. */
    real *dres, *dlnf, *dfchg, *dfch, *dln2, *datty, *dqkv, *dln1;
    /* Line 576: Perform this operation as part of the current algorithm step. */
    LayerActs scratch, own[MAXL], *la[MAXL];
    /* Line 577: Perform this operation as part of the current algorithm step. */
    void *blocks[4096]; int nb;
} Acts;

/* Line 580: Allocate or resize memory for the data structure described by this assignment. */
static real *aalloc(Acts *a, size_t n) { real *p = calloc(n, sizeof(real)); a->blocks[a->nb++] = p; a->bytes += n * sizeof(real); return p; }
/* Line 581: Declare this file-local function; its parameters define the inputs it receives. */
static void layer_alloc(Acts *a, LayerActs *L, const Config *c) {
    /* Line 582: Declare the variable(s) used by the following computation and establish their types. */
    size_t BT = (size_t)a->B * a->T, C = c->C, NH = c->NH, T = a->T;
    /* Line 583: Update `L->ln1` using the expression on this line. */
    L->ln1 = aalloc(a, BT * C); L->ln1m = aalloc(a, BT); L->ln1r = aalloc(a, BT);
    /* Line 584: Update `L->qkv` using the expression on this line. */
    L->qkv = aalloc(a, BT * 3 * C); L->atty = aalloc(a, BT * C);
    /* Line 585: Update `L->att` using the expression on this line. */
    L->att = aalloc(a, (size_t)a->B * NH * T * a->km);          /* km < T when attention is sparse */
    /* Line 586: Update `L->ap` using the expression on this line. */
    L->ap = aalloc(a, BT * C); L->res2 = aalloc(a, BT * C);
    /* Line 587: Update `L->ln2` using the expression on this line. */
    L->ln2 = aalloc(a, BT * C); L->ln2m = aalloc(a, BT); L->ln2r = aalloc(a, BT);
    /* Line 588: Update `L->fch` using the expression on this line. */
    L->fch = aalloc(a, BT * 4 * C); L->fchg = aalloc(a, BT * 4 * C); L->fp = aalloc(a, BT * C); L->res3 = aalloc(a, BT * C);
}
/* Layers below first_train share one scratch buffer (their activations are never needed again). */
/* Line 591: Declare this file-local function; its parameters define the inputs it receives. */
static void acts_alloc(Acts *a, const Config *c, int B, int T, int n_act, int first_train, int training) {
    /* Line 592: Initialize a memory region with the specified byte value. */
    memset(a, 0, sizeof(*a));
    /* Line 593: Update `a->B` using the expression on this line. */
    a->B = B; a->T = T; a->n_act = n_act; a->first_train = first_train;
    /* Line 594: Update `a->km` using the expression on this line. */
    a->km = sparse_km(T, c->win, c->stride, c->sink);
    /* Line 595: Declare the variable(s) used by the following computation and establish their types. */
    size_t BT = (size_t)B * T, C = c->C, V = c->V;
    /* Line 596: Update `a->enc` using the expression on this line. */
    a->enc = aalloc(a, BT * C); a->lnf = aalloc(a, BT * C); a->lnfm = aalloc(a, BT); a->lnfr = aalloc(a, BT);
    /* Line 597: Update `a->logits` using the expression on this line. */
    a->logits = aalloc(a, BT * V); a->probs = aalloc(a, BT * V);
    /* Line 598: Perform this operation as part of the current algorithm step. */
    layer_alloc(a, &a->scratch, c);
    /* Line 599: Run the following loop for each item in the range or sequence specified here. */
    for (int l = 0; l < n_act; l++) {
        /* Line 600: Check this condition before executing the associated branch: l < first_train. */
        if (l < first_train) a->la[l] = &a->scratch;
        /* Line 601: Handle the alternative branch when the preceding condition was false. */
        else { layer_alloc(a, &a->own[l], c); a->la[l] = &a->own[l]; }
    }
    /* Line 603: Check this condition before executing the associated branch: training. */
    if (training) {
        /* Line 604: Update `a->dres` using the expression on this line. */
        a->dres = aalloc(a, BT * C); a->dlnf = aalloc(a, BT * C); a->dfchg = aalloc(a, BT * 4 * C);
        /* Line 605: Update `a->dfch` using the expression on this line. */
        a->dfch = aalloc(a, BT * 4 * C); a->dln2 = aalloc(a, BT * C); a->datty = aalloc(a, BT * C);
        /* Line 606: Update `a->dqkv` using the expression on this line. */
        a->dqkv = aalloc(a, BT * 3 * C); a->dln1 = aalloc(a, BT * C);
    }
}
/* Line 609: Release previously allocated memory so it is not leaked. */
static void acts_free(Acts *a) { for (int i = 0; i < a->nb; i++) free(a->blocks[i]); a->nb = 0; }

/* ------------------------------------------------------------------ forward / backward */
/* Line 612: Declare this file-local function; its parameters define the inputs it receives. */
static Sparse sparse_of(const Config *c, const Acts *a) {
    /* Line 613: Declare the variable(s) used by the following computation and establish their types. */
    Sparse sp = { c->win, c->stride, c->sink, a->km };
    /* Line 614: Check this condition before executing the associated branch: a->km < sparse_km(a->T, c->win, c->stride, c->sink). */
    if (a->km < sparse_km(a->T, c->win, c->stride, c->sink)) {      /* attention rows would overflow */
        /* Line 615: Format and write diagnostic or user-facing text. */
        fprintf(stderr, "internal error: activation buffers were allocated for a different attention pattern\n"); abort(); }
    /* Line 616: Return this value to the caller and finish the current function. */
    return sp;
}
/* Line 618: Declare this file-local function; its parameters define the inputs it receives. */
static real forward(Model *M, Acts *a, const int *tok, const int *tgt) {
    /* Line 619: Declare the variable(s) used by the following computation and establish their types. */
    const Config *c = &M->c; const Ptrs *P = &M->P;
    /* Line 620: Declare the variable(s) used by the following computation and establish their types. */
    int B = a->B, T = a->T, C = c->C, V = c->V, NH = c->NH, BT = B * T;
    /* Line 621: Declare the variable(s) used by the following computation and establish their types. */
    Sparse sp = sparse_of(c, a);
    /* Line 622: Perform this operation as part of the current algorithm step. */
    encoder_forward(a->enc, tok, P->wte, B, T, C);
    /* Line 623: Declare the variable(s) used by the following computation and establish their types. */
    real *inp = a->enc;
    /* Line 624: Run the following loop for each item in the range or sequence specified here. */
    for (int l = 0; l < a->n_act; l++) {
        /* Line 625: Perform this operation as part of the current algorithm step. */
        LayerActs *L = a->la[l];
        /* Line 626: Perform this operation as part of the current algorithm step. */
        layernorm_forward(L->ln1, L->ln1m, L->ln1r, inp, P->l[l].ln1w, P->l[l].ln1b, BT, C);
        /* Line 627: Perform this operation as part of the current algorithm step. */
        matmul_forward(L->qkv, L->ln1, P->l[l].qkvw, P->l[l].qkvb, BT, C, 3 * C);
        /* Line 628: Perform this operation as part of the current algorithm step. */
        rope_rows(L->qkv, B, T, C, NH, M->rcos, M->rsin, 1);       /* q and k now carry their position */
        /* Line 629: Perform this operation as part of the current algorithm step. */
        attention_forward(L->atty, L->att, L->qkv, B, T, C, NH, sp);
        /* Line 630: Perform this operation as part of the current algorithm step. */
        matmul_forward(L->ap, L->atty, P->l[l].apw, P->l[l].apb, BT, C, C);
        /* Line 631: Perform this operation as part of the current algorithm step. */
        residual_forward(L->res2, inp, L->ap, (size_t)BT * C);   /* last use of inp: scratch aliasing is safe */
        /* Line 632: Perform this operation as part of the current algorithm step. */
        layernorm_forward(L->ln2, L->ln2m, L->ln2r, L->res2, P->l[l].ln2w, P->l[l].ln2b, BT, C);
        /* Line 633: Perform this operation as part of the current algorithm step. */
        matmul_forward(L->fch, L->ln2, P->l[l].fcw, P->l[l].fcb, BT, C, 4 * C);
        /* Line 634: Perform this operation as part of the current algorithm step. */
        act_forward(L->fchg, L->fch, BT, 4 * C, M->act);
        /* Line 635: Check this condition before executing the associated branch: M->abl_l == l. */
        if (M->abl_l == l)                                   /* analysis: silence one hidden unit */
            /* Line 636: Run the following loop for each item in the range or sequence specified here. */
            for (int n = 0; n < BT; n++) L->fchg[(size_t)n * 4 * C + M->abl_j] = 0;
        /* Line 637: Perform this operation as part of the current algorithm step. */
        matmul_forward(L->fp, L->fchg, P->l[l].fpw, P->l[l].fpb, BT, 4 * C, C);
        /* Line 638: Perform this operation as part of the current algorithm step. */
        residual_forward(L->res3, L->res2, L->fp, (size_t)BT * C);
        /* Line 639: Update `inp` using the expression on this line. */
        inp = L->res3;
    }
    /* Line 641: Update `a->last` using the expression on this line. */
    a->last = inp;
    /* Line 642: Perform this operation as part of the current algorithm step. */
    layernorm_forward(a->lnf, a->lnfm, a->lnfr, inp, P->lnfw, P->lnfb, BT, C);
    /* Line 643: Perform this operation as part of the current algorithm step. */
    matmul_forward(a->logits, a->lnf, P->wte, NULL, BT, C, V);     /* tied output head */
    /* Line 644: Check this condition before executing the associated branch: !tgt. */
    if (!tgt) return 0;
    /* Line 645: Declare the variable(s) used by the following computation and establish their types. */
    real loss = 0;
    /* Line 646: Run the following loop for each item in the range or sequence specified here. */
    for (int n = 0; n < BT; n++) {
        /* Line 647: Declare the variable(s) used by the following computation and establish their types. */
        const real *x = a->logits + (size_t)n * V; real *pr = a->probs + (size_t)n * V, mx = x[0], sum = 0;
        /* Line 648: Run the following loop for each item in the range or sequence specified here. */
        for (int i = 1; i < V; i++) if (x[i] > mx) mx = x[i];
        /* Line 649: Run the following loop for each item in the range or sequence specified here. */
        for (int i = 0; i < V; i++) { pr[i] = exp(x[i] - mx); sum += pr[i]; }
        /* Line 650: Run the following loop for each item in the range or sequence specified here. */
        for (int i = 0; i < V; i++) pr[i] /= sum;
        /* Line 651: Update `loss` using the expression on this line. */
        loss -= log(pr[tgt[n]]);
    }
    /* Line 653: Return this value to the caller and finish the current function. */
    return loss / BT;
}

/* Gradients accumulate into M->grads. Stops at layer first_train; embeddings only if train_emb. */
/* Line 657: Declare this file-local function; its parameters define the inputs it receives. */
static void backward(Model *M, Acts *a, const int *tok, const int *tgt, int train_emb, real gscale) {
    /* Line 658: Declare the variable(s) used by the following computation and establish their types. */
    const Config *c = &M->c; const Ptrs *P = &M->P, *G = &M->G;
    /* Line 659: Declare the variable(s) used by the following computation and establish their types. */
    int B = a->B, T = a->T, C = c->C, V = c->V, NH = c->NH, BT = B * T, ft = a->first_train;
    /* Line 660: Declare the variable(s) used by the following computation and establish their types. */
    Sparse sp = sparse_of(c, a);
    /* Line 661: Run the following loop for each item in the range or sequence specified here. */
    for (int n = 0; n < BT; n++) {                                   /* dlogits = (p - onehot) / BT */
        /* Line 662: Declare the variable(s) used by the following computation and establish their types. */
        real *pr = a->probs + (size_t)n * V;
        /* Line 663: Run the following loop for each item in the range or sequence specified here. */
        for (int i = 0; i < V; i++) pr[i] *= gscale / BT;
        /* Line 664: Update `pr[tgt[n]]` using the expression on this line. */
        pr[tgt[n]] -= gscale / BT;
    }
    /* Line 666: Initialize a memory region with the specified byte value. */
    memset(a->dlnf, 0, sizeof(real) * BT * C); memset(a->dres, 0, sizeof(real) * BT * C);
    /* Line 667: Perform this operation as part of the current algorithm step. */
    matmul_backward(a->dlnf, train_emb ? G->wte : NULL, NULL, a->probs, a->lnf, P->wte, BT, C, V);
    /* Line 668: Perform this operation as part of the current algorithm step. */
    layernorm_backward(a->dres, G->lnfw, G->lnfb, a->dlnf, a->last, P->lnfw, a->lnfm, a->lnfr, BT, C);
    /* Line 669: Run the following loop for each item in the range or sequence specified here. */
    for (int l = a->n_act - 1; l >= ft; l--) {
        /* Line 670: Perform this operation as part of the current algorithm step. */
        LayerActs *L = a->la[l]; real *inp = (l == 0) ? a->enc : a->la[l - 1]->res3;
        /* Line 671: Initialize a memory region with the specified byte value. */
        memset(a->dfchg, 0, sizeof(real) * BT * 4 * C); memset(a->dln2, 0, sizeof(real) * BT * C);
        /* Line 672: Perform this operation as part of the current algorithm step. */
        matmul_backward(a->dfchg, G->l[l].fpw, G->l[l].fpb, a->dres, L->fchg, P->l[l].fpw, BT, 4 * C, C);
        /* Line 673: Initialize a memory region with the specified byte value. */
        memset(a->dfch, 0, sizeof(real) * BT * 4 * C);
        /* Line 674: Perform this operation as part of the current algorithm step. */
        act_backward(a->dfch, L->fch, a->dfchg, BT, 4 * C, M->act);
        /* Line 675: Perform this operation as part of the current algorithm step. */
        matmul_backward(a->dln2, G->l[l].fcw, G->l[l].fcb, a->dfch, L->ln2, P->l[l].fcw, BT, C, 4 * C);
        /* Line 676: Perform this operation as part of the current algorithm step. */
        layernorm_backward(a->dres, G->l[l].ln2w, G->l[l].ln2b, a->dln2, L->res2, P->l[l].ln2w, L->ln2m, L->ln2r, BT, C);
        /* Line 677: Initialize a memory region with the specified byte value. */
        memset(a->datty, 0, sizeof(real) * BT * C); memset(a->dqkv, 0, sizeof(real) * BT * 3 * C);
        /* Line 678: Initialize a memory region with the specified byte value. */
        memset(a->dln1, 0, sizeof(real) * BT * C);
        /* Line 679: Perform this operation as part of the current algorithm step. */
        matmul_backward(a->datty, G->l[l].apw, G->l[l].apb, a->dres, L->atty, P->l[l].apw, BT, C, C);
        /* Line 680: Perform this operation as part of the current algorithm step. */
        attention_backward(a->dqkv, a->datty, L->qkv, L->att, B, T, C, NH, sp);
        /* Line 681: Perform this operation as part of the current algorithm step. */
        rope_rows(a->dqkv, B, T, C, NH, M->rcos, M->rsin, -1);     /* undo the rotation on dq, dk */
        /* Line 682: Perform this operation as part of the current algorithm step. */
        matmul_backward(a->dln1, G->l[l].qkvw, G->l[l].qkvb, a->dqkv, L->ln1, P->l[l].qkvw, BT, C, 3 * C);
        /* Line 683: Perform this operation as part of the current algorithm step. */
        layernorm_backward(a->dres, G->l[l].ln1w, G->l[l].ln1b, a->dln1, inp, P->l[l].ln1w, L->ln1m, L->ln1r, BT, C);
    }
    /* Line 685: Check this condition before executing the associated branch: train_emb) encoder_backward(G->wte, a->dres, tok, B, T, C. */
    if (train_emb) encoder_backward(G->wte, a->dres, tok, B, T, C);
}

/* ------------------------------------------------------------------ optimizer */
/* Line 689: Begin defining a type alias or structure used by the model. */
typedef struct { size_t off, len; } Range;
/* Line 690: Declare this file-local function; its parameters define the inputs it receives. */
static int trainable_ranges(Model *M, int ft, int n_act, int train_emb, Range *r) {
    /* Line 691: Declare the variable(s) used by the following computation and establish their types. */
    int n = 0; const Config *c = &M->c; real *base = M->params;
    /* Line 692: Check this condition before executing the associated branch: train_emb) r[n++] = (Range){ (size_t)(M->P.wte - base), (size_t. */
    if (train_emb) r[n++] = (Range){ (size_t)(M->P.wte - base), (size_t)c->V * c->C };
    /* Line 693: Run the following loop for each item in the range or sequence specified here. */
    for (int l = ft; l < n_act; l++) r[n++] = (Range){ (size_t)(M->P.l[l].ln1w - base), layer_size(c) };
    /* Line 694: Update `r[n` using the expression on this line. */
    r[n++] = (Range){ (size_t)(M->P.lnfw - base), (size_t)2 * c->C };
    /* Line 695: Return this value to the caller and finish the current function. */
    return n;
}
/* Line 697: Declare this file-local function; its parameters define the inputs it receives. */
static void adamw_step(Model *M, const Range *r, int nr, real lr, int t, real wd, real clip) {
    /* Line 698: Declare the variable(s) used by the following computation and establish their types. */
    double sq = 0;
    /* Line 699: Run the following loop for each item in the range or sequence specified here. */
    for (int k = 0; k < nr; k++) for (size_t i = 0; i < r[k].len; i++) { double g = M->grads[r[k].off + i]; sq += g * g; }
    /* Line 700: Declare the variable(s) used by the following computation and establish their types. */
    real norm = sqrt((real)sq), coef = (clip > 0 && norm > clip) ? clip / norm : 1;
    /* Line 701: Declare the variable(s) used by the following computation and establish their types. */
    const real b1 = 0.9, b2 = 0.95, eps = 1e-8;
    /* Line 702: Declare the variable(s) used by the following computation and establish their types. */
    real c1 = 1 - pow(b1, t), c2 = 1 - pow(b2, t);
    /* Line 703: Run the following loop for each item in the range or sequence specified here. */
    for (int k = 0; k < nr; k++) for (size_t i = 0; i < r[k].len; i++) {
        /* Line 704: Declare the variable(s) used by the following computation and establish their types. */
        size_t j = r[k].off + i; real g = M->grads[j] * coef;
        /* Line 705: Update `M->m[j]` using the expression on this line. */
        M->m[j] = b1 * M->m[j] + (1 - b1) * g; M->v[j] = b2 * M->v[j] + (1 - b2) * g * g;
        /* Line 706: Update `M->params[j]` using the expression on this line. */
        M->params[j] -= lr * ((M->m[j] / c1) / (sqrt(M->v[j] / c2) + eps) + wd * M->params[j]);
    }
}

/* ------------------------------------------------------------------ stacking */
/* Line 711: Declare this file-local function; its parameters define the inputs it receives. */
static void grow_copy(Model *M, int old, int new_) {
    /* Line 712: Declare the variable(s) used by the following computation and establish their types. */
    size_t ls = layer_size(&M->c);
    /* Line 713: Run the following loop for each item in the range or sequence specified here. */
    for (int i = old; i < new_; i++) memcpy(M->P.l[i].ln1w, M->P.l[i - old].ln1w, ls * sizeof(real));
}

/* ------------------------------------------------------------------ data */
/* raw = the text as bytes; data = the same text as token ids (made by tokenize_data) */
/* Line 718: Perform this operation as part of the current algorithm step. */
static unsigned char *raw; static size_t nraw;
/* Line 719: Perform this operation as part of the current algorithm step. */
static int *data; static size_t ndata;
/* Line 720: Perform this operation as part of the current algorithm step. */
static void raw_set(unsigned char *b, size_t n) {          /* takes ownership of b; drops stale tokens */
    /* Line 721: Release previously allocated memory so it is not leaked. */
    free(raw); free(data); data = NULL; ndata = 0; raw = b; nraw = n;
}
/* Line 723: Declare this file-local function; its parameters define the inputs it receives. */
static void make_synthetic(size_t n) {
    /* Line 724: Declare the variable(s) used by the following computation and establish their types. */
    const char *S[] = {"the cat", "a dog", "the bird", "a fox", "my friend", "the old man"};
    /* Line 725: Declare the variable(s) used by the following computation and establish their types. */
    const char *Vb[] = {"sat on", "ran to", "looked at", "jumped on", "walked past", "slept near"};
    /* Line 726: Declare the variable(s) used by the following computation and establish their types. */
    const char *O[] = {"the mat.", "a tree.", "the sun.", "a hill.", "the river.", "an old house."};
    /* Line 727: Allocate or resize memory for the data structure described by this assignment. */
    unsigned char *buf = malloc(n + 128); size_t len = 0;
    /* Line 728: Repeat the following block while this condition remains true. */
    while (len < n) len += (size_t)sprintf((char *)buf + len, "%s %s %s ", S[rnd32() % 6], Vb[rnd32() % 6], O[rnd32() % 6]);
    /* Line 729: Perform this operation as part of the current algorithm step. */
    raw_set(buf, len);
}
/* Line 731: Perform this operation as part of the current algorithm step. */
static int try_load_file(const char *path) {                 /* 0 = ok, -1 = failed (nothing changed) */
    /* Line 732: Open the requested file using the mode supplied here. */
    FILE *f = fopen(path, "rb"); if (!f) return -1;
    /* Line 733: Perform this operation as part of the current algorithm step. */
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    /* Line 734: Check this condition before executing the associated branch: n <= 0) { fclose(f. */
    if (n <= 0) { fclose(f); return -1; }
    /* Line 735: Allocate or resize memory for the data structure described by this assignment. */
    unsigned char *b = malloc((size_t)n);
    /* Line 736: Check this condition before executing the associated branch: fread(b, 1, (size_t)n, f) != (size_t)n) { fclose(f); free(b. */
    if (fread(b, 1, (size_t)n, f) != (size_t)n) { fclose(f); free(b); return -1; }
    /* Line 737: Close the file handle and release its associated resources. */
    fclose(f);
    /* Line 738: Perform this operation as part of the current algorithm step. */
    raw_set(b, (size_t)n); return 0;
}
/* Line 740: Declare this file-local function; its parameters define the inputs it receives. */
static void load_file(const char *path) {
    /* Line 741: Check this condition before executing the associated branch: try_load_file(path)) { fprintf(stderr, "cannot read %s (missing or empty)\n", path); exit(1. */
    if (try_load_file(path)) { fprintf(stderr, "cannot read %s (missing or empty)\n", path); exit(1); }
}
/* Line 743: Declare this file-local function; its parameters define the inputs it receives. */
static void tokenize_data(const Tokenizer *tk) {
    /* Line 744: Allocate or resize memory for the data structure described by this assignment. */
    free(data); data = malloc((nraw ? nraw : 1) * sizeof(int));
    /* Line 745: Update `ndata` using the expression on this line. */
    ndata = tok_encode(tk, raw, nraw, data);
    /* Line 746: Format and write diagnostic or user-facing text. */
    printf("tokenized %zu bytes into %zu tokens (%.2f bytes/token)\n", nraw, ndata, ndata ? (double)nraw / (double)ndata : 0.0);
}
/* A model with a vocabulary above 256 but no merges yet learns its BPE merges from the first text it sees. */
/* Line 749: Declare this file-local function; its parameters define the inputs it receives. */
static int ensure_tokenizer(Model *M) {
    /* Line 750: Check this condition before executing the associated branch: M->c.V <= 256 || M->tok.nm > 0 || !nraw. */
    if (M->c.V <= 256 || M->tok.nm > 0 || !nraw) return 0;
    /* Line 751: Perform this operation as part of the current algorithm step. */
    tok_train(&M->tok, raw, nraw, M->c.V - 256, 1);
    /* Line 752: Return this value to the caller and finish the current function. */
    return M->tok.nm > 0;
}
/* Line 754: Declare this file-local function; its parameters define the inputs it receives. */
static void get_batch(int *x, int *y, int B, int T) {
    /* Line 755: Run the following loop for each item in the range or sequence specified here. */
    for (int b = 0; b < B; b++) {
        /* Line 756: Declare the variable(s) used by the following computation and establish their types. */
        size_t o = rnd32() % (ndata - T - 1);
        /* Line 757: Run the following loop for each item in the range or sequence specified here. */
        for (int t = 0; t < T; t++) { x[b * T + t] = data[o + t]; y[b * T + t] = data[o + t + 1]; }
    }
}

/* ------------------------------------------------------------------ model <-> bytes */
/* file = "SGPT3" + 11 ints + 2*nmerges ints (the tokenizer) + parameters */
#define NHDR 11
/* Line 764: Perform this operation as part of the current algorithm step. */
static size_t model_hdr_bytes(const Model *M) { return 8 + NHDR * sizeof(int) + 2 * (size_t)M->tok.nm * sizeof(int); }
/* Line 765: Declare this file-local function; its parameters define the inputs it receives. */
static void model_free(Model *M) {
    /* Line 766: Release previously allocated memory so it is not leaked. */
    free(M->params); free(M->grads); free(M->m); free(M->v); free(M->act); free(M->rcos); free(M->rsin);
    /* Line 767: Release previously allocated memory so it is not leaked. */
    tok_free(&M->tok); memset(M, 0, sizeof *M);
}
/* Line 769: Declare this file-local function; its parameters define the inputs it receives. */
static unsigned char *model_to_buf(const Model *M, size_t *len) {
    /* Line 770: Declare the variable(s) used by the following computation and establish their types. */
    size_t pb = M->n * sizeof(real), hb = model_hdr_bytes(M);
    /* Line 771: Allocate or resize memory for the data structure described by this assignment. */
    unsigned char *b = malloc(hb + pb);
    /* Line 772: Declare the variable(s) used by the following computation and establish their types. */
    int h[NHDR] = { M->c.V, M->c.T, M->c.C, M->c.NH, M->c.L, (int)sizeof(real), M->mixed,
                    /* Line 773: Perform this operation as part of the current algorithm step. */
                    M->c.win, M->c.stride, M->c.sink, M->tok.nm };
    /* Line 774: Copy a block of bytes from the source buffer into the destination buffer. */
    memcpy(b, "SGPT3\0\0\0", 8); memcpy(b + 8, h, sizeof h);
    /* Line 775: Run the following loop for each item in the range or sequence specified here. */
    for (int m = 0; m < M->tok.nm; m++) {
        /* Line 776: Declare the variable(s) used by the following computation and establish their types. */
        int ab[2] = { M->tok.ma[m], M->tok.mb[m] };
        /* Line 777: Copy a block of bytes from the source buffer into the destination buffer. */
        memcpy(b + 8 + sizeof h + (size_t)m * sizeof ab, ab, sizeof ab);
    }
    /* Line 779: Copy a block of bytes from the source buffer into the destination buffer. */
    memcpy(b + hb, M->params, pb);
    *len = hb + pb; return b;
}
/* Size of the header of a model buffer, or 0 if it is not a valid SGPT3 buffer. */
/* Line 783: Declare this file-local function; its parameters define the inputs it receives. */
static size_t buf_hdr_bytes(const unsigned char *b, size_t len) {
    /* Line 784: Declare the variable(s) used by the following computation and establish their types. */
    size_t fixed = 8 + NHDR * sizeof(int);
    /* Line 785: Check this condition before executing the associated branch: len < fixed || memcmp(b, "SGPT3", 5). */
    if (len < fixed || memcmp(b, "SGPT3", 5)) return 0;
    /* Line 786: Copy a block of bytes from the source buffer into the destination buffer. */
    int nm; memcpy(&nm, b + 8 + (NHDR - 1) * sizeof(int), sizeof nm);
    /* Line 787: Check this condition before executing the associated branch: nm < 0 || nm > MAXV. */
    if (nm < 0 || nm > MAXV) return 0;
    /* Line 788: Declare the variable(s) used by the following computation and establish their types. */
    size_t hb = fixed + 2 * (size_t)nm * sizeof(int);
    /* Line 789: Return this value to the caller and finish the current function. */
    return hb <= len ? hb : 0;
}
/* Returns 0 on success; on failure writes a message to err and returns -1 (never exits). */
/* Line 792: Declare this file-local function; its parameters define the inputs it receives. */
static int model_from_buf(Model *M, const unsigned char *b, size_t len, char *err, size_t en) {
    /* Line 793: Check this condition before executing the associated branch: len >= 5 && (!memcmp(b, "SGPT1", 5) || !memcmp(b, "SGPT2", 5)). */
    if (len >= 5 && (!memcmp(b, "SGPT1", 5) || !memcmp(b, "SGPT2", 5))) {
        /* Line 794: Format and write diagnostic or user-facing text. */
        snprintf(err, en, "saved by an older version (byte-level, learned positions); it cannot be loaded, please retrain"); return -1; }
    /* Line 795: Declare the variable(s) used by the following computation and establish their types. */
    size_t hb = buf_hdr_bytes(b, len);
    /* Line 796: Check this condition before executing the associated branch: !hb) { snprintf(err, en, "not a model from this program, or truncated". */
    if (!hb) { snprintf(err, en, "not a model from this program, or truncated"); return -1; }
    /* Line 797: Copy a block of bytes from the source buffer into the destination buffer. */
    int h[NHDR]; memcpy(h, b + 8, sizeof h);
    /* Line 798: Check this condition before executing the associated branch: h[5] != (int)sizeof(real)) { snprintf(err, en, "saved with a different float size". */
    if (h[5] != (int)sizeof(real)) { snprintf(err, en, "saved with a different float size"); return -1; }
    /* Line 799: Declare the variable(s) used by the following computation and establish their types. */
    Config c = { h[0], h[1], h[2], h[3], h[4], h[7], h[8], h[9] };
    /* Line 800: Declare the variable(s) used by the following computation and establish their types. */
    int nm = h[10];
    /* Line 801: Check this condition before executing the associated branch: c.V < 256 || c.V > MAXV || c.T < 2 || c.T > MAXT || c.C < 1 || c.C > 4096 || c.NH < 1 || c.C % c.NH || (c.C / c.NH. */
    if (c.V < 256 || c.V > MAXV || c.T < 2 || c.T > MAXT || c.C < 1 || c.C > 4096 || c.NH < 1 || c.C % c.NH || (c.C / c.NH) % 2 ||
        /* Line 802: Perform this operation as part of the current algorithm step. */
        c.L < 1 || c.L > MAXL || c.win < 0 || c.stride < 0 || c.sink < 0 || nm > c.V - 256) {
        /* Line 803: Format and write diagnostic or user-facing text. */
        snprintf(err, en, "model header is invalid"); return -1; }
    /* Line 804: Perform this operation as part of the current algorithm step. */
    Ptrs tmp; size_t n = layout(&tmp, &c, NULL);
    /* Line 805: Check this condition before executing the associated branch: len != hb + n * sizeof(real)) { snprintf(err, en, "model data has the wrong size". */
    if (len != hb + n * sizeof(real)) { snprintf(err, en, "model data has the wrong size"); return -1; }
    /* Line 806: Initialize a memory region with the specified byte value. */
    Tokenizer tk; memset(&tk, 0, sizeof tk); tk.nm = nm;
    /* Line 807: Check this condition before executing the associated branch: nm. */
    if (nm) {
        /* Line 808: Allocate or resize memory for the data structure described by this assignment. */
        tk.ma = malloc((size_t)nm * sizeof(int)); tk.mb = malloc((size_t)nm * sizeof(int));
        /* Line 809: Run the following loop for each item in the range or sequence specified here. */
        for (int m = 0; m < nm; m++) {
            /* Line 810: Copy a block of bytes from the source buffer into the destination buffer. */
            int ab[2]; memcpy(ab, b + 8 + sizeof h + (size_t)m * sizeof ab, sizeof ab); tk.ma[m] = ab[0]; tk.mb[m] = ab[1];
        }
    }
    /* Line 813: Check this condition before executing the associated branch: tok_finalize(&tk)) { free(tk.ma); free(tk.mb); snprintf(err, en, "the stored tokenizer is invalid". */
    if (tok_finalize(&tk)) { free(tk.ma); free(tk.mb); snprintf(err, en, "the stored tokenizer is invalid"); return -1; }
    /* Line 814: Copy a block of bytes from the source buffer into the destination buffer. */
    model_init(M, &c, 0.02); set_act_mode(M, h[6]); memcpy(M->params, b + hb, n * sizeof(real));
    /* Line 815: Update `M->tok` using the expression on this line. */
    M->tok = tk;
    /* Line 816: Return this value to the caller and finish the current function. */
    return 0;
}

/* ------------------------------------------------------------------ text + model database (SQLite + zstd) */
/* Line 820: Declare this file-local function; its parameters define the inputs it receives. */
static void db_unavailable(void) {
    /* Line 821: Format and write diagnostic or user-facing text. */
    fprintf(stderr, "this build has no database support. Install libsqlite3-dev and libzstd-dev, then rebuild\n"
                    /* Line 822: Perform this operation as part of the current algorithm step. */
                    "with -DHAVE_DB and -lsqlite3 -lzstd (the CMake build does this automatically).\n");
}
#ifdef HAVE_DB
/* Table docs(...): training text, zstd chunks of ~1 MiB, de-duplicated by hash.
 * Table models(...): whole models, zstd-compressed after a byte-plane shuffle of the float weights. */
#define DB_CHUNK (1 << 20)
#define MODEL_ZLEVEL 6
/* Line 829: Perform this operation as part of the current algorithm step. */
static const int DB_ON = 1;
/* Line 830: Declare this file-local function; its parameters define the inputs it receives. */
static sqlite3 *db_open(const char *path) {
    /* Line 831: Perform this operation as part of the current algorithm step. */
    sqlite3 *db = NULL; char *err = NULL;
    /* Line 832: Check this condition before executing the associated branch: sqlite3_open(path, &db) != SQLITE_OK) { fprintf(stderr, "cannot open database %s: %s\n", path, sqlite3_errmsg(db)); exit(1. */
    if (sqlite3_open(path, &db) != SQLITE_OK) { fprintf(stderr, "cannot open database %s: %s\n", path, sqlite3_errmsg(db)); exit(1); }
    /* Line 833: Check this condition before executing the associated branch: (sqlite3_exec(db, "CREATE TABLE IF NOT EXISTS docs (id INTEGER PRIMARY KEY, name TEXT NOT NULL, ". */
    if (sqlite3_exec(db, "CREATE TABLE IF NOT EXISTS docs (id INTEGER PRIMARY KEY, name TEXT NOT NULL, "
                         /* Line 834: Perform this operation as part of the current algorithm step. */
                         "hash INTEGER NOT NULL UNIQUE, raw_bytes INTEGER NOT NULL, "
                         /* Line 835: Perform this operation as part of the current algorithm step. */
                         "added TEXT DEFAULT CURRENT_TIMESTAMP, data BLOB NOT NULL);"
                         /* Line 836: Perform this operation as part of the current algorithm step. */
                         "CREATE TABLE IF NOT EXISTS models (id INTEGER PRIMARY KEY, name TEXT NOT NULL, "
                         /* Line 837: Perform this operation as part of the current algorithm step. */
                         "layers INTEGER, width INTEGER, heads INTEGER, ctx INTEGER, mixed INTEGER, "
                         /* Line 838: Perform this operation as part of the current algorithm step. */
                         "raw_bytes INTEGER NOT NULL, saved TEXT DEFAULT CURRENT_TIMESTAMP, data BLOB NOT NULL);",
                     /* Line 839: Format and write diagnostic or user-facing text. */
                     NULL, NULL, &err) != SQLITE_OK) { fprintf(stderr, "database error: %s\n", err); exit(1); }
    /* Line 840: Return this value to the caller and finish the current function. */
    return db;
}
/* Line 842: Declare this file-local function; its parameters define the inputs it receives. */
static sqlite3_stmt *db_prepare(sqlite3 *db, const char *sql) {
    /* Line 843: Perform this operation as part of the current algorithm step. */
    sqlite3_stmt *st = NULL;
    /* Line 844: Check this condition before executing the associated branch: sqlite3_prepare_v2(db, sql, -1, &st, NULL) != SQLITE_OK) { fprintf(stderr, "database error: %s\n", sqlite3_errmsg(db)); exit(1. */
    if (sqlite3_prepare_v2(db, sql, -1, &st, NULL) != SQLITE_OK) { fprintf(stderr, "database error: %s\n", sqlite3_errmsg(db)); exit(1); }
    /* Line 845: Return this value to the caller and finish the current function. */
    return st;
}
/* Line 847: Declare this file-local function; its parameters define the inputs it receives. */
static void db_ingest(const char *dbpath, char **files, int nf, int level) {
    /* Line 848: Perform this operation as part of the current algorithm step. */
    sqlite3 *db = db_open(dbpath);
    /* Line 849: Perform this operation as part of the current algorithm step. */
    sqlite3_stmt *st = db_prepare(db, "INSERT OR IGNORE INTO docs(name, hash, raw_bytes, data) VALUES(?,?,?,?)");
    /* Line 850: Perform this operation as part of the current algorithm step. */
    sqlite3_exec(db, "BEGIN", NULL, NULL, NULL);
    /* Line 851: Run the following loop for each item in the range or sequence specified here. */
    for (int i = 0; i < nf; i++) {
        /* Line 852: Open the requested file using the mode supplied here. */
        FILE *f = fopen(files[i], "rb"); if (!f) { perror(files[i]); continue; }
        /* Line 853: Perform this operation as part of the current algorithm step. */
        fseek(f, 0, SEEK_END); long fsz = ftell(f); fseek(f, 0, SEEK_SET);
        /* Line 854: Allocate or resize memory for the data structure described by this assignment. */
        unsigned char *buf = malloc((size_t)fsz + 2); size_t n = fread(buf, 1, (size_t)fsz, f); fclose(f);
        /* Line 855: Check this condition before executing the associated branch: n && buf[n - 1] != '\n'. */
        if (n && buf[n - 1] != '\n') buf[n++] = '\n';          /* so chunks always end on a line boundary */
        /* Line 856: Declare the variable(s) used by the following computation and establish their types. */
        size_t pos = 0, raw_tot = 0, comp_tot = 0; int chunk = 0, added = 0, skipped = 0;
        /* Line 857: Repeat the following block while this condition remains true. */
        while (pos < n) {
            /* Line 858: Declare the variable(s) used by the following computation and establish their types. */
            size_t len = n - pos > DB_CHUNK ? DB_CHUNK : n - pos, back = 0;
            /* Line 859: Check this condition before executing the associated branch: pos + len < n. */
            if (pos + len < n) {                               /* not the last chunk: end it just after a newline */
                /* Line 860: Repeat the following block while this condition remains true. */
                while (back < 4096 && back + 1 < len && buf[pos + len - 1 - back] != '\n') back++;
                /* Line 861: Check this condition before executing the associated branch: buf[pos + len - 1 - back] == '\n'. */
                if (buf[pos + len - 1 - back] == '\n') len -= back;
            }
            /* Line 863: Allocate or resize memory for the data structure described by this assignment. */
            size_t cap = ZSTD_compressBound(len); unsigned char *z = malloc(cap);
            /* Line 864: Declare the variable(s) used by the following computation and establish their types. */
            size_t zn = ZSTD_compress(z, cap, buf + pos, len, level);
            /* Line 865: Check this condition before executing the associated branch: ZSTD_isError(zn)) { fprintf(stderr, "zstd error: %s\n", ZSTD_getErrorName(zn)); exit(1. */
            if (ZSTD_isError(zn)) { fprintf(stderr, "zstd error: %s\n", ZSTD_getErrorName(zn)); exit(1); }
            /* Line 866: Format and write diagnostic or user-facing text. */
            char name[512]; snprintf(name, sizeof name, "%s#%d", files[i], chunk++);
            /* Line 867: Perform this operation as part of the current algorithm step. */
            sqlite3_reset(st);
            /* Line 868: Perform this operation as part of the current algorithm step. */
            sqlite3_bind_text(st, 1, name, -1, SQLITE_TRANSIENT);
            /* Line 869: Perform this operation as part of the current algorithm step. */
            sqlite3_bind_int64(st, 2, (sqlite3_int64)fnv1a(buf + pos, len));
            /* Line 870: Perform this operation as part of the current algorithm step. */
            sqlite3_bind_int64(st, 3, (sqlite3_int64)len);
            /* Line 871: Perform this operation as part of the current algorithm step. */
            sqlite3_bind_blob(st, 4, z, (int)zn, SQLITE_TRANSIENT);
            /* Line 872: Check this condition before executing the associated branch: sqlite3_step(st) != SQLITE_DONE) { fprintf(stderr, "database error: %s\n", sqlite3_errmsg(db)); exit(1. */
            if (sqlite3_step(st) != SQLITE_DONE) { fprintf(stderr, "database error: %s\n", sqlite3_errmsg(db)); exit(1); }
            /* Line 873: Check this condition before executing the associated branch: sqlite3_changes(db) > 0. */
            if (sqlite3_changes(db) > 0) { added++; raw_tot += len; comp_tot += zn; } else skipped++;
            /* Line 874: Release previously allocated memory so it is not leaked. */
            free(z); pos += len;
        }
        /* Line 876: Format and write diagnostic or user-facing text. */
        printf("%s: %d chunk(s) added, %d duplicate(s) skipped; %.1f KB -> %.1f KB%s\n", files[i], added, skipped,
               /* Line 877: Perform this operation as part of the current algorithm step. */
               raw_tot / 1e3, comp_tot / 1e3, comp_tot ? "" : " (nothing new)");
        /* Line 878: Release previously allocated memory so it is not leaked. */
        free(buf);
    }
    /* Line 880: Perform this operation as part of the current algorithm step. */
    sqlite3_exec(db, "COMMIT", NULL, NULL, NULL); sqlite3_finalize(st); sqlite3_close(db);
}
/* Line 882: Declare this file-local function; its parameters define the inputs it receives. */
static void db_stats(const char *dbpath) {
    /* Line 883: Perform this operation as part of the current algorithm step. */
    sqlite3 *db = db_open(dbpath);
    /* Line 884: Perform this operation as part of the current algorithm step. */
    sqlite3_stmt *st = db_prepare(db, "SELECT COUNT(*), COALESCE(SUM(raw_bytes),0), COALESCE(SUM(LENGTH(data)),0) FROM docs");
    /* Line 885: Check this condition before executing the associated branch: sqlite3_step(st) == SQLITE_ROW. */
    if (sqlite3_step(st) == SQLITE_ROW) {
        /* Line 886: Declare the variable(s) used by the following computation and establish their types. */
        double raw = (double)sqlite3_column_int64(st, 1), comp = (double)sqlite3_column_int64(st, 2);
        /* Line 887: Format and write diagnostic or user-facing text. */
        printf("%s: %lld chunk(s), %.2f MB of text stored in %.2f MB (%.1fx smaller)\n", dbpath,
               /* Line 888: Perform this operation as part of the current algorithm step. */
               (long long)sqlite3_column_int64(st, 0), raw / 1e6, comp / 1e6, comp > 0 ? raw / comp : 0.0);
    }
    /* Line 890: Perform this operation as part of the current algorithm step. */
    sqlite3_finalize(st);
    /* Line 891: Update `st` using the expression on this line. */
    st = db_prepare(db, "SELECT name, raw_bytes, LENGTH(data) FROM docs ORDER BY id LIMIT 20");
    /* Line 892: Repeat the following block while this condition remains true. */
    while (sqlite3_step(st) == SQLITE_ROW)
        /* Line 893: Format and write diagnostic or user-facing text. */
        printf("  %-40s %9lld -> %8lld bytes\n", (const char *)sqlite3_column_text(st, 0),
               /* Line 894: Perform this operation as part of the current algorithm step. */
               (long long)sqlite3_column_int64(st, 1), (long long)sqlite3_column_int64(st, 2));
    /* Line 895: Perform this operation as part of the current algorithm step. */
    sqlite3_finalize(st); sqlite3_close(db);
}
/* Step to the next stored chunk and decompress it. Returns 0 when there are no more. */
/* Line 898: Declare this file-local function; its parameters define the inputs it receives. */
static int db_next(sqlite3_stmt *st, unsigned char **out, size_t *len) {
    /* Line 899: Check this condition before executing the associated branch: sqlite3_step(st) != SQLITE_ROW. */
    if (sqlite3_step(st) != SQLITE_ROW) return 0;
    /* Line 900: Declare the variable(s) used by the following computation and establish their types. */
    size_t raw = (size_t)sqlite3_column_int64(st, 0);
    /* Line 901: Declare the variable(s) used by the following computation and establish their types. */
    const void *blob = sqlite3_column_blob(st, 1); int bn = sqlite3_column_bytes(st, 1);
    *out = malloc(raw ? raw : 1);
    /* Line 903: Declare the variable(s) used by the following computation and establish their types. */
    size_t got = ZSTD_decompress(*out, raw, blob, (size_t)bn);
    /* Line 904: Check this condition before executing the associated branch: ZSTD_isError(got) || got != raw) { fprintf(stderr, "corrupt chunk in database\n"); exit(1. */
    if (ZSTD_isError(got) || got != raw) { fprintf(stderr, "corrupt chunk in database\n"); exit(1); }
    *len = raw; return 1;
}
/* Line 907: Perform this operation as part of the current algorithm step. */
static int db_load_text(const char *dbpath) {                 /* 0 = ok, -1 = no text (message printed) */
    /* Line 908: Perform this operation as part of the current algorithm step. */
    sqlite3 *db = db_open(dbpath);
    /* Line 909: Perform this operation as part of the current algorithm step. */
    sqlite3_stmt *st = db_prepare(db, "SELECT COALESCE(SUM(raw_bytes),0), COUNT(*) FROM docs");
    /* Line 910: Perform this operation as part of the current algorithm step. */
    sqlite3_step(st); size_t total = (size_t)sqlite3_column_int64(st, 0); long long nd = sqlite3_column_int64(st, 1);
    /* Line 911: Perform this operation as part of the current algorithm step. */
    sqlite3_finalize(st);
    /* Line 912: Check this condition before executing the associated branch: !total) { fprintf(stderr, "database %s has no training text; add some with --ingest (or /ingest)\n", dbpath); sqlite3_close(db. */
    if (!total) { fprintf(stderr, "database %s has no training text; add some with --ingest (or /ingest)\n", dbpath); sqlite3_close(db); return -1; }
    /* Line 913: Allocate or resize memory for the data structure described by this assignment. */
    unsigned char *tmp = malloc(total ? total : 1); size_t got = 0;
    /* Line 914: Update `st` using the expression on this line. */
    st = db_prepare(db, "SELECT raw_bytes, data FROM docs ORDER BY id");
    /* Line 915: Declare the variable(s) used by the following computation and establish their types. */
    unsigned char *buf; size_t len;
    /* Line 916: Repeat the following block while this condition remains true. */
    while (db_next(st, &buf, &len)) {
        /* Line 917: Run the following loop for each item in the range or sequence specified here. */
        for (size_t i = 0; i < len && got < total; i++) tmp[got++] = buf[i];
        /* Line 918: Release previously allocated memory so it is not leaked. */
        free(buf);
    }
    /* Line 920: Perform this operation as part of the current algorithm step. */
    sqlite3_finalize(st); sqlite3_close(db);
    /* Line 921: Format and write diagnostic or user-facing text. */
    raw_set(tmp, got); printf("loaded %zu bytes of text from %lld chunk(s) in %s\n", got, nd, dbpath);
    /* Line 922: Return this value to the caller and finish the current function. */
    return 0;
}
/* Line 924: Declare this file-local function; its parameters define the inputs it receives. */
static void db_export(const char *dbpath, const char *outpath) {
    /* Line 925: Open the requested file using the mode supplied here. */
    sqlite3 *db = db_open(dbpath); FILE *f = fopen(outpath, "wb"); if (!f) { perror(outpath); exit(1); }
    /* Line 926: Perform this operation as part of the current algorithm step. */
    sqlite3_stmt *st = db_prepare(db, "SELECT raw_bytes, data FROM docs ORDER BY id");
    /* Line 927: Declare the variable(s) used by the following computation and establish their types. */
    unsigned char *buf; size_t len, total = 0;
    /* Line 928: Repeat the following block while this condition remains true. */
    while (db_next(st, &buf, &len)) { fwrite(buf, 1, len, f); total += len; free(buf); }
    /* Line 929: Close the file handle and release its associated resources. */
    fclose(f); sqlite3_finalize(st); sqlite3_close(db);
    /* Line 930: Format and write diagnostic or user-facing text. */
    printf("wrote %zu bytes to %s\n", total, outpath);
}

/* ---- stored models ---- */
/* Group the same byte of every float together (all exponent bytes, then all mantissa bytes...).
 * Lossless, and zstd then finds more repetition: ~93% -> ~85% of original size in my measurement. */
/* Line 936: Declare this file-local function; its parameters define the inputs it receives. */
static void shuffle_planes(unsigned char *dst, const unsigned char *src, size_t n, size_t es) {
    /* Line 937: Run the following loop for each item in the range or sequence specified here. */
    for (size_t i = 0; i < n; i++) for (size_t p = 0; p < es; p++) dst[p * n + i] = src[i * es + p];
}
/* Line 939: Declare this file-local function; its parameters define the inputs it receives. */
static void unshuffle_planes(unsigned char *dst, const unsigned char *src, size_t n, size_t es) {
    /* Line 940: Run the following loop for each item in the range or sequence specified here. */
    for (size_t i = 0; i < n; i++) for (size_t p = 0; p < es; p++) dst[i * es + p] = src[p * n + i];
}
/* Line 942: Declare this file-local function; its parameters define the inputs it receives. */
static long long mdb_next_id(sqlite3 *db) {
    /* Line 943: Perform this operation as part of the current algorithm step. */
    sqlite3_stmt *st = db_prepare(db, "SELECT COALESCE(MAX(id),0)+1 FROM models"); long long id = 1;
    /* Line 944: Check this condition before executing the associated branch: sqlite3_step(st) == SQLITE_ROW) id = sqlite3_column_int64(st, 0. */
    if (sqlite3_step(st) == SQLITE_ROW) id = sqlite3_column_int64(st, 0);
    /* Line 945: Perform this operation as part of the current algorithm step. */
    sqlite3_finalize(st); return id;
}
/* Line 947: Perform this operation as part of the current algorithm step. */
static int mdb_name(sqlite3 *db, long long id, char *name, size_t nn) {      /* 1 if the model exists */
    /* Line 948: Perform this operation as part of the current algorithm step. */
    sqlite3_stmt *st = db_prepare(db, "SELECT name FROM models WHERE id=?"); int found = 0;
    /* Line 949: Perform this operation as part of the current algorithm step. */
    sqlite3_bind_int64(st, 1, id);
    /* Line 950: Check this condition before executing the associated branch: sqlite3_step(st) == SQLITE_ROW) { found = 1; snprintf(name, nn, "%s", (const char *)sqlite3_column_text(st, 0). */
    if (sqlite3_step(st) == SQLITE_ROW) { found = 1; snprintf(name, nn, "%s", (const char *)sqlite3_column_text(st, 0)); }
    /* Line 951: Perform this operation as part of the current algorithm step. */
    sqlite3_finalize(st); return found;
}
/* Line 953: Declare this file-local function; its parameters define the inputs it receives. */
static int mdb_save(sqlite3 *db, long long id, const char *name_in, const Model *M, char *name_out, size_t nn) {
    /* Line 954: Allocate or resize memory for the data structure described by this assignment. */
    size_t len; unsigned char *raw = model_to_buf(M, &len), *sh = malloc(len);
    /* Line 955: Copy a block of bytes from the source buffer into the destination buffer. */
    size_t hb = model_hdr_bytes(M); memcpy(sh, raw, hb); shuffle_planes(sh + hb, raw + hb, M->n, sizeof(real));
    /* Line 956: Allocate or resize memory for the data structure described by this assignment. */
    size_t cap = ZSTD_compressBound(len); unsigned char *z = malloc(cap);
    /* Line 957: Declare the variable(s) used by the following computation and establish their types. */
    size_t zn = ZSTD_compress(z, cap, sh, len, MODEL_ZLEVEL);
    /* Line 958: Declare the variable(s) used by the following computation and establish their types. */
    int rc = -1;
    /* Line 959: Check this condition before executing the associated branch: ZSTD_isError(zn)) fprintf(stderr, "zstd error: %s\n", ZSTD_getErrorName(zn). */
    if (ZSTD_isError(zn)) fprintf(stderr, "zstd error: %s\n", ZSTD_getErrorName(zn));
    /* Line 960: Handle the alternative branch when the preceding condition was false. */
    else {
        /* Line 961: Declare the variable(s) used by the following computation and establish their types. */
        char name[128];
        /* Line 962: Check this condition before executing the associated branch: name_in && *name_in) snprintf(name, sizeof name, "%s", name_in. */
        if (name_in && *name_in) snprintf(name, sizeof name, "%s", name_in);
        /* Line 963: Handle the alternative branch when the preceding condition was false. */
        else if (!mdb_name(db, id, name, sizeof name)) snprintf(name, sizeof name, "model-%lld", id);
        /* Line 964: Perform this operation as part of the current algorithm step. */
        sqlite3_stmt *st = db_prepare(db, "INSERT OR REPLACE INTO models(id,name,layers,width,heads,ctx,mixed,raw_bytes,data) VALUES(?,?,?,?,?,?,?,?,?)");
        /* Line 965: Perform this operation as part of the current algorithm step. */
        sqlite3_bind_int64(st, 1, id); sqlite3_bind_text(st, 2, name, -1, SQLITE_TRANSIENT);
        /* Line 966: Perform this operation as part of the current algorithm step. */
        sqlite3_bind_int64(st, 3, M->c.L); sqlite3_bind_int64(st, 4, M->c.C); sqlite3_bind_int64(st, 5, M->c.NH);
        /* Line 967: Perform this operation as part of the current algorithm step. */
        sqlite3_bind_int64(st, 6, M->c.T); sqlite3_bind_int64(st, 7, M->mixed); sqlite3_bind_int64(st, 8, (sqlite3_int64)len);
        /* Line 968: Perform this operation as part of the current algorithm step. */
        sqlite3_bind_blob(st, 9, z, (int)zn, SQLITE_TRANSIENT);
        /* Line 969: Check this condition before executing the associated branch: sqlite3_step(st) == SQLITE_DONE. */
        if (sqlite3_step(st) == SQLITE_DONE) {
            /* Line 970: Format and write diagnostic or user-facing text. */
            rc = 0; snprintf(name_out, nn, "%s", name);
            /* Line 971: Format and write diagnostic or user-facing text. */
            printf("saved as #%lld '%s': %.2f MB -> %.2f MB stored (%.0f%% of original)\n", id, name, len / 1e6, zn / 1e6, 100.0 * zn / len);
        /* Line 972: Format and write diagnostic or user-facing text. */
        } else fprintf(stderr, "database error: %s\n", sqlite3_errmsg(db));
        /* Line 973: Perform this operation as part of the current algorithm step. */
        sqlite3_finalize(st);
    }
    /* Line 975: Release previously allocated memory so it is not leaked. */
    free(raw); free(sh); free(z); return rc;
}
/* Line 977: Declare this file-local function; its parameters define the inputs it receives. */
static int mdb_load(sqlite3 *db, long long id, Model *out, char *name, size_t nn, char *err, size_t en) {
    /* Line 978: Perform this operation as part of the current algorithm step. */
    sqlite3_stmt *st = db_prepare(db, "SELECT name, raw_bytes, data FROM models WHERE id=?");
    /* Line 979: Perform this operation as part of the current algorithm step. */
    sqlite3_bind_int64(st, 1, id);
    /* Line 980: Check this condition before executing the associated branch: sqlite3_step(st) != SQLITE_ROW) { sqlite3_finalize(st); snprintf(err, en, "no model with id %lld (see /list-models)", id. */
    if (sqlite3_step(st) != SQLITE_ROW) { sqlite3_finalize(st); snprintf(err, en, "no model with id %lld (see /list-models)", id); return -1; }
    /* Line 981: Format and write diagnostic or user-facing text. */
    snprintf(name, nn, "%s", (const char *)sqlite3_column_text(st, 0));
    /* Line 982: Declare the variable(s) used by the following computation and establish their types. */
    size_t raw = (size_t)sqlite3_column_int64(st, 1); const void *blob = sqlite3_column_blob(st, 2); int bn = sqlite3_column_bytes(st, 2);
    /* Line 983: Allocate or resize memory for the data structure described by this assignment. */
    unsigned char *sh = malloc(raw ? raw : 1), *buf = malloc(raw ? raw : 1);
    /* Line 984: Declare the variable(s) used by the following computation and establish their types. */
    size_t got = ZSTD_decompress(sh, raw, blob, (size_t)bn);
    /* Line 985: Perform this operation as part of the current algorithm step. */
    sqlite3_finalize(st);
    /* Line 986: Declare the variable(s) used by the following computation and establish their types. */
    int rc = -1;
    /* Line 987: Declare the variable(s) used by the following computation and establish their types. */
    size_t hb = (!ZSTD_isError(got) && got == raw) ? buf_hdr_bytes(sh, raw) : 0;
    /* Line 988: Check this condition before executing the associated branch: !hb) snprintf(err, en, "the stored model is corrupt, or was saved by an older version (byte-level, learned positions) and cannot be loaded". */
    if (!hb) snprintf(err, en, "the stored model is corrupt, or was saved by an older version (byte-level, learned positions) and cannot be loaded");
    /* Line 989: Handle the alternative branch when the preceding condition was false. */
    else {
        /* Line 990: Copy a block of bytes from the source buffer into the destination buffer. */
        memcpy(buf, sh, hb);
        /* Line 991: Perform this operation as part of the current algorithm step. */
        unshuffle_planes(buf + hb, sh + hb, (raw - hb) / sizeof(real), sizeof(real));
        /* Line 992: Update `rc` using the expression on this line. */
        rc = model_from_buf(out, buf, raw, err, en);
    }
    /* Line 994: Release previously allocated memory so it is not leaked. */
    free(sh); free(buf); return rc;
}
/* Line 996: Declare this file-local function; its parameters define the inputs it receives. */
static int mdb_delete(sqlite3 *db, long long id) {
    /* Line 997: Perform this operation as part of the current algorithm step. */
    sqlite3_stmt *st = db_prepare(db, "DELETE FROM models WHERE id=?"); sqlite3_bind_int64(st, 1, id);
    /* Line 998: Perform this operation as part of the current algorithm step. */
    sqlite3_step(st); int n = sqlite3_changes(db); sqlite3_finalize(st); return n;
}
/* Line 1000: Declare this file-local function; its parameters define the inputs it receives. */
static int mdb_list(sqlite3 *db) {
    /* Line 1001: Perform this operation as part of the current algorithm step. */
    sqlite3_stmt *st = db_prepare(db, "SELECT id, name, layers, width, heads, ctx, mixed, raw_bytes, LENGTH(data), saved FROM models ORDER BY id");
    /* Line 1002: Declare the variable(s) used by the following computation and establish their types. */
    int n = 0;
    /* Line 1003: Repeat the following block while this condition remains true. */
    while (sqlite3_step(st) == SQLITE_ROW) {
        /* Line 1004: Check this condition before executing the associated branch: !n++) printf("%4s  %-22s %6s %5s %5s %4s %-6s %10s  %s\n", "id", "name", "layers", "width", "heads", "ctx", "acts", "stored", "saved". */
        if (!n++) printf("%4s  %-22s %6s %5s %5s %4s %-6s %10s  %s\n", "id", "name", "layers", "width", "heads", "ctx", "acts", "stored", "saved");
        /* Line 1005: Format and write diagnostic or user-facing text. */
        printf("%4lld  %-22.22s %6lld %5lld %5lld %4lld %-6s %7.2f MB  %s\n", (long long)sqlite3_column_int64(st, 0),
               /* Line 1006: Perform this operation as part of the current algorithm step. */
               (const char *)sqlite3_column_text(st, 1), (long long)sqlite3_column_int64(st, 2), (long long)sqlite3_column_int64(st, 3),
               /* Line 1007: Perform this operation as part of the current algorithm step. */
               (long long)sqlite3_column_int64(st, 4), (long long)sqlite3_column_int64(st, 5),
               /* Line 1008: Perform this operation as part of the current algorithm step. */
               sqlite3_column_int64(st, 6) ? "mixed" : "gelu", sqlite3_column_int64(st, 8) / 1e6,
               /* Line 1009: Perform this operation as part of the current algorithm step. */
               (const char *)sqlite3_column_text(st, 9));
    }
    /* Line 1011: Perform this operation as part of the current algorithm step. */
    sqlite3_finalize(st); return n;
}
#else
/* Line 1014: Begin defining a type alias or structure used by the model. */
typedef void sqlite3;
/* Line 1015: Perform this operation as part of the current algorithm step. */
static const int DB_ON = 0;
/* Line 1016: Perform this operation as part of the current algorithm step. */
static sqlite3 *db_open(const char *p) { (void)p; return NULL; }
/* Line 1017: Perform this operation as part of the current algorithm step. */
static void db_ingest(const char *p, char **f, int n, int lvl) { (void)p; (void)f; (void)n; (void)lvl; db_unavailable(); exit(1); }
/* Line 1018: Perform this operation as part of the current algorithm step. */
static void db_stats(const char *p) { (void)p; db_unavailable(); exit(1); }
/* Line 1019: Perform this operation as part of the current algorithm step. */
static void db_export(const char *p, const char *o) { (void)p; (void)o; db_unavailable(); exit(1); }
/* Line 1020: Perform this operation as part of the current algorithm step. */
static int db_load_text(const char *p) { (void)p; db_unavailable(); return -1; }
/* Line 1021: Perform this operation as part of the current algorithm step. */
static long long mdb_next_id(sqlite3 *d) { (void)d; return 1; }
/* Line 1022: Perform this operation as part of the current algorithm step. */
static int mdb_name(sqlite3 *d, long long i, char *n, size_t nn) { (void)d; (void)i; (void)n; (void)nn; return 0; }
/* Line 1023: Declare this file-local function; its parameters define the inputs it receives. */
static int mdb_save(sqlite3 *d, long long i, const char *ni, const Model *M, char *no, size_t nn) {
    /* Line 1024: Perform this operation as part of the current algorithm step. */
    (void)d; (void)i; (void)ni; (void)M; (void)no; (void)nn; db_unavailable(); return -1; }
/* Line 1025: Declare this file-local function; its parameters define the inputs it receives. */
static int mdb_load(sqlite3 *d, long long i, Model *o, char *n, size_t nn, char *e, size_t en) {
    /* Line 1026: Perform this operation as part of the current algorithm step. */
    (void)d; (void)i; (void)o; (void)n; (void)nn; (void)e; (void)en; db_unavailable(); return -1; }
/* Line 1027: Perform this operation as part of the current algorithm step. */
static int mdb_delete(sqlite3 *d, long long i) { (void)d; (void)i; return 0; }
/* Line 1028: Perform this operation as part of the current algorithm step. */
static int mdb_list(sqlite3 *d) { (void)d; db_unavailable(); return 0; }
#endif

/* ------------------------------------------------------------------ save / load / generate / chat */
/* Line 1032: Declare this file-local function; its parameters define the inputs it receives. */
static void save_model(const Model *M, const char *path) {
    /* Line 1033: Declare the variable(s) used by the following computation and establish their types. */
    size_t len; unsigned char *b = model_to_buf(M, &len);
    /* Line 1034: Open the requested file using the mode supplied here. */
    FILE *f = fopen(path, "wb"); if (!f) { perror(path); exit(1); }
    /* Line 1035: Release previously allocated memory so it is not leaked. */
    fwrite(b, 1, len, f); fclose(f); free(b);
    /* Line 1036: Format and write diagnostic or user-facing text. */
    printf("saved %s (%.1f MB)\n", path, M->n * sizeof(real) / 1e6);
}
/* Line 1038: Declare this file-local function; its parameters define the inputs it receives. */
static void load_model(Model *M, const char *path) {
    /* Line 1039: Open the requested file using the mode supplied here. */
    FILE *f = fopen(path, "rb"); if (!f) { perror(path); exit(1); }
    /* Line 1040: Perform this operation as part of the current algorithm step. */
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    /* Line 1041: Allocate or resize memory for the data structure described by this assignment. */
    unsigned char *b = malloc(n > 0 ? (size_t)n : 1); char err[128];
    /* Line 1042: Check this condition before executing the associated branch: n <= 0 || fread(b, 1, (size_t)n, f) != (size_t)n) { fprintf(stderr, "cannot read %s\n", path); exit(1. */
    if (n <= 0 || fread(b, 1, (size_t)n, f) != (size_t)n) { fprintf(stderr, "cannot read %s\n", path); exit(1); }
    /* Line 1043: Close the file handle and release its associated resources. */
    fclose(f);
    /* Line 1044: Check this condition before executing the associated branch: model_from_buf(M, b, (size_t)n, err, sizeof err)) { fprintf(stderr, "%s: %s\n", path, err); exit(1. */
    if (model_from_buf(M, b, (size_t)n, err, sizeof err)) { fprintf(stderr, "%s: %s\n", path, err); exit(1); }
    /* Line 1045: Release previously allocated memory so it is not leaked. */
    free(b);
}
/* Make room for more layers: new model with newL layers, old weights copied in,
 * new layers start as identity blocks (zero output projections). The tokenizer moves over. */
/* Line 1049: Declare this file-local function; its parameters define the inputs it receives. */
static void model_resize(Model *M, int newL) {
    /* Line 1050: Declare the variable(s) used by the following computation and establish their types. */
    Model N; Config c = M->c; c.L = newL; model_init(&N, &c, 0.02); set_act_mode(&N, M->mixed);
    /* Line 1051: Declare the variable(s) used by the following computation and establish their types. */
    size_t C = c.C, ls = layer_size(&c);
    /* Line 1052: Copy a block of bytes from the source buffer into the destination buffer. */
    memcpy(N.P.wte, M->P.wte, (size_t)c.V * C * sizeof(real));
    /* Line 1053: Run the following loop for each item in the range or sequence specified here. */
    for (int l = 0; l < M->c.L; l++) memcpy(N.P.l[l].ln1w, M->P.l[l].ln1w, ls * sizeof(real));
    /* Line 1054: Copy a block of bytes from the source buffer into the destination buffer. */
    memcpy(N.P.lnfw, M->P.lnfw, 2 * C * sizeof(real));
    /* Line 1055: Initialize a memory region with the specified byte value. */
    N.tok = M->tok; memset(&M->tok, 0, sizeof M->tok);
    /* Line 1056: Release previously allocated memory so it is not leaked. */
    free(M->params); free(M->grads); free(M->m); free(M->v); free(M->act); free(M->rcos); free(M->rsin);
    *M = N;
}

/* ------------------------------------------------------------------ KV cache + one-position decoding */
/* Layer norm of a single row (same arithmetic as layernorm_forward). */
/* Line 1062: Declare this file-local function; its parameters define the inputs it receives. */
static void ln_row(real *out, const real *x, const real *w, const real *b, int C) {
    /* Line 1063: Declare the variable(s) used by the following computation and establish their types. */
    real m = 0, v = 0;
    /* Line 1064: Run the following loop for each item in the range or sequence specified here. */
    for (int i = 0; i < C; i++) m += x[i];
    /* Line 1065: Update `m` using the expression on this line. */
    m /= C;
    /* Line 1066: Run the following loop for each item in the range or sequence specified here. */
    for (int i = 0; i < C; i++) v += (x[i] - m) * (x[i] - m);
    /* Line 1067: Declare the variable(s) used by the following computation and establish their types. */
    real s = 1 / sqrt(v / C + (real)1e-5);
    /* Line 1068: Run the following loop for each item in the range or sequence specified here. */
    for (int i = 0; i < C; i++) out[i] = (x[i] - m) * s * w[i] + (b ? b[i] : 0);
}
/* o = W x + bias for ONE row. Parallel over outputs (a 1-row matmul has no rows to split). */
/* Line 1071: Declare this file-local function; its parameters define the inputs it receives. */
static void matvec(real *o, const real *x, const real *W, const real *bias, int Ci, int Co) {
    #pragma omp parallel for if((size_t)Ci * Co > 65536)
    /* Line 1073: Run the following loop for each item in the range or sequence specified here. */
    for (int j = 0; j < Co; j++) {
        /* Line 1074: Declare the variable(s) used by the following computation and establish their types. */
        const real *w = W + (size_t)j * Ci; real s = bias ? bias[j] : 0;
        #pragma omp simd reduction(+:s)
        /* Line 1076: Run the following loop for each item in the range or sequence specified here. */
        for (int i = 0; i < Ci; i++) s += x[i] * w[i];
        /* Line 1077: Update `o[j]` using the expression on this line. */
        o[j] = s;
    }
}

/* Line 1081: Begin defining a type alias or structure used by the model. */
typedef struct {
    /* Line 1082: Declare the variable(s) used by the following computation and establish their types. */
    int T, n;                 /* capacity (= the context length) and number of cached positions */
    /* Line 1083: Declare the variable(s) used by the following computation and establish their types. */
    real *k, *v;              /* [layer][T][C]; k is stored AFTER the rotary rotation */
    /* Line 1084: Declare the variable(s) used by the following computation and establish their types. */
    int *tok;                 /* the tokens in the cache (needed to rebuild it when it is full) */
    /* Line 1085: Declare the variable(s) used by the following computation and establish their types. */
    int *idx;
    /* Line 1086: Declare the variable(s) used by the following computation and establish their types. */
    real *x, *h, *qkv, *y, *hid, *hidg, *sc, *logits;
} KVCache;

/* Line 1089: Declare this file-local function; its parameters define the inputs it receives. */
static void kv_init(KVCache *kc, const Model *M) {
    /* Line 1090: Declare the variable(s) used by the following computation and establish their types. */
    const Config *c = &M->c; size_t C = (size_t)c->C;
    /* Line 1091: Initialize a memory region with the specified byte value. */
    memset(kc, 0, sizeof *kc); kc->T = c->T;
    /* Line 1092: Allocate or resize memory for the data structure described by this assignment. */
    kc->k = calloc((size_t)c->L * c->T * C, sizeof(real)); kc->v = calloc((size_t)c->L * c->T * C, sizeof(real));
    /* Line 1093: Allocate or resize memory for the data structure described by this assignment. */
    kc->tok = calloc((size_t)c->T, sizeof(int)); kc->idx = calloc((size_t)c->T, sizeof(int));
    /* Line 1094: Allocate or resize memory for the data structure described by this assignment. */
    kc->x = calloc(C, sizeof(real)); kc->h = calloc(C, sizeof(real)); kc->qkv = calloc(3 * C, sizeof(real));
    /* Line 1095: Allocate or resize memory for the data structure described by this assignment. */
    kc->y = calloc(C, sizeof(real)); kc->hid = calloc(4 * C, sizeof(real)); kc->hidg = calloc(4 * C, sizeof(real));
    /* Line 1096: Allocate or resize memory for the data structure described by this assignment. */
    kc->sc = calloc((size_t)c->T, sizeof(real)); kc->logits = calloc((size_t)c->V, sizeof(real));
}
/* Line 1098: Declare this file-local function; its parameters define the inputs it receives. */
static void kv_free(KVCache *kc) {
    /* Line 1099: Release previously allocated memory so it is not leaked. */
    free(kc->k); free(kc->v); free(kc->tok); free(kc->idx); free(kc->x); free(kc->h); free(kc->qkv);
    /* Line 1100: Release previously allocated memory so it is not leaked. */
    free(kc->y); free(kc->hid); free(kc->hidg); free(kc->sc); free(kc->logits); memset(kc, 0, sizeof *kc);
}

/* Run ONE token through all layers at position kc->n (must be < T). Keys/values of the earlier
 * positions come from the cache; only this position's q/k/v are computed. */
/* Line 1105: Declare this file-local function; its parameters define the inputs it receives. */
static void kv_step(const Model *M, KVCache *kc, int token, int want_logits) {
    /* Line 1106: Declare the variable(s) used by the following computation and establish their types. */
    const Config *c = &M->c; const Ptrs *P = &M->P;
    /* Line 1107: Declare the variable(s) used by the following computation and establish their types. */
    int C = c->C, NH = c->NH, hs = C / NH, h2 = hs / 2, V = c->V, T = c->T, pos = kc->n;
    /* Line 1108: Declare the variable(s) used by the following computation and establish their types. */
    real scale = 1 / sqrt((real)hs);
    /* Line 1109: Copy a block of bytes from the source buffer into the destination buffer. */
    memcpy(kc->x, P->wte + (size_t)token * C, (size_t)C * sizeof(real));
    /* Line 1110: Run the following loop for each item in the range or sequence specified here. */
    for (int l = 0; l < c->L; l++) {
        /* Line 1111: Perform this operation as part of the current algorithm step. */
        ln_row(kc->h, kc->x, P->l[l].ln1w, P->l[l].ln1b, C);
        /* Line 1112: Perform this operation as part of the current algorithm step. */
        matvec(kc->qkv, kc->h, P->l[l].qkvw, P->l[l].qkvb, C, 3 * C);
        /* Line 1113: Run the following loop for each item in the range or sequence specified here. */
        for (int h = 0; h < NH; h++) {
            /* Line 1114: Perform this operation as part of the current algorithm step. */
            rope_head(kc->qkv + h * hs, hs, M->rcos + (size_t)pos * h2, M->rsin + (size_t)pos * h2, 1);
            /* Line 1115: Perform this operation as part of the current algorithm step. */
            rope_head(kc->qkv + C + h * hs, hs, M->rcos + (size_t)pos * h2, M->rsin + (size_t)pos * h2, 1);
        }
        /* Line 1117: Declare the variable(s) used by the following computation and establish their types. */
        real *kl = kc->k + (size_t)l * T * C, *vl = kc->v + (size_t)l * T * C;
        /* Line 1118: Copy a block of bytes from the source buffer into the destination buffer. */
        memcpy(kl + (size_t)pos * C, kc->qkv + C, (size_t)C * sizeof(real));
        /* Line 1119: Copy a block of bytes from the source buffer into the destination buffer. */
        memcpy(vl + (size_t)pos * C, kc->qkv + 2 * C, (size_t)C * sizeof(real));
        /* Line 1120: Declare the variable(s) used by the following computation and establish their types. */
        int n = sparse_keys(pos, c->win, c->stride, c->sink, kc->idx);
        /* Line 1121: Run the following loop for each item in the range or sequence specified here. */
        for (int h = 0; h < NH; h++) {
            /* Line 1122: Declare the variable(s) used by the following computation and establish their types. */
            const real *q = kc->qkv + h * hs; real mx = -1e30, sum = 0;
            /* Line 1123: Run the following loop for each item in the range or sequence specified here. */
            for (int ci = 0; ci < n; ci++) {
                /* Line 1124: Declare the variable(s) used by the following computation and establish their types. */
                const real *k = kl + (size_t)kc->idx[ci] * C + h * hs; real s = 0;
                /* Line 1125: Run the following loop for each item in the range or sequence specified here. */
                for (int i = 0; i < hs; i++) s += q[i] * k[i];
                /* Line 1126: Update `kc->sc[ci]` using the expression on this line. */
                kc->sc[ci] = s * scale; if (kc->sc[ci] > mx) mx = kc->sc[ci];
            }
            /* Line 1128: Run the following loop for each item in the range or sequence specified here. */
            for (int ci = 0; ci < n; ci++) { kc->sc[ci] = exp(kc->sc[ci] - mx); sum += kc->sc[ci]; }
            /* Line 1129: Run the following loop for each item in the range or sequence specified here. */
            for (int ci = 0; ci < n; ci++) kc->sc[ci] /= sum;
            /* Line 1130: Declare the variable(s) used by the following computation and establish their types. */
            real *o = kc->y + h * hs;
            /* Line 1131: Run the following loop for each item in the range or sequence specified here. */
            for (int i = 0; i < hs; i++) o[i] = 0;
            /* Line 1132: Run the following loop for each item in the range or sequence specified here. */
            for (int ci = 0; ci < n; ci++) {
                /* Line 1133: Declare the variable(s) used by the following computation and establish their types. */
                const real *v = vl + (size_t)kc->idx[ci] * C + h * hs;
                /* Line 1134: Run the following loop for each item in the range or sequence specified here. */
                for (int i = 0; i < hs; i++) o[i] += kc->sc[ci] * v[i];
            }
        }
        /* Line 1137: Perform this operation as part of the current algorithm step. */
        matvec(kc->h, kc->y, P->l[l].apw, P->l[l].apb, C, C);
        /* Line 1138: Run the following loop for each item in the range or sequence specified here. */
        for (int i = 0; i < C; i++) kc->x[i] += kc->h[i];
        /* Line 1139: Perform this operation as part of the current algorithm step. */
        ln_row(kc->h, kc->x, P->l[l].ln2w, P->l[l].ln2b, C);
        /* Line 1140: Perform this operation as part of the current algorithm step. */
        matvec(kc->hid, kc->h, P->l[l].fcw, P->l[l].fcb, C, 4 * C);
        /* Line 1141: Perform this operation as part of the current algorithm step. */
        act_forward(kc->hidg, kc->hid, 1, 4 * C, M->act);
        /* Line 1142: Perform this operation as part of the current algorithm step. */
        matvec(kc->h, kc->hidg, P->l[l].fpw, P->l[l].fpb, 4 * C, C);
        /* Line 1143: Run the following loop for each item in the range or sequence specified here. */
        for (int i = 0; i < C; i++) kc->x[i] += kc->h[i];
    }
    /* Line 1145: Check this condition before executing the associated branch: want_logits. */
    if (want_logits) {
        /* Line 1146: Perform this operation as part of the current algorithm step. */
        ln_row(kc->h, kc->x, P->lnfw, P->lnfb, C);
        /* Line 1147: Perform this operation as part of the current algorithm step. */
        matvec(kc->logits, kc->h, P->wte, NULL, C, V);
    }
    /* Line 1149: Update `kc->tok[pos]` using the expression on this line. */
    kc->tok[pos] = token; kc->n++;
}
/* Append a token. If the cache is full, drop the oldest half and re-encode the rest from
 * position 0 first, so positions and contexts always look like they did in training. */
/* Line 1153: Declare this file-local function; its parameters define the inputs it receives. */
static void kv_push(const Model *M, KVCache *kc, int token, int want_logits) {
    /* Line 1154: Check this condition before executing the associated branch: kc->n >= kc->T. */
    if (kc->n >= kc->T) {
        /* Line 1155: Declare the variable(s) used by the following computation and establish their types. */
        int keep = kc->T / 2; if (keep < 1) keep = 1;
        /* Line 1156: Allocate or resize memory for the data structure described by this assignment. */
        int *tmp = malloc((size_t)keep * sizeof(int));
        /* Line 1157: Copy a block of bytes from the source buffer into the destination buffer. */
        memcpy(tmp, kc->tok + (kc->T - keep), (size_t)keep * sizeof(int));
        /* Line 1158: Update `kc->n` using the expression on this line. */
        kc->n = 0;
        /* Line 1159: Run the following loop for each item in the range or sequence specified here. */
        for (int i = 0; i < keep; i++) kv_step(M, kc, tmp[i], 0);
        /* Line 1160: Release previously allocated memory so it is not leaked. */
        free(tmp);
    }
    /* Line 1162: Perform this operation as part of the current algorithm step. */
    kv_step(M, kc, token, want_logits);
}

/* Terminal-safe output of generated bytes. A token can end in the middle of a multi-byte UTF-8
 * character (and an untrained model can emit broken sequences), so bytes are checked as they stream:
 * complete valid sequences pass through, anything else is shown as '?'. */
/* Line 1168: Begin defining a type alias or structure used by the model. */
typedef struct { unsigned char b[4]; int have, need; unsigned char lo, hi; } U8Out;   /* lo..hi: allowed range of the next byte */
/* Line 1169: Declare this file-local function; its parameters define the inputs it receives. */
static void u8_put(U8Out *u, unsigned char c) {
    /* Line 1170: Check this condition before executing the associated branch: u->need. */
    if (u->need) {
        /* Line 1171: Check this condition before executing the associated branch: c >= u->lo && c <= u->hi. */
        if (c >= u->lo && c <= u->hi) {
            /* Line 1172: Update `u->b[u->have` using the expression on this line. */
            u->b[u->have++] = c; u->lo = 0x80; u->hi = 0xBF;
            /* Line 1173: Check this condition before executing the associated branch: --u->need == 0) { fwrite(u->b, 1, (size_t)u->have, stdout. */
            if (--u->need == 0) { fwrite(u->b, 1, (size_t)u->have, stdout); u->have = 0; }
            /* Line 1174: Return this value to the caller and finish the current function. */
            return;
        }
        /* Line 1176: Perform this operation as part of the current algorithm step. */
        putchar('?'); u->need = 0; u->have = 0;                    /* broken sequence; c is handled fresh below */
    }
    /* Line 1178: Check this condition before executing the associated branch: c == '\n' || c == '\t' || (c >= 32 && c < 127)) putchar(c. */
    if (c == '\n' || c == '\t' || (c >= 32 && c < 127)) putchar(c);
    /* Line 1179: Handle the alternative branch when the preceding condition was false. */
    else if (c >= 0xC2 && c <= 0xF4) {
        /* Line 1180: Update `u->b[0]` using the expression on this line. */
        u->b[0] = c; u->have = 1; u->need = c >= 0xF0 ? 3 : c >= 0xE0 ? 2 : 1;
        /* Line 1181: Update `u->lo` using the expression on this line. */
        u->lo = 0x80; u->hi = 0xBF;                                /* Unicode rules for the 2nd byte: no overlongs, surrogates or > U+10FFFF */
        /* Line 1182: Check this condition before executing the associated branch: c == 0xE0) u->lo = 0xA0; else if (c == 0xED. */
        if (c == 0xE0) u->lo = 0xA0; else if (c == 0xED) u->hi = 0x9F;
        /* Line 1183: Handle the alternative branch when the preceding condition was false. */
        else if (c == 0xF0) u->lo = 0x90; else if (c == 0xF4) u->hi = 0x8F;
    }
    /* Line 1185: Handle the alternative branch when the preceding condition was false. */
    else putchar('?');
}
/* Line 1187: Perform this operation as part of the current algorithm step. */
static void u8_flush(U8Out *u) { if (u->need) putchar('?'); u->need = 0; u->have = 0; }

/* Continue `prompt` by n_tokens tokens. temp < 1 = safer, > 1 = wilder. */
/* Line 1190: Declare this file-local function; its parameters define the inputs it receives. */
static void generate(Model *M, const char *prompt, int n_tokens, double temp, int echo) {
    /* Line 1191: Declare the variable(s) used by the following computation and establish their types. */
    int T = M->c.T, V = M->c.V, nvalid = 256 + M->tok.nm; if (nvalid > V) nvalid = V;
    /* Line 1192: Declare the variable(s) used by the following computation and establish their types. */
    size_t plen = strlen(prompt); if (plen == 0) { prompt = " "; plen = 1; }
    /* Line 1193: Allocate or resize memory for the data structure described by this assignment. */
    int *pt = malloc((plen + 1) * sizeof(int));
    /* Line 1194: Declare the variable(s) used by the following computation and establish their types. */
    int np = (int)tok_encode(&M->tok, (const unsigned char *)prompt, plen, pt);
    /* Line 1195: Perform this operation as part of the current algorithm step. */
    KVCache kc; kv_init(&kc, M);
    /* Line 1196: Allocate or resize memory for the data structure described by this assignment. */
    real *pr = malloc((size_t)nvalid * sizeof(real)); U8Out u8; memset(&u8, 0, sizeof u8);
    /* Line 1197: Check this condition before executing the associated branch: echo) printf("%s", prompt. */
    if (echo) printf("%s", prompt);
    /* Line 1198: Run the following loop for each item in the range or sequence specified here. */
    for (int i = np > T ? np - T : 0; i < np; i++) kv_push(M, &kc, pt[i], i == np - 1);
    /* Line 1199: Run the following loop for each item in the range or sequence specified here. */
    for (int k = 0; k < n_tokens; k++) {
        /* Line 1200: Declare the variable(s) used by the following computation and establish their types. */
        const real *x = kc.logits; real mx = x[0], sum = 0;
        /* Line 1201: Run the following loop for each item in the range or sequence specified here. */
        for (int i = 1; i < nvalid; i++) if (x[i] > mx) mx = x[i];       /* ids without a string are never picked */
        /* Line 1202: Run the following loop for each item in the range or sequence specified here. */
        for (int i = 0; i < nvalid; i++) { pr[i] = exp((x[i] - mx) / (real)temp); sum += pr[i]; }
        /* Line 1203: Declare the variable(s) used by the following computation and establish their types. */
        double u = rnd_uniform() * sum, acc = 0; int pick = nvalid - 1;
        /* Line 1204: Run the following loop for each item in the range or sequence specified here. */
        for (int i = 0; i < nvalid; i++) { acc += pr[i]; if (acc >= u) { pick = i; break; } }
        /* Line 1205: Run the following loop for each item in the range or sequence specified here. */
        for (int i = 0; i < M->tok.slen[pick]; i++) u8_put(&u8, M->tok.str[pick][i]);
        /* Line 1206: Perform this operation as part of the current algorithm step. */
        fflush(stdout);
        /* Line 1207: Check this condition before executing the associated branch: k + 1 < n_tokens) kv_push(M, &kc, pick, 1. */
        if (k + 1 < n_tokens) kv_push(M, &kc, pick, 1);
    }
    /* Line 1209: Release previously allocated memory so it is not leaked. */
    u8_flush(&u8); printf("\n"); kv_free(&kc); free(pr); free(pt);
}
/* Line 1211: Declare this file-local function; its parameters define the inputs it receives. */
static void chat_loop(Model *M, double temp, int len) {
    /* Line 1212: Declare the variable(s) used by the following computation and establish their types. */
    char line[4096];
    /* Line 1213: Format and write diagnostic or user-facing text. */
    printf("Type some text and press Enter; the model continues it. Ctrl-D quits.\n");
    /* Line 1214: Run the following loop for each item in the range or sequence specified here. */
    for (;;) {
        /* Line 1215: Format and write diagnostic or user-facing text. */
        printf("> "); fflush(stdout);
        /* Line 1216: Check this condition before executing the associated branch: !fgets(line, sizeof line, stdin). */
        if (!fgets(line, sizeof line, stdin)) break;
        /* Line 1217: Perform this operation as part of the current algorithm step. */
        line[strcspn(line, "\n")] = 0;
        /* Line 1218: Perform this operation as part of the current algorithm step. */
        generate(M, line, len, temp, 0);
    }
    /* Line 1220: Format and write diagnostic or user-facing text. */
    printf("\n");
}

/* ------------------------------------------------------------------ one training run */
/* Line 1224: Perform this operation as part of the current algorithm step. */
static volatile sig_atomic_t g_stop = 0;      /* set by Ctrl-C in the TUI to stop training early */

/* Train layers [ft, depth) for `steps` steps with a fresh AdamW. Returns the steps actually done. */
/* Line 1227: Declare this file-local function; its parameters define the inputs it receives. */
static int train_steps(Model *M, int depth, int ft, int train_emb, int steps, int B, int accum, double lr, const char *label) {
    /* Line 1228: Declare the variable(s) used by the following computation and establish their types. */
    const Config *c = &M->c; int T = c->T, done = 0;
    /* Line 1229: Allocate or resize memory for the data structure described by this assignment. */
    int *x = malloc(sizeof(int) * B * T), *y = malloc(sizeof(int) * B * T); Range r[MAXL + 4];
    /* Line 1230: Initialize a memory region with the specified byte value. */
    memset(M->m, 0, M->n * sizeof(real)); memset(M->v, 0, M->n * sizeof(real));         /* fresh optimizer */
    /* Line 1231: Declare the variable(s) used by the following computation and establish their types. */
    Acts a; acts_alloc(&a, c, B, T, depth, ft, 1); g_stop = 0;
    /* Line 1232: Declare the variable(s) used by the following computation and establish their types. */
    int nr = trainable_ranges(M, ft, depth, train_emb, r); size_t ntrain = 0;
    /* Line 1233: Run the following loop for each item in the range or sequence specified here. */
    for (int k = 0; k < nr; k++) ntrain += r[k].len;
    /* Line 1234: Format and write diagnostic or user-facing text. */
    printf("=== %s: %d layers active, %.2fM trainable params, %.1f MB activations ===\n", label, depth, ntrain / 1e6, a.bytes / 1e6);
    /* Line 1235: Declare the variable(s) used by the following computation and establish their types. */
    int warmup = steps < 100 ? steps / 4 + 1 : 50;
    /* Line 1236: Run the following loop for each item in the range or sequence specified here. */
    for (int step = 0; step < steps; step++) {
        /* Line 1237: Check this condition before executing the associated branch: g_stop) { printf("  stopped early at step %d\n", step. */
        if (g_stop) { printf("  stopped early at step %d\n", step); break; }
        /* Line 1238: Declare the variable(s) used by the following computation and establish their types. */
        double warm = (step + 1.0) / warmup; if (warm > 1) warm = 1;
        /* Line 1239: Declare the variable(s) used by the following computation and establish their types. */
        double cs = 0.1 + 0.9 * 0.5 * (1 + cos(PI_ * step / steps));
        /* Line 1240: Initialize a memory region with the specified byte value. */
        memset(M->grads, 0, M->n * sizeof(real)); real loss = 0;
        /* Line 1241: Run the following loop for each item in the range or sequence specified here. */
        for (int k = 0; k < accum; k++) {
            /* Line 1242: Perform this operation as part of the current algorithm step. */
            get_batch(x, y, B, T); loss = forward(M, &a, x, y); backward(M, &a, x, y, train_emb, (real)1 / accum);
        }
        /* Line 1244: Perform this operation as part of the current algorithm step. */
        adamw_step(M, r, nr, (real)(lr * warm * cs), step + 1, 0, 1.0);
        /* Line 1245: Update `done` using the expression on this line. */
        done++;
        /* Line 1246: Check this condition before executing the associated branch: step % 50 == 0 || step == steps - 1) { printf("  [d%d] step %d/%d loss %.4f\n", depth, step + 1, steps, (double)loss); fflush(stdout. */
        if (step % 50 == 0 || step == steps - 1) { printf("  [d%d] step %d/%d loss %.4f\n", depth, step + 1, steps, (double)loss); fflush(stdout); }
    }
    /* Line 1248: Release previously allocated memory so it is not leaked. */
    acts_free(&a); free(x); free(y); return done;
}

/* ------------------------------------------------------------------ activation analysis */
/* Silence every hidden unit in turn (output set to 0) and record how much the loss rises.
 * Units are grouped by activation type, so the table shows which activations the model relies on. */
/* Line 1254: Declare this file-local function; its parameters define the inputs it receives. */
static void analyze(Model *M, int Be) {
    /* Line 1255: Check this condition before executing the associated branch: !M->mixed) { printf("analyze: every unit uses gelu in this model; train with --mixed-act to compare activations\n". */
    if (!M->mixed) { printf("analyze: every unit uses gelu in this model; train with --mixed-act to compare activations\n"); return; }
    /* Line 1256: Declare the variable(s) used by the following computation and establish their types. */
    int T = M->c.T, H = 4 * M->c.C, L = M->c.L; if (Be < 1) Be = 1;
    /* Line 1257: Allocate or resize memory for the data structure described by this assignment. */
    int *x = malloc(sizeof(int) * Be * T), *y = malloc(sizeof(int) * Be * T);
    /* Line 1258: Perform this operation as part of the current algorithm step. */
    get_batch(x, y, Be, T);
    /* Line 1259: Declare the variable(s) used by the following computation and establish their types. */
    Acts a; acts_alloc(&a, &M->c, Be, T, L, L, 0);
    /* Line 1260: Update `M->abl_l` using the expression on this line. */
    M->abl_l = -1; double base = forward(M, &a, x, y);
    /* Line 1261: Declare this file-local function; its parameters define the inputs it receives. */
    static double sum[MAXL][NACT]; static int cnt[NACT]; memset(sum, 0, sizeof sum); memset(cnt, 0, sizeof cnt);
    /* Line 1262: Run the following loop for each item in the range or sequence specified here. */
    for (int j = 0; j < H; j++) cnt[M->act[j]]++;
    /* Line 1263: Format and write diagnostic or user-facing text. */
    printf("analyzing %d layers x %d units on %d sequences of %d tokens (%d forward passes)...\n", L, H, Be, T, L * H);
    /* Line 1264: Run the following loop for each item in the range or sequence specified here. */
    for (int l = 0; l < L; l++) {
        /* Line 1265: Run the following loop for each item in the range or sequence specified here. */
        for (int j = 0; j < H; j++) { M->abl_l = l; M->abl_j = j; sum[l][M->act[j]] += (double)forward(M, &a, x, y) - base; }
        /* Line 1266: Format and write diagnostic or user-facing text. */
        printf("  layer %d/%d done\n", l + 1, L); fflush(stdout);
    }
    /* Line 1268: Update `M->abl_l` using the expression on this line. */
    M->abl_l = -1;
    /* Line 1269: Format and write diagnostic or user-facing text. */
    printf("\nbaseline loss %.4f. Mean loss increase per silenced unit, in milli-nats (higher = model relies on it more):\n", base);
    /* Line 1270: Format and write diagnostic or user-facing text. */
    printf("%-7s", "layer"); for (int k = 0; k < NACT; k++) printf("%9s", ACT_NAMES[k]); printf("   most relied on\n");
    /* Line 1271: Declare the variable(s) used by the following computation and establish their types. */
    double tot[NACT] = { 0 };
    /* Line 1272: Run the following loop for each item in the range or sequence specified here. */
    for (int l = 0; l <= L; l++) {
        /* Line 1273: Declare the variable(s) used by the following computation and establish their types. */
        double v[NACT]; int best = 0;
        /* Line 1274: Run the following loop for each item in the range or sequence specified here. */
        for (int k = 0; k < NACT; k++) {
            /* Line 1275: Update `v[k]` using the expression on this line. */
            v[k] = l < L ? sum[l][k] : tot[k] / L;
            /* Line 1276: Check this condition before executing the associated branch: l < L. */
            if (l < L) { v[k] = v[k] / cnt[k]; tot[k] += v[k]; }
            /* Line 1277: Check this condition before executing the associated branch: v[k] > v[best]. */
            if (v[k] > v[best]) best = k;
        }
        /* Line 1279: Check this condition before executing the associated branch: l < L) printf("%-7d", l + 1); else printf("%-7s", "all". */
        if (l < L) printf("%-7d", l + 1); else printf("%-7s", "all");
        /* Line 1280: Run the following loop for each item in the range or sequence specified here. */
        for (int k = 0; k < NACT; k++) printf("%9.2f", v[k] * 1000);
        /* Line 1281: Format and write diagnostic or user-facing text. */
        printf("   %s\n", ACT_NAMES[best]);
    }
    /* Line 1283: Format and write diagnostic or user-facing text. */
    printf("(units per activation: "); for (int k = 0; k < NACT; k++) printf("%s=%d ", ACT_NAMES[k], cnt[k]); printf(")\n");
    /* Line 1284: Format and write diagnostic or user-facing text. */
    printf("Note: this measures reliance, not optimality, and a few sequences are noisy. Use --eval-seqs 16 or more for a firmer read.\n");
    /* Line 1285: Release previously allocated memory so it is not leaked. */
    acts_free(&a); free(x); free(y);
}
/* Line 1287: Declare this file-local function; its parameters define the inputs it receives. */
static void ensure_data(const char *datafile, int use_db, const char *dbpath) {
    /* Line 1288: Check this condition before executing the associated branch: nraw. */
    if (nraw) return;
    /* Line 1289: Check this condition before executing the associated branch: use_db) { if (db_load_text(dbpath)) exit(1); } else if (datafile) load_file(datafile); else make_synthetic(300000. */
    if (use_db) { if (db_load_text(dbpath)) exit(1); } else if (datafile) load_file(datafile); else make_synthetic(300000);
}

/* ------------------------------------------------------------------ self test */
/* Line 1293: Perform this operation as part of the current algorithm step. */
static real loss_at(Model *M, Acts *a, const int *x, const int *y) { return forward(M, a, x, y); }
#define DBL (sizeof(real) == 8)

/* Line 1296: Declare this file-local function; its parameters define the inputs it receives. */
static int sk_allowed(int t, int j, int win, int stride, int sink) {
    /* Line 1297: Check this condition before executing the associated branch: win <= 0 || t - j < win || j < sink. */
    if (win <= 0 || t - j < win || j < sink) return 1;
    /* Line 1298: Return this value to the caller and finish the current function. */
    return stride > 0 && (t - j) % stride == 0;
}
/* sparse_keys must list exactly the allowed keys, in order, never more than sparse_km. */
/* Line 1301: Declare this file-local function; its parameters define the inputs it receives. */
static int selftest_sparse(void) {
    /* Line 1302: Declare the variable(s) used by the following computation and establish their types. */
    int cfg[][3] = { {0,0,0}, {4,0,0}, {4,3,0}, {5,3,2}, {1,1,1}, {8,16,3}, {3,2,7}, {50,7,4}, {16,0,3}, {2,5,0} };
    /* Line 1303: Declare the variable(s) used by the following computation and establish their types. */
    int idx[MAXT], bad = 0, checked = 0;
    /* Line 1304: Run the following loop for each item in the range or sequence specified here. */
    for (int q = 0; q < 10; q++) for (int T = 1; T <= 130; T++) {
        /* Line 1305: Declare the variable(s) used by the following computation and establish their types. */
        int km = sparse_km(T, cfg[q][0], cfg[q][1], cfg[q][2]);
        /* Line 1306: Run the following loop for each item in the range or sequence specified here. */
        for (int t = 0; t < T; t++) {
            /* Line 1307: Declare the variable(s) used by the following computation and establish their types. */
            int n = sparse_keys(t, cfg[q][0], cfg[q][1], cfg[q][2], idx), cnt = 0, same = 1;
            /* Line 1308: Run the following loop for each item in the range or sequence specified here. */
            for (int j = 0; j <= t; j++) if (sk_allowed(t, j, cfg[q][0], cfg[q][1], cfg[q][2])) { if (cnt >= n || idx[cnt] != j) same = 0; cnt++; }
            /* Line 1309: Check this condition before executing the associated branch: !same || cnt != n || n > km || idx[n - 1] != t. */
            if (!same || cnt != n || n > km || idx[n - 1] != t) bad++;
            /* Line 1310: Update `checked` using the expression on this line. */
            checked++;
        }
    }
    /* Line 1313: Format and write diagnostic or user-facing text. */
    printf("sparse pattern: %d (query, config) cases against brute force, %d bad\n", checked, bad);
    /* Line 1314: Return this value to the caller and finish the current function. */
    return bad != 0;
}

/* Line 1317: Declare this file-local function; its parameters define the inputs it receives. */
static int selftest_tokenizer(void) {
    /* Line 1318: Declare the variable(s) used by the following computation and establish their types. */
    char txt[8000]; size_t n = 0;
    /* Line 1319: Declare the variable(s) used by the following computation and establish their types. */
    const char *wd[] = {"the", "cat", "sat", "on", "mat", "dog", "ran", "to", "a", "tree"};
    /* Line 1320: Run the following loop for each item in the range or sequence specified here. */
    for (int i = 0; i < 400; i++) n += (size_t)sprintf(txt + n, "%s%s", wd[rnd32() % 10], i % 7 == 6 ? ".\n" : " ");
    /* Line 1321: Format and write diagnostic or user-facing text. */
    n += (size_t)sprintf(txt + n, "caf\xc3\xa9 \xff\xfe       x ");
    /* Line 1322: Run the following loop for each item in the range or sequence specified here. */
    for (int i = 0; i < 300; i++) txt[n++] = 'z';                            /* longer than one chunk */
    /* Line 1323: Initialize a memory region with the specified byte value. */
    Tokenizer tk; memset(&tk, 0, sizeof tk); tok_train(&tk, (unsigned char *)txt, n, 60, 0);
    /* Line 1324: Allocate or resize memory for the data structure described by this assignment. */
    int *ids = malloc((n + 700) * sizeof(int)); int bad = 0;
    /* Line 1325: Allocate or resize memory for the data structure described by this assignment. */
    size_t nt = tok_encode(&tk, (unsigned char *)txt, n, ids), o = 0; unsigned char *dec = malloc(n + 700);
    /* Line 1326: Run the following loop for each item in the range or sequence specified here. */
    for (size_t i = 0; i < nt; i++) { memcpy(dec + o, tk.str[ids[i]], (size_t)tk.slen[ids[i]]); o += (size_t)tk.slen[ids[i]]; }
    /* Line 1327: Check this condition before executing the associated branch: o != n || memcmp(dec, txt, n). */
    if (o != n || memcmp(dec, txt, n)) bad++;
    /* Line 1328: Declare the variable(s) used by the following computation and establish their types. */
    unsigned char rb[700]; for (int i = 0; i < 700; i++) rb[i] = (unsigned char)rnd32();   /* arbitrary bytes still roundtrip */
    /* Line 1329: Declare the variable(s) used by the following computation and establish their types. */
    size_t nr = tok_encode(&tk, rb, 700, ids); o = 0;
    /* Line 1330: Run the following loop for each item in the range or sequence specified here. */
    for (size_t i = 0; i < nr; i++) { memcpy(dec + o, tk.str[ids[i]], (size_t)tk.slen[ids[i]]); o += (size_t)tk.slen[ids[i]]; }
    /* Line 1331: Check this condition before executing the associated branch: o != 700 || memcmp(dec, rb, 700). */
    if (o != 700 || memcmp(dec, rb, 700)) bad++;
    /* Line 1332: Check this condition before executing the associated branch: tk.nm < 10 || tk.nm > 60 || nt * 2 >= n. */
    if (tk.nm < 10 || tk.nm > 60 || nt * 2 >= n) bad++;
    /* Line 1333: Format and write diagnostic or user-facing text. */
    printf("tokenizer: %d merges, %zu bytes -> %zu tokens (%.2fx), roundtrip %s, %d bad\n", tk.nm, n, nt, (double)n / (double)nt, bad ? "FAILED" : "ok", bad);

    /* model file roundtrip keeps config, tokenizer and weights */
    /* Line 1336: Declare the variable(s) used by the following computation and establish their types. */
    Config c = { 256 + tk.nm, 16, 16, 2, 2, 4, 3, 1 }; Model M, R; char err[128];
    /* Line 1337: Perform this operation as part of the current algorithm step. */
    model_init(&M, &c, 0.1); fill_normal(M.params, M.n, 0.1); set_act_mode(&M, 1); M.tok = tk;
    /* Line 1338: Declare the variable(s) used by the following computation and establish their types. */
    size_t len; unsigned char *buf = model_to_buf(&M, &len); int rc = model_from_buf(&R, buf, len, err, sizeof err), bad2 = rc != 0;
    /* Line 1339: Check this condition before executing the associated branch: !rc. */
    if (!rc) {
        /* Line 1340: Update `bad2` using the expression on this line. */
        bad2 = memcmp(R.params, M.params, M.n * sizeof(real)) || R.c.win != 4 || R.c.stride != 3 || R.c.sink != 1 || R.mixed != 1
               /* Line 1341: Perform this operation as part of the current algorithm step. */
               || R.tok.nm != M.tok.nm || memcmp(R.tok.ma, M.tok.ma, (size_t)M.tok.nm * sizeof(int)) || memcmp(R.tok.mb, M.tok.mb, (size_t)M.tok.nm * sizeof(int));
        /* Line 1342: Declare the variable(s) used by the following computation and establish their types. */
        size_t n2 = tok_encode(&R.tok, (unsigned char *)txt, n, ids); if (n2 != nt) bad2 = 1;
        /* Line 1343: Release previously allocated memory so it is not leaked. */
        model_free(&R);
    }
    /* Line 1345: Format and write diagnostic or user-facing text. */
    printf("model file roundtrip (config + tokenizer + weights): %s\n", bad2 ? "FAILED" : "ok");
    /* Line 1346: Release previously allocated memory so it is not leaked. */
    free(buf); model_free(&M); free(ids); free(dec);
    /* Line 1347: Return this value to the caller and finish the current function. */
    return bad || bad2;
}

/* Line 1350: Declare this file-local function; its parameters define the inputs it receives. */
static int selftest_one(int mixed, int sparse) {
    /* Line 1351: Format and write diagnostic or user-facing text. */
    char tag[24]; snprintf(tag, sizeof tag, "%s/%s", mixed ? "mixed" : "gelu ", sparse ? "sparse" : "dense ");
    /* Line 1352: Declare the variable(s) used by the following computation and establish their types. */
    Config c = { 32, 8, 16, 2, 4, sparse ? 3 : 0, sparse ? 2 : 0, sparse ? 1 : 0 };
    /* Line 1353: Declare the variable(s) used by the following computation and establish their types. */
    Model M; model_init(&M, &c, 0.1); set_act_mode(&M, mixed);
    /* Line 1354: Perform this operation as part of the current algorithm step. */
    fill_normal(M.params, M.n, 0.1);                                  /* nonzero everywhere */
    /* Line 1355: Declare the variable(s) used by the following computation and establish their types. */
    int B = 2, T = 8, x[16], y[16];
    /* Line 1356: Run the following loop for each item in the range or sequence specified here. */
    for (int i = 0; i < 16; i++) { x[i] = rnd32() % 32; y[i] = rnd32() % 32; }
    /* Line 1357: Declare the variable(s) used by the following computation and establish their types. */
    Acts a; acts_alloc(&a, &c, B, T, 4, 0, 1);
    /* Line 1358: Initialize a memory region with the specified byte value. */
    real base = loss_at(&M, &a, x, y); memset(M.grads, 0, M.n * sizeof(real)); backward(&M, &a, x, y, 1, 1);
    /* Line 1359: Declare the variable(s) used by the following computation and establish their types. */
    double eps = DBL ? 1e-6 : 1e-2, worst = 0; int bad = 0;
    /* spot-check params across the whole model, plus extra checks on the MLP and the qkv weights
     * (the qkv gradient goes through attention AND the rotary rotation) */
    /* Line 1362: Run the following loop for each item in the range or sequence specified here. */
    for (int k = 0; k < 90; k++) {
        /* Line 1363: Declare the variable(s) used by the following computation and establish their types. */
        size_t j = rnd32() % M.n;
        /* Line 1364: Check this condition before executing the associated branch: k >= 50 && k < 70) j = (size_t)(M.P.l[k % 4].fcw - M.params) + rnd32() % (4 * 16 * 16. */
        if (k >= 50 && k < 70) j = (size_t)(M.P.l[k % 4].fcw - M.params) + rnd32() % (4 * 16 * 16);
        /* Line 1365: Check this condition before executing the associated branch: k >= 70) j = (size_t)(M.P.l[k % 4].qkvw - M.params) + rnd32() % (3 * 16 * 16. */
        if (k >= 70) j = (size_t)(M.P.l[k % 4].qkvw - M.params) + rnd32() % (3 * 16 * 16);
        /* Line 1366: Declare the variable(s) used by the following computation and establish their types. */
        real keep = M.params[j];
        /* Line 1367: Update `M.params[j]` using the expression on this line. */
        M.params[j] = keep + eps; real lp = loss_at(&M, &a, x, y);
        /* Line 1368: Update `M.params[j]` using the expression on this line. */
        M.params[j] = keep - eps; real lm = loss_at(&M, &a, x, y); M.params[j] = keep;
        /* Line 1369: Declare the variable(s) used by the following computation and establish their types. */
        double num = (lp - lm) / (2 * eps), ana = M.grads[j];
        /* Line 1370: Declare the variable(s) used by the following computation and establish their types. */
        double rel = fabs(num - ana) / (fabs(num) + fabs(ana) + 1e-7);
        /* Line 1371: Check this condition before executing the associated branch: rel > worst. */
        if (rel > worst) worst = rel;
        /* Line 1372: Check this condition before executing the associated branch: rel > (DBL ? 1e-5 : 5e-2) && fabs(num - ana) > (DBL ? 1e-9 : 1e-6). */
        if (rel > (DBL ? 1e-5 : 5e-2) && fabs(num - ana) > (DBL ? 1e-9 : 1e-6)) bad++;
    }
    /* Line 1374: Format and write diagnostic or user-facing text. */
    printf("[%s] gradient check: worst relative error %.2e, %d/90 bad\n", tag, worst, bad);

    /* Line 1376: Allocate or resize memory for the data structure described by this assignment. */
    real *full = malloc(M.n * sizeof(real)); memcpy(full, M.grads, M.n * sizeof(real));
    /* Line 1377: Declare the variable(s) used by the following computation and establish their types. */
    Acts f; acts_alloc(&f, &c, B, T, 4, 2, 1);                         /* freeze layers 0,1 and embeddings */
    /* Line 1378: Initialize a memory region with the specified byte value. */
    forward(&M, &f, x, y); memset(M.grads, 0, M.n * sizeof(real)); backward(&M, &f, x, y, 0, 1);
    /* Line 1379: Declare the variable(s) used by the following computation and establish their types. */
    Range r[MAXL + 4]; int nr = trainable_ranges(&M, 2, 4, 0, r); double dmax = 0;
    /* Line 1380: Run the following loop for each item in the range or sequence specified here. */
    for (int k = 0; k < nr; k++) for (size_t i = 0; i < r[k].len; i++) {
        /* Line 1381: Declare the variable(s) used by the following computation and establish their types. */
        double d = fabs(M.grads[r[k].off + i] - full[r[k].off + i]); if (d > dmax) dmax = d; }
    /* Line 1382: Format and write diagnostic or user-facing text. */
    printf("[%s] freeze check:   max |grad difference| on trainable params %.2e (should be ~0)\n", tag, dmax);

    /* Line 1384: Update `M.abl_l` using the expression on this line. */
    M.abl_l = 1; M.abl_j = 3; real ablated = loss_at(&M, &a, x, y); M.abl_l = -1; real again = loss_at(&M, &a, x, y);
    /* Line 1385: Format and write diagnostic or user-facing text. */
    printf("[%s] ablation check: loss %.6f -> %.6f when one unit is silenced, back to %.6f when restored\n", tag, (double)base, (double)ablated, (double)again);

    /* Line 1387: Declare the variable(s) used by the following computation and establish their types. */
    Model N; model_init(&N, &c, 0.1); set_act_mode(&N, mixed);         /* identity growth check */
    /* Line 1388: Perform this operation as part of the current algorithm step. */
    fill_normal(N.P.wte, (size_t)c.V * c.C, 0.1);
    /* Line 1389: Run the following loop for each item in the range or sequence specified here. */
    for (int l = 0; l < 2; l++) fill_normal(N.P.l[l].ln1w, layer_size(&c), 0.1);
    /* Line 1390: Declare the variable(s) used by the following computation and establish their types. */
    Acts s2, s4; acts_alloc(&s2, &c, B, T, 2, 0, 0); acts_alloc(&s4, &c, B, T, 4, 0, 0);
    /* Line 1391: Declare the variable(s) used by the following computation and establish their types. */
    real l2 = forward(&N, &s2, x, y), l4 = forward(&N, &s4, x, y);
    /* Line 1392: Format and write diagnostic or user-facing text. */
    printf("[%s] identity check: loss with 2 layers %.9f, after adding 2 zero-init layers %.9f\n", tag, (double)l2, (double)l4);

    /* RoPE: q.k depends only on the distance between the two positions */
    /* Line 1395: Declare the variable(s) used by the following computation and establish their types. */
    int hs = c.C / c.NH, h2 = hs / 2; real q0[16], k0[16], q1[16], k1[16];
    /* Line 1396: Run the following loop for each item in the range or sequence specified here. */
    for (int i = 0; i < hs; i++) { q0[i] = q1[i] = (real)rnd_normal(); k0[i] = k1[i] = (real)rnd_normal(); }
    /* Line 1397: Perform this operation as part of the current algorithm step. */
    rope_head(q0, hs, M.rcos + 3 * h2, M.rsin + 3 * h2, 1); rope_head(k0, hs, M.rcos + 1 * h2, M.rsin + 1 * h2, 1);
    /* Line 1398: Perform this operation as part of the current algorithm step. */
    rope_head(q1, hs, M.rcos + 7 * h2, M.rsin + 7 * h2, 1); rope_head(k1, hs, M.rcos + 5 * h2, M.rsin + 5 * h2, 1);
    /* Line 1399: Declare the variable(s) used by the following computation and establish their types. */
    double d0 = 0, d1 = 0; for (int i = 0; i < hs; i++) { d0 += q0[i] * k0[i]; d1 += q1[i] * k1[i]; }
    /* Line 1400: Declare the variable(s) used by the following computation and establish their types. */
    double rope_err = fabs(d0 - d1);
    /* Line 1401: Format and write diagnostic or user-facing text. */
    printf("[%s] rope check:     dot(q@3,k@1) - dot(q@7,k@5) = %.2e (same distance, should be ~0)\n", tag, rope_err);

    /* KV cache: decoding one token at a time must give the logits of the full forward pass */
    /* Line 1404: Declare the variable(s) used by the following computation and establish their types. */
    Acts fa; acts_alloc(&fa, &c, 1, T, 4, 0, 0); forward(&M, &fa, x, NULL);
    /* Line 1405: Perform this operation as part of the current algorithm step. */
    KVCache kc; kv_init(&kc, &M); double kvd = 0, lmax = 1e-6;
    /* Line 1406: Run the following loop for each item in the range or sequence specified here. */
    for (int t = 0; t < T; t++) {
        /* Line 1407: Perform this operation as part of the current algorithm step. */
        kv_push(&M, &kc, x[t], 1);
        /* Line 1408: Run the following loop for each item in the range or sequence specified here. */
        for (int i = 0; i < c.V; i++) {
            /* Line 1409: Declare the variable(s) used by the following computation and establish their types. */
            double d = fabs((double)kc.logits[i] - (double)fa.logits[(size_t)t * c.V + i]); if (d > kvd) kvd = d;
            /* Line 1410: Check this condition before executing the associated branch: fabs((double)fa.logits[(size_t)t * c.V + i]) > lmax) lmax = fabs((double)fa.logits[(size_t)t * c.V + i]. */
            if (fabs((double)fa.logits[(size_t)t * c.V + i]) > lmax) lmax = fabs((double)fa.logits[(size_t)t * c.V + i]);
        }
    }
    /* Line 1413: Update `kvd` using the expression on this line. */
    kvd /= lmax;
    /* Line 1414: Format and write diagnostic or user-facing text. */
    printf("[%s] kv-cache check: max relative logit difference vs full forward %.2e\n", tag, kvd);
    /* run past the context length: after the oldest half is dropped the cache must equal a fresh forward over what is left */
    /* Line 1416: Release previously allocated memory so it is not leaked. */
    kv_free(&kc); kv_init(&kc, &M); int z[11]; for (int i = 0; i < 11; i++) z[i] = rnd32() % 32;
    /* Line 1417: Run the following loop for each item in the range or sequence specified here. */
    for (int i = 0; i < 11; i++) kv_push(&M, &kc, z[i], i == 10);
    /* Line 1418: Declare the variable(s) used by the following computation and establish their types. */
    Acts fb; acts_alloc(&fb, &c, 1, kc.n, 4, 0, 0); forward(&M, &fb, kc.tok, NULL);
    /* Line 1419: Declare the variable(s) used by the following computation and establish their types. */
    double rbd = 0, rmax = 1e-6;
    /* Line 1420: Run the following loop for each item in the range or sequence specified here. */
    for (int i = 0; i < c.V; i++) {
        /* Line 1421: Declare the variable(s) used by the following computation and establish their types. */
        double d = fabs((double)kc.logits[i] - (double)fb.logits[(size_t)(kc.n - 1) * c.V + i]); if (d > rbd) rbd = d;
        /* Line 1422: Check this condition before executing the associated branch: fabs((double)kc.logits[i]) > rmax) rmax = fabs((double)kc.logits[i]. */
        if (fabs((double)kc.logits[i]) > rmax) rmax = fabs((double)kc.logits[i]);
    }
    /* Line 1424: Update `rbd` using the expression on this line. */
    rbd /= rmax;
    /* Line 1425: Format and write diagnostic or user-facing text. */
    printf("[%s] rebase check:   11 tokens through a context of %d (cache holds %d): relative logit difference %.2e\n", tag, T, kc.n, rbd);
    /* Line 1426: Release previously allocated memory so it is not leaked. */
    kv_free(&kc); acts_free(&fa); acts_free(&fb);

    /* a window that covers the whole context must equal dense attention */
    /* Line 1429: Declare the variable(s) used by the following computation and establish their types. */
    double dens = 0;
    /* Line 1430: Check this condition before executing the associated branch: sparse. */
    if (sparse) {
        /* Line 1431: Declare the variable(s) used by the following computation and establish their types. */
        Acts da; Config c0 = c; c0.win = 0; acts_alloc(&da, &c0, B, T, 4, 0, 0);
        /* Line 1432: Update `M.c.win` using the expression on this line. */
        M.c.win = 0; real ld = forward(&M, &da, x, y); M.c.win = T; real lw = forward(&M, &da, x, y); M.c.win = c.win;
        /* Line 1433: Release previously allocated memory so it is not leaked. */
        dens = fabs((double)ld - (double)lw); acts_free(&da);
        /* Line 1434: Format and write diagnostic or user-facing text. */
        printf("[%s] window=T check: |dense loss - window=T loss| = %.2e\n", tag, dens);
    }
    /* Line 1436: Declare the variable(s) used by the following computation and establish their types. */
    int ok = bad == 0 && dmax < (DBL ? 1e-9 : 1e-4) && fabs(l2 - l4) < (DBL ? 1e-12 : 1e-5)
             /* Line 1437: Perform this operation as part of the current algorithm step. */
             && fabs((double)ablated - (double)base) > 1e-9 && fabs((double)again - (double)base) < 1e-12
             /* Line 1438: Perform this operation as part of the current algorithm step. */
             && rope_err < (DBL ? 1e-9 : 1e-4) && kvd < (DBL ? 1e-9 : 1e-4) && rbd < (DBL ? 1e-9 : 1e-4) && dens < (DBL ? 1e-12 : 1e-5);
    /* Line 1439: Release previously allocated memory so it is not leaked. */
    free(full); acts_free(&a); acts_free(&f); acts_free(&s2); acts_free(&s4); model_free(&M); model_free(&N);
    /* Line 1440: Return this value to the caller and finish the current function. */
    return !ok;
}

/* Line 1443: Declare this file-local function; its parameters define the inputs it receives. */
static int selftest(void) {
    /* every activation's derivative against finite differences */
    /* Line 1445: Declare the variable(s) used by the following computation and establish their types. */
    double xs[] = { -3, -1, -0.3, 0.2, 0.7, 2.5 }, worst = 0; int bad = 0;
    /* Line 1446: Run the following loop for each item in the range or sequence specified here. */
    for (int k = 0; k < NACT; k++) for (int i = 0; i < 6; i++) {
        /* Line 1447: Declare the variable(s) used by the following computation and establish their types. */
        double e = DBL ? 1e-6 : 1e-2, num = ((double)act_f(k, (real)(xs[i] + e)) - (double)act_f(k, (real)(xs[i] - e))) / (2 * e);
        /* Line 1448: Declare the variable(s) used by the following computation and establish their types. */
        double ana = act_d(k, (real)xs[i]), rel = fabs(num - ana) / (fabs(num) + fabs(ana) + 1e-9);
        /* Line 1449: Check this condition before executing the associated branch: rel > worst. */
        if (rel > worst) worst = rel;
        /* Line 1450: Check this condition before executing the associated branch: rel > (DBL ? 1e-6 : 2e-2)) { bad++; printf("  bad: %s at %g: numeric %g, analytic %g\n", ACT_NAMES[k], xs[i], num, ana. */
        if (rel > (DBL ? 1e-6 : 2e-2)) { bad++; printf("  bad: %s at %g: numeric %g, analytic %g\n", ACT_NAMES[k], xs[i], num, ana); }
    }
    /* Line 1452: Format and write diagnostic or user-facing text. */
    printf("activation derivatives (%d types): worst relative error %.2e, %d bad\n", NACT, worst, bad);
    /* Line 1453: Declare the variable(s) used by the following computation and establish their types. */
    int r = bad != 0;
    /* Line 1454: Perform this operation as part of the current algorithm step. */
    r |= selftest_sparse(); r |= selftest_tokenizer();
    /* Line 1455: Perform this operation as part of the current algorithm step. */
    r |= selftest_one(0, 0); r |= selftest_one(1, 0); r |= selftest_one(0, 1); r |= selftest_one(1, 1);
    /* Line 1456: Format and write diagnostic or user-facing text. */
    printf(r ? "SELFTEST FAILED\n" : "SELFTEST PASSED\n"); return r;
}

/* ------------------------------------------------------------------ interactive text UI */
/* Line 1460: Begin defining a type alias or structure used by the model. */
typedef struct {
    /* Line 1461: Perform this operation as part of the current algorithm step. */
    sqlite3 *db; const char *dbpath;
    /* Line 1462: Declare the variable(s) used by the following computation and establish their types. */
    Model M; int have, dirty, mode;                  /* mode: 0 = idle, 1 = chat, 2 = train */
    /* Line 1463: Perform this operation as part of the current algorithm step. */
    long long cur_id; char cur_name[128];
    /* Line 1464: Declare the variable(s) used by the following computation and establish their types. */
    int steps, B, accum, len; double lr, temp;
} Tui;

/* Line 1467: Declare this file-local function; its parameters define the inputs it receives. */
static void on_sigint(int sig) {
    /* Line 1468: Perform this operation as part of the current algorithm step. */
    (void)sig; g_stop = 1;
    /* Line 1469: Declare this file-local function; its parameters define the inputs it receives. */
    static const char msg[] = "\n(Ctrl-C stops training. Use /quit to exit.)\n";
    /* Line 1470: Check this condition before executing the associated branch: write(1, msg, sizeof msg - 1). */
    if (write(1, msg, sizeof msg - 1)) { }
}
/* Line 1472: Declare this file-local function; its parameters define the inputs it receives. */
static int confirm(const char *q) {
    /* Line 1473: Format and write diagnostic or user-facing text. */
    char buf[64]; printf("%s (y/N) ", q); fflush(stdout);
    /* Line 1474: Check this condition before executing the associated branch: !fgets(buf, sizeof buf, stdin). */
    if (!fgets(buf, sizeof buf, stdin)) return 0;
    /* Line 1475: Return this value to the caller and finish the current function. */
    return buf[0] == 'y' || buf[0] == 'Y';
}
/* Line 1477: Declare this file-local function; its parameters define the inputs it receives. */
static char *trim(char *s) {
    /* Line 1478: Repeat the following block while this condition remains true. */
    while (*s && isspace((unsigned char)*s)) s++;
    /* Line 1479: Declare the variable(s) used by the following computation and establish their types. */
    size_t n = strlen(s); while (n && isspace((unsigned char)s[n - 1])) s[--n] = 0;
    /* Line 1480: Return this value to the caller and finish the current function. */
    return s;
}
/* Line 1482: Declare this file-local function; its parameters define the inputs it receives. */
static char *unquote(char *s) {
    /* Line 1483: Declare the variable(s) used by the following computation and establish their types. */
    size_t n = strlen(s);
    /* Line 1484: Check this condition before executing the associated branch: n >= 2 && (s[0] == '"' || s[0] == '\'') && s[n - 1] == s[0]. */
    if (n >= 2 && (s[0] == '"' || s[0] == '\'') && s[n - 1] == s[0]) { s[n - 1] = 0; return s + 1; }
    /* Line 1485: Return this value to the caller and finish the current function. */
    return s;
}
/* Line 1487: Declare this file-local function; its parameters define the inputs it receives. */
static void tui_help(void) {
    /* Line 1488: Format and write diagnostic or user-facing text. */
    printf("  /list-models             list models saved in the database\n"
           /* Line 1489: Perform this operation as part of the current algorithm step. */
           "  /load <id>               load a saved model (decompresses it)\n"
           /* Line 1490: Perform this operation as part of the current algorithm step. */
           "  /save [id] [name]        save the current model, compressed (new id if none given)\n"
           /* Line 1491: Perform this operation as part of the current algorithm step. */
           "  /delete-model <id>       delete a saved model\n"
           /* Line 1492: Perform this operation as part of the current algorithm step. */
           "  /new [layers=4 embd=64 heads=4 seq=64 mixed=on vocab=512 window=32 stride=8 sink=2]  fresh model\n"
           /* Line 1493: Perform this operation as part of the current algorithm step. */
           "  /grow <layers> [copy]    add layers (new ones start as no-ops, or as copies with 'copy')\n"
           /* Line 1494: Perform this operation as part of the current algorithm step. */
           "  /train [file]            training mode; with a file, train on it now ('db' = text stored by /ingest)\n"
           /* Line 1495: Perform this operation as part of the current algorithm step. */
           "  /chat                    chat mode: type text, the model continues it\n"
           /* Line 1496: Perform this operation as part of the current algorithm step. */
           "  /ingest <files>          add text files to the compressed corpus in the database\n"
           /* Line 1497: Perform this operation as part of the current algorithm step. */
           "  /set <steps|lr|batch|temp|len> <value>\n"
           /* Line 1498: Perform this operation as part of the current algorithm step. */
           "  /status   /help   /quit\n");
}
/* Line 1500: Declare this file-local function; its parameters define the inputs it receives. */
static void tui_status(Tui *t) {
    /* Line 1501: Format and write diagnostic or user-facing text. */
    printf("database: %s%s\n", t->dbpath, DB_ON ? "" : " (not available in this build)");
    /* Line 1502: Check this condition before executing the associated branch: !t->have) printf("model: none (use /new or /load <id>)\n". */
    if (!t->have) printf("model: none (use /new or /load <id>)\n");
    /* Line 1503: Handle the alternative branch when the preceding condition was false. */
    else {
        /* Line 1504: Format and write diagnostic or user-facing text. */
        printf("model: %d layers, width %d, %d heads, context %d tokens, activations %s, %.2fM params\n", t->M.c.L, t->M.c.C, t->M.c.NH,
               /* Line 1505: Perform this operation as part of the current algorithm step. */
               t->M.c.T, t->M.mixed ? "mixed" : "gelu", t->M.n / 1e6);
        /* Line 1506: Format and write diagnostic or user-facing text. */
        printf("tokens: vocab %d, %d BPE merges%s\n", t->M.c.V, t->M.tok.nm, (t->M.c.V > 256 && !t->M.tok.nm) ? " (learned from the first text you /train on)" : "");
        /* Line 1507: Check this condition before executing the associated branch: t->M.c.win > 0) printf("attention: sparse, window %d + sink %d + every %d-th token\n", t->M.c.win, t->M.c.sink, t->M.c.stride. */
        if (t->M.c.win > 0) printf("attention: sparse, window %d + sink %d + every %d-th token\n", t->M.c.win, t->M.c.sink, t->M.c.stride);
        /* Line 1508: Handle the alternative branch when the preceding condition was false. */
        else printf("attention: dense\n");
        /* Line 1509: Check this condition before executing the associated branch: t->cur_id > 0) printf("saved as: #%lld '%s'%s\n", t->cur_id, t->cur_name, t->dirty ? " (changed since saving)" : "". */
        if (t->cur_id > 0) printf("saved as: #%lld '%s'%s\n", t->cur_id, t->cur_name, t->dirty ? " (changed since saving)" : "");
        /* Line 1510: Handle the alternative branch when the preceding condition was false. */
        else printf("saved as: not saved yet\n");
    }
    /* Line 1512: Format and write diagnostic or user-facing text. */
    printf("mode: %s\nsettings: steps=%d lr=%g batch=%d temp=%g len=%d\n",
           /* Line 1513: Update `t->mode` using the expression on this line. */
           t->mode == 1 ? "chat" : t->mode == 2 ? "train" : "command", t->steps, t->lr, t->B, t->temp, t->len);
}
/* Line 1515: Perform this operation as part of the current algorithm step. */
static int tui_guard(Tui *t, const char *action) {          /* ok to discard the current model? */
    /* Line 1516: Declare the variable(s) used by the following computation and establish their types. */
    char q[200];
    /* Line 1517: Check this condition before executing the associated branch: !t->have || !t->dirty. */
    if (!t->have || !t->dirty) return 1;
    /* Line 1518: Format and write diagnostic or user-facing text. */
    snprintf(q, sizeof q, "The current model has unsaved changes that %s will discard. Continue?", action);
    /* Line 1519: Return this value to the caller and finish the current function. */
    return confirm(q);
}
/* Line 1521: Declare this file-local function; its parameters define the inputs it receives. */
static void tui_train(Tui *t, char *arg) {
    /* Line 1522: Declare the variable(s) used by the following computation and establish their types. */
    int T = t->M.c.T; arg = unquote(trim(arg));
    /* Line 1523: Check this condition before executing the associated branch: !strcasecmp(arg, "db"). */
    if (!strcasecmp(arg, "db")) {
        /* Line 1524: Check this condition before executing the associated branch: !DB_ON) { db_unavailable(. */
        if (!DB_ON) { db_unavailable(); return; }
        /* Line 1525: Check this condition before executing the associated branch: db_load_text(t->dbpath). */
        if (db_load_text(t->dbpath)) return;
    /* Line 1526: Format and write diagnostic or user-facing text. */
    } else if (try_load_file(arg)) { printf("cannot read '%s' (missing, unreadable or empty)\n", arg); return; }
    /* Line 1527: Check this condition before executing the associated branch: ensure_tokenizer(&t->M). */
    if (ensure_tokenizer(&t->M)) t->dirty = 1;               /* first text for a fresh model: learn its BPE merges */
    /* Line 1528: Perform this operation as part of the current algorithm step. */
    tokenize_data(&t->M.tok);
    /* Line 1529: Check this condition before executing the associated branch: ndata < (size_t)T + 2) { printf("that text is too short: need more than %d tokens, got %zu\n", T + 1, ndata. */
    if (ndata < (size_t)T + 2) { printf("that text is too short: need more than %d tokens, got %zu\n", T + 1, ndata); return; }
    /* Line 1530: Format and write diagnostic or user-facing text. */
    printf("training on %zu tokens for %d steps (Ctrl-C stops early)...\n", ndata, t->steps);
    /* Line 1531: Declare the variable(s) used by the following computation and establish their types. */
    int done = train_steps(&t->M, t->M.c.L, 0, 1, t->steps, t->B, t->accum, t->lr, "train");
    /* Line 1532: Check this condition before executing the associated branch: done > 0. */
    if (done > 0) t->dirty = 1;
    /* Line 1533: Format and write diagnostic or user-facing text. */
    printf("trained %d steps. %s\n", done, t->cur_id > 0 ? "Use /save to update the stored model." : "Use /save to keep this model.");
}

/* returns 1 to quit */
/* Line 1537: Declare this file-local function; its parameters define the inputs it receives. */
static int tui_command(Tui *t, char *line) {
    /* Line 1538: Declare the variable(s) used by the following computation and establish their types. */
    char *cmd = line, *sp = line;
    /* Line 1539: Repeat the following block while this condition remains true. */
    while (*sp && !isspace((unsigned char)*sp)) sp++;
    /* Line 1540: Declare the variable(s) used by the following computation and establish their types. */
    char *args = sp; if (*sp) { *sp = 0; args = trim(sp + 1); }
    /* Line 1541: Run the following loop for each item in the range or sequence specified here. */
    for (char *p = cmd; *p; p++) *p = (char)tolower((unsigned char)*p);     /* commands are case-insensitive */

    /* Line 1543: Check this condition before executing the associated branch: !strcmp(cmd, "/help") || !strcmp(cmd, "/?")) tui_help(. */
    if (!strcmp(cmd, "/help") || !strcmp(cmd, "/?")) tui_help();
    /* Line 1544: Handle the alternative branch when the preceding condition was false. */
    else if (!strcmp(cmd, "/quit") || !strcmp(cmd, "/exit")) { if (tui_guard(t, "quitting")) return 1; printf("cancelled\n"); }
    /* Line 1545: Handle the alternative branch when the preceding condition was false. */
    else if (!strcmp(cmd, "/status")) tui_status(t);
    /* Line 1546: Handle the alternative branch when the preceding condition was false. */
    else if (!strcmp(cmd, "/list-models") || !strcmp(cmd, "/list") || !strcmp(cmd, "/models")) {
        /* Line 1547: Check this condition before executing the associated branch: !DB_ON) db_unavailable(. */
        if (!DB_ON) db_unavailable();
        /* Line 1548: Handle the alternative branch when the preceding condition was false. */
        else if (!mdb_list(t->db)) printf("(no saved models yet: /new, /train something, then /save)\n");
    }
    /* Line 1550: Handle the alternative branch when the preceding condition was false. */
    else if (!strcmp(cmd, "/load")) {
        /* Line 1551: Declare the variable(s) used by the following computation and establish their types. */
        char *end; long long id = strtoll(args, &end, 10);
        /* Line 1552: Check this condition before executing the associated branch: !DB_ON) { db_unavailable(. */
        if (!DB_ON) { db_unavailable(); return 0; }
        /* Line 1553: Check this condition before executing the associated branch: end == args) { printf("usage: /load <id>   (see /list-models)\n". */
        if (end == args) { printf("usage: /load <id>   (see /list-models)\n"); return 0; }
        /* Line 1554: Check this condition before executing the associated branch: !tui_guard(t, "loading another model")) { printf("cancelled\n". */
        if (!tui_guard(t, "loading another model")) { printf("cancelled\n"); return 0; }
        /* Line 1555: Declare the variable(s) used by the following computation and establish their types. */
        Model N; char name[128], err[160];
        /* Line 1556: Check this condition before executing the associated branch: mdb_load(t->db, id, &N, name, sizeof name, err, sizeof err)) { printf("cannot load: %s\n", err. */
        if (mdb_load(t->db, id, &N, name, sizeof name, err, sizeof err)) { printf("cannot load: %s\n", err); return 0; }
        /* Line 1557: Check this condition before executing the associated branch: t->have) model_free(&t->M. */
        if (t->have) model_free(&t->M);
        /* Line 1558: Format and write diagnostic or user-facing text. */
        t->M = N; t->have = 1; t->dirty = 0; t->cur_id = id; snprintf(t->cur_name, sizeof t->cur_name, "%s", name);
        /* Line 1559: Format and write diagnostic or user-facing text. */
        printf("loaded #%lld '%s': %d layers, width %d, context %d, activations %s\n", id, name, N.c.L, N.c.C, N.c.T, N.mixed ? "mixed" : "gelu");
    }
    /* Line 1561: Handle the alternative branch when the preceding condition was false. */
    else if (!strcmp(cmd, "/save")) {
        /* Line 1562: Check this condition before executing the associated branch: !DB_ON) { db_unavailable(. */
        if (!DB_ON) { db_unavailable(); return 0; }
        /* Line 1563: Check this condition before executing the associated branch: !t->have) { printf("no model to save: /new or /load first\n". */
        if (!t->have) { printf("no model to save: /new or /load first\n"); return 0; }
        /* Line 1564: Declare the variable(s) used by the following computation and establish their types. */
        char *end; long long id = strtoll(args, &end, 10); char *name = args;
        /* Line 1565: Check this condition before executing the associated branch: end == args) id = 0; else name = trim(end. */
        if (end == args) id = 0; else name = trim(end);
        /* Line 1566: Check this condition before executing the associated branch: id < 0) { printf("ids start at 1\n". */
        if (id < 0) { printf("ids start at 1\n"); return 0; }
        /* Line 1567: Check this condition before executing the associated branch: id == 0) id = t->cur_id > 0 ? t->cur_id : mdb_next_id(t->db. */
        if (id == 0) id = t->cur_id > 0 ? t->cur_id : mdb_next_id(t->db);
        /* Line 1568: Declare the variable(s) used by the following computation and establish their types. */
        char old[128];
        /* Line 1569: Check this condition before executing the associated branch: id != t->cur_id && mdb_name(t->db, id, old, sizeof old). */
        if (id != t->cur_id && mdb_name(t->db, id, old, sizeof old)) {
            /* Line 1570: Format and write diagnostic or user-facing text. */
            char q[220]; snprintf(q, sizeof q, "Model #%lld '%s' already exists. Overwrite it?", id, old);
            /* Line 1571: Check this condition before executing the associated branch: !confirm(q)) { printf("cancelled\n". */
            if (!confirm(q)) { printf("cancelled\n"); return 0; }
        }
        /* Line 1573: Declare the variable(s) used by the following computation and establish their types. */
        const char *use_name = name;                           /* empty = keep the existing name, or "model-<id>" */
        /* Line 1574: Check this condition before executing the associated branch: !*use_name && id == t->cur_id. */
        if (!*use_name && id == t->cur_id) use_name = t->cur_name;
        /* Line 1575: Declare the variable(s) used by the following computation and establish their types. */
        char final_name[128];
        /* Line 1576: Check this condition before executing the associated branch: !mdb_save(t->db, id, use_name, &t->M, final_name, sizeof final_name). */
        if (!mdb_save(t->db, id, use_name, &t->M, final_name, sizeof final_name)) {
            /* Line 1577: Format and write diagnostic or user-facing text. */
            t->cur_id = id; snprintf(t->cur_name, sizeof t->cur_name, "%s", final_name); t->dirty = 0;
        }
    }
    /* Line 1580: Handle the alternative branch when the preceding condition was false. */
    else if (!strcmp(cmd, "/delete-model") || !strcmp(cmd, "/delete")) {
        /* Line 1581: Declare the variable(s) used by the following computation and establish their types. */
        char *end; long long id = strtoll(args, &end, 10); char nm[128];
        /* Line 1582: Check this condition before executing the associated branch: !DB_ON) { db_unavailable(. */
        if (!DB_ON) { db_unavailable(); return 0; }
        /* Line 1583: Check this condition before executing the associated branch: end == args) { printf("usage: /delete-model <id>   (see /list-models)\n". */
        if (end == args) { printf("usage: /delete-model <id>   (see /list-models)\n"); return 0; }
        /* Line 1584: Check this condition before executing the associated branch: !mdb_name(t->db, id, nm, sizeof nm)) { printf("no model with id %lld\n", id. */
        if (!mdb_name(t->db, id, nm, sizeof nm)) { printf("no model with id %lld\n", id); return 0; }
        /* Line 1585: Format and write diagnostic or user-facing text. */
        char q[200]; snprintf(q, sizeof q, "Permanently delete model #%lld '%s'?", id, nm);
        /* Line 1586: Check this condition before executing the associated branch: !confirm(q)) { printf("cancelled\n". */
        if (!confirm(q)) { printf("cancelled\n"); return 0; }
        /* Line 1587: Format and write diagnostic or user-facing text. */
        mdb_delete(t->db, id); printf("deleted #%lld '%s'\n", id, nm);
        /* Line 1588: Check this condition before executing the associated branch: id == t->cur_id && t->have) { t->cur_id = 0; t->dirty = 1; printf("(the copy in memory is kept, but it is no longer saved)\n". */
        if (id == t->cur_id && t->have) { t->cur_id = 0; t->dirty = 1; printf("(the copy in memory is kept, but it is no longer saved)\n"); }
    }
    /* Line 1590: Handle the alternative branch when the preceding condition was false. */
    else if (!strcmp(cmd, "/new")) {
        /* Line 1591: Declare the variable(s) used by the following computation and establish their types. */
        int layers = 4, embd = 64, heads = 4, seq = 64, mixed = 0, bad = 0, vocab = 512, win = 32, stride = 8, sink = 2;
        /* Line 1592: Run the following loop for each item in the range or sequence specified here. */
        for (char *tok = strtok(args, " \t"); tok; tok = strtok(NULL, " \t")) {
            /* Line 1593: Declare the variable(s) used by the following computation and establish their types. */
            char *eq = strchr(tok, '='); if (!eq) { bad = 1; break; }
            *eq = 0; int v = atoi(eq + 1);
            /* Line 1595: Check this condition before executing the associated branch: !strcmp(tok, "layers")) layers = v; else if (!strcmp(tok, "embd"). */
            if (!strcmp(tok, "layers")) layers = v; else if (!strcmp(tok, "embd")) embd = v;
            /* Line 1596: Handle the alternative branch when the preceding condition was false. */
            else if (!strcmp(tok, "heads")) heads = v; else if (!strcmp(tok, "seq")) seq = v;
            /* Line 1597: Handle the alternative branch when the preceding condition was false. */
            else if (!strcmp(tok, "vocab")) vocab = v; else if (!strcmp(tok, "window")) win = v;
            /* Line 1598: Handle the alternative branch when the preceding condition was false. */
            else if (!strcmp(tok, "stride")) stride = v; else if (!strcmp(tok, "sink")) sink = v;
            /* Line 1599: Handle the alternative branch when the preceding condition was false. */
            else if (!strcmp(tok, "mixed")) mixed = !strcmp(eq + 1, "on") || !strcmp(eq + 1, "yes") || v == 1;
            /* Line 1600: Handle the alternative branch when the preceding condition was false. */
            else { bad = 1; break; }
        }
        /* Line 1602: Check this condition before executing the associated branch: bad || layers < 1 || layers > MAXL || heads < 1 || embd < 8 || embd % heads || (embd / heads. */
        if (bad || layers < 1 || layers > MAXL || heads < 1 || embd < 8 || embd % heads || (embd / heads) % 2 || seq < 2 || seq > MAXT ||
            /* Line 1603: Perform this operation as part of the current algorithm step. */
            vocab < 256 || vocab > MAXV || win < 0 || stride < 0 || sink < 0) {
            /* Line 1604: Format and write diagnostic or user-facing text. */
            printf("usage: /new [layers=4 embd=64 heads=4 seq=64 mixed=on vocab=512 window=32 stride=8 sink=2]\n"
                   /* Line 1605: Perform this operation as part of the current algorithm step. */
                   "  embd must divide by heads and embd/heads must be even (RoPE); layers <= %d, seq <= %d, vocab 256..%d;\n"
                   /* Line 1606: Perform this operation as part of the current algorithm step. */
                   "  window=0 gives dense attention; vocab=256 means plain bytes\n", MAXL, MAXT, MAXV);
            /* Line 1607: Return this value to the caller and finish the current function. */
            return 0; }
        /* Line 1608: Check this condition before executing the associated branch: (double)layers * 12.0 * embd * embd + (double)vocab * embd > 5e7) { printf("that model is too large for this program (limit about 50M parameters)\n". */
        if ((double)layers * 12.0 * embd * embd + (double)vocab * embd > 5e7) { printf("that model is too large for this program (limit about 50M parameters)\n"); return 0; }
        /* Line 1609: Check this condition before executing the associated branch: !tui_guard(t, "creating a new model")) { printf("cancelled\n". */
        if (!tui_guard(t, "creating a new model")) { printf("cancelled\n"); return 0; }
        /* Line 1610: Release previously allocated memory so it is not leaked. */
        Config c = { vocab, seq, embd, heads, layers, win, stride, sink }; if (t->have) model_free(&t->M);
        /* Line 1611: Perform this operation as part of the current algorithm step. */
        model_init(&t->M, &c, 0.02); set_act_mode(&t->M, mixed);
        /* Line 1612: Update `t->have` using the expression on this line. */
        t->have = 1; t->dirty = 1; t->cur_id = 0; t->cur_name[0] = 0;
        /* Line 1613: Format and write diagnostic or user-facing text. */
        printf("new model: %d layers, width %d, %d heads, context %d tokens, vocab %d, %s attention, activations %s, %.2fM params.\n",
               /* Line 1614: Perform this operation as part of the current algorithm step. */
               layers, embd, heads, seq, vocab, win > 0 ? "sparse" : "dense", mixed ? "mixed" : "gelu", t->M.n / 1e6);
        /* Line 1615: Check this condition before executing the associated branch: vocab > 256) printf("BPE merges are learned from the first text you /train on. /train it, then /save.\n". */
        if (vocab > 256) printf("BPE merges are learned from the first text you /train on. /train it, then /save.\n");
        /* Line 1616: Handle the alternative branch when the preceding condition was false. */
        else printf("/train it, then /save.\n");
    }
    /* Line 1618: Handle the alternative branch when the preceding condition was false. */
    else if (!strcmp(cmd, "/grow")) {
        /* Line 1619: Check this condition before executing the associated branch: !t->have) { printf("no model: /new or /load first\n". */
        if (!t->have) { printf("no model: /new or /load first\n"); return 0; }
        /* Line 1620: Declare the variable(s) used by the following computation and establish their types. */
        int copy = strstr(args, "copy") != NULL, n = atoi(args), old = t->M.c.L;
        /* Line 1621: Check this condition before executing the associated branch: n <= old || n > MAXL) { printf("usage: /grow <layers> [copy]   (more than the current %d, at most %d)\n", old, MAXL. */
        if (n <= old || n > MAXL) { printf("usage: /grow <layers> [copy]   (more than the current %d, at most %d)\n", old, MAXL); return 0; }
        /* Line 1622: Perform this operation as part of the current algorithm step. */
        model_resize(&t->M, n); if (copy) grow_copy(&t->M, old, n);
        /* Line 1623: Format and write diagnostic or user-facing text. */
        t->dirty = 1; printf("grew from %d to %d layers (%s). /train to teach the new layers.\n", old, n, copy ? "copies of existing layers" : "new layers start as no-ops");
    }
    /* Line 1625: Handle the alternative branch when the preceding condition was false. */
    else if (!strcmp(cmd, "/train")) {
        /* Line 1626: Check this condition before executing the associated branch: !t->have) { printf("no model: /new or /load first\n". */
        if (!t->have) { printf("no model: /new or /load first\n"); return 0; }
        /* Line 1627: Update `t->mode` using the expression on this line. */
        t->mode = 2;
        /* Line 1628: Check this condition before executing the associated branch: *args) tui_train(t, args. */
        if (*args) tui_train(t, args);
        /* Line 1629: Handle the alternative branch when the preceding condition was false. */
        else printf("training mode: type a file path to train on it ('db' for stored text), /chat to talk, /set steps N to change length.\n");
    }
    /* Line 1631: Handle the alternative branch when the preceding condition was false. */
    else if (!strcmp(cmd, "/chat")) {
        /* Line 1632: Check this condition before executing the associated branch: !t->have) { printf("no model: /new or /load first\n". */
        if (!t->have) { printf("no model: /new or /load first\n"); return 0; }
        /* Line 1633: Format and write diagnostic or user-facing text. */
        t->mode = 1; printf("chat mode: type some text and the model continues it. /train to switch back.\n");
    }
    /* Line 1635: Handle the alternative branch when the preceding condition was false. */
    else if (!strcmp(cmd, "/ingest")) {
        /* Line 1636: Check this condition before executing the associated branch: !DB_ON) { db_unavailable(. */
        if (!DB_ON) { db_unavailable(); return 0; }
        /* Line 1637: Declare the variable(s) used by the following computation and establish their types. */
        char *files[64]; int nf = 0;
        /* Line 1638: Run the following loop for each item in the range or sequence specified here. */
        for (char *tok = strtok(args, " \t"); tok && nf < 64; tok = strtok(NULL, " \t")) files[nf++] = unquote(tok);
        /* Line 1639: Check this condition before executing the associated branch: !nf) { printf("usage: /ingest <file> [file...]\n". */
        if (!nf) { printf("usage: /ingest <file> [file...]\n"); return 0; }
        /* Line 1640: Perform this operation as part of the current algorithm step. */
        db_ingest(t->dbpath, files, nf, 10);
    }
    /* Line 1642: Handle the alternative branch when the preceding condition was false. */
    else if (!strcmp(cmd, "/set")) {
        /* Line 1643: Declare the variable(s) used by the following computation and establish their types. */
        char key[32] = ""; double v = 0;
        /* Line 1644: Check this condition before executing the associated branch: sscanf(args, "%31s %lf", key, &v) != 2) { printf("usage: /set <steps|lr|batch|temp|len> <value>\n". */
        if (sscanf(args, "%31s %lf", key, &v) != 2) { printf("usage: /set <steps|lr|batch|temp|len> <value>\n"); return 0; }
        /* Line 1645: Check this condition before executing the associated branch: !strcmp(key, "steps") && v >= 1) t->steps = (int. */
        if (!strcmp(key, "steps") && v >= 1) t->steps = (int)v;
        /* Line 1646: Handle the alternative branch when the preceding condition was false. */
        else if (!strcmp(key, "lr") && v > 0) t->lr = v;
        /* Line 1647: Handle the alternative branch when the preceding condition was false. */
        else if (!strcmp(key, "batch") && v >= 1 && v <= 256) t->B = (int)v;
        /* Line 1648: Handle the alternative branch when the preceding condition was false. */
        else if (!strcmp(key, "temp") && v > 0) t->temp = v;
        /* Line 1649: Handle the alternative branch when the preceding condition was false. */
        else if (!strcmp(key, "len") && v >= 1 && v <= 5000) t->len = (int)v;
        /* Line 1650: Handle the alternative branch when the preceding condition was false. */
        else { printf("cannot set '%s' to %g\n", key, v); return 0; }
        /* Line 1651: Format and write diagnostic or user-facing text. */
        printf("%s = %g\n", key, v);
    }
    /* Line 1653: Handle the alternative branch when the preceding condition was false. */
    else printf("unknown command %s (try /help)\n", cmd);
    /* Line 1654: Return this value to the caller and finish the current function. */
    return 0;
}

/* Line 1657: Declare this file-local function; its parameters define the inputs it receives. */
static int tui(const char *dbpath, int B, int accum, double lr, double temp, int len) {
    /* Line 1658: Initialize a memory region with the specified byte value. */
    Tui t; memset(&t, 0, sizeof t);
    /* Line 1659: Update `t.dbpath` using the expression on this line. */
    t.dbpath = dbpath; t.steps = 300; t.B = B; t.accum = accum; t.lr = lr; t.temp = temp; t.len = len;
    /* Line 1660: Check this condition before executing the associated branch: DB_ON) t.db = db_open(dbpath. */
    if (DB_ON) t.db = db_open(dbpath);
    /* Line 1661: Perform this operation as part of the current algorithm step. */
    signal(SIGINT, on_sigint);
    /* Line 1662: Format and write diagnostic or user-facing text. */
    printf("stacked_gpt text UI. Models are stored compressed in %s. Type /help for commands.\n", dbpath);
    /* Line 1663: Check this condition before executing the associated branch: !DB_ON) printf("(built without database support: /save, /load etc. are unavailable)\n". */
    if (!DB_ON) printf("(built without database support: /save, /load etc. are unavailable)\n");
    /* Line 1664: Declare the variable(s) used by the following computation and establish their types. */
    char line[4096], tag[200];
    /* Line 1665: Run the following loop for each item in the range or sequence specified here. */
    for (;;) {
        /* Line 1666: Check this condition before executing the associated branch: !t.have) snprintf(tag, sizeof tag, "no model". */
        if (!t.have) snprintf(tag, sizeof tag, "no model");
        /* Line 1667: Handle the alternative branch when the preceding condition was false. */
        else if (t.cur_id > 0) snprintf(tag, sizeof tag, "#%lld %.40s%s", t.cur_id, t.cur_name, t.dirty ? "*" : "");
        /* Line 1668: Handle the alternative branch when the preceding condition was false. */
        else snprintf(tag, sizeof tag, "unsaved*");
        /* Line 1669: Format and write diagnostic or user-facing text. */
        printf("[%s | %s] > ", t.mode == 1 ? "chat" : t.mode == 2 ? "train" : "cmd", tag); fflush(stdout);
        /* Line 1670: Check this condition before executing the associated branch: !fgets(line, sizeof line, stdin)) { printf("\n". */
        if (!fgets(line, sizeof line, stdin)) { printf("\n"); break; }
        /* Line 1671: Declare the variable(s) used by the following computation and establish their types. */
        char *in = trim(line); if (!*in) continue;
        /* Line 1672: Check this condition before executing the associated branch: in[0] == '/') { if (tui_command(&t, in). */
        if (in[0] == '/') { if (tui_command(&t, in)) break; }
        /* Line 1673: Handle the alternative branch when the preceding condition was false. */
        else if (t.mode == 1) generate(&t.M, in, t.len, t.temp, 0);
        /* Line 1674: Handle the alternative branch when the preceding condition was false. */
        else if (t.mode == 2) tui_train(&t, in);
        /* Line 1675: Handle the alternative branch when the preceding condition was false. */
        else printf("Type a command (try /help). Use /chat to talk to the model or /train to teach it.\n");
    }
    /* Line 1677: Check this condition before executing the associated branch: t.have) model_free(&t.M. */
    if (t.have) model_free(&t.M);
    /* Line 1678: Return this value to the caller and finish the current function. */
    return 0;
}

/* ------------------------------------------------------------------ main */
/* Line 1682: Declare this file-local function; its parameters define the inputs it receives. */
static int parse_list(const char *s, int *out) {
    /* Line 1683: Declare the variable(s) used by the following computation and establish their types. */
    int n = 0; char buf[256]; strncpy(buf, s, 255); buf[255] = 0;
    /* Line 1684: Run the following loop for each item in the range or sequence specified here. */
    for (char *t = strtok(buf, ","); t; t = strtok(NULL, ",")) out[n++] = atoi(t);
    /* Line 1685: Return this value to the caller and finish the current function. */
    return n;
}

/* Line 1688: Declare the variable(s) used by the following computation and establish their types. */
int main(int argc, char **argv) {
    /* Line 1689: Declare the variable(s) used by the following computation and establish their types. */
    const char *datafile = NULL, *stages_s = NULL, *steps_s = NULL, *savefile = NULL, *loadfile = NULL;
    /* Line 1690: Allocate or resize memory for the data structure described by this assignment. */
    const char *dbpath = NULL, *exportfile = NULL; char **ingest = malloc(sizeof(char *) * (size_t)argc); int nif = 0;
    /* Line 1691: Declare the variable(s) used by the following computation and establish their types. */
    int copy = 0, freeze = 0, chat = 0, genlen = 200, B = 8, T = 64, C = 64, NH = 4, accum = 1;
    /* Line 1692: Declare the variable(s) used by the following computation and establish their types. */
    int mixed = 0, do_analyze = 0, eval_seqs = 4, use_db = 0, db_stats_flag = 0, zlevel = 10, tui_flag = 0;
    /* Line 1693: Declare the variable(s) used by the following computation and establish their types. */
    int vocab = 512, win = 32, stride = 8, sink = 2, attn_given = 0;
    /* Line 1694: Declare the variable(s) used by the following computation and establish their types. */
    double lr = 3e-3, temp = 0.8;
    /* Line 1695: Run the following loop for each item in the range or sequence specified here. */
    for (int i = 1; i < argc; i++) {
        /* Line 1696: Declare the variable(s) used by the following computation and establish their types. */
        const char *k = argv[i]; int more = i + 1 < argc;
        /* Line 1697: Check this condition before executing the associated branch: !strcmp(k, "--selftest")) return selftest(. */
        if (!strcmp(k, "--selftest")) return selftest();
        /* Line 1698: Handle the alternative branch when the preceding condition was false. */
        else if (!strcmp(k, "--freeze-old")) freeze = 1;
        /* Line 1699: Handle the alternative branch when the preceding condition was false. */
        else if (!strcmp(k, "--chat")) chat = 1;
        /* Line 1700: Handle the alternative branch when the preceding condition was false. */
        else if (!strcmp(k, "--tui")) tui_flag = 1;
        /* Line 1701: Handle the alternative branch when the preceding condition was false. */
        else if (!strcmp(k, "--mixed-act")) mixed = 1;
        /* Line 1702: Handle the alternative branch when the preceding condition was false. */
        else if (!strcmp(k, "--analyze")) do_analyze = 1;
        /* Line 1703: Handle the alternative branch when the preceding condition was false. */
        else if (!strcmp(k, "--use-db")) use_db = 1;
        /* Line 1704: Handle the alternative branch when the preceding condition was false. */
        else if (!strcmp(k, "--db-stats")) db_stats_flag = 1;
        /* Line 1705: Handle the alternative branch when the preceding condition was false. */
        else if (!strcmp(k, "--dense")) { win = 0; attn_given = 1; }
        /* Line 1706: Handle the alternative branch when the preceding condition was false. */
        else if (!strcmp(k, "--ingest")) { while (i + 1 < argc && strncmp(argv[i + 1], "--", 2)) ingest[nif++] = argv[++i]; }
        /* Line 1707: Handle the alternative branch when the preceding condition was false. */
        else if (more && !strcmp(k, "--db")) dbpath = argv[++i];
        /* Line 1708: Handle the alternative branch when the preceding condition was false. */
        else if (more && !strcmp(k, "--db-export")) exportfile = argv[++i];
        /* Line 1709: Handle the alternative branch when the preceding condition was false. */
        else if (more && !strcmp(k, "--zstd-level")) zlevel = atoi(argv[++i]);
        /* Line 1710: Handle the alternative branch when the preceding condition was false. */
        else if (more && !strcmp(k, "--eval-seqs")) eval_seqs = atoi(argv[++i]);
        /* Line 1711: Handle the alternative branch when the preceding condition was false. */
        else if (more && !strcmp(k, "--init")) copy = !strcmp(argv[++i], "copy");
        /* Line 1712: Handle the alternative branch when the preceding condition was false. */
        else if (more && !strcmp(k, "--data")) datafile = argv[++i];
        /* Line 1713: Handle the alternative branch when the preceding condition was false. */
        else if (more && !strcmp(k, "--save")) savefile = argv[++i];
        /* Line 1714: Handle the alternative branch when the preceding condition was false. */
        else if (more && !strcmp(k, "--load")) loadfile = argv[++i];
        /* Line 1715: Handle the alternative branch when the preceding condition was false. */
        else if (more && !strcmp(k, "--stages")) stages_s = argv[++i];
        /* Line 1716: Handle the alternative branch when the preceding condition was false. */
        else if (more && !strcmp(k, "--steps")) steps_s = argv[++i];
        /* Line 1717: Handle the alternative branch when the preceding condition was false. */
        else if (more && !strcmp(k, "--batch")) B = atoi(argv[++i]);
        /* Line 1718: Handle the alternative branch when the preceding condition was false. */
        else if (more && !strcmp(k, "--seq")) T = atoi(argv[++i]);
        /* Line 1719: Handle the alternative branch when the preceding condition was false. */
        else if (more && !strcmp(k, "--embd")) C = atoi(argv[++i]);
        /* Line 1720: Handle the alternative branch when the preceding condition was false. */
        else if (more && !strcmp(k, "--heads")) NH = atoi(argv[++i]);
        /* Line 1721: Handle the alternative branch when the preceding condition was false. */
        else if (more && !strcmp(k, "--vocab")) vocab = atoi(argv[++i]);
        /* Line 1722: Handle the alternative branch when the preceding condition was false. */
        else if (more && !strcmp(k, "--window")) { win = atoi(argv[++i]); attn_given = 1; }
        /* Line 1723: Handle the alternative branch when the preceding condition was false. */
        else if (more && !strcmp(k, "--stride")) { stride = atoi(argv[++i]); attn_given = 1; }
        /* Line 1724: Handle the alternative branch when the preceding condition was false. */
        else if (more && !strcmp(k, "--sink")) { sink = atoi(argv[++i]); attn_given = 1; }
        /* Line 1725: Handle the alternative branch when the preceding condition was false. */
        else if (more && !strcmp(k, "--accum")) accum = atoi(argv[++i]);
        /* Line 1726: Handle the alternative branch when the preceding condition was false. */
        else if (more && !strcmp(k, "--lr")) lr = atof(argv[++i]);
        /* Line 1727: Handle the alternative branch when the preceding condition was false. */
        else if (more && !strcmp(k, "--temp")) temp = atof(argv[++i]);
        /* Line 1728: Handle the alternative branch when the preceding condition was false. */
        else if (more && !strcmp(k, "--len")) genlen = atoi(argv[++i]);
        /* Line 1729: Handle the alternative branch when the preceding condition was false. */
        else { fprintf(stderr, "unknown or incomplete argument: %s\n", k); return 1; }
    }

    /* Line 1732: Check this condition before executing the associated branch: tui_flag) return tui(dbpath ? dbpath : "stacked_gpt.db", B, accum, lr, temp, genlen. */
    if (tui_flag) return tui(dbpath ? dbpath : "stacked_gpt.db", B, accum, lr, temp, genlen);

    /* ---- database commands (act, then exit unless --use-db is also given) ---- */
    /* Line 1735: Check this condition before executing the associated branch: nif || db_stats_flag || exportfile || use_db. */
    if (nif || db_stats_flag || exportfile || use_db) {
        /* Line 1736: Check this condition before executing the associated branch: !dbpath) { fprintf(stderr, "database options need --db FILE\n". */
        if (!dbpath) { fprintf(stderr, "database options need --db FILE\n"); return 1; }
        /* Line 1737: Check this condition before executing the associated branch: zlevel < 1 || zlevel > 22) { fprintf(stderr, "--zstd-level must be 1..22\n". */
        if (zlevel < 1 || zlevel > 22) { fprintf(stderr, "--zstd-level must be 1..22\n"); return 1; }
        /* Line 1738: Check this condition before executing the associated branch: nif) db_ingest(dbpath, ingest, nif, zlevel. */
        if (nif) db_ingest(dbpath, ingest, nif, zlevel);
        /* Line 1739: Check this condition before executing the associated branch: db_stats_flag) db_stats(dbpath. */
        if (db_stats_flag) db_stats(dbpath);
        /* Line 1740: Check this condition before executing the associated branch: exportfile) db_export(dbpath, exportfile. */
        if (exportfile) db_export(dbpath, exportfile);
        /* Line 1741: Check this condition before executing the associated branch: !use_db. */
        if (!use_db) return 0;
    }

    /* Line 1744: Declare the variable(s) used by the following computation and establish their types. */
    Model M; int stages[MAXL], steps[MAXL], ns = 0, prev = 0, do_train = 1;
    /* Line 1745: Check this condition before executing the associated branch: loadfile. */
    if (loadfile) {
        /* Line 1746: Perform this operation as part of the current algorithm step. */
        load_model(&M, loadfile); prev = M.c.L; T = M.c.T;
        /* Line 1747: Format and write diagnostic or user-facing text. */
        printf("loaded %s: %d layers, width %d, context %d, vocab %d\n", loadfile, M.c.L, M.c.C, M.c.T, M.c.V);
        /* Line 1748: Check this condition before executing the associated branch: mixed && !M.mixed) printf("note: this model was trained with plain gelu, so --mixed-act is ignored\n". */
        if (mixed && !M.mixed) printf("note: this model was trained with plain gelu, so --mixed-act is ignored\n");
        /* Line 1749: Check this condition before executing the associated branch: attn_given) printf("note: the attention pattern is part of the model file, so --window/--stride/--sink/--dense are ignored\n". */
        if (attn_given) printf("note: the attention pattern is part of the model file, so --window/--stride/--sink/--dense are ignored\n");
        /* Line 1750: Update `do_train` using the expression on this line. */
        do_train = stages_s || steps_s;                       /* load alone = just chat/sample/analyze */
        /* Line 1751: Check this condition before executing the associated branch: do_train. */
        if (do_train) {
            /* Line 1752: Check this condition before executing the associated branch: !steps_s) { fprintf(stderr, "--stages needs --steps too\n". */
            if (!steps_s) { fprintf(stderr, "--stages needs --steps too\n"); return 1; }
            /* Line 1753: Check this condition before executing the associated branch: !stages_s) { stages[0] = M.c.L; ns = 1; } else ns = parse_list(stages_s, stages. */
            if (!stages_s) { stages[0] = M.c.L; ns = 1; } else ns = parse_list(stages_s, stages);
        }
    } else {
        /* Line 1756: Check this condition before executing the associated branch: !stages_s. */
        if (!stages_s) stages_s = "2,4,8";
        /* Line 1757: Check this condition before executing the associated branch: !steps_s. */
        if (!steps_s) steps_s = "300,300,600";
        /* Line 1758: Update `ns` using the expression on this line. */
        ns = parse_list(stages_s, stages);
        /* Line 1759: Check this condition before executing the associated branch: T < 2 || T > MAXT || C % NH || NH < 1 || (C / NH) % 2. */
        if (T < 2 || T > MAXT || C % NH || NH < 1 || (C / NH) % 2) {
            /* Line 1760: Format and write diagnostic or user-facing text. */
            fprintf(stderr, "bad config (seq 2..%d; embd must be divisible by heads, and embd/heads must be even for RoPE)\n", MAXT); return 1; }
        /* Line 1761: Check this condition before executing the associated branch: vocab < 256 || vocab > MAXV) { fprintf(stderr, "--vocab must be 256..%d (256 = plain bytes)\n", MAXV. */
        if (vocab < 256 || vocab > MAXV) { fprintf(stderr, "--vocab must be 256..%d (256 = plain bytes)\n", MAXV); return 1; }
        /* Line 1762: Check this condition before executing the associated branch: win < 0 || stride < 0 || sink < 0) { fprintf(stderr, "--window, --stride and --sink must not be negative\n". */
        if (win < 0 || stride < 0 || sink < 0) { fprintf(stderr, "--window, --stride and --sink must not be negative\n"); return 1; }
        /* Line 1763: Perform this operation as part of the current algorithm step. */
        ensure_data(datafile, use_db, dbpath);               /* the tokenizer is learned from the text, so load it first */
        /* Line 1764: Initialize a memory region with the specified byte value. */
        Tokenizer tk; memset(&tk, 0, sizeof tk);
        /* Line 1765: Perform this operation as part of the current algorithm step. */
        tok_train(&tk, raw, nraw, vocab - 256, 1);
        /* Line 1766: Declare the variable(s) used by the following computation and establish their types. */
        Config c = { 256 + tk.nm, T, C, NH, stages[ns - 1], win, stride, sink };
        /* Line 1767: Perform this operation as part of the current algorithm step. */
        model_init(&M, &c, 0.02); M.tok = tk; set_act_mode(&M, mixed);
    }
    /* Line 1769: Format and write diagnostic or user-facing text. */
    printf("activations: %s\n", M.mixed ? "mixed per unit (gelu relu2 tanh silu linear sigmoid)" : "gelu");
    /* Line 1770: Check this condition before executing the associated branch: M.c.win > 0) printf("attention: sparse (last %d tokens + first %d + every %d-th back. */
    if (M.c.win > 0) printf("attention: sparse (last %d tokens + first %d + every %d-th back), at most %d of %d keys per query\n",
                            /* Line 1771: Perform this operation as part of the current algorithm step. */
                            M.c.win, M.c.sink, M.c.stride, sparse_km(M.c.T, M.c.win, M.c.stride, M.c.sink), M.c.T);
    /* Line 1772: Handle the alternative branch when the preceding condition was false. */
    else printf("attention: dense (every token sees every earlier token in the context)\n");

    /* Line 1774: Check this condition before executing the associated branch: do_train. */
    if (do_train) {
        /* Line 1775: Declare the variable(s) used by the following computation and establish their types. */
        int nt = parse_list(steps_s, steps);
        /* Line 1776: Check this condition before executing the associated branch: ns != nt || ns < 1) { fprintf(stderr, "--stages and --steps need the same number of entries\n". */
        if (ns != nt || ns < 1) { fprintf(stderr, "--stages and --steps need the same number of entries\n"); return 1; }
        /* Line 1777: Run the following loop for each item in the range or sequence specified here. */
        for (int s = 0; s < ns; s++)
            /* Line 1778: Check this condition before executing the associated branch: stages[s] < (s ? stages[s - 1] : prev) || stages[s] > MAXL. */
            if (stages[s] < (s ? stages[s - 1] : prev) || stages[s] > MAXL) {
                /* Line 1779: Format and write diagnostic or user-facing text. */
                fprintf(stderr, "stages must not shrink the model (it has %d layers) and be <= %d\n", prev, MAXL); return 1; }
        /* Line 1780: Check this condition before executing the associated branch: stages[ns - 1] > M.c.L) { model_resize(&M, stages[ns - 1]); printf("grew model to %d layers\n", M.c.L. */
        if (stages[ns - 1] > M.c.L) { model_resize(&M, stages[ns - 1]); printf("grew model to %d layers\n", M.c.L); }
        /* Line 1781: Perform this operation as part of the current algorithm step. */
        ensure_data(datafile, use_db, dbpath);
        /* Line 1782: Perform this operation as part of the current algorithm step. */
        ensure_tokenizer(&M);                                 /* only acts on a loaded model that never saw text */
        /* Line 1783: Perform this operation as part of the current algorithm step. */
        tokenize_data(&M.tok);
        /* Line 1784: Check this condition before executing the associated branch: ndata < (size_t)T + 2) { fprintf(stderr, "training text is too short (need more than %d tokens, got %zu)\n", T + 1, ndata. */
        if (ndata < (size_t)T + 2) { fprintf(stderr, "training text is too short (need more than %d tokens, got %zu)\n", T + 1, ndata); return 1; }
        /* Line 1785: Declare the variable(s) used by the following computation and establish their types. */
        const Config *c = &M.c;
        /* Line 1786: Format and write diagnostic or user-facing text. */
        printf("model: %d layers max, width %d, vocab %d, %.2fM params, %zu tokens of data\n", c->L, c->C, c->V, M.n / 1e6, ndata);
        /* Line 1787: Run the following loop for each item in the range or sequence specified here. */
        for (int s = 0; s < ns; s++) {
            /* Line 1788: Declare the variable(s) used by the following computation and establish their types. */
            int depth = stages[s], grows = depth > prev;
            /* Line 1789: Declare the variable(s) used by the following computation and establish their types. */
            int ft = (freeze && prev && grows) ? prev : 0;
            /* Line 1790: Check this condition before executing the associated branch: grows && prev && copy) grow_copy(&M, prev, depth. */
            if (grows && prev && copy) grow_copy(&M, prev, depth);
            /* Line 1791: Format and write diagnostic or user-facing text. */
            char label[32]; snprintf(label, sizeof label, "stage %d", s + 1);
            /* Line 1792: Perform this operation as part of the current algorithm step. */
            train_steps(&M, depth, ft, ft == 0, steps[s], B, accum, lr, label);
            /* Line 1793: Update `prev` using the expression on this line. */
            prev = depth;
        }
    }
    /* Line 1796: Check this condition before executing the associated branch: savefile) save_model(&M, savefile. */
    if (savefile) save_model(&M, savefile);
    /* Line 1797: Check this condition before executing the associated branch: do_analyze. */
    if (do_analyze) {
        /* Line 1798: Perform this operation as part of the current algorithm step. */
        ensure_data(datafile, use_db, dbpath);
        /* Line 1799: Perform this operation as part of the current algorithm step. */
        ensure_tokenizer(&M);
        /* Line 1800: Check this condition before executing the associated branch: !ndata) tokenize_data(&M.tok. */
        if (!ndata) tokenize_data(&M.tok);
        /* Line 1801: Check this condition before executing the associated branch: ndata < (size_t)M.c.T + 2) { fprintf(stderr, "need more text to analyze (pass the same --data you trained on)\n". */
        if (ndata < (size_t)M.c.T + 2) { fprintf(stderr, "need more text to analyze (pass the same --data you trained on)\n"); return 1; }
        /* Line 1802: Perform this operation as part of the current algorithm step. */
        analyze(&M, eval_seqs);
    }
    /* Line 1804: Check this condition before executing the associated branch: chat) chat_loop(&M, temp, genlen. */
    if (chat) chat_loop(&M, temp, genlen);
    /* Line 1805: Handle the alternative branch when the preceding condition was false. */
    else if (!do_analyze) { printf("sample: "); generate(&M, "the ", genlen, temp, 1); }
    /* Line 1806: Return this value to the caller and finish the current function. */
    return 0;
}
