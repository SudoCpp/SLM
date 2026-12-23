/*
 * tokenizer.c - Byte-level BPE tokenizer: train merges, encode text into token ids.
 * (part of the stacked GPT program; shared declarations are in sgpt.h)
 *
 * ======================================================================
 *  BYTE-PAIR ENCODING (BPE), step by step
 * ======================================================================
 *
 * WHY TOKENS INSTEAD OF BYTES?
 *   A transformer sees a sequence of T symbols and its attention cost grows
 *   like T^2. If every byte were a symbol, a context of T = 128 would cover
 *   only ~128 characters. Common words ("the", " and") are always the same
 *   few bytes, so we can give them ONE id. The same context then covers
 *   ~3-4x more text, and the model does not have to spend capacity learning
 *   to spell frequent words letter by letter. The price is a bigger
 *   embedding table (V rows instead of 256).
 *
 * BYTE-LEVEL BASE VOCABULARY (ids 0..255)
 *   Token ids 0..255 are the 256 possible byte values. Therefore ANY input,
 *   in any language or even binary, can be encoded: there is no "unknown
 *   token". Merges only add ids on top: merge number m creates id 256+m.
 *   Vocabulary size is V = 256 + number_of_merges.
 *
 * PRE-TOKENIZATION (chunks)
 *   Before BPE runs, the text is cut into CHUNKS (see chunk_end): a run of
 *   letters/digits, a run of punctuation, or a run of whitespace. A single
 *   space in front of a word or punctuation run stays attached to it, so
 *   the text "the cat, sat" becomes
 *       "the" " cat" "," " sat"
 *   This "leading space" convention (as in GPT-2) means " cat" (a word that
 *   starts after a space) and "cat" (mid-line or start of text) get
 *   different tokens, and the space is never a separate token before a word.
 *   Merges NEVER cross chunk borders: pairs are counted and merged only
 *   inside a chunk. Reasons: (1) tokens stay word-like, we never learn junk
 *   such as "e t" from "the time"; (2) a chunk is short (at most MAXCHUNK
 *   bytes), so encoding it is cheap; (3) identical chunks can be counted
 *   once, which is what makes training fast (see Complexity).
 *
 * LEARNING LOOP (tok_train)
 *   1. Split the training text into chunks and count how often each
 *      DISTINCT chunk occurs. Each distinct chunk is a "word" = a list of
 *      symbols, initially its bytes.
 *   2. Count every adjacent symbol pair (a,b) over all words, each pair
 *      weighted by the count of the word it appears in.
 *   3. Pick the pair with the highest count. Ties go to the numerically
 *      smallest pair key (a<<32 | b), so training is deterministic.
 *   4. Record it as merge m (new token 256+m = string(a) + string(b)) and
 *      replace every adjacent (a,b) in every word by the new symbol.
 *   5. Repeat from 2 until max_merges is reached, or until the best pair
 *      occurs fewer than 2 times (merging a pair seen once only memorizes
 *      the training text and saves nothing).
 *
 * WORKED EXAMPLE: text "low lower lowest". The first word has no leading space,
 *   so the chunks are "low", "_lower", "_lowest".
 *   Each occurs once. Start (bytes shown as characters, "_" is the space):
 *       l o w      _ l o w e r      _ l o w e s t
 *   Pair counts: (l,o)=3 (o,w)=3 (w,e)=2 (e,r)=1 (_,l)=2 (e,s)=1 ...
 *   (l,o) and (o,w) tie at 3; the smaller key wins, say (l,o):
 *       merge 0: l+o -> "lo"   (id 256)
 *       lo w     _ lo w e r    _ lo w e s t
 *   Now (lo,w)=3 is the best:
 *       merge 1: lo+w -> "low" (id 257)
 *       low      _ low e r     _ low e s t
 *   Then (_,low)=2 -> merge 2 "_low" (id 258), then (_low,e)=2 -> merge 3
 *   "_lowe" (id 259). Afterwards every remaining pair has count 1, so
 *   training stops. The word "low" is now a single token, " lowest" is
 *   "_lowe" "s" "t".
 *
 * WHY A LOWER MERGE INDEX = HIGHER PRIORITY
 *   Merges are learned in order of decreasing frequency (at the time they
 *   were picked), and later merges may build on the products of earlier
 *   ones (id 258 uses id 257). So the merge list is also a dependency
 *   order: merge m only uses ids < 256+m. tok_finalize checks this. When
 *   encoding we must apply merges in the same order they were learned,
 *   otherwise we would get different tokens than during training.
 *
 * ENCODING (tok_encode)
 *   For each chunk: start from its bytes; repeatedly find, among all
 *   adjacent pairs, the one with the LOWEST merge rank, and merge it (leftmost
 *   first on a tie of equal pairs); stop when no adjacent pair is a known
 *   merge. This replays the training merges in rank order. The rank lookup
 *   (a,b) -> m must be fast, so we use a hash table.
 *
 * THE HASH TABLE (hk / hv)
 *   Open addressing with linear probing: capacity hcap is a power of two
 *   (so "& (hcap-1)" is a cheap modulo) and at least 2*nm+2, i.e. load
 *   factor <= 0.5. hk[s] holds the 64-bit key (a<<32 | b), hv[s] holds the
 *   rank m. An empty slot has hk = all ones (~0), which can never be a real
 *   key because ids are small. To look up we start at hash(key) and step
 *   to the next slot until we find the key (hit) or an empty slot (miss).
 *   If a pair appears twice in the merge list (cannot happen when training,
 *   but a file could contain it) the first, lowest rank, wins.
 *
 * COMPLEXITY
 *   Training works on DISTINCT chunks with counts, not on the raw text.
 *   Natural text has maybe 10^4..10^5 distinct chunks even in megabytes,
 *   so each merge round costs O(total symbols in the distinct words),
 *   independent of the text length. Total cost: O(max_merges * symbols).
 *   Training reads at most BPE_SAMPLE bytes. Encoding costs about
 *   O(len^2) per chunk in the worst case (len <= MAXCHUNK = 128), but chunks
 *   are typically 3-8 bytes, so it is effectively linear in the text size.
 */
#include "sgpt.h"

/* ------------------------------------------------------------------ BPE tokenizer */

/* Release everything the tokenizer owns and reset it to the empty state
 * (nm = 0, no merges: a pure byte tokenizer). Safe to call on a zeroed struct. */
void tok_free(Tokenizer *t)
{
    if (t->str)
        for (int i = 0; i < 256 + t->nm; i++)
            free(t->str[i]);
    free(t->str);
    free(t->slen);
    free(t->ma);
    free(t->mb);
    free(t->hk);
    free(t->hv);
    memset(t, 0, sizeof *t);
}
/* Pack a pair of token ids into one 64-bit key: a in the high half, b in the low half.
 * Comparing keys as integers orders pairs by (a, b), which gives the tie-break rule. */
static uint64_t pair_key(int a, int b)
{
    return ((uint64_t)(uint32_t)a << 32) | (uint32_t)b;
}
/* Fibonacci hashing: multiply by 2^64/golden ratio to spread the bits, then fold the
 * high half down because the table index is taken from the LOW bits. */
static size_t pair_hash(uint64_t k)
{
    k *= 0x9E3779B97F4A7C15ULL;
    k ^= k >> 32;
    return (size_t)k;
}

/* Build the token strings and the lookup table from ma/mb (the only state that is saved
 * in model files; everything else is derived here). 0 = ok, -1 = merge list is invalid.
 * Validity: merge m may only use ids that already exist, i.e. < 256 + m. */
int tok_finalize(Tokenizer *t)
{
    int n = 256 + t->nm;
    for (int m = 0; m < t->nm; m++)
        if (t->ma[m] < 0 || t->ma[m] >= 256 + m || t->mb[m] < 0 || t->mb[m] >= 256 + m)
            return -1;
    /* byte string of every token: bytes are themselves, merged token = concatenation of its parts */
    t->str = calloc((size_t)n, sizeof *t->str);
    t->slen = calloc((size_t)n, sizeof(int));
    for (int i = 0; i < 256; i++)
    {
        t->str[i] = malloc(1);
        t->str[i][0] = (unsigned char)i;
        t->slen[i] = 1;
    }
    for (int m = 0; m < t->nm; m++)
    {
        int id = 256 + m, a = t->ma[m], b = t->mb[m], la = t->slen[a], lb = t->slen[b];
        t->str[id] = malloc((size_t)la + lb);
        memcpy(t->str[id], t->str[a], la);
        memcpy(t->str[id] + la, t->str[b], lb);
        t->slen[id] = la + lb;
    }
    /* hash table (a,b) -> m, load factor <= 0.5; 0xFF bytes mark every slot as empty */
    t->hcap = 16;
    while (t->hcap < 2 * (size_t)t->nm + 2)
        t->hcap <<= 1;
    t->hk = malloc(t->hcap * sizeof *t->hk);
    t->hv = malloc(t->hcap * sizeof *t->hv);
    memset(t->hk, 0xFF, t->hcap * sizeof *t->hk);
    for (int m = 0; m < t->nm; m++)
    {
        uint64_t key = pair_key(t->ma[m], t->mb[m]);
        size_t mask = t->hcap - 1, s = pair_hash(key) & mask;
        while (t->hk[s] != ~0ULL && t->hk[s] != key)
            s = (s + 1) & mask;
        if (t->hk[s] == ~0ULL)
        {
            t->hk[s] = key;
            t->hv[s] = m;
        } /* keep the first (lowest) rank */
    }
    return 0;
}
/* Merge rank of the pair (a,b), or -1 if that pair is not a merge. Linear probing: walk
 * from the home slot until the key (hit) or an empty slot (miss, key is absent). */
static int tok_rank(const Tokenizer *t, int a, int b)
{
    if (!t->hcap)
        return -1;
    uint64_t key = pair_key(a, b);
    size_t mask = t->hcap - 1, s = pair_hash(key) & mask;
    while (t->hk[s] != ~0ULL)
    {
        if (t->hk[s] == key)
            return t->hv[s];
        s = (s + 1) & mask;
    }
    return -1;
}

/* Pre-tokenizer: split text into chunks of letters/digits, of punctuation, or of whitespace.
 * A single space in front of a word or punctuation run stays attached to it (" the", " (").
 * BPE merges happen inside a chunk only. */

/* Character class of a byte: 2 = whitespace, 0 = word character (letters, digits, and all
 * bytes >= 128 so UTF-8 multi-byte letters stay together), 1 = punctuation / symbols. */
static int cclass(unsigned char c)
{
    if (c == ' ' || c == '\n' || c == '\t' || c == '\r')
        return 2;
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c >= 128)
        return 0;
    return 1;
}
/* End (exclusive) of the chunk that starts at s[i]; always > i, so callers make progress.
 * The chunk is one run of equal character class, optionally preceded by one space. */
static size_t chunk_end(const unsigned char *s, size_t n, size_t i)
{
    size_t j = i;
    if (s[j] == ' ' && j + 1 < n && cclass(s[j + 1]) != 2)
        j++; /* a lone space glues to the next word/punct run */
    if (cclass(s[j]) == 2)
    {
        while (j < n && cclass(s[j]) == 2)
            j++;
        if (j < n && s[j - 1] == ' ' && j - 1 > i)
            j--; /* leave the last space for the next word */
    }
    else
    {
        int cl = cclass(s[j]);
        while (j < n && cclass(s[j]) == cl)
            j++;
    }
    if (j - i > MAXCHUNK)
        j = i + MAXCHUNK; /* cap so encode's fixed buffer suffices */
    return j;
}

/* Readable form of a token for messages: printable ASCII as is, \n, and \xNN for everything else. */
static void tok_show(const Tokenizer *t, int id, char *out, size_t cap)
{
    size_t o = 0;
    out[0] = 0;
    for (int i = 0; i < t->slen[id] && o + 6 < cap; i++)
    {
        unsigned char c = t->str[id][i];
        if (c == '\n')
        {
            out[o++] = '\\';
            out[o++] = 'n';
        }
        else if (c >= 32 && c < 127)
            out[o++] = (char)c;
        else
            o += (size_t)snprintf(out + o, cap - o, "\\x%02x", c);
    }
    out[o] = 0;
}

/* A distinct chunk during training: where its first occurrence is in the text (off), its
 * current length in symbols (len, shrinks as merges are applied), how many times the chunk
 * occurs in the text (cnt) and its current symbols (sym). */
typedef struct
{
    size_t off;
    int len;
    long long cnt;
    int *sym;
} Word;

/* Learn up to max_merges merges from txt (at most BPE_SAMPLE bytes of it) and store them
 * in tk (replacing whatever it held). Works on the DISTINCT chunks with counts, so the cost
 * depends on the number of distinct words, not on the size of the text.
 * With 0 merges the tokenizer is a plain byte tokenizer. */
void tok_train(Tokenizer *tk, const unsigned char *txt, size_t n, int max_merges, int verbose)
{
    tok_free(tk);
    if (n > BPE_SAMPLE)
        n = BPE_SAMPLE;
    if (max_merges <= 0 || n == 0)
    {
        tok_finalize(tk);
        return;
    }
    /* tab = open-addressing hash set of distinct chunks (stores word index + 1, 0 = empty) */
    size_t cap = 1 << 14, nw = 0, wcap = 1024;
    int *tab = calloc(cap, sizeof(int));
    Word *w = malloc(wcap * sizeof *w);
    for (size_t i = 0; i < n;)
    { /* 1. count distinct chunks */
        size_t e = chunk_end(txt, n, i);
        int len = (int)(e - i);
        size_t s = fnv1a(txt + i, (size_t)len) & (cap - 1);
        while (tab[s])
        {
            Word *x = &w[tab[s] - 1];
            if (x->len == len && !memcmp(txt + x->off, txt + i, (size_t)len))
                break;
            s = (s + 1) & (cap - 1);
        }
        if (tab[s])
            w[tab[s] - 1].cnt++;
        else
        {
            if (nw == wcap)
            {
                wcap *= 2;
                w = realloc(w, wcap * sizeof *w);
            }
            w[nw] = (Word){i, len, 1, NULL};
            tab[s] = (int)++nw;
            if (nw * 2 > cap)
            { /* keep load factor <= 0.5: grow and rehash */
                cap *= 2;
                free(tab);
                tab = calloc(cap, sizeof(int));
                for (size_t k = 0; k < nw; k++)
                {
                    size_t s2 = fnv1a(txt + w[k].off, (size_t)w[k].len) & (cap - 1);
                    while (tab[s2])
                        s2 = (s2 + 1) & (cap - 1);
                    tab[s2] = (int)k + 1;
                }
            }
        }
        i = e;
    }
    free(tab);
    size_t tot = 0; /* 1b. initial symbols = the raw bytes of each word */
    for (size_t k = 0; k < nw; k++)
    {
        w[k].sym = malloc((size_t)w[k].len * sizeof(int));
        for (int j = 0; j < w[k].len; j++)
            w[k].sym[j] = txt[w[k].off + (size_t)j];
        tot += (size_t)w[k].len;
    }
    /* pair-count table: pk = key (empty = ~0), pc = weighted count; size > 2 * total symbols
     * guarantees room for every distinct pair at load factor <= 0.5 */
    size_t pcap = 1024;
    while (pcap < 2 * tot + 16)
        pcap <<= 1;
    uint64_t *pk = malloc(pcap * sizeof *pk);
    long long *pc = malloc(pcap * sizeof *pc);
    int *ma = malloc((size_t)max_merges * sizeof(int)), *mb = malloc((size_t)max_merges * sizeof(int)), nm = 0;
    for (int m = 0; m < max_merges; m++)
    {                                        /* 2. repeatedly merge the commonest pair */
        memset(pk, 0xFF, pcap * sizeof *pk); /* recount from scratch each round: simple, and fast enough */
        for (size_t k = 0; k < nw; k++)
            for (int j = 0; j + 1 < w[k].len; j++)
            {
                uint64_t key = pair_key(w[k].sym[j], w[k].sym[j + 1]);
                size_t s = pair_hash(key) & (pcap - 1);
                while (pk[s] != ~0ULL && pk[s] != key)
                    s = (s + 1) & (pcap - 1);
                if (pk[s] == ~0ULL)
                {
                    pk[s] = key;
                    pc[s] = 0;
                }
                pc[s] += w[k].cnt; /* a pair in a word seen 50 times counts 50 */
            }
        /* best pair = highest count; on equal counts the smaller key (a, then b) wins */
        uint64_t bk = ~0ULL;
        long long bc = 0;
        for (size_t s = 0; s < pcap; s++)
            if (pk[s] != ~0ULL && (pc[s] > bc || (pc[s] == bc && pk[s] < bk)))
            {
                bc = pc[s];
                bk = pk[s];
            }
        if (bc < 2)
            break; /* nothing left that repeats */
        int a = (int)(bk >> 32), b = (int)(bk & 0xFFFFFFFFu), id = 256 + m;
        ma[m] = a;
        mb[m] = b;
        nm++;
        for (size_t k = 0; k < nw; k++)
        { /* replace (a,b) by id, left to right, in place */
            int *sy = w[k].sym, L = w[k].len, o = 0;
            for (int j = 0; j < L;)
                if (j + 1 < L && sy[j] == a && sy[j + 1] == b)
                {
                    sy[o++] = id;
                    j += 2;
                }
                else
                    sy[o++] = sy[j++];
            w[k].len = o;
        }
    }
    /* hand the merge list to the tokenizer; tok_finalize derives strings and hash table */
    if (nm)
    {
        tk->nm = nm;
        tk->ma = ma;
        tk->mb = mb;
    }
    else
    {
        free(ma);
        free(mb);
    }
    tok_finalize(tk);
    if (verbose)
    {
        printf("bpe: learned %d merges (vocab %d) from %zu bytes, %zu distinct chunks%s\n", nm, 256 + nm, n, nw,
               nm < max_merges ? " (ran out of repeating pairs)" : "");
        printf("bpe: first merges:");
        for (int m = 0; m < nm && m < 8; m++)
        {
            char s[48];
            tok_show(tk, 256 + m, s, sizeof s);
            printf(" \"%s\"", s);
        }
        printf("\n");
    }
    for (size_t k = 0; k < nw; k++)
        free(w[k].sym);
    free(w);
    free(pk);
    free(pc);
}

/* Encode s[0..n) into out (capacity >= n, since a token covers at least one byte). Returns
 * the number of tokens. Deterministic and lossless: concatenating the token strings gives
 * back exactly s. */
size_t tok_encode(const Tokenizer *t, const unsigned char *s, size_t n, int *out)
{
    size_t no = 0;
    int buf[MAXCHUNK];
    for (size_t i = 0; i < n;)
    {
        size_t e = chunk_end(s, n, i);
        int len = (int)(e - i);
        for (int k = 0; k < len; k++)
            buf[k] = s[i + (size_t)k];
        /* greedy replay of the training: always do the lowest-rank (= earliest learned) merge
         * that is currently possible; the leftmost one if the same pair occurs several times */
        while (t->nm && len > 1)
        {
            int best = -1, bi = -1;
            for (int k = 0; k + 1 < len; k++)
            {
                int r = tok_rank(t, buf[k], buf[k + 1]);
                if (r >= 0 && (best < 0 || r < best))
                {
                    best = r;
                    bi = k;
                }
            }
            if (bi < 0)
                break;
            buf[bi] = 256 + best; /* new token id = 256 + rank; close the gap */
            memmove(buf + bi + 1, buf + bi + 2, (size_t)(len - bi - 2) * sizeof(int));
            len--;
        }
        for (int k = 0; k < len; k++)
            out[no++] = buf[k];
        i = e;
    }
    return no;
}
