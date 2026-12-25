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
 *   such as "e t" from "the time"; (2) a chunk is short (at most MAX_CHUNK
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
 *   O(len^2) per chunk in the worst case (len <= MAX_CHUNK = 128), but chunks
 *   are typically 3-8 bytes, so it is effectively linear in the text size.
 */
#include "sgpt.h"

/* ------------------------------------------------------------------ BPE tokenizer */

/* Release everything the tokenizer owns and reset it to the empty state
 * (nm = 0, no merges: a pure byte tokenizer). Safe to call on a zeroed struct. */
void tok_free(Tokenizer *tokenizer)
{
    if (tokenizer->token_bytes)
        for (int id = 0; id < 256 + tokenizer->num_merges; id++)
            free(tokenizer->token_bytes[id]);
    free(tokenizer->token_bytes);
    free(tokenizer->token_length);
    free(tokenizer->merge_left);
    free(tokenizer->merge_right);
    free(tokenizer->pair_keys);
    free(tokenizer->pair_ranks);
    memset(tokenizer, 0, sizeof *tokenizer);
}
/* Pack a pair of token ids into one 64-bit key: a in the high half, b in the low half.
 * Comparing keys as integers orders pairs by (a, b), which gives the tie-break rule. */
static uint64_t pair_key(int left, int right)
{
    return ((uint64_t)(uint32_t)left << 32) | (uint32_t)right;
}
/* Fibonacci hashing: multiply by 2^64/golden ratio to spread the bits, then fold the
 * high half down because the table index is taken from the LOW bits. */
static size_t pair_hash(uint64_t key)
{
    key *= 0x9E3779B97F4A7C15ULL;
    key ^= key >> 32;
    return (size_t)key;
}

/* Build the token strings and the lookup table from ma/mb (the only state that is saved
 * in model files; everything else is derived here). 0 = ok, -1 = merge list is invalid.
 * Validity: merge m may only use ids that already exist, i.e. < 256 + m. */
int tok_finalize(Tokenizer *tokenizer)
{
    int num_tokens = 256 + tokenizer->num_merges;
    for (int merge = 0; merge < tokenizer->num_merges; merge++)
        if (tokenizer->merge_left[merge] < 0 || tokenizer->merge_left[merge] >= 256 + merge || tokenizer->merge_right[merge] < 0 || tokenizer->merge_right[merge] >= 256 + merge)
            return -1;
    /* byte string of every token: bytes are themselves, merged token = concatenation of its parts */
    tokenizer->token_bytes = calloc((size_t)num_tokens, sizeof *tokenizer->token_bytes);
    tokenizer->token_length = calloc((size_t)num_tokens, sizeof(int));
    for (int i = 0; i < 256; i++)
    {
        tokenizer->token_bytes[i] = malloc(1);
        tokenizer->token_bytes[i][0] = (unsigned char)i;
        tokenizer->token_length[i] = 1;
    }
    for (int merge = 0; merge < tokenizer->num_merges; merge++)
    {
        int id = 256 + merge, left = tokenizer->merge_left[merge], right = tokenizer->merge_right[merge], left_length = tokenizer->token_length[left], right_length = tokenizer->token_length[right];
        tokenizer->token_bytes[id] = malloc((size_t)left_length + right_length);
        memcpy(tokenizer->token_bytes[id], tokenizer->token_bytes[left], left_length);
        memcpy(tokenizer->token_bytes[id] + left_length, tokenizer->token_bytes[right], right_length);
        tokenizer->token_length[id] = left_length + right_length;
    }
    /* hash table (a,b) -> m, load factor <= 0.5; 0xFF bytes mark every slot as empty */
    tokenizer->pair_table_size = 16;
    while (tokenizer->pair_table_size < 2 * (size_t)tokenizer->num_merges + 2)
        tokenizer->pair_table_size <<= 1;
    tokenizer->pair_keys = malloc(tokenizer->pair_table_size * sizeof *tokenizer->pair_keys);
    tokenizer->pair_ranks = malloc(tokenizer->pair_table_size * sizeof *tokenizer->pair_ranks);
    memset(tokenizer->pair_keys, 0xFF, tokenizer->pair_table_size * sizeof *tokenizer->pair_keys);
    for (int merge = 0; merge < tokenizer->num_merges; merge++)
    {
        uint64_t key = pair_key(tokenizer->merge_left[merge], tokenizer->merge_right[merge]);
        size_t mask = tokenizer->pair_table_size - 1, slot = pair_hash(key) & mask;
        while (tokenizer->pair_keys[slot] != ~0ULL && tokenizer->pair_keys[slot] != key)
            slot = (slot + 1) & mask;
        if (tokenizer->pair_keys[slot] == ~0ULL)
        {
            tokenizer->pair_keys[slot] = key;
            tokenizer->pair_ranks[slot] = merge;
        } /* keep the first (lowest) rank */
    }
    return 0;
}
/* Merge rank of the pair (a,b), or -1 if that pair is not a merge. Linear probing: walk
 * from the home slot until the key (hit) or an empty slot (miss, key is absent). */
static int tok_rank(const Tokenizer *tokenizer, int left, int right)
{
    if (!tokenizer->pair_table_size)
        return -1;
    uint64_t key = pair_key(left, right);
    size_t mask = tokenizer->pair_table_size - 1, slot = pair_hash(key) & mask;
    while (tokenizer->pair_keys[slot] != ~0ULL)
    {
        if (tokenizer->pair_keys[slot] == key)
            return tokenizer->pair_ranks[slot];
        slot = (slot + 1) & mask;
    }
    return -1;
}

/* Pre-tokenizer: split text into chunks of letters/digits, of punctuation, or of whitespace.
 * A single space in front of a word or punctuation run stays attached to it (" the", " (").
 * BPE merges happen inside a chunk only. */

/* Character class of a byte: 2 = whitespace, 0 = word character (letters, digits, and all
 * bytes >= 128 so UTF-8 multi-byte letters stay together), 1 = punctuation / symbols. */
static int cclass(unsigned char byte)
{
    if (byte == ' ' || byte == '\n' || byte == '\t' || byte == '\r')
        return 2;
    if ((byte >= 'a' && byte <= 'z') || (byte >= 'A' && byte <= 'Z') || (byte >= '0' && byte <= '9') || byte >= 128)
        return 0;
    return 1;
}
/* End (exclusive) of the chunk that starts at s[i]; always > i, so callers make progress.
 * The chunk is one run of equal character class, optionally preceded by one space. */
static size_t chunk_end(const unsigned char *text, size_t length, size_t start)
{
    size_t end = start;
    if (text[end] == ' ' && end + 1 < length && cclass(text[end + 1]) != 2)
        end++; /* a lone space glues to the next word/punct run */
    if (cclass(text[end]) == 2)
    {
        while (end < length && cclass(text[end]) == 2)
            end++;
        if (end < length && text[end - 1] == ' ' && end - 1 > start)
            end--; /* leave the last space for the next word */
    }
    else
    {
        int byte_class = cclass(text[end]);
        while (end < length && cclass(text[end]) == byte_class)
            end++;
    }
    if (end - start > MAX_CHUNK)
        end = start + MAX_CHUNK; /* cap so encode's fixed buffer suffices */
    return end;
}

/* Readable form of a token for messages: printable ASCII as is, \n, and \xNN for everything else. */
static void tok_show(const Tokenizer *tokenizer, int id, char *out, size_t capacity)
{
    size_t written = 0;
    out[0] = 0;
    for (int i = 0; i < tokenizer->token_length[id] && written + 6 < capacity; i++)
    {
        unsigned char byte = tokenizer->token_bytes[id][i];
        if (byte == '\n')
        {
            out[written++] = '\\';
            out[written++] = 'n';
        }
        else if (byte >= 32 && byte < 127)
            out[written++] = (char)byte;
        else
            written += (size_t)snprintf(out + written, capacity - written, "\\x%02x", byte);
    }
    out[written] = 0;
}

/* A distinct chunk during training: where its first occurrence is in the text (off), its
 * current length in symbols (len, shrinks as merges are applied), how many times the chunk
 * occurs in the text (cnt) and its current symbols (sym). */
typedef struct
{
    size_t offset;
    int length;
    long long count;
    int *symbols;
} Word;

/* Learn up to max_merges merges from txt (at most BPE_SAMPLE bytes of it) and store them
 * in tk (replacing whatever it held). Works on the DISTINCT chunks with counts, so the cost
 * depends on the number of distinct words, not on the size of the text.
 * With 0 merges the tokenizer is a plain byte tokenizer. */
void tok_train(Tokenizer *tokenizer, const unsigned char *text, size_t length, int max_merges, int verbose)
{
    tok_free(tokenizer);
    if (length > BPE_SAMPLE)
        length = BPE_SAMPLE;
    if (max_merges <= 0 || length == 0)
    {
        tok_finalize(tokenizer);
        return;
    }
    /* tab = open-addressing hash set of distinct chunks (stores word index + 1, 0 = empty) */
    size_t table_size = 1 << 14, num_words = 0, word_capacity = 1024;
    int *table = calloc(table_size, sizeof(int));
    Word *words = malloc(word_capacity * sizeof *words);
    for (size_t start = 0; start < length;)
    { /* 1. count distinct chunks */
        size_t end = chunk_end(text, length, start);
        int chunk_length = (int)(end - start);
        size_t slot = fnv1a(text + start, (size_t)chunk_length) & (table_size - 1);
        while (table[slot])
        {
            Word *x = &words[table[slot] - 1];
            if (x->length == chunk_length && !memcmp(text + x->offset, text + start, (size_t)chunk_length))
                break;
            slot = (slot + 1) & (table_size - 1);
        }
        if (table[slot])
            words[table[slot] - 1].count++;
        else
        {
            if (num_words == word_capacity)
            {
                word_capacity *= 2;
                words = realloc(words, word_capacity * sizeof *words);
            }
            words[num_words] = (Word){start, chunk_length, 1, NULL};
            table[slot] = (int)++num_words;
            if (num_words * 2 > table_size)
            { /* keep load factor <= 0.5: grow and rehash */
                table_size *= 2;
                free(table);
                table = calloc(table_size, sizeof(int));
                for (size_t word = 0; word < num_words; word++)
                {
                    size_t probe = fnv1a(text + words[word].offset, (size_t)words[word].length) & (table_size - 1);
                    while (table[probe])
                        probe = (probe + 1) & (table_size - 1);
                    table[probe] = (int)word + 1;
                }
            }
        }
        start = end;
    }
    free(table);
    size_t total_symbols = 0; /* 1b. initial symbols = the raw bytes of each word */
    for (size_t word = 0; word < num_words; word++)
    {
        words[word].symbols = malloc((size_t)words[word].length * sizeof(int));
        for (int pos = 0; pos < words[word].length; pos++)
            words[word].symbols[pos] = text[words[word].offset + (size_t)pos];
        total_symbols += (size_t)words[word].length;
    }
    /* pair-count table: pk = key (empty = ~0), pc = weighted count; size > 2 * total symbols
     * guarantees room for every distinct pair at load factor <= 0.5 */
    size_t count_capacity = 1024;
    while (count_capacity < 2 * total_symbols + 16)
        count_capacity <<= 1;
    uint64_t *count_keys = malloc(count_capacity * sizeof *count_keys);
    long long *pair_counts = malloc(count_capacity * sizeof *pair_counts);
    int *merge_left = malloc((size_t)max_merges * sizeof(int)), *merge_right = malloc((size_t)max_merges * sizeof(int)), num_merges = 0;
    for (int merge = 0; merge < max_merges; merge++)
    {                                                                  /* 2. repeatedly merge the commonest pair */
        memset(count_keys, 0xFF, count_capacity * sizeof *count_keys); /* recount from scratch each round: simple, and fast enough */
        for (size_t word = 0; word < num_words; word++)
            for (int pos = 0; pos + 1 < words[word].length; pos++)
            {
                uint64_t key = pair_key(words[word].symbols[pos], words[word].symbols[pos + 1]);
                size_t slot = pair_hash(key) & (count_capacity - 1);
                while (count_keys[slot] != ~0ULL && count_keys[slot] != key)
                    slot = (slot + 1) & (count_capacity - 1);
                if (count_keys[slot] == ~0ULL)
                {
                    count_keys[slot] = key;
                    pair_counts[slot] = 0;
                }
                pair_counts[slot] += words[word].count; /* a pair in a word seen 50 times counts 50 */
            }
        /* best pair = highest count; on equal counts the smaller key (a, then b) wins */
        uint64_t best_key = ~0ULL;
        long long best_count = 0;
        for (size_t slot = 0; slot < count_capacity; slot++)
            if (count_keys[slot] != ~0ULL && (pair_counts[slot] > best_count || (pair_counts[slot] == best_count && count_keys[slot] < best_key)))
            {
                best_count = pair_counts[slot];
                best_key = count_keys[slot];
            }
        if (best_count < 2)
            break; /* nothing left that repeats */
        int left = (int)(best_key >> 32), right = (int)(best_key & 0xFFFFFFFFu), new_id = 256 + merge;
        merge_left[merge] = left;
        merge_right[merge] = right;
        num_merges++;
        for (size_t word = 0; word < num_words; word++)
        { /* replace (a,b) by id, left to right, in place */
            int *symbols = words[word].symbols, num_symbols = words[word].length, kept = 0;
            for (int pos = 0; pos < num_symbols;)
                if (pos + 1 < num_symbols && symbols[pos] == left && symbols[pos + 1] == right)
                {
                    symbols[kept++] = new_id;
                    pos += 2;
                }
                else
                    symbols[kept++] = symbols[pos++];
            words[word].length = kept;
        }
    }
    /* hand the merge list to the tokenizer; tok_finalize derives strings and hash table */
    if (num_merges)
    {
        tokenizer->num_merges = num_merges;
        tokenizer->merge_left = merge_left;
        tokenizer->merge_right = merge_right;
    }
    else
    {
        free(merge_left);
        free(merge_right);
    }
    tok_finalize(tokenizer);
    if (verbose)
    {
        printf("bpe: learned %d merges (vocab %d) from %zu bytes, %zu distinct chunks%s\n", num_merges, 256 + num_merges, length, num_words,
               num_merges < max_merges ? " (ran out of repeating pairs)" : "");
        printf("bpe: first merges:");
        for (int merge = 0; merge < num_merges && merge < 8; merge++)
        {
            char slot[48];
            tok_show(tokenizer, 256 + merge, slot, sizeof slot);
            printf(" \"%s\"", slot);
        }
        printf("\n");
    }
    for (size_t word = 0; word < num_words; word++)
        free(words[word].symbols);
    free(words);
    free(count_keys);
    free(pair_counts);
}

/* Encode s[0..n) into out (capacity >= n, since a token covers at least one byte). Returns
 * the number of tokens. Deterministic and lossless: concatenating the token strings gives
 * back exactly s. */
size_t tok_encode(const Tokenizer *tokenizer, const unsigned char *text, size_t length, int *out)
{
    size_t num_out = 0;
    int symbols[MAX_CHUNK];
    for (size_t start = 0; start < length;)
    {
        size_t end = chunk_end(text, length, start);
        int chunk_length = (int)(end - start);
        for (int pos = 0; pos < chunk_length; pos++)
            symbols[pos] = text[start + (size_t)pos];
        /* greedy replay of the training: always do the lowest-rank (= earliest learned) merge
         * that is currently possible; the leftmost one if the same pair occurs several times */
        while (tokenizer->num_merges && chunk_length > 1)
        {
            int best_rank = -1, best_pos = -1;
            for (int pos = 0; pos + 1 < chunk_length; pos++)
            {
                int rank = tok_rank(tokenizer, symbols[pos], symbols[pos + 1]);
                if (rank >= 0 && (best_rank < 0 || rank < best_rank))
                {
                    best_rank = rank;
                    best_pos = pos;
                }
            }
            if (best_pos < 0)
                break;
            symbols[best_pos] = 256 + best_rank; /* new token id = 256 + rank; close the gap */
            memmove(symbols + best_pos + 1, symbols + best_pos + 2, (size_t)(chunk_length - best_pos - 2) * sizeof(int));
            chunk_length--;
        }
        for (int pos = 0; pos < chunk_length; pos++)
            out[num_out++] = symbols[pos];
        start = end;
    }
    return num_out;
}
