/*
 * doc2txt.c - turn a folder tree of documents (.doc .rtf .htm .html .txt, and .cha CHILDES transcripts) into clean plain text
 *             that the model can train on.
 *
 *   ./bin/stacked_gpt --convert "/path/to/library" corpus_txt --combine corpus.txt
 *
 * Why this exists: the model only reads raw text. A document collection is usually Word files,
 * so everything is converted, cleaned and (optionally) merged into ONE file for --data.
 * No external tools are needed: the Word reader below is written from the file-format specs.
 *
 * What is written
 *   - one .txt file per source document, in a mirrored folder tree under DST
 *     (name.txt stays name.txt; name.doc becomes name.doc.txt so two files never collide);
 *   - with --combine FILE: every document in ONE file, documents shuffled and separated by a
 *     blank line. Shuffling matters: the BPE tokenizer is learned from only the first few MB of
 *     the training text (BPE_SAMPLE), so an ordered file would teach it a single folder's vocabulary.
 *   Documents with fewer than --min-chars characters (default 200) and exact duplicates are skipped.
 *
 * The three readers
 *
 *   1. Microsoft Word 97-2003 (.doc).  A .doc is a tiny file system inside one file, the
 *      "Compound File Binary" (OLE2) format:
 *        - the file is cut into equal SECTORS (512 or 4096 bytes); a FAT (file allocation table,
 *          itself stored in sectors listed in the header) says, for every sector, which sector
 *          follows it. A "stream" is therefore a linked list of sectors: sector -> FAT[sector] -> ...
 *          until the end-of-chain marker.
 *        - a directory (also a stream) lists named streams with their first sector and size.
 *        - streams smaller than 4096 bytes live in a "mini stream" with 64-byte mini sectors
 *          and their own mini FAT.
 *      Word keeps its text in the stream "WordDocument", but the text is NOT stored in order:
 *      the "piece table" (inside the "0Table" or "1Table" stream, in a structure called the CLX)
 *      lists pieces: character positions [cp_i, cp_i+1) live at byte offset fc_i of WordDocument,
 *      either as 8-bit Windows-1252 text (compressed pieces) or as UTF-16. "Fast save" appends
 *      edits at the end of the file and only rewrites the piece table, which is why reading the
 *      bytes from start to end gives garbage while following the pieces gives the real text.
 *      Inside the text, control characters mean: 13 = paragraph end, 7 = table cell end, 11 = line
 *      break, 12 = page/section break, and 19/20/21 delimit a FIELD ("code" 20 "shown result" 21):
 *      the code part (for example HYPERLINK "http://...") is hidden and only the result is kept.
 *      We keep the main text and the footnotes; headers/footers are dropped because they repeat
 *      on every page. Old Word 6/95 files have no piece table: their text is one run in the file.
 *   2. RTF: the text is plain ASCII with backslash commands; commands are dropped, a few are
 *      translated (\par = newline, \'e9 = a byte in Windows-1252, \u233 = Unicode) and "destination"
 *      groups that are not body text ({\fonttbl ...}, {\*\generator ...}, pictures) are skipped.
 *   3. HTML: tags are removed, <script>/<style>/<head> contents skipped, block tags become newlines,
 *      character entities (&amp; &#8217; ...) are decoded.
 *   Plain text is decoded as UTF-8 if it is valid UTF-8, otherwise as Windows-1252.
 *
 * Cleaning (clean_text): typographic characters are replaced by ASCII (curly quotes, dashes,
 * ellipsis, non-breaking space), so the tokenizer does not waste merges on look-alike symbols;
 * control characters are dropped; runs of spaces become one space; at most one blank line in a row.
 * Real accented letters are kept as UTF-8.
 */
#include "sgpt.h"
#include <dirent.h>
#include <errno.h>
#include <sys/stat.h>
#include <sys/types.h>

/* ------------------------------------------------------------------ small helpers */

typedef struct
{
    unsigned char *p;
    size_t n, cap;
} Buf; /* growable byte buffer */

static void buf_put(Buf *b, unsigned char c)
{
    if (b->n == b->cap)
    {
        b->cap = b->cap ? b->cap * 2 : 4096;
        b->p = realloc(b->p, b->cap);
        if (!b->p)
        {
            fprintf(stderr, "out of memory\n");
            exit(1);
        }
    }
    b->p[b->n++] = c;
}

static uint32_t rd16(const unsigned char *p) { return (uint32_t)p[0] | (uint32_t)p[1] << 8; }
static uint32_t rd32(const unsigned char *p) { return rd16(p) | rd16(p + 2) << 16; }

/* Windows-1252 differs from Latin-1 only in 0x80..0x9F, where it has printable punctuation. */
static const uint16_t CP1252_HI[32] = {
    0x20AC, 0, 0x201A, 0x0192, 0x201E, 0x2026, 0x2020, 0x2021, 0x02C6, 0x2030, 0x0160, 0x2039, 0x0152, 0, 0x017D, 0,
    0, 0x2018, 0x2019, 0x201C, 0x201D, 0x2022, 0x2013, 0x2014, 0x02DC, 0x2122, 0x0161, 0x203A, 0x0153, 0, 0x017E, 0x0178};
static uint32_t cp1252(unsigned c) { return (c >= 0x80 && c < 0xA0) ? CP1252_HI[c - 0x80] : c; }

/* Append one Unicode code point to out as UTF-8, replacing typographic characters by ASCII
 * and dropping control characters. Every extractor funnels its text through here. */
static void emit_cp(Buf *o, uint32_t cp)
{
    if (cp == 0x2018 || cp == 0x2019 || cp == 0x201A || cp == 0x2032)
        cp = '\'';
    else if (cp == 0x201C || cp == 0x201D || cp == 0x201E || cp == 0x2033)
        cp = '"';
    else if ((cp >= 0x2010 && cp <= 0x2015) || cp == 0x2212)
        cp = '-';
    else if (cp == 0x2026)
    {
        buf_put(o, '.');
        buf_put(o, '.');
        buf_put(o, '.');
        return;
    }
    else if (cp == 0xA0 || (cp >= 0x2002 && cp <= 0x200A) || cp == 0x3000)
        cp = ' ';
    else if (cp == 0x2022 || cp == 0xB7)
        cp = '*';
    else if (cp == 0x2028 || cp == 0x2029 || cp == 0x0B || cp == 0x0C)
        cp = '\n';
    else if (cp == 0xFEFF || cp == 0xAD || (cp >= 0x200B && cp <= 0x200F))
        return;
    if (cp == 0)
        return;
    if (cp < 0x20)
    {
        if (cp == '\n' || cp == '\t' || cp == '\r')
            buf_put(o, (unsigned char)cp);
        return;
    }
    if (cp == 0x7F || (cp >= 0x80 && cp < 0xA0) || (cp >= 0xD800 && cp < 0xE000) || cp > 0x10FFFF)
        return;
    if (cp < 0x80)
        buf_put(o, (unsigned char)cp);
    else if (cp < 0x800)
    {
        buf_put(o, (unsigned char)(0xC0 | cp >> 6));
        buf_put(o, (unsigned char)(0x80 | (cp & 63)));
    }
    else if (cp < 0x10000)
    {
        buf_put(o, (unsigned char)(0xE0 | cp >> 12));
        buf_put(o, (unsigned char)(0x80 | (cp >> 6 & 63)));
        buf_put(o, (unsigned char)(0x80 | (cp & 63)));
    }
    else
    {
        buf_put(o, (unsigned char)(0xF0 | cp >> 18));
        buf_put(o, (unsigned char)(0x80 | (cp >> 12 & 63)));
        buf_put(o, (unsigned char)(0x80 | (cp >> 6 & 63)));
        buf_put(o, (unsigned char)(0x80 | (cp & 63)));
    }
}

/* Is the whole buffer well-formed UTF-8? (Windows-1252 text almost never is.) */
static int utf8_valid(const unsigned char *s, size_t n)
{
    for (size_t i = 0; i < n;)
    {
        unsigned char c = s[i];
        int k = c < 0x80 ? 0 : (c >> 5) == 6 ? 1
                           : (c >> 4) == 14  ? 2
                           : (c >> 3) == 30  ? 3
                                             : -1;
        if (k < 0 || i + (size_t)k >= n + (k == 0))
        {
            if (k != 0)
                return 0;
        }
        for (int j = 1; j <= k; j++)
            if (i + (size_t)j >= n || (s[i + (size_t)j] & 0xC0) != 0x80)
                return 0;
        if (k == 1 && c < 0xC2)
            return 0;
        i += (size_t)k + 1;
    }
    return 1;
}

/* Decode bytes to code points: UTF-8 if valid, else Windows-1252. Caller frees. */
static uint32_t *to_cps(const unsigned char *s, size_t n, size_t *ncp)
{
    uint32_t *r = malloc((n + 1) * sizeof *r);
    size_t m = 0;
    if (utf8_valid(s, n))
    {
        for (size_t i = 0; i < n;)
        {
            unsigned char c = s[i];
            uint32_t cp;
            int k;
            if (c < 0x80)
            {
                cp = c;
                k = 0;
            }
            else if ((c >> 5) == 6)
            {
                cp = c & 31;
                k = 1;
            }
            else if ((c >> 4) == 14)
            {
                cp = c & 15;
                k = 2;
            }
            else
            {
                cp = c & 7;
                k = 3;
            }
            for (int j = 1; j <= k; j++)
                cp = cp << 6 | (s[i + (size_t)j] & 63);
            r[m++] = cp;
            i += (size_t)k + 1;
        }
    }
    else
        for (size_t i = 0; i < n; i++)
            r[m++] = cp1252(s[i]);
    *ncp = m;
    return r;
}

/* ------------------------------------------------------------------ cleaning */

/* In place: unify line ends, collapse runs of spaces, drop spaces at line start/end, allow at most
 * one blank line in a row, trim the ends. */
static void clean_text(Buf *b)
{
    size_t w = 0;
    int nl = 0, at_start = 1, pending = 0;
    for (size_t i = 0; i < b->n; i++)
    {
        unsigned char c = b->p[i];
        if (c == '\r')
        {
            if (i + 1 < b->n && b->p[i + 1] == '\n')
                continue;
            c = '\n';
        }
        if (c == ' ' || c == '\t')
        {
            if (!at_start)
                pending = 1;
            continue;
        }
        if (c == '\n')
        {
            pending = 0;
            if (w > 0 && nl < 2)
            {
                b->p[w++] = '\n';
                nl++;
            }
            at_start = 1;
            continue;
        }
        if (pending)
            b->p[w++] = ' ';
        pending = 0;
        b->p[w++] = c;
        nl = 0;
        at_start = 0;
    }
    while (w > 0 && b->p[w - 1] == '\n')
        w--;
    b->n = w;
}

/* ------------------------------------------------------------------ Word (.doc): compound file */

typedef struct
{
    const unsigned char *d;
    size_t n;        /* the whole file */
    unsigned sshift; /* sector size = 1 << sshift (9 or 12) */
    uint32_t *fat;
    size_t nfat; /* FAT: next sector of every sector */
    unsigned char *dir;
    size_t ndir; /* directory entries, 128 bytes each */
    unsigned char *mini;
    size_t mini_n; /* the mini stream (holds all small streams) */
    uint32_t *minifat;
    size_t nminifat; /* FAT of the mini stream (64-byte sectors) */
    uint32_t cutoff; /* streams smaller than this live in the mini stream */
} Cfb;

#define CFB_MAXREG 0xFFFFFFFAu /* ids above this are markers: free, end-of-chain, FAT... */

static void cfb_close(Cfb *c)
{
    free(c->fat);
    free(c->dir);
    free(c->mini);
    free(c->minifat);
    memset(c, 0, sizeof *c);
}

/* Read the sector chain that starts at `start` (follow the FAT). size = bytes wanted or (size_t)-1
 * for "until the chain ends". Returns a malloc'ed buffer. The count is capped by the file size,
 * so a lying header or a looping chain cannot make us allocate or loop without bound. */
static unsigned char *cfb_chain(const Cfb *c, uint32_t start, size_t size, size_t *outn)
{
    size_t ss = (size_t)1 << c->sshift, maxsec = c->n / ss + 1;
    size_t want = size == (size_t)-1 ? maxsec : (size + ss - 1) / ss;
    if (want > maxsec)
        want = maxsec;
    unsigned char *r = malloc(want * ss + 1);
    size_t got = 0;
    uint32_t s = start;
    while (got < want && s < CFB_MAXREG)
    {
        size_t off = ((size_t)s + 1) << c->sshift;
        if (off + ss > c->n)
            break;
        memcpy(r + got * ss, c->d + off, ss);
        got++;
        if (s >= c->nfat)
            break;
        s = c->fat[s];
    }
    *outn = got * ss;
    if (size != (size_t)-1 && *outn > size)
        *outn = size;
    return r;
}

/* Same for the mini stream, with 64-byte sectors. */
static unsigned char *cfb_mini_chain(const Cfb *c, uint32_t start, size_t size, size_t *outn)
{
    size_t want = (size + 63) / 64, maxsec = c->mini_n / 64;
    if (want > maxsec)
        want = maxsec;
    unsigned char *r = malloc(want * 64 + 1);
    size_t got = 0;
    uint32_t s = start;
    while (got < want && s < CFB_MAXREG)
    {
        if ((size_t)s * 64 + 64 > c->mini_n)
            break;
        memcpy(r + got * 64, c->mini + (size_t)s * 64, 64);
        got++;
        if (s >= c->nminifat)
            break;
        s = c->minifat[s];
    }
    *outn = got * 64 < size ? got * 64 : size;
    return r;
}

static int cfb_open(Cfb *c, const unsigned char *d, size_t n)
{
    static const unsigned char magic[8] = {0xD0, 0xCF, 0x11, 0xE0, 0xA1, 0xB1, 0x1A, 0xE1};
    memset(c, 0, sizeof *c);
    if (n < 512 || memcmp(d, magic, 8))
        return -1;
    c->d = d;
    c->n = n;
    c->sshift = rd16(d + 0x1E);
    if (c->sshift != 9 && c->sshift != 12)
        return -1;
    size_t ss = (size_t)1 << c->sshift, per = ss / 4;
    /* 1. which sectors hold the FAT: the first 109 are listed in the header, more through a DIFAT chain */
    size_t nfs = rd32(d + 0x2C), cap = nfs < n / ss + 1 ? nfs : n / ss + 1, k = 0;
    uint32_t *fs = malloc((cap + 1) * sizeof *fs);
    for (int i = 0; i < 109 && k < cap; i++)
    {
        uint32_t id = rd32(d + 0x4C + 4 * i);
        if (id < CFB_MAXREG)
            fs[k++] = id;
    }
    uint32_t dif = rd32(d + 0x44);
    for (size_t g = 0; g < rd32(d + 0x48) && dif < CFB_MAXREG && k < cap && g < n / ss; g++)
    {
        size_t off = ((size_t)dif + 1) << c->sshift;
        if (off + ss > n)
            break;
        for (size_t i = 0; i + 1 < per && k < cap; i++)
        {
            uint32_t id = rd32(d + off + 4 * i);
            if (id < CFB_MAXREG)
                fs[k++] = id;
        }
        dif = rd32(d + off + 4 * (per - 1));
    }
    /* 2. load the FAT */
    c->fat = malloc((k * per + 1) * sizeof *c->fat);
    for (size_t i = 0; i < k; i++)
    {
        size_t off = ((size_t)fs[i] + 1) << c->sshift;
        for (size_t j = 0; j < per; j++)
            c->fat[c->nfat++] = off + ss <= n ? rd32(d + off + 4 * j) : 0xFFFFFFFEu;
    }
    free(fs);
    /* 3. the directory */
    size_t dn;
    c->dir = cfb_chain(c, rd32(d + 0x30), (size_t)-1, &dn);
    c->ndir = dn / 128;
    if (!c->ndir)
    {
        cfb_close(c);
        return -1;
    }
    c->cutoff = rd32(d + 0x38);
    /* 4. the mini stream and mini FAT (entry 0 is the root: its stream is the mini stream) */
    c->mini = cfb_chain(c, rd32(c->dir + 0x74), rd32(c->dir + 0x78), &c->mini_n);
    size_t mfn;
    unsigned char *mf = cfb_chain(c, rd32(d + 0x3C), (size_t)rd32(d + 0x40) * ss, &mfn);
    c->minifat = malloc((mfn / 4 + 1) * sizeof *c->minifat);
    for (size_t i = 0; i < mfn / 4; i++)
        c->minifat[i] = rd32(mf + 4 * i);
    c->nminifat = mfn / 4;
    free(mf);
    return 0;
}

/* Find a stream by name (directory names are UTF-16; Word's are plain ASCII) and read it. */
static unsigned char *cfb_stream(const Cfb *c, const char *name, size_t *len)
{
    size_t nl = strlen(name);
    for (size_t i = 0; i < c->ndir; i++)
    {
        const unsigned char *e = c->dir + 128 * i;
        if (e[0x42] != 2 || rd16(e + 0x40) != 2 * (nl + 1))
            continue;
        size_t j = 0;
        while (j < nl && rd16(e + 2 * j) == (unsigned char)name[j])
            j++;
        if (j != nl)
            continue;
        size_t size = rd32(e + 0x78);
        uint32_t start = rd32(e + 0x74);
        return size < c->cutoff ? cfb_mini_chain(c, start, size, len) : cfb_chain(c, start, size, len);
    }
    return NULL;
}

/* ------------------------------------------------------------------ Word (.doc): text */

/* Field state: 19 begins a field, 20 separates its code from its result, 21 ends it. */
typedef struct
{
    unsigned char instr[32];
    int depth;
} Fields;

static void word_char(Buf *o, Fields *f, uint32_t cp)
{
    if (cp == 0x13)
    {
        if (f->depth < 32)
            f->instr[f->depth++] = 1;
        return;
    }
    if (cp == 0x14)
    {
        if (f->depth > 0)
            f->instr[f->depth - 1] = 0;
        return;
    }
    if (cp == 0x15)
    {
        if (f->depth > 0)
            f->depth--;
        return;
    }
    for (int i = 0; i < f->depth; i++)
        if (f->instr[i])
            return; /* inside a field code: hidden */
    if (cp == 0x0D || cp == 0x0E)
        cp = '\n'; /* paragraph end / column break */
    else if (cp == 0x07)
        cp = ' '; /* table cell or row end */
    else if (cp == 0x1E)
        cp = '-'; /* non-breaking hyphen */
    emit_cp(o, cp);
}

/* Emit the characters with character positions [lo, hi) using the piece table plc (n pieces). */
static void word_pieces(Buf *o, Fields *f, const unsigned char *w, size_t wl, const unsigned char *plc, size_t n,
                        uint32_t lo, uint32_t hi)
{
    const unsigned char *pcd = plc + 4 * (n + 1);
    for (size_t i = 0; i < n; i++)
    {
        uint32_t a = rd32(plc + 4 * i), b = rd32(plc + 4 * (i + 1));
        if (b <= a)
            continue;
        uint32_t from = a > lo ? a : lo, to = b < hi ? b : hi;
        if (from >= to)
            continue;
        uint32_t fc = rd32(pcd + 8 * i + 2);
        int comp = (fc & 0x40000000u) != 0;
        fc &= 0x3FFFFFFFu;
        if (comp) /* 8-bit text; the stored fc is twice the byte offset */
        {
            size_t off = (size_t)fc / 2 + (from - a);
            for (uint32_t cp = from; cp < to && off < wl; cp++)
                word_char(o, f, cp1252(w[off++]));
        }
        else /* UTF-16 little endian, possibly with surrogate pairs (2 positions) */
        {
            size_t off = (size_t)fc + 2 * (size_t)(from - a);
            for (uint32_t cp = from; cp < to && off + 1 < wl; cp++, off += 2)
            {
                uint32_t u = rd16(w + off);
                if (u >= 0xD800 && u < 0xDC00 && cp + 1 < to && off + 3 < wl)
                {
                    uint32_t u2 = rd16(w + off + 2);
                    if (u2 >= 0xDC00 && u2 < 0xE000)
                    {
                        u = 0x10000 + ((u - 0xD800) << 10) + (u2 - 0xDC00);
                        cp++;
                        off += 2;
                    }
                }
                word_char(o, f, u);
            }
        }
    }
}

/* Extract the text of a Word document held in memory. 0 = ok, -1 = unreadable or encrypted. */
static int word_text(const unsigned char *data, size_t n, Buf *o)
{
    Cfb c;
    if (cfb_open(&c, data, n))
        return -1;
    size_t wl = 0, tl = 0;
    unsigned char *w = cfb_stream(&c, "WordDocument", &wl), *t = NULL;
    int rc = -1;
    Fields f;
    memset(&f, 0, sizeof f);
    if (!w || wl < 0x40 || (rd16(w) != 0xA5EC && rd16(w) != 0xA5DC))
        goto done;
    unsigned nfib = rd16(w + 2), flags = rd16(w + 0x0A);
    if (flags & 0x0100)
        goto done;   /* encrypted */
    if (nfib < 0xC0) /* Word 6 / 95: one run of text */
    {
        size_t a = rd32(w + 0x18), b = rd32(w + 0x1C);
        if (a > wl || b > wl || a >= b)
            goto done;
        for (size_t i = a; i < b; i++)
            word_char(o, &f, cp1252(w[i]));
        rc = 0;
        goto done;
    }
    /* Word 97+: the FIB (file information block) says how long each text part is and where the CLX is */
    size_t pos = 0x22 + 2 * (size_t)rd16(w + 0x20); /* skip csw + fibRgW */
    if (pos + 2 > wl)
        goto done;
    size_t cslw = rd16(w + pos);
    pos += 2;
    if (cslw < 5 || pos + cslw * 4 + 2 > wl)
        goto done;
    uint32_t ccp_text = rd32(w + pos + 12), ccp_ftn = rd32(w + pos + 16); /* fibRgLw[3], [4] */
    pos += cslw * 4;
    size_t cb = rd16(w + pos);
    pos += 2; /* number of (fc, lcb) pairs */
    if (cb < 34 || pos + 34 * 8 > wl)
        goto done;
    uint32_t fc_clx = rd32(w + pos + 33 * 8), lcb_clx = rd32(w + pos + 33 * 8 + 4);
    t = cfb_stream(&c, (flags & 0x0200) ? "1Table" : "0Table", &tl); /* fWhichTblStm picks 0Table / 1Table */
    if (!t || (size_t)fc_clx + lcb_clx > tl)
        goto done;
    const unsigned char *clx = t + fc_clx;
    size_t p = 0;
    while (p + 5 <= lcb_clx) /* skip Prc records (type 1) ... */
    {
        if (clx[p] == 1)
        {
            p += 3 + rd16(clx + p + 1);
            continue;
        }
        if (clx[p] != 2)
            goto done;
        size_t plcl = rd32(clx + p + 1); /* ... until the piece table (type 2) */
        if (p + 5 + plcl > lcb_clx || plcl < 4)
            goto done;
        size_t np = (plcl - 4) / 12; /* np+1 CPs of 4 bytes + np PCDs of 8 */
        word_pieces(o, &f, w, wl, clx + p + 5, np, 0, ccp_text);
        if (ccp_ftn && ccp_text + ccp_ftn > ccp_text) /* footnotes follow the main text */
        {
            buf_put(o, '\n');
            word_pieces(o, &f, w, wl, clx + p + 5, np, ccp_text, ccp_text + ccp_ftn);
        }
        rc = 0;
        break;
    }
done:
    free(w);
    free(t);
    cfb_close(&c);
    return rc;
}

/* ------------------------------------------------------------------ RTF */

static const char *RTF_SKIP[] = {"fonttbl", "colortbl", "stylesheet", "info", "pict", "header", "footer", "headerl", "headerr",
                                 "headerf", "footerl", "footerr", "footerf", "footnote", "object", "themedata", "colorschememapping", "datastore",
                                 "latentstyles", "listtable", "listoverridetable", "rsidtbl", "generator", "fldinst", "xmlnstbl", NULL};

static void rtf_text(const unsigned char *s, size_t n, Buf *o)
{
    unsigned char stack[512];
    int sp = 0, skip = 0, uc = 1, ucskip = 0;
    for (size_t i = 0; i < n;)
    {
        unsigned char c = s[i];
        if (ucskip > 0 && c != '{' && c != '}') /* the ANSI stand-in(s) that follow \uN */
        {
            if (c == '\\' && i + 1 < n && s[i + 1] == '\'')
            {
                i += 4;
                ucskip--;
                continue;
            }
            if (c != '\\')
            {
                i++;
                ucskip--;
                continue;
            }
            ucskip = 0;
        }
        if (c == '{')
        {
            if (sp < 512)
                stack[sp++] = (unsigned char)skip;
            i++;
            ucskip = 0;
        }
        else if (c == '}')
        {
            if (sp)
                skip = stack[--sp];
            i++;
            ucskip = 0;
        }
        else if (c == '\\' && i + 1 < n)
        {
            unsigned char d = s[i + 1];
            if (isalpha(d))
            {
                char w[33];
                int wn = 0;
                size_t st = i;
                i++;
                while (i < n && isalpha(s[i]) && wn < 32)
                    w[wn++] = (char)s[i++];
                w[wn] = 0;
                int arg = 0, has = 0, neg = 0;
                if (i < n && s[i] == '-')
                {
                    neg = 1;
                    i++;
                }
                while (i < n && isdigit(s[i]))
                {
                    arg = arg * 10 + (s[i++] - '0');
                    has = 1;
                }
                if (neg)
                    arg = -arg;
                if (i < n && s[i] == ' ')
                    i++;
                int dest = st > 0 && s[st - 1] == '{';
                for (int k = 0; RTF_SKIP[k]; k++)
                    if (dest && !strcmp(w, RTF_SKIP[k]))
                        skip = 1;
                if (skip)
                    continue;
                if (!strcmp(w, "par") || !strcmp(w, "line") || !strcmp(w, "row") || !strcmp(w, "sect") || !strcmp(w, "page"))
                    buf_put(o, '\n');
                else if (!strcmp(w, "tab") || !strcmp(w, "cell"))
                    buf_put(o, ' ');
                else if (!strcmp(w, "lquote") || !strcmp(w, "rquote"))
                    buf_put(o, '\'');
                else if (!strcmp(w, "ldblquote") || !strcmp(w, "rdblquote"))
                    buf_put(o, '"');
                else if (!strcmp(w, "emdash") || !strcmp(w, "endash"))
                    buf_put(o, '-');
                else if (!strcmp(w, "bullet"))
                    buf_put(o, '*');
                else if (!strcmp(w, "uc") && has)
                    uc = arg;
                else if (!strcmp(w, "u") && has)
                {
                    emit_cp(o, (uint32_t)(arg < 0 ? arg + 65536 : arg));
                    ucskip = uc;
                }
            }
            else if (d == '\'')
            {
                if (i + 3 < n && isxdigit(s[i + 2]) && isxdigit(s[i + 3]) && !skip)
                    emit_cp(o, cp1252((unsigned)strtoul((char[]){(char)s[i + 2], (char)s[i + 3], 0}, NULL, 16)));
                i += 4;
            }
            else
            {
                if (d == '*')
                    skip = 1; /* {\*\xyz ...}: ignorable destination */
                else if (!skip)
                {
                    if (d == '\\' || d == '{' || d == '}')
                        buf_put(o, d);
                    else if (d == '~')
                        buf_put(o, ' ');
                    else if (d == '_')
                        buf_put(o, '-');
                    else if (d == '\n' || d == '\r')
                        buf_put(o, '\n');
                }
                i += 2;
            }
        }
        else
        {
            if (!skip && c != '\r' && c != '\n')
                emit_cp(o, cp1252(c));
            i++;
        }
    }
}

/* ------------------------------------------------------------------ HTML */

static uint32_t html_entity(const char *name, size_t n, int *ok)
{
    static const struct
    {
        const char *s;
        uint32_t cp;
    } T[] = {
        {"amp", '&'}, {"lt", '<'}, {"gt", '>'}, {"quot", '"'}, {"apos", '\''}, {"nbsp", ' '}, {"ldquo", '"'}, {"rdquo", '"'}, {"lsquo", '\''}, {"rsquo", '\''}, {"mdash", '-'}, {"ndash", '-'}, {"hellip", 0x2026}, {"bull", '*'}, {"middot", '*'}, {"copy", 0xA9}, {"reg", 0xAE}, {"trade", 0x2122}, {"eacute", 0xE9}, {"egrave", 0xE8}, {"agrave", 0xE0}, {"aacute", 0xE1}, {"iacute", 0xED}, {"oacute", 0xF3}, {"uacute", 0xFA}, {"ntilde", 0xF1}, {"uuml", 0xFC}, {"ouml", 0xF6}, {"auml", 0xE4}, {"ccedil", 0xE7}, {NULL, 0}};
    *ok = 1;
    if (n >= 2 && name[0] == '#')
    {
        char tmp[16];
        if (n - 1 >= sizeof tmp)
        {
            *ok = 0;
            return 0;
        }
        memcpy(tmp, name + 1, n - 1);
        tmp[n - 1] = 0;
        return (uint32_t)((tmp[0] == 'x' || tmp[0] == 'X') ? strtoul(tmp + 1, NULL, 16) : strtoul(tmp, NULL, 10));
    }
    for (int i = 0; T[i].s; i++)
        if (strlen(T[i].s) == n && !memcmp(T[i].s, name, n))
            return T[i].cp;
    *ok = 0;
    return 0;
}

static int tag_is(const char *t, size_t n, const char *name) { return strlen(name) == n && !strncasecmp(t, name, n); }

static void html_text(const unsigned char *s, size_t n, Buf *o)
{
    size_t m;
    uint32_t *cp = to_cps(s, n, &m);
    char skip_tag[8] = "";
    size_t i = 0;
    while (i < m)
    {
        uint32_t c = cp[i];
        if (c == '<')
        {
            if (i + 3 < m && cp[i + 1] == '!' && cp[i + 2] == '-' && cp[i + 3] == '-') /* comment */
            {
                i += 4;
                while (i + 2 < m && !(cp[i] == '-' && cp[i + 1] == '-' && cp[i + 2] == '>'))
                    i++;
                i += 3;
                continue;
            }
            size_t j = i + 1;
            int closing = 0;
            char t[16];
            size_t tn = 0;
            if (j < m && cp[j] == '/')
            {
                closing = 1;
                j++;
            }
            while (j < m && tn < 15 && ((cp[j] < 128 && isalnum((int)cp[j]))))
                t[tn++] = (char)cp[j++];
            t[tn] = 0;
            while (j < m && cp[j] != '>')
                j++; /* to the end of the tag */
            i = j + 1;
            if (skip_tag[0]) /* inside script/style/head */
            {
                if (closing && tag_is(t, tn, skip_tag))
                    skip_tag[0] = 0;
                continue;
            }
            if (!closing && (tag_is(t, tn, "script") || tag_is(t, tn, "style") || tag_is(t, tn, "head") || tag_is(t, tn, "title")))
            {
                strcpy(skip_tag, t);
                for (char *q = skip_tag; *q; q++)
                    *q = (char)tolower(*q);
                continue;
            }
            if (tag_is(t, tn, "td") || tag_is(t, tn, "th"))
                buf_put(o, ' ');
            else if (tag_is(t, tn, "p") || tag_is(t, tn, "br") || tag_is(t, tn, "div") || tag_is(t, tn, "tr") ||
                     tag_is(t, tn, "li") || tag_is(t, tn, "table") || tag_is(t, tn, "ul") || tag_is(t, tn, "ol") ||
                     tag_is(t, tn, "blockquote") || tag_is(t, tn, "pre") || tag_is(t, tn, "hr") ||
                     (tn == 2 && (t[0] == 'h' || t[0] == 'H') && t[1] >= '1' && t[1] <= '6'))
                buf_put(o, '\n');
            continue;
        }
        if (skip_tag[0])
        {
            i++;
            continue;
        }
        if (c == '&') /* &name; or &#1234; */
        {
            size_t j = i + 1;
            char nm[16];
            size_t k = 0;
            while (j < m && k < 15 && cp[j] < 128 && (isalnum((int)cp[j]) || cp[j] == '#'))
                nm[k++] = (char)cp[j++];
            int ok;
            uint32_t v = (j < m && cp[j] == ';' && k) ? html_entity(nm, k, &ok) : (ok = 0);
            if (ok)
            {
                emit_cp(o, v);
                i = j + 1;
                continue;
            }
        }
        emit_cp(o, c);
        i++;
    }
    free(cp);
}

/* ------------------------------------------------------------------ one file */

static unsigned char *read_file(const char *path, size_t *n)
{
    FILE *f = fopen(path, "rb");
    if (!f)
        return NULL;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz < 0 || sz > (512L << 20))
    {
        fclose(f);
        return NULL;
    }
    unsigned char *b = malloc((size_t)sz + 1);
    *n = fread(b, 1, (size_t)sz, f);
    fclose(f);
    return b;
}

static int ext_is(const char *name, const char *ext)
{
    size_t a = strlen(name), b = strlen(ext);
    return a > b + 1 && name[a - b - 1] == '.' && !strcasecmp(name + a - b, ext);
}

/* Read one document and return its cleaned UTF-8 text in *out. 0 = ok, -1 = could not be read.
 * The kind is decided by the CONTENT first (some ".doc" files are really RTF or plain text). */
static int convert_file(const char *path, Buf *out)
{
    size_t n = 0;
    unsigned char *d = read_file(path, &n);
    int rc = 0;
    if (!d)
        return -1;
    if (n >= 8 && d[0] == 0xD0 && d[1] == 0xCF && d[2] == 0x11 && d[3] == 0xE0)
        rc = word_text(d, n, out);
    else if (n >= 5 && !memcmp(d, "{\\rtf", 5))
        rtf_text(d, n, out);
    else if (ext_is(path, "htm") || ext_is(path, "html"))
        html_text(d, n, out);
    else if (ext_is(path, "cha")) /* CHILDES transcript: parent = User, child = Assistant (childes.c) */
    {
        char *dlg = cha_to_dialogue(d, n, 6, train_options.reverse_roles);
        size_t m;
        uint32_t *cp = to_cps((unsigned char *)dlg, strlen(dlg), &m);
        for (size_t i = 0; i < m; i++)
            emit_cp(out, cp[i]);
        free(cp);
        free(dlg);
    }
    else
    {
        size_t m;
        uint32_t *cp = to_cps(d, n, &m);
        for (size_t i = 0; i < m; i++)
            emit_cp(out, cp[i]);
        free(cp);
    }
    free(d);
    if (rc == 0)
        clean_text(out);
    return rc;
}

/* ------------------------------------------------------------------ the folder tree */

typedef struct
{
    char *out;
    Buf t;
} Doc; /* out = where its .txt file goes (NULL: not written) */

typedef struct
{
    size_t min_chars;
    const char *dst;
    uint64_t *seen;
    size_t seen_cap, seen_n; /* hashes of the documents kept so far (exact-duplicate check) */
    Doc *docs;
    size_t ndocs, cdocs; /* ALL documents stay in memory: the boilerplate pass needs to see them all */
    long files, tiny, dups, failed;
} Conv;

static int seen_add(Conv *s, uint64_t h) /* open addressing; 0 is the empty marker; returns 1 if already present */
{
    if (!h)
        h = 1;
    if (s->seen_n * 2 >= s->seen_cap)
    {
        size_t nc = s->seen_cap ? s->seen_cap * 2 : 1 << 12;
        uint64_t *t = calloc(nc, sizeof *t);
        for (size_t i = 0; i < s->seen_cap; i++)
            if (s->seen[i])
            {
                size_t k = s->seen[i] & (nc - 1);
                while (t[k])
                    k = (k + 1) & (nc - 1);
                t[k] = s->seen[i];
            }
        free(s->seen);
        s->seen = t;
        s->seen_cap = nc;
    }
    size_t k = h & (s->seen_cap - 1);
    while (s->seen[k])
    {
        if (s->seen[k] == h)
            return 1;
        k = (k + 1) & (s->seen_cap - 1);
    }
    s->seen[k] = h;
    s->seen_n++;
    return 0;
}

static void mkpath(const char *path) /* mkdir -p */
{
    char tmp[4096];
    snprintf(tmp, sizeof tmp, "%s", path);
    for (char *p = tmp + 1; *p; p++)
        if (*p == '/')
        {
            *p = 0;
            mkdir(tmp, 0777);
            *p = '/';
        }
    mkdir(tmp, 0777);
}

static int cmp_name(const void *a, const void *b) { return strcmp(*(char *const *)a, *(char *const *)b); }

/* Depth-first walk in sorted order (the same order on every run). Every readable document is converted,
 * cleaned and kept in cv->docs unless it is a duplicate or too short. */
static void walk(Conv *cv, const char *src, const char *dst)
{
    DIR *d = opendir(src);
    if (!d)
    {
        fprintf(stderr, "cannot open %s\n", src);
        return;
    }
    char **names = NULL;
    size_t nn = 0, cap = 0;
    struct dirent *e;
    while ((e = readdir(d)))
    {
        if (e->d_name[0] == '.')
            continue;
        if (nn == cap)
        {
            cap = cap ? cap * 2 : 64;
            names = realloc(names, cap * sizeof *names);
        }
        names[nn++] = strdup(e->d_name);
    }
    closedir(d);
    qsort(names, nn, sizeof *names, cmp_name);
    for (size_t i = 0; i < nn; i++)
    {
        char sp[4096], dp[4096];
        struct stat st;
        snprintf(sp, sizeof sp, "%s/%s", src, names[i]);
        if (lstat(sp, &st) == 0 && S_ISDIR(st.st_mode))
        {
            snprintf(dp, sizeof dp, "%s/%s", dst, names[i]);
            walk(cv, sp, dp);
        }
        else if (lstat(sp, &st) == 0 && S_ISREG(st.st_mode) &&
                 (ext_is(names[i], "doc") || ext_is(names[i], "txt") || ext_is(names[i], "rtf") ||
                  ext_is(names[i], "htm") || ext_is(names[i], "html") || ext_is(names[i], "cha")))
        {
            cv->files++;
            if (cv->files % 500 == 0)
            {
                fprintf(stderr, "\rreading: %ld files...", cv->files);
                fflush(stderr);
            }
            Buf t = {0};
            if (convert_file(sp, &t) != 0)
            {
                cv->failed++;
                fprintf(stderr, "\nfailed: %s\n", sp);
                free(t.p);
            }
            else if (t.n < cv->min_chars)
            {
                cv->tiny++;
                free(t.p);
            }
            else if (seen_add(cv, fnv1a(t.p, t.n)))
            {
                cv->dups++;
                free(t.p);
            }
            else
            {
                if (cv->ndocs == cv->cdocs)
                {
                    cv->cdocs = cv->cdocs ? cv->cdocs * 2 : 1024;
                    cv->docs = realloc(cv->docs, cv->cdocs * sizeof *cv->docs);
                }
                Doc *dc = &cv->docs[cv->ndocs++];
                dc->t = t;
                dc->out = NULL;
                if (cv->dst)
                {
                    snprintf(dp, sizeof dp, "%s/%s%s", dst, names[i], ext_is(names[i], "txt") ? "" : ".txt");
                    dc->out = strdup(dp);
                }
            }
        }
        free(names[i]);
    }
    free(names);
}

/* ------------------------------------------------------------------ repeated headers and footers */

/* Boilerplate = a line (a paragraph, in these files) that appears, word for word, in many DIFFERENT
 * documents: copyright notices, "All rights reserved", mailing addresses, subscription blurbs,
 * "Back to top". A model trained on it just memorises it and recites it. We count, for every line of at
 * least BOILER_MINLEN characters, in how many documents it occurs (a line repeated inside one document
 * counts once); lines found in at least `thr` documents are deleted from every document.
 * Short lines are never touched ("Amen.", chapter titles and so on legitimately repeat). */
#define BOILER_MINLEN 25
typedef struct
{
    uint64_t h;
    uint32_t cnt, last, len;
    const unsigned char *p;
} LineE;
/* Dialogue lines ("User: ..." / "Assistant: ...", e.g. from CHILDES) are never boilerplate: the same question or answer
 * recurring across many conversations is exactly what a conversation model should learn. */
static int is_dialogue_line(const unsigned char *p, size_t len)
{
    return (len > 6 && !memcmp(p, "User: ", 6)) || (len > 11 && !memcmp(p, "Assistant: ", 11));
}

/* Digits are treated as equal, so "(c) 2004 Foo. All rights reserved" and "(c) 2001 Foo. ..." or
 * "Page 3 of 12" / "Page 4 of 12" count as the same line. */
static uint64_t line_hash(const unsigned char *p, size_t n)
{
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < n; i++)
    {
        h ^= (p[i] >= '0' && p[i] <= '9') ? '0' : p[i];
        h *= 1099511628211ULL;
    }
    return h | 1; /* never 0 */
}
static int line_same(const unsigned char *a, const unsigned char *b, size_t n)
{
    for (size_t i = 0; i < n; i++)
        if (a[i] != b[i] && !(a[i] >= '0' && a[i] <= '9' && b[i] >= '0' && b[i] <= '9'))
            return 0;
    return 1;
}
static LineE *line_find(LineE *tab, size_t cap, uint64_t h, const unsigned char *p, size_t len)
{
    size_t k = h & (cap - 1);
    while (tab[k].len)
    {
        if (tab[k].h == h && tab[k].len == len && line_same(tab[k].p, p, len))
            return &tab[k];
        k = (k + 1) & (cap - 1);
    }
    return &tab[k]; /* the empty slot where it would go */
}

static int cmp_line_cnt(const void *a, const void *b)
{
    const LineE *x = *(LineE *const *)a, *y = *(LineE *const *)b;
    return x->cnt < y->cnt ? 1 : x->cnt > y->cnt ? -1
                                                 : 0;
}

static void strip_boilerplate(Conv *cv, int min_docs)
{
    size_t nlines = 0;
    for (size_t d = 0; d < cv->ndocs; d++)
        for (size_t i = 0; i < cv->docs[d].t.n; i++)
            nlines += cv->docs[d].t.p[i] == '\n';
    size_t cap = 1 << 12;
    while (cap < 2 * (nlines + cv->ndocs + 1))
        cap <<= 1;
    LineE *tab = calloc(cap, sizeof *tab);
    uint32_t thr = (uint32_t)(cv->ndocs * 3 / 1000);
    if (thr < (uint32_t)min_docs)
        thr = (uint32_t)min_docs;
    /* pass 1: count the number of documents containing each long line */
    for (size_t d = 0; d < cv->ndocs; d++)
    {
        const unsigned char *p = cv->docs[d].t.p, *end = p + cv->docs[d].t.n;
        while (p < end)
        {
            const unsigned char *nl = memchr(p, '\n', (size_t)(end - p));
            size_t len = nl ? (size_t)(nl - p) : (size_t)(end - p);
            if (len >= BOILER_MINLEN && !is_dialogue_line(p, len))
            {
                uint64_t h = line_hash(p, len);
                LineE *e = line_find(tab, cap, h, p, len);
                if (!e->len)
                {
                    e->h = h;
                    e->len = (uint32_t)len;
                    e->p = p;
                    e->cnt = 1;
                    e->last = (uint32_t)d;
                }
                else if (e->last != (uint32_t)d)
                {
                    e->cnt++;
                    e->last = (uint32_t)d;
                }
            }
            p += len + 1;
        }
    }
    /* show what will be removed, most frequent first, so the user can judge the threshold */
    size_t nb = 0;
    for (size_t k = 0; k < cap; k++)
        nb += tab[k].len && tab[k].cnt >= thr;
    if (!nb)
    {
        printf("boilerplate: no line occurs in %u or more documents\n", thr);
        free(tab);
        return;
    }
    LineE **bl = malloc(nb * sizeof *bl);
    nb = 0;
    for (size_t k = 0; k < cap; k++)
        if (tab[k].len && tab[k].cnt >= thr)
            bl[nb++] = &tab[k];
    qsort(bl, nb, sizeof *bl, cmp_line_cnt);
    printf("boilerplate: %zu distinct lines occur in >= %u documents; most common:\n", nb, thr);
    for (size_t i = 0; i < nb && i < 12; i++)
        printf("  %5u x  %.*s%s\n", bl[i]->cnt, bl[i]->len > 90 ? 90 : (int)bl[i]->len, (const char *)bl[i]->p, bl[i]->len > 90 ? "..." : "");
    free(bl);
    /* pass 2: rebuild every document without those lines */
    size_t removed = 0, bytes = 0;
    unsigned char **old = malloc((cv->ndocs + 1) * sizeof *old); /* the table points into the old texts: free them only at the end */
    for (size_t d = 0; d < cv->ndocs; d++)
    {
        Buf *t = &cv->docs[d].t;
        Buf n = {0};
        const unsigned char *p = t->p, *end = p + t->n;
        while (p < end)
        {
            const unsigned char *nl = memchr(p, '\n', (size_t)(end - p));
            size_t len = nl ? (size_t)(nl - p) : (size_t)(end - p);
            int drop = 0;
            if (len >= BOILER_MINLEN && !is_dialogue_line(p, len))
            {
                LineE *e = line_find(tab, cap, line_hash(p, len), p, len);
                drop = e->len && e->cnt >= thr;
            }
            if (drop)
            {
                removed++;
                bytes += len;
            }
            else
            {
                for (size_t i = 0; i < len; i++)
                    buf_put(&n, p[i]);
                buf_put(&n, '\n');
            }
            p += len + 1;
        }
        old[d] = t->p;
        *t = n;
        clean_text(t);
    }
    for (size_t d = 0; d < cv->ndocs; d++)
        free(old[d]);
    free(old);
    printf("boilerplate: removed %zu lines (%.1f MB)\n", removed, (double)bytes / 1e6);
    free(tab);
}

/* Read src, drop duplicates and boilerplate, shuffle. The documents are left in cv. */
static void collect(Conv *cv, const char *src, const char *dst, int min_chars, int boiler)
{
    memset(cv, 0, sizeof *cv);
    cv->min_chars = (size_t)(min_chars < 0 ? 0 : min_chars);
    cv->dst = dst;
    walk(cv, src, dst);
    fprintf(stderr, "\r                          \r");
    if (boiler > 0 && cv->ndocs)
        strip_boilerplate(cv, boiler);
    rng_state = 1337; /* fixed seed: the same shuffle every run */
    for (size_t i = cv->ndocs; i > 1; i--)
    {
        size_t j = rnd32() % i;
        Doc t = cv->docs[i - 1];
        cv->docs[i - 1] = cv->docs[j];
        cv->docs[j] = t;
    }
}

static void conv_free(Conv *cv)
{
    for (size_t i = 0; i < cv->ndocs; i++)
    {
        free(cv->docs[i].t.p);
        free(cv->docs[i].out);
    }
    free(cv->docs);
    free(cv->seen);
}

/* Convert everything under src into text files under dst (mirrored folders). With combine != NULL also
 * write all documents, shuffled, to that one file. boiler = remove lines found in at least that many
 * documents (0 = keep everything). Returns 0 on success. */
int convert_tree(const char *src, const char *dst, const char *combine, int min_chars, int boiler)
{
    Conv cv;
    collect(&cv, src, dst, min_chars, boiler);
    double chars = 0;
    size_t kept = 0;
    for (size_t i = 0; i < cv.ndocs; i++)
    {
        Doc *d = &cv.docs[i];
        if (d->t.n < cv.min_chars)
        {
            cv.tiny++;
            continue;
        } /* emptied by the boilerplate pass */
        char dir[4096];
        snprintf(dir, sizeof dir, "%s", d->out);
        char *sl = strrchr(dir, '/');
        if (sl)
            *sl = 0;
        mkpath(dir);
        FILE *f = fopen(d->out, "wb");
        if (f)
        {
            fwrite(d->t.p, 1, d->t.n, f);
            fputc('\n', f);
            fclose(f);
        }
        chars += (double)d->t.n;
        kept++;
    }
    if (combine)
    {
        FILE *f = fopen(combine, "wb");
        if (!f)
        {
            fprintf(stderr, "cannot write %s\n", combine);
            conv_free(&cv);
            return 1;
        }
        for (size_t i = 0; i < cv.ndocs; i++)
            if (cv.docs[i].t.n >= cv.min_chars)
            {
                fwrite(cv.docs[i].t.p, 1, cv.docs[i].t.n, f);
                fputs("\n\n", f);
            }
        fclose(f);
    }
    printf("convert: %ld files read, %zu written (%.1f MB of text), %ld too short, %ld duplicates, %ld failed\n",
           cv.files, kept, chars / 1e6, cv.tiny, cv.dups, cv.failed);
    if (combine)
        printf("convert: combined file %s\n", combine);
    conv_free(&cv);
    return 0;
}

/* Training straight from a folder: the same pipeline, but the text is returned in memory (malloc'ed,
 * documents shuffled and separated by blank lines) instead of being written. NULL if nothing was found. */
unsigned char *corpus_from_dir(const char *dir, size_t *n)
{
    Conv cv;
    collect(&cv, dir, NULL, 200, 20);
    Buf all = {0};
    for (size_t i = 0; i < cv.ndocs; i++)
    {
        if (cv.docs[i].t.n < cv.min_chars)
            continue;
        for (size_t k = 0; k < cv.docs[i].t.n; k++)
            buf_put(&all, cv.docs[i].t.p[k]);
        buf_put(&all, '\n');
        buf_put(&all, '\n');
    }
    printf("corpus: %ld files read, %.1f MB of text from %s\n", cv.files, (double)all.n / 1e6, dir);
    conv_free(&cv);
    *n = all.n;
    if (!all.n)
    {
        free(all.p);
        return NULL;
    }
    return all.p;
}
