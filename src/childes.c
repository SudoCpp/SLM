/*
 * childes.c - read CHAT transcripts (.cha files, the CHILDES / TalkBank format) of parents talking with a child and
 *             rewrite them as "User:" / "Assistant:" dialogue: the ADULT is the User, the CHILD is the Assistant.
 *
 * Why: a model trained on this learns to answer the way a young child answers, in short, simple sentences, which is a
 * good place to start before it learns more complex language (see the staged training in the README).
 * Used automatically when a folder given to --convert, --data or /train contains .cha files (doc2txt.c).
 *
 * The CHAT format, as far as it matters here
 *     @Participants:	CHI Ross Target_Child, MOT Mary Mother      who speaks, as "CODE [Name] Role", comma separated
 *     *MOT:	what do you want ?                                   a "main tier": * + speaker code + colon + a tab + the words
 *     %mor:	pro:wh|what ...                                      a "dependent tier" (grammar analysis): ignored
 *     *CHI:	more juice please .                                  a long utterance may continue on lines that start with a tab
 * Inside an utterance there are annotations that are not speech and are removed:
 *     [ ... ]  comments and corrections ([/] retracing, [: word] replacement ...)     < and >  delimit a group a [..] refers to
 *     xxx yyy www  unintelligible / untranscribed     &=laughs &-um &uh  gestures and fillers     0word  an omitted word
 *     (.) (..)  pauses     +... +/. +"  special sentence endings     ^ : (inside words)   lengthening, pauses
 *     word@c   word-class marker (the @... is dropped)     ice_cream  compound (becomes "ice cream")     \x15 1000_2000 \x15  timing marks
 * CHAT text is lower case without capitals, so each utterance is given a capital letter, "i" becomes "I", spaces before
 * . ? ! , are removed and an ending . is added if there is none.
 *
 * Turn building: consecutive utterances by adults are merged into one User turn, consecutive utterances by the child into one
 * Assistant turn. A pair is written as one User line and one Assistant line (each on a single line, as the answer-only loss
 * expects). The child's words are kept only when an adult spoke first, so every Assistant line has something it answers.
 * REVERSED ROLES (--reverse-roles, /set reverse 1): the other way round. The child is the User and the adult the Assistant,
 * so the model learns what a parent says in reply to a child; adult words are kept only after the child spoke first.
 * Other children (siblings, playmates) are skipped. Every `per_block` pairs a blank line ends the "conversation".
 */
#include "sgpt.h"

typedef struct
{
    char *p;
    size_t n, cap;
} Str;

static void s_put(Str *s, char c)
{
    if (s->n + 2 > s->cap)
    {
        s->cap = s->cap ? s->cap * 2 : 256;
        s->p = realloc(s->p, s->cap);
        if (!s->p)
        {
            fprintf(stderr, "out of memory\n");
            exit(1);
        }
    }
    s->p[s->n++] = c;
    s->p[s->n] = 0;
}
static void s_puts(Str *s, const char *t)
{
    while (*t)
        s_put(s, *t++);
}

/* ---- who is who ---- */
typedef struct
{
    char code[16];
    int kind;
} Speaker; /* kind: 0 adult (User), 1 target child (Assistant), 2 other child (skipped) */

static int role_kind(const char *role)
{
    char r[64];
    size_t i = 0;
    for (; role[i] && i < 63; i++)
        r[i] = (char)tolower((unsigned char)role[i]);
    r[i] = 0;
    if (!strcmp(r, "target_child"))
        return 1;
    static const char *other[] = {"child", "sibling", "brother", "sister", "playmate", "peer", "cousin", "friend", "subject", NULL};
    for (int k = 0; other[k]; k++)
        if (strstr(r, other[k]))
            return 2;
    return 0; /* mother, father, investigator, grandmother, teacher ... */
}

/* "@Participants: CHI Ross Target_Child, MOT Mary Mother"  ->  speaker table.
 * Each entry is "CODE [Name] Role": the code is the first word and the role is the last one. */
static int parse_participants(const char *line, Speaker *sp, int max)
{
    int n = 0;
    char buf[1024], *save1 = NULL;
    snprintf(buf, sizeof buf, "%s", line);
    for (char *ent = strtok_r(buf, ",", &save1); ent && n < max; ent = strtok_r(NULL, ",", &save1))
    {
        char *w[8], *save2 = NULL;
        int nw = 0;
        for (char *t = strtok_r(ent, " \t", &save2); t && nw < 8; t = strtok_r(NULL, " \t", &save2))
            w[nw++] = t;
        if (nw < 2)
            continue; /* a code and at least a role */
        snprintf(sp[n].code, sizeof sp[n].code, "%s", w[0]);
        sp[n].kind = role_kind(w[nw - 1]);
        n++;
    }
    return n;
}

/* ---- cleaning one utterance ---- */
static int symbol_len(const char *p) /* decorative UTF-8 symbols of CHAT: arrows, brackets, ... */
{
    static const char *sym[] = {"\xE2\x86\x91", "\xE2\x86\x93", "\xE2\x89\xA0", "\xE2\x80\xA1", "\xE2\x80\x9E", "\xE2\x80\xB9",
                                "\xE2\x80\xBA", "\xE2\x8C\x88", "\xE2\x8C\x89", "\xE2\x8C\x8A", "\xE2\x8C\x8B", "\xCB\x88", "\xCB\x8C", NULL};
    for (int k = 0; sym[k]; k++)
        if (!strncmp(p, sym[k], strlen(sym[k])))
            return (int)strlen(sym[k]);
    return 0;
}

/* in: the text after "*CHI:\t".  out: a clean sentence, or an empty string if nothing was said. */
static void clean_utterance(const char *in, Str *out)
{
    size_t n = strlen(in);
    char *t = malloc(n + 2);
    size_t w = 0;
    int br = 0, bullet = 0;
    for (size_t i = 0; i < n; i++) /* pass 1: drop timing marks, [...] groups and < > */
    {
        unsigned char c = (unsigned char)in[i];
        if (c == 0x15)
        {
            bullet = !bullet;
            continue;
        }
        if (bullet)
            continue;
        if (c == '[')
        {
            br++;
            t[w++] = ' ';
            continue;
        }
        if (c == ']')
        {
            if (br)
                br--;
            t[w++] = ' ';
            continue;
        }
        if (br)
            continue;
        int sl = symbol_len(in + i);
        if (sl)
        {
            i += (size_t)sl - 1;
            continue;
        }
        t[w++] = (c == '<' || c == '>') ? ' ' : (char)c;
    }
    t[w] = 0;
    Str u = {0};
    for (char *tok = strtok(t, " \t\r\n"); tok; tok = strtok(NULL, " \t\r\n")) /* pass 2: word by word */
    {
        if (!strcmp(tok, "xxx") || !strcmp(tok, "yyy") || !strcmp(tok, "www"))
            continue;
        if (tok[0] == '&' || tok[0] == '+')
            continue; /* gestures, fillers, special endings */
        if (tok[0] == '0' && (tok[1] == 0 || isalpha((unsigned char)tok[1])))
            continue; /* omitted word */
        if (tok[0] == '(' && strspn(tok, "().") == strlen(tok))
            continue; /* a pause: (.) (..) (...) */
        char word[128];
        size_t k = 0;
        for (size_t i = 0; tok[i] && k < sizeof word - 2; i++)
        {
            unsigned char c = (unsigned char)tok[i];
            if (c == '(' || c == ')' || c == ':' || c == '^' || c == '~')
                continue;
            if (c == '@' && i > 0)
                break; /* word@c, word@s:eng */
            word[k++] = c == '_' ? ' ' : (char)c;
        }
        word[k] = 0;
        int has_alnum = 0;
        for (size_t i = 0; word[i]; i++)
            if (isalnum((unsigned char)word[i]))
                has_alnum = 1;
        if (!has_alnum && strcmp(word, ".") && strcmp(word, "?") && strcmp(word, "!") && strcmp(word, ","))
            continue; /* "(.)" and the like */
        if (!strcmp(word, "i") || !strncmp(word, "i'", 2))
            word[0] = 'I'; /* the pronoun */
        if (u.n)
            s_put(&u, ' ');
        s_puts(&u, word);
    }
    /* tidy: no space before . ? ! , ; at most one "." in a row */
    Str v = {0};
    for (size_t i = 0; i < u.n; i++)
    {
        char c = u.p[i];
        if (c == ' ' && i + 1 < u.n && strchr(".?!,", u.p[i + 1]))
            continue;
        if (c == '.' && v.n && v.p[v.n - 1] == '.')
            continue;
        s_put(&v, c);
    }
    int alpha = 0;
    for (size_t i = 0; i < v.n; i++)
        if (isalpha((unsigned char)v.p[i]))
        {
            alpha = 1;
            break;
        }
    if (alpha)
    {
        for (size_t i = 0; i < v.n; i++)
            if (isalpha((unsigned char)v.p[i]))
            {
                v.p[i] = (char)toupper((unsigned char)v.p[i]);
                break;
            }
        if (!strchr(".?!", v.p[v.n - 1]))
            s_put(&v, '.');
        s_puts(out, v.p);
    }
    free(t);
    free(u.p);
    free(v.p);
}

/* ---- the whole transcript ---- */
typedef struct
{
    Str user, asst;
    Str *out;
    int count, per_block, user_kind, asst_kind;
} Dlg; /* kinds: 0 adult, 1 child */

static void flush_pair(Dlg *d)
{
    if (d->user.n && d->asst.n)
    {
        s_puts(d->out, "User: ");
        s_puts(d->out, d->user.p);
        s_puts(d->out, "\nAssistant: ");
        s_puts(d->out, d->asst.p);
        s_put(d->out, '\n');
        if (++d->count % d->per_block == 0)
            s_put(d->out, '\n');
    }
    d->user.n = d->asst.n = 0;
    if (d->user.p)
        d->user.p[0] = 0;
    if (d->asst.p)
        d->asst.p[0] = 0;
}

static void add_utterance(Dlg *d, int kind, const char *raw)
{
    Str u = {0};
    clean_utterance(raw, &u);
    if (u.n)
    {
        if (kind == d->user_kind) /* the User side speaks: starts a new pair once the other side has answered */
        {
            if (d->asst.n)
                flush_pair(d);
            if (d->user.n)
                s_put(&d->user, ' ');
            s_puts(&d->user, u.p);
        }
        else if (kind == d->asst_kind && d->user.n) /* the Assistant side, answering */
        {
            if (d->asst.n)
                s_put(&d->asst, ' ');
            s_puts(&d->asst, u.p);
        }
    }
    free(u.p);
}

/* Convert one transcript. Returns a malloc'ed string (possibly empty), never NULL. per_block <= 0 means 6.
 * reverse = 0: adult = User, child = Assistant (the model learns to answer like a child).
 * reverse = 1: child = User, adult = Assistant (the model learns to answer a child like a parent would). */
char *cha_to_dialogue(const unsigned char *data, size_t n, int per_block, int reverse)
{
    Str out = {0};
    s_put(&out, 0);
    out.n = 0;
    out.p[0] = 0;
    Dlg d;
    memset(&d, 0, sizeof d);
    d.out = &out;
    d.per_block = per_block > 0 ? per_block : 6;
    d.user_kind = reverse ? 1 : 0;
    d.asst_kind = reverse ? 0 : 1;
    Speaker sp[16];
    int nsp = 0;
    Str cur = {0}, part = {0};
    int mode = 0, cur_kind = 0; /* mode: 0 ignore, 1 collecting a main tier, 2 collecting @Participants */
    size_t i = 0;
    while (i <= n)
    {
        size_t e = i;
        while (e < n && data[e] != '\n')
            e++;
        size_t len = e - i;
        if (len && data[i + len - 1] == '\r')
            len--;
        char *line = malloc(len + 1);
        memcpy(line, data + i, len);
        line[len] = 0;
        int at_end = (i == n);
        if (line[0] == '\t' || (line[0] == ' ' && mode)) /* continuation of the previous tier */
        {
            if (mode == 1)
            {
                s_put(&cur, ' ');
                s_puts(&cur, line);
            }
            else if (mode == 2)
            {
                s_put(&part, ' ');
                s_puts(&part, line);
            }
        }
        else
        {
            if (mode == 1 && cur.n)
                add_utterance(&d, cur_kind, cur.p); /* the previous main tier is complete */
            if (mode == 2 && part.n)
                nsp = parse_participants(part.p, sp, 16);
            cur.n = part.n = 0;
            if (cur.p)
                cur.p[0] = 0;
            if (part.p)
                part.p[0] = 0;
            mode = 0;
            if (line[0] == '*')
            {
                char *colon = strchr(line, ':');
                if (colon)
                {
                    *colon = 0;
                    const char *code = line + 1;
                    cur_kind = !strcmp(code, "CHI") ? 1 : 0;
                    for (int k = 0; k < nsp; k++)
                        if (!strcmp(sp[k].code, code))
                            cur_kind = sp[k].kind;
                    char *text = colon + 1;
                    while (*text == '\t' || *text == ' ')
                        text++;
                    s_puts(&cur, text);
                    mode = cur_kind == 2 ? 0 : 1;
                }
            }
            else if (!strncmp(line, "@Participants:", 14))
            {
                s_puts(&part, line + 14);
                mode = 2;
            }
        }
        free(line);
        if (at_end)
            break;
        i = e + 1;
    }
    flush_pair(&d);
    if (d.count % d.per_block != 0)
        s_put(&out, '\n');
    free(cur.p);
    free(part.p);
    free(d.user.p);
    free(d.asst.p);
    return out.p;
}
