/*
 * facts.c - a small fact database the model READS instead of memorizing (retrieval).
 *
 * A model with a few million weights learns "My name is Casey" only by seeing it thousands of times, and changing
 * it means retraining. Here the facts live in a SQLite table instead:
 *
 *      facts(key TEXT PRIMARY KEY, value TEXT, keywords TEXT)        e.g.  name | Casey | name,called,who are you
 *
 * Before each reply in talk mode, facts_select() picks the facts whose KEYWORDS appear in the user's question (or in the
 * previous user line, so follow-ups like "how old is he?" still work) and the program puts them at the TOP of the prompt:
 *
 *      Facts: name=Casey; age=six; teacher=Mr. Davis
 *      User: What is your name?
 *      Assistant: My name is Casey.
 *
 * The model is TRAINED (tools/gen_fact_dialog.py) on conversations like this with random facts, so it learns the skill
 * "copy the answer from the Facts line", and "I do not know" when the fact is not there. Then a new teacher, a birthday
 * or a different child's name is a database edit (/fact set), not a training run.
 *
 * The matching rule is deliberately simple and MUST stay identical to select_facts() in tools/gen_fact_dialog.py, because
 * the model only works if the prompts it sees at run time look like the ones it was trained on:
 *   - lowercase the text, turn every non-alphanumeric run into one space, pad with a space on both sides
 *   - a fact is selected when any of its keywords (comma separated, may be several words) appears as whole words
 *   - at most 6 facts and 240 bytes, in the order they were added; none selected = no Facts line at all
 * Without -DHAVE_DB (USE_DB=ON in CMake) every function here is a stub.
 */
#include "sgpt.h"

#define MAXSEL 6
#define MAXFACTBYTES 240

#ifdef HAVE_DB
/* Default keywords for the well-known keys (copy: tools/gen_fact_dialog.py, KEYWORDS). Any other key uses its own name. */
static const char *const DEFKW[][2] =
    {
        {"name", "name,called,who are you"}, {"age", "old,age,birthday"}, {"grade", "grade"}, {"teacher", "teacher"}, {"town", "live,town,home,city"}, {"state", "state,live"}, {"brother", "brother"}, {"brother_age", "brother"}, {"mother", "mother,mama,mom"}, {"father", "father,daddy,dad"}, {"dog", "dog,puppy"}, {"cat", "cat,kitten"}, {"horse", "horse,pony"}, {"favorite_food", "favorite"}, {"best_friend", "friend,friends"}, {NULL, NULL}};

/* lowercase, non-alphanumerics -> single spaces, one space at each end. */
static void normalize(const char *in, char *out, size_t n)
{
    size_t k = 0;
    if (n < 3)
    {
        if (n)
            out[0] = 0;
        return;
    }
    out[k++] = ' ';
    for (const char *p = in; *p && k + 2 < n; p++)
    {
        if (isalnum((unsigned char)*p))
            out[k++] = (char)tolower((unsigned char)*p);
        else if (out[k - 1] != ' ')
            out[k++] = ' ';
    }
    if (out[k - 1] != ' ')
        out[k++] = ' ';
    out[k] = 0;
}
/* does the comma separated keyword list match (as whole words) somewhere in the normalized text? */
static int kw_match(const char *kw, const char *text)
{
    char buf[200];
    snprintf(buf, sizeof buf, "%s", kw);
    for (char *w = strtok(buf, ","); w; w = strtok(NULL, ","))
    {
        char nw[100], pat[110];
        normalize(w, nw, sizeof nw);
        snprintf(pat, sizeof pat, "%s", nw); /* nw is " word " already */
        if (strlen(pat) > 2 && strstr(text, pat))
            return 1;
    }
    return 0;
}

static sqlite3 *fdb;
static int f_on;

static int fexec(const char *sql)
{
    char *e = NULL;
    int r = sqlite3_exec(fdb, sql, NULL, NULL, &e);
    if (r)
    {
        fprintf(stderr, "facts: %s\n", e);
        sqlite3_free(e);
    }
    return r;
}

/* Use this open database for facts (creates the table). Pass NULL to detach. */
void facts_use(sqlite3 *db)
{
    fdb = db;
    if (!db)
        return;
    fexec("CREATE TABLE IF NOT EXISTS facts (key TEXT PRIMARY KEY, value TEXT NOT NULL, keywords TEXT NOT NULL);");
}
void facts_enable(int on) { f_on = on; }
int facts_enabled(void) { return fdb && f_on; }

static int valid_key(const char *k)
{
    if (!*k || strlen(k) > 30)
        return 0;
    for (; *k; k++)
        if (!(islower((unsigned char)*k) || isdigit((unsigned char)*k) || *k == '_'))
            return 0;
    return 1;
}
/* Add or change a fact. kw = comma separated keywords, or NULL to keep the old ones / use the defaults. 0 = ok. */
int facts_set(const char *key, const char *value, const char *kw)
{
    if (!fdb)
        return 1;
    if (!valid_key(key))
    {
        fprintf(stderr, "fact keys use only a-z, 0-9 and _ (e.g. teacher, brother_age)\n");
        return 1;
    }
    if (!*value || strlen(value) > 80 || strchr(value, ';') || strchr(value, '\n'))
    {
        fprintf(stderr, "a fact value is 1..80 characters with no ';' and no line break\n");
        return 1;
    }
    char def[100];
    snprintf(def, sizeof def, "%s", key);
    for (char *p = def; *p; p++)
        if (*p == '_')
            *p = ' ';
    for (int i = 0; DEFKW[i][0]; i++)
        if (!strcmp(DEFKW[i][0], key))
        {
            snprintf(def, sizeof def, "%s", DEFKW[i][1]);
            break;
        }
    sqlite3_stmt *st;
    sqlite3_prepare_v2(fdb, "SELECT keywords FROM facts WHERE key=?", -1, &st, NULL);
    sqlite3_bind_text(st, 1, key, -1, SQLITE_STATIC);
    char old[200] = "";
    if (sqlite3_step(st) == SQLITE_ROW)
        snprintf(old, sizeof old, "%s", (const char *)sqlite3_column_text(st, 0));
    sqlite3_finalize(st);
    const char *use = kw && *kw ? kw : *old ? old
                                            : def;
    sqlite3_prepare_v2(fdb, "INSERT INTO facts(key,value,keywords) VALUES(?,?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value, keywords=excluded.keywords", -1, &st, NULL);
    sqlite3_bind_text(st, 1, key, -1, SQLITE_STATIC);
    sqlite3_bind_text(st, 2, value, -1, SQLITE_STATIC);
    sqlite3_bind_text(st, 3, use, -1, SQLITE_STATIC);
    int r = sqlite3_step(st) != SQLITE_DONE;
    sqlite3_finalize(st);
    return r;
}
int facts_del(const char *key)
{
    if (!fdb)
        return 1;
    sqlite3_stmt *st;
    sqlite3_prepare_v2(fdb, "DELETE FROM facts WHERE key=?", -1, &st, NULL);
    sqlite3_bind_text(st, 1, key, -1, SQLITE_STATIC);
    sqlite3_step(st);
    sqlite3_finalize(st);
    return sqlite3_changes(fdb) == 0;
}
int facts_clear(void) { return fdb ? fexec("DELETE FROM facts;") : 1; }
/* Print every fact; returns how many. */
int facts_list(void)
{
    if (!fdb)
        return 0;
    sqlite3_stmt *st;
    sqlite3_prepare_v2(fdb, "SELECT key,value,keywords FROM facts ORDER BY rowid", -1, &st, NULL);
    int n = 0;
    while (sqlite3_step(st) == SQLITE_ROW)
    {
        printf("  %-14s = %-28s (keywords: %s)\n", sqlite3_column_text(st, 0), sqlite3_column_text(st, 1), sqlite3_column_text(st, 2));
        n++;
    }
    sqlite3_finalize(st);
    return n;
}
/* Build the "Facts: k=v; k=v\n" line for a question (q2 = the previous user line, may be NULL). out is "" when nothing matches.
 * Returns the number of facts selected. */
int facts_select(const char *q1, const char *q2, char *out, size_t outn)
{
    out[0] = 0;
    if (!facts_enabled())
        return 0;
    char text[1200], a[600], b[600];
    normalize(q1 ? q1 : "", a, sizeof a);
    normalize(q2 ? q2 : "", b, sizeof b);
    snprintf(text, sizeof text, "%s%s", a, b + 1); /* b + 1: the two padding spaces become one */
    sqlite3_stmt *st;
    sqlite3_prepare_v2(fdb, "SELECT key,value,keywords FROM facts ORDER BY rowid", -1, &st, NULL);
    char line[MAXFACTBYTES + 64] = "Facts: ";
    int n = 0;
    while (sqlite3_step(st) == SQLITE_ROW && n < MAXSEL)
    {
        if (!kw_match((const char *)sqlite3_column_text(st, 2), text))
            continue;
        char item[160];
        snprintf(item, sizeof item, "%s%s=%s", n ? "; " : "", sqlite3_column_text(st, 0), sqlite3_column_text(st, 1));
        if (strlen(line) + strlen(item) > MAXFACTBYTES)
            break;
        strcat(line, item);
        n++;
    }
    sqlite3_finalize(st);
    if (n)
        snprintf(out, outn, "%s\n", line);
    return n;
}
#else
void facts_use(sqlite3 *db) { (void)db; }
void facts_enable(int on) { (void)on; }
int facts_enabled(void) { return 0; }
int facts_set(const char *k, const char *v, const char *kw)
{
    (void)k;
    (void)v;
    (void)kw;
    db_unavailable();
    return 1;
}
int facts_del(const char *k)
{
    (void)k;
    db_unavailable();
    return 1;
}
int facts_clear(void)
{
    db_unavailable();
    return 1;
}
int facts_list(void)
{
    db_unavailable();
    return 0;
}
int facts_select(const char *q1, const char *q2, char *out, size_t n)
{
    (void)q1;
    (void)q2;
    if (n)
        out[0] = 0;
    return 0;
}
#endif
