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
static void normalize(const char *input, char *out, size_t capacity)
{
    size_t written = 0;
    if (capacity < 3)
    {
        if (capacity)
            out[0] = 0;
        return;
    }
    out[written++] = ' ';
    for (const char *cursor = input; *cursor && written + 2 < capacity; cursor++)
    {
        if (isalnum((unsigned char)*cursor))
            out[written++] = (char)tolower((unsigned char)*cursor);
        else if (out[written - 1] != ' ')
            out[written++] = ' ';
    }
    if (out[written - 1] != ' ')
        out[written++] = ' ';
    out[written] = 0;
}
/* does the comma separated keyword list match (as whole words) somewhere in the normalized text? */
static int kw_match(const char *keywords, const char *text)
{
    char copy[200];
    snprintf(copy, sizeof copy, "%s", keywords);
    for (char *word = strtok(copy, ","); word; word = strtok(NULL, ","))
    {
        char clean_word[100], pattern[110];
        normalize(word, clean_word, sizeof clean_word);
        snprintf(pattern, sizeof pattern, "%s", clean_word); /* nw is " word " already */
        if (strlen(pattern) > 2 && strstr(text, pattern))
            return 1;
    }
    return 0;
}

static sqlite3 *fdb;
static int f_on;

static int fexec(const char *sql)
{
    char *error = NULL;
    int status = sqlite3_exec(fdb, sql, NULL, NULL, &error);
    if (status)
    {
        fprintf(stderr, "facts: %s\n", error);
        sqlite3_free(error);
    }
    return status;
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
int facts_set(const char *key, const char *value, const char *keywords)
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
    char default_keywords[100];
    snprintf(default_keywords, sizeof default_keywords, "%s", key);
    for (char *cursor = default_keywords; *cursor; cursor++)
        if (*cursor == '_')
            *cursor = ' ';
    for (int i = 0; DEFKW[i][0]; i++)
        if (!strcmp(DEFKW[i][0], key))
        {
            snprintf(default_keywords, sizeof default_keywords, "%s", DEFKW[i][1]);
            break;
        }
    sqlite3_stmt *statement;
    sqlite3_prepare_v2(fdb, "SELECT keywords FROM facts WHERE key=?", -1, &statement, NULL);
    sqlite3_bind_text(statement, 1, key, -1, SQLITE_STATIC);
    char old[200] = "";
    if (sqlite3_step(statement) == SQLITE_ROW)
        snprintf(old, sizeof old, "%s", (const char *)sqlite3_column_text(statement, 0));
    sqlite3_finalize(statement);
    const char *use = keywords && *keywords ? keywords : *old ? old
                                                              : default_keywords;
    sqlite3_prepare_v2(fdb, "INSERT INTO facts(key,value,keywords) VALUES(?,?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value, keywords=excluded.keywords", -1, &statement, NULL);
    sqlite3_bind_text(statement, 1, key, -1, SQLITE_STATIC);
    sqlite3_bind_text(statement, 2, value, -1, SQLITE_STATIC);
    sqlite3_bind_text(statement, 3, use, -1, SQLITE_STATIC);
    int failed = sqlite3_step(statement) != SQLITE_DONE;
    sqlite3_finalize(statement);
    return failed;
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
int facts_select(const char *question, const char *previous_question, char *out, size_t capacity)
{
    out[0] = 0;
    if (!facts_enabled())
        return 0;
    char text[1200], clean_question[600], clean_previous[600];
    normalize(question ? question : "", clean_question, sizeof clean_question);
    normalize(previous_question ? previous_question : "", clean_previous, sizeof clean_previous);
    snprintf(text, sizeof text, "%s%s", clean_question, clean_previous + 1); /* b + 1: the two padding spaces become one */
    sqlite3_stmt *st;
    sqlite3_prepare_v2(fdb, "SELECT key,value,keywords FROM facts ORDER BY rowid", -1, &st, NULL);
    char line[MAXFACTBYTES + 64] = "Facts: ";
    int length = 0;
    while (sqlite3_step(st) == SQLITE_ROW && length < MAXSEL)
    {
        if (!kw_match((const char *)sqlite3_column_text(st, 2), text))
            continue;
        char item[160];
        snprintf(item, sizeof item, "%s%s=%s", length ? "; " : "", sqlite3_column_text(st, 0), sqlite3_column_text(st, 1));
        if (strlen(line) + strlen(item) > MAXFACTBYTES)
            break;
        strcat(line, item);
        length++;
    }
    sqlite3_finalize(st);
    if (length)
        snprintf(out, capacity, "%s\n", line);
    return length;
}
#else
void facts_use(sqlite3 *db) { (void)db; }
void facts_enable(int on) { (void)on; }
int facts_enabled(void) { return 0; }
int facts_set(const char *k, const char *v, const char *keywords)
{
    (void)k;
    (void)v;
    (void)keywords;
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
int facts_select(const char *question, const char *previous_question, char *out, size_t length)
{
    (void)question;
    (void)previous_question;
    if (length)
        out[0] = 0;
    return 0;
}
#endif
