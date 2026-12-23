/*
 * database.c - Text + model database (SQLite + zstd). Stubs when built without HAVE_DB.
 * (part of the stacked GPT program; shared declarations are in sgpt.h)
 *
 * One SQLite file holds two things, both compressed with zstd:
 *   - training TEXT, split into ~1 MiB chunks ending on line boundaries. Each chunk's FNV-1a hash is a
 *     UNIQUE column, so ingesting the same text twice stores nothing new (dedupe).
 *   - saved MODELS (weights + config + tokenizer), used by the TUI's /save and /load.
 * Everything is stored as a BLOB together with its uncompressed size, which the reader needs to
 * allocate the output buffer. Without -DHAVE_DB the file only provides stubs that print how to enable it.
 * The "mdb_" functions are for models, the "db_" functions for text.
 */
#include "sgpt.h"

/* ------------------------------------------------------------------ text + model database (SQLite + zstd) */
/* Explain how to get a build with database support (used by the stubs and the TUI). */
void db_unavailable(void)
{
    fprintf(stderr, "this build has no database support. Install libsqlite3-dev and libzstd-dev, then rebuild\n"
                    "with -DHAVE_DB and -lsqlite3 -lzstd (the CMake build does this automatically).\n");
}
#ifdef HAVE_DB
/* Table docs(...): training text, zstd chunks of ~1 MiB, de-duplicated by hash.
 * Table models(...): whole models, zstd-compressed after a byte-plane shuffle of the float weights. */
#define DB_CHUNK (1 << 20)
#define MODEL_ZLEVEL 6
/* Open (creating if needed) the database file and make sure both tables exist. Exits on failure. */
sqlite3 *db_open(const char *path)
{
    sqlite3 *db = NULL;
    char *err = NULL;
    if (sqlite3_open(path, &db) != SQLITE_OK)
    {
        fprintf(stderr, "cannot open database %s: %s\n", path, sqlite3_errmsg(db));
        exit(1);
    }
    if (sqlite3_exec(db, "CREATE TABLE IF NOT EXISTS docs (id INTEGER PRIMARY KEY, name TEXT NOT NULL, "
                         "hash INTEGER NOT NULL UNIQUE, raw_bytes INTEGER NOT NULL, "
                         "added TEXT DEFAULT CURRENT_TIMESTAMP, data BLOB NOT NULL);"
                         "CREATE TABLE IF NOT EXISTS models (id INTEGER PRIMARY KEY, name TEXT NOT NULL, "
                         "layers INTEGER, width INTEGER, heads INTEGER, ctx INTEGER, mixed INTEGER, "
                         "raw_bytes INTEGER NOT NULL, saved TEXT DEFAULT CURRENT_TIMESTAMP, data BLOB NOT NULL);",
                     NULL, NULL, &err) != SQLITE_OK)
    {
        fprintf(stderr, "database error: %s\n", err);
        exit(1);
    }
    return db;
}
/* Compile an SQL statement, exiting with a message if it is invalid (a programming error). */
static sqlite3_stmt *db_prepare(sqlite3 *db, const char *sql)
{
    sqlite3_stmt *st = NULL;
    if (sqlite3_prepare_v2(db, sql, -1, &st, NULL) != SQLITE_OK)
    {
        fprintf(stderr, "database error: %s\n", sqlite3_errmsg(db));
        exit(1);
    }
    return st;
}
/* Read each file, cut it into chunks, compress each chunk with zstd at `level` (1 fast .. 22 smallest) and
 * INSERT OR IGNORE it: the UNIQUE hash column makes a duplicate chunk a no-op, which is how
 * re-ingesting is detected (sqlite3_changes() == 0). All inserts run in one transaction (much faster). */
void db_ingest(const char *dbpath, char **files, int nf, int level)
{
    sqlite3 *db = db_open(dbpath);
    sqlite3_stmt *st = db_prepare(db, "INSERT OR IGNORE INTO docs(name, hash, raw_bytes, data) VALUES(?,?,?,?)");
    sqlite3_exec(db, "BEGIN", NULL, NULL, NULL);
    for (int i = 0; i < nf; i++)
    {
        FILE *f = fopen(files[i], "rb");
        if (!f)
        {
            perror(files[i]);
            continue;
        }
        fseek(f, 0, SEEK_END);
        long fsz = ftell(f);
        fseek(f, 0, SEEK_SET);
        unsigned char *buf = malloc((size_t)fsz + 2);
        size_t n = fread(buf, 1, (size_t)fsz, f);
        fclose(f);
        if (n && buf[n - 1] != '\n')
            buf[n++] = '\n'; /* so chunks always end on a line boundary */
        size_t pos = 0, raw_tot = 0, comp_tot = 0;
        int chunk = 0, added = 0, skipped = 0;
        while (pos < n)
        {
            size_t len = n - pos > DB_CHUNK ? DB_CHUNK : n - pos, back = 0;
            if (pos + len < n)
            { /* not the last chunk: end it just after a newline */
                while (back < 4096 && back + 1 < len && buf[pos + len - 1 - back] != '\n')
                    back++;
                if (buf[pos + len - 1 - back] == '\n')
                    len -= back;
            }
            size_t cap = ZSTD_compressBound(len);
            unsigned char *z = malloc(cap);
            size_t zn = ZSTD_compress(z, cap, buf + pos, len, level);
            if (ZSTD_isError(zn))
            {
                fprintf(stderr, "zstd error: %s\n", ZSTD_getErrorName(zn));
                exit(1);
            }
            char name[512];
            snprintf(name, sizeof name, "%s#%d", files[i], chunk++);
            sqlite3_reset(st);
            sqlite3_bind_text(st, 1, name, -1, SQLITE_TRANSIENT);
            sqlite3_bind_int64(st, 2, (sqlite3_int64)fnv1a(buf + pos, len));
            sqlite3_bind_int64(st, 3, (sqlite3_int64)len);
            sqlite3_bind_blob(st, 4, z, (int)zn, SQLITE_TRANSIENT);
            if (sqlite3_step(st) != SQLITE_DONE)
            {
                fprintf(stderr, "database error: %s\n", sqlite3_errmsg(db));
                exit(1);
            }
            if (sqlite3_changes(db) > 0)
            {
                added++;
                raw_tot += len;
                comp_tot += zn;
            }
            else
                skipped++;
            free(z);
            pos += len;
        }
        printf("%s: %d chunk(s) added, %d duplicate(s) skipped; %.1f KB -> %.1f KB%s\n", files[i], added, skipped,
               raw_tot / 1e3, comp_tot / 1e3, comp_tot ? "" : " (nothing new)");
        free(buf);
    }
    sqlite3_exec(db, "COMMIT", NULL, NULL, NULL);
    sqlite3_finalize(st);
    sqlite3_close(db);
}
/* Print how many chunks are stored, raw vs compressed size, and the first 20 chunks. */
void db_stats(const char *dbpath)
{
    sqlite3 *db = db_open(dbpath);
    sqlite3_stmt *st = db_prepare(db, "SELECT COUNT(*), COALESCE(SUM(raw_bytes),0), COALESCE(SUM(LENGTH(data)),0) FROM docs");
    if (sqlite3_step(st) == SQLITE_ROW)
    {
        double raw = (double)sqlite3_column_int64(st, 1), comp = (double)sqlite3_column_int64(st, 2);
        printf("%s: %lld chunk(s), %.2f MB of text stored in %.2f MB (%.1fx smaller)\n", dbpath,
               (long long)sqlite3_column_int64(st, 0), raw / 1e6, comp / 1e6, comp > 0 ? raw / comp : 0.0);
    }
    sqlite3_finalize(st);
    st = db_prepare(db, "SELECT name, raw_bytes, LENGTH(data) FROM docs ORDER BY id LIMIT 20");
    while (sqlite3_step(st) == SQLITE_ROW)
        printf("  %-40s %9lld -> %8lld bytes\n", (const char *)sqlite3_column_text(st, 0),
               (long long)sqlite3_column_int64(st, 1), (long long)sqlite3_column_int64(st, 2));
    sqlite3_finalize(st);
    sqlite3_close(db);
}
/* Step to the next stored chunk and decompress it. Returns 0 when there are no more. */
static int db_next(sqlite3_stmt *st, unsigned char **out, size_t *len)
{
    if (sqlite3_step(st) != SQLITE_ROW)
        return 0;
    size_t raw = (size_t)sqlite3_column_int64(st, 0);
    const void *blob = sqlite3_column_blob(st, 1);
    int bn = sqlite3_column_bytes(st, 1);
    *out = malloc(raw ? raw : 1);
    size_t got = ZSTD_decompress(*out, raw, blob, (size_t)bn);
    if (ZSTD_isError(got) || got != raw)
    {
        fprintf(stderr, "corrupt chunk in database\n");
        exit(1);
    }
    *len = raw;
    return 1;
}
/* Decompress all stored text, in id order, into the global text buffer (raw_set in data.c) for training. */
int db_load_text(const char *dbpath)
{ /* 0 = ok, -1 = no text (message printed) */
    sqlite3 *db = db_open(dbpath);
    sqlite3_stmt *st = db_prepare(db, "SELECT COALESCE(SUM(raw_bytes),0), COUNT(*) FROM docs");
    sqlite3_step(st);
    size_t total = (size_t)sqlite3_column_int64(st, 0);
    long long nd = sqlite3_column_int64(st, 1);
    sqlite3_finalize(st);
    if (!total)
    {
        fprintf(stderr, "database %s has no training text; add some with --ingest (or /ingest)\n", dbpath);
        sqlite3_close(db);
        return -1;
    }
    unsigned char *tmp = malloc(total ? total : 1);
    size_t got = 0;
    st = db_prepare(db, "SELECT raw_bytes, data FROM docs ORDER BY id");
    unsigned char *buf;
    size_t len;
    while (db_next(st, &buf, &len))
    {
        for (size_t i = 0; i < len && got < total; i++)
            tmp[got++] = buf[i];
        free(buf);
    }
    sqlite3_finalize(st);
    sqlite3_close(db);
    raw_set(tmp, got);
    printf("loaded %zu bytes of text from %lld chunk(s) in %s\n", got, nd, dbpath);
    return 0;
}
/* Write all stored text, decompressed, to a plain file. */
void db_export(const char *dbpath, const char *outpath)
{
    sqlite3 *db = db_open(dbpath);
    FILE *f = fopen(outpath, "wb");
    if (!f)
    {
        perror(outpath);
        exit(1);
    }
    sqlite3_stmt *st = db_prepare(db, "SELECT raw_bytes, data FROM docs ORDER BY id");
    unsigned char *buf;
    size_t len, total = 0;
    while (db_next(st, &buf, &len))
    {
        fwrite(buf, 1, len, f);
        total += len;
        free(buf);
    }
    fclose(f);
    sqlite3_finalize(st);
    sqlite3_close(db);
    printf("wrote %zu bytes to %s\n", total, outpath);
}

/* ---- stored models ---- */
/* BYTE-PLANE SHUFFLE. n values of es bytes each (here n floats, es = 4). Output layout: all first
 * bytes, then all second bytes, ... Group the same byte of every float together (all exponent bytes, then all mantissa bytes...).
 * Lossless, and zstd then finds more repetition: ~93% -> ~85% of original size in my measurement. */
static void shuffle_planes(unsigned char *dst, const unsigned char *src, size_t n, size_t es)
{
    for (size_t i = 0; i < n; i++)
        for (size_t p = 0; p < es; p++)
            dst[p * n + i] = src[i * es + p];
}
/* Exact inverse of shuffle_planes. */
static void unshuffle_planes(unsigned char *dst, const unsigned char *src, size_t n, size_t es)
{
    for (size_t i = 0; i < n; i++)
        for (size_t p = 0; p < es; p++)
            dst[i * es + p] = src[p * n + i];
}
/* Smallest unused id (one more than the current maximum). */
long long mdb_next_id(sqlite3 *db)
{
    sqlite3_stmt *st = db_prepare(db, "SELECT COALESCE(MAX(id),0)+1 FROM models");
    long long id = 1;
    if (sqlite3_step(st) == SQLITE_ROW)
        id = sqlite3_column_int64(st, 0);
    sqlite3_finalize(st);
    return id;
}
/* Copy the name of model `id` into `name`. Returns 1 if the model exists, else 0. */
int mdb_name(sqlite3 *db, long long id, char *name, size_t nn)
{ /* 1 if the model exists */
    sqlite3_stmt *st = db_prepare(db, "SELECT name FROM models WHERE id=?");
    int found = 0;
    sqlite3_bind_int64(st, 1, id);
    if (sqlite3_step(st) == SQLITE_ROW)
    {
        found = 1;
        snprintf(name, nn, "%s", (const char *)sqlite3_column_text(st, 0));
    }
    sqlite3_finalize(st);
    return found;
}
/* Save model M under `id` (replacing any existing one). Steps: serialise to bytes (model_io.c), shuffle the
 * float section (the header stays as is: it is not floats), compress, store. Returns 0 on success. */
int mdb_save(sqlite3 *db, long long id, const char *name_in, const Model *M, char *name_out, size_t nn)
{
    size_t len;
    unsigned char *raw = model_to_buf(M, &len), *sh = malloc(len);
    size_t hb = model_hdr_bytes(M);
    memcpy(sh, raw, hb);
    shuffle_planes(sh + hb, raw + hb, M->n, sizeof(real));
    size_t cap = ZSTD_compressBound(len);
    unsigned char *z = malloc(cap);
    size_t zn = ZSTD_compress(z, cap, sh, len, MODEL_ZLEVEL);
    int rc = -1;
    if (ZSTD_isError(zn))
        fprintf(stderr, "zstd error: %s\n", ZSTD_getErrorName(zn));
    else
    {
        char name[128];
        if (name_in && *name_in)
            snprintf(name, sizeof name, "%s", name_in);
        else if (!mdb_name(db, id, name, sizeof name))
            snprintf(name, sizeof name, "model-%lld", id);
        sqlite3_stmt *st = db_prepare(db, "INSERT OR REPLACE INTO models(id,name,layers,width,heads,ctx,mixed,raw_bytes,data) VALUES(?,?,?,?,?,?,?,?,?)");
        sqlite3_bind_int64(st, 1, id);
        sqlite3_bind_text(st, 2, name, -1, SQLITE_TRANSIENT);
        sqlite3_bind_int64(st, 3, M->c.L);
        sqlite3_bind_int64(st, 4, M->c.C);
        sqlite3_bind_int64(st, 5, M->c.NH);
        sqlite3_bind_int64(st, 6, M->c.T);
        sqlite3_bind_int64(st, 7, M->mixed);
        sqlite3_bind_int64(st, 8, (sqlite3_int64)len);
        sqlite3_bind_blob(st, 9, z, (int)zn, SQLITE_TRANSIENT);
        if (sqlite3_step(st) == SQLITE_DONE)
        {
            rc = 0;
            snprintf(name_out, nn, "%s", name);
            printf("saved as #%lld '%s': %.2f MB -> %.2f MB stored (%.0f%% of original)\n", id, name, len / 1e6, zn / 1e6, 100.0 * zn / len);
        }
        else
            fprintf(stderr, "database error: %s\n", sqlite3_errmsg(db));
        sqlite3_finalize(st);
    }
    free(raw);
    free(sh);
    free(z);
    return rc;
}
/* Load model `id`: decompress, check the size matches the recorded raw_bytes, undo the shuffle, then rebuild
 * the Model from bytes. Returns 0 on success, else -1 with a message in err. */
int mdb_load(sqlite3 *db, long long id, Model *out, char *name, size_t nn, char *err, size_t en)
{
    sqlite3_stmt *st = db_prepare(db, "SELECT name, raw_bytes, data FROM models WHERE id=?");
    sqlite3_bind_int64(st, 1, id);
    if (sqlite3_step(st) != SQLITE_ROW)
    {
        sqlite3_finalize(st);
        snprintf(err, en, "no model with id %lld (see /list-models)", id);
        return -1;
    }
    snprintf(name, nn, "%s", (const char *)sqlite3_column_text(st, 0));
    size_t raw = (size_t)sqlite3_column_int64(st, 1);
    const void *blob = sqlite3_column_blob(st, 2);
    int bn = sqlite3_column_bytes(st, 2);
    unsigned char *sh = malloc(raw ? raw : 1), *buf = malloc(raw ? raw : 1);
    size_t got = ZSTD_decompress(sh, raw, blob, (size_t)bn);
    sqlite3_finalize(st);
    int rc = -1;
    size_t hb = (!ZSTD_isError(got) && got == raw) ? buf_hdr_bytes(sh, raw) : 0;
    if (!hb)
        snprintf(err, en, "the stored model is corrupt, or was saved by an older version (byte-level, learned positions) and cannot be loaded");
    else
    {
        memcpy(buf, sh, hb);
        unshuffle_planes(buf + hb, sh + hb, (raw - hb) / sizeof(real), sizeof(real));
        rc = model_from_buf(out, buf, raw, err, en);
    }
    free(sh);
    free(buf);
    return rc;
}
/* Delete model `id`; returns the number of rows removed (0 or 1). */
int mdb_delete(sqlite3 *db, long long id)
{
    sqlite3_stmt *st = db_prepare(db, "DELETE FROM models WHERE id=?");
    sqlite3_bind_int64(st, 1, id);
    sqlite3_step(st);
    int n = sqlite3_changes(db);
    sqlite3_finalize(st);
    return n;
}
/* Print a table of saved models. Returns how many there were. */
int mdb_list(sqlite3 *db)
{
    sqlite3_stmt *st = db_prepare(db, "SELECT id, name, layers, width, heads, ctx, mixed, raw_bytes, LENGTH(data), saved FROM models ORDER BY id");
    int n = 0;
    while (sqlite3_step(st) == SQLITE_ROW)
    {
        if (!n++)
            printf("%4s  %-22s %6s %5s %5s %4s %-6s %10s  %s\n", "id", "name", "layers", "width", "heads", "ctx", "acts", "stored", "saved");
        printf("%4lld  %-22.22s %6lld %5lld %5lld %4lld %-6s %7.2f MB  %s\n", (long long)sqlite3_column_int64(st, 0),
               (const char *)sqlite3_column_text(st, 1), (long long)sqlite3_column_int64(st, 2), (long long)sqlite3_column_int64(st, 3),
               (long long)sqlite3_column_int64(st, 4), (long long)sqlite3_column_int64(st, 5),
               sqlite3_column_int64(st, 6) ? "mixed" : "gelu", sqlite3_column_int64(st, 8) / 1e6,
               (const char *)sqlite3_column_text(st, 9));
    }
    sqlite3_finalize(st);
    return n;
}
/* ---- build without HAVE_DB: no-op or "unavailable" stubs with the same signatures ---- */
#else
sqlite3 *db_open(const char *p)
{
    (void)p;
    return NULL;
}
void db_ingest(const char *p, char **f, int n, int lvl)
{
    (void)p;
    (void)f;
    (void)n;
    (void)lvl;
    db_unavailable();
    exit(1);
}
void db_stats(const char *p)
{
    (void)p;
    db_unavailable();
    exit(1);
}
void db_export(const char *p, const char *o)
{
    (void)p;
    (void)o;
    db_unavailable();
    exit(1);
}
int db_load_text(const char *p)
{
    (void)p;
    db_unavailable();
    return -1;
}
long long mdb_next_id(sqlite3 *d)
{
    (void)d;
    return 1;
}
int mdb_name(sqlite3 *d, long long i, char *n, size_t nn)
{
    (void)d;
    (void)i;
    (void)n;
    (void)nn;
    return 0;
}
int mdb_save(sqlite3 *d, long long i, const char *ni, const Model *M, char *no, size_t nn)
{
    (void)d;
    (void)i;
    (void)ni;
    (void)M;
    (void)no;
    (void)nn;
    db_unavailable();
    return -1;
}
int mdb_load(sqlite3 *d, long long i, Model *o, char *n, size_t nn, char *e, size_t en)
{
    (void)d;
    (void)i;
    (void)o;
    (void)n;
    (void)nn;
    (void)e;
    (void)en;
    db_unavailable();
    return -1;
}
int mdb_delete(sqlite3 *d, long long i)
{
    (void)d;
    (void)i;
    return 0;
}
int mdb_list(sqlite3 *d)
{
    (void)d;
    db_unavailable();
    return 0;
}
#endif
