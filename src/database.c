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
void db_ingest(const char *dbpath, char **files, int num_files, int level)
{
    sqlite3 *db = db_open(dbpath);
    sqlite3_stmt *st = db_prepare(db, "INSERT OR IGNORE INTO docs(name, hash, raw_bytes, data) VALUES(?,?,?,?)");
    sqlite3_exec(db, "BEGIN", NULL, NULL, NULL);
    for (int i = 0; i < num_files; i++)
    {
        FILE *file = fopen(files[i], "rb");
        if (!file)
        {
            perror(files[i]);
            continue;
        }
        fseek(file, 0, SEEK_END);
        long file_size = ftell(file);
        fseek(file, 0, SEEK_SET);
        unsigned char *buffer = malloc((size_t)file_size + 2);
        size_t length = fread(buffer, 1, (size_t)file_size, file);
        fclose(file);
        if (length && buffer[length - 1] != '\n')
            buffer[length++] = '\n'; /* so chunks always end on a line boundary */
        size_t position = 0, raw_total = 0, compressed_total = 0;
        int chunk = 0, added = 0, skipped = 0;
        while (position < length)
        {
            size_t chunk_length = length - position > DB_CHUNK ? DB_CHUNK : length - position, back = 0;
            if (position + chunk_length < length)
            { /* not the last chunk: end it just after a newline */
                while (back < 4096 && back + 1 < chunk_length && buffer[position + chunk_length - 1 - back] != '\n')
                    back++;
                if (buffer[position + chunk_length - 1 - back] == '\n')
                    chunk_length -= back;
            }
            size_t capacity = ZSTD_compressBound(chunk_length);
            unsigned char *compressed = malloc(capacity);
            size_t compressed_size = ZSTD_compress(compressed, capacity, buffer + position, chunk_length, level);
            if (ZSTD_isError(compressed_size))
            {
                fprintf(stderr, "zstd error: %s\n", ZSTD_getErrorName(compressed_size));
                exit(1);
            }
            char name[512];
            snprintf(name, sizeof name, "%s#%d", files[i], chunk++);
            sqlite3_reset(st);
            sqlite3_bind_text(st, 1, name, -1, SQLITE_TRANSIENT);
            sqlite3_bind_int64(st, 2, (sqlite3_int64)fnv1a(buffer + position, chunk_length));
            sqlite3_bind_int64(st, 3, (sqlite3_int64)chunk_length);
            sqlite3_bind_blob(st, 4, compressed, (int)compressed_size, SQLITE_TRANSIENT);
            if (sqlite3_step(st) != SQLITE_DONE)
            {
                fprintf(stderr, "database error: %s\n", sqlite3_errmsg(db));
                exit(1);
            }
            if (sqlite3_changes(db) > 0)
            {
                added++;
                raw_total += chunk_length;
                compressed_total += compressed_size;
            }
            else
                skipped++;
            free(compressed);
            position += chunk_length;
        }
        printf("%s: %d chunk(s) added, %d duplicate(s) skipped; %.1f KB -> %.1f KB%s\n", files[i], added, skipped,
               raw_total / 1e3, compressed_total / 1e3, compressed_total ? "" : " (nothing new)");
        free(buffer);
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
        double text_bytes = (double)sqlite3_column_int64(st, 1), comp = (double)sqlite3_column_int64(st, 2);
        printf("%s: %lld chunk(s), %.2f MB of text stored in %.2f MB (%.1fx smaller)\n", dbpath,
               (long long)sqlite3_column_int64(st, 0), text_bytes / 1e6, comp / 1e6, comp > 0 ? text_bytes / comp : 0.0);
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
static int db_next(sqlite3_stmt *st, unsigned char **out, size_t *length)
{
    if (sqlite3_step(st) != SQLITE_ROW)
        return 0;
    size_t text_bytes = (size_t)sqlite3_column_int64(st, 0);
    const void *blob = sqlite3_column_blob(st, 1);
    int blob_size = sqlite3_column_bytes(st, 1);
    *out = malloc(text_bytes ? text_bytes : 1);
    size_t got = ZSTD_decompress(*out, text_bytes, blob, (size_t)blob_size);
    if (ZSTD_isError(got) || got != text_bytes)
    {
        fprintf(stderr, "corrupt chunk in database\n");
        exit(1);
    }
    *length = text_bytes;
    return 1;
}
/* Decompress all stored text, in id order, into the global text buffer (raw_set in data.c) for training. */
int db_load_text(const char *dbpath)
{ /* 0 = ok, -1 = no text (message printed) */
    sqlite3 *db = db_open(dbpath);
    sqlite3_stmt *st = db_prepare(db, "SELECT COALESCE(SUM(raw_bytes),0), COUNT(*) FROM docs");
    sqlite3_step(st);
    size_t total = (size_t)sqlite3_column_int64(st, 0);
    long long num_chunks = sqlite3_column_int64(st, 1);
    sqlite3_finalize(st);
    if (!total)
    {
        fprintf(stderr, "database %s has no training text; add some with --ingest (or /ingest)\n", dbpath);
        sqlite3_close(db);
        return -1;
    }
    unsigned char *joined = malloc(total ? total : 1);
    size_t got = 0;
    st = db_prepare(db, "SELECT raw_bytes, data FROM docs ORDER BY id");
    unsigned char *chunk;
    size_t length;
    while (db_next(st, &chunk, &length))
    {
        for (size_t i = 0; i < length && got < total; i++)
            joined[got++] = chunk[i];
        free(chunk);
    }
    sqlite3_finalize(st);
    sqlite3_close(db);
    raw_set(joined, got);
    printf("loaded %zu bytes of text from %lld chunk(s) in %s\n", got, num_chunks, dbpath);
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
int mdb_name(sqlite3 *db, long long id, char *name, size_t name_size)
{ /* 1 if the model exists */
    sqlite3_stmt *st = db_prepare(db, "SELECT name FROM models WHERE id=?");
    int found = 0;
    sqlite3_bind_int64(st, 1, id);
    if (sqlite3_step(st) == SQLITE_ROW)
    {
        found = 1;
        snprintf(name, name_size, "%s", (const char *)sqlite3_column_text(st, 0));
    }
    sqlite3_finalize(st);
    return found;
}
/* Save model M under `id` (replacing any existing one). Steps: serialise to bytes (model_io.c), shuffle the
 * float section (the header stays as is: it is not floats), compress, store. Returns 0 on success. */
int mdb_save(sqlite3 *db, long long id, const char *name_in, const Model *model, char *name_out, size_t name_size)
{
    size_t length;
    unsigned char *text_bytes = model_to_buf(model, &length), *shuffled = malloc(length);
    size_t header_bytes = model_hdr_bytes(model);
    memcpy(shuffled, text_bytes, header_bytes);
    shuffle_planes(shuffled + header_bytes, text_bytes + header_bytes, model->param_count, sizeof(real));
    size_t capacity = ZSTD_compressBound(length);
    unsigned char *compressed = malloc(capacity);
    size_t compressed_size = ZSTD_compress(compressed, capacity, shuffled, length, MODEL_ZLEVEL);
    int status = -1;
    if (ZSTD_isError(compressed_size))
        fprintf(stderr, "zstd error: %s\n", ZSTD_getErrorName(compressed_size));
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
        sqlite3_bind_int64(st, 3, model->config.num_layers);
        sqlite3_bind_int64(st, 4, model->config.embed_dim);
        sqlite3_bind_int64(st, 5, model->config.num_heads);
        sqlite3_bind_int64(st, 6, model->config.seq_len);
        sqlite3_bind_int64(st, 7, model->activation_mode);
        sqlite3_bind_int64(st, 8, (sqlite3_int64)length);
        sqlite3_bind_blob(st, 9, compressed, (int)compressed_size, SQLITE_TRANSIENT);
        if (sqlite3_step(st) == SQLITE_DONE)
        {
            status = 0;
            snprintf(name_out, name_size, "%s", name);
            printf("saved as #%lld '%s': %.2f MB -> %.2f MB stored (%.0f%% of original)\n", id, name, length / 1e6, compressed_size / 1e6, 100.0 * compressed_size / length);
        }
        else
            fprintf(stderr, "database error: %s\n", sqlite3_errmsg(db));
        sqlite3_finalize(st);
    }
    free(text_bytes);
    free(shuffled);
    free(compressed);
    return status;
}
/* Load model `id`: decompress, check the size matches the recorded raw_bytes, undo the shuffle, then rebuild
 * the Model from bytes. Returns 0 on success, else -1 with a message in err. */
int mdb_load(sqlite3 *db, long long id, Model *out, char *name, size_t name_size, char *err, size_t error_size)
{
    sqlite3_stmt *st = db_prepare(db, "SELECT name, raw_bytes, data FROM models WHERE id=?");
    sqlite3_bind_int64(st, 1, id);
    if (sqlite3_step(st) != SQLITE_ROW)
    {
        sqlite3_finalize(st);
        snprintf(err, error_size, "no model with id %lld (see /list-models)", id);
        return -1;
    }
    snprintf(name, name_size, "%s", (const char *)sqlite3_column_text(st, 0));
    size_t text_bytes = (size_t)sqlite3_column_int64(st, 1);
    const void *blob = sqlite3_column_blob(st, 2);
    int blob_size = sqlite3_column_bytes(st, 2);
    unsigned char *shuffled = malloc(text_bytes ? text_bytes : 1), *buffer = malloc(text_bytes ? text_bytes : 1);
    size_t unpacked_size = ZSTD_decompress(shuffled, text_bytes, blob, (size_t)blob_size);
    sqlite3_finalize(st);
    int status = -1;
    size_t header_bytes = (!ZSTD_isError(unpacked_size) && unpacked_size == text_bytes) ? buf_hdr_bytes(shuffled, text_bytes) : 0;
    if (!header_bytes)
        snprintf(err, error_size, "the stored model is corrupt, or was saved by an older version (byte-level, learned positions) and cannot be loaded");
    else
    {
        memcpy(buffer, shuffled, header_bytes);
        unshuffle_planes(buffer + header_bytes, shuffled + header_bytes, (text_bytes - header_bytes) / sizeof(real), sizeof(real));
        status = model_from_buf(out, buffer, text_bytes, err, error_size);
    }
    free(shuffled);
    free(buffer);
    return status;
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
void db_ingest(const char *p, char **file, int length, int lvl)
{
    (void)p;
    (void)file;
    (void)length;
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
int mdb_name(sqlite3 *d, long long i, char *n, size_t name_size)
{
    (void)d;
    (void)i;
    (void)n;
    (void)name_size;
    return 0;
}
int mdb_save(sqlite3 *d, long long i, const char *ni, const Model *model, char *no, size_t name_size)
{
    (void)d;
    (void)i;
    (void)ni;
    (void)model;
    (void)no;
    (void)name_size;
    db_unavailable();
    return -1;
}
int mdb_load(sqlite3 *d, long long i, Model *o, char *n, size_t name_size, char *e, size_t error_size)
{
    (void)d;
    (void)i;
    (void)o;
    (void)n;
    (void)name_size;
    (void)e;
    (void)error_size;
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
