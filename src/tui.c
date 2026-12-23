/*
 * tui.c - Interactive text UI (--tui).
 * (part of the stacked GPT program; shared declarations are in sgpt.h)
 *
 * A line-based "slash command" shell that ties the other files together: create / grow / train /
 * chat with a model and save it to (or load it from) the compressed SQLite database in
 * database.c. Lines starting with '/' are commands (see /help); other lines are interpreted by
 * the current mode: chat = a prompt for generate(), train = a file path to train on.
 * The Tui struct holds the one model in memory and a `dirty` flag (changed since last save) that
 * guards against losing work. It is not a curses UI: it only reads lines and prints.
 */
#include "sgpt.h"
#include <sys/stat.h>

/* ------------------------------------------------------------------ interactive text UI */
/* All state of the session. cur_id > 0 means the model in memory came from / was saved as that database id. */
typedef struct
{
    sqlite3 *db;
    const char *dbpath;
    Model M;
    char *hist;
    int have, dirty, mode; /* mode: 0 = idle, 1 = chat, 2 = train */
    long long cur_id;
    char cur_name[128];
    int steps, B, accum, len;
    double lr, temp;
} Tui;

/* Ctrl-C only raises g_stop, which train_steps polls each step, so training ends cleanly instead of killing the
 * program. write() (not printf) because only async-signal-safe calls are allowed in a handler. */
static void on_sigint(int sig)
{
    (void)sig;
    g_stop = 1;
    static const char msg[] = "\n(Ctrl-C stops training. Use /quit to exit.)\n";
    if (write(1, msg, sizeof msg - 1))
    {
    }
}
/* Ask a yes/no question; anything but y/Y (or EOF) means no. */
static int confirm(const char *q)
{
    char buf[64];
    printf("%s (y/N) ", q);
    fflush(stdout);
    if (!fgets(buf, sizeof buf, stdin))
        return 0;
    return buf[0] == 'y' || buf[0] == 'Y';
}
/* Strip leading and trailing whitespace in place; returns a pointer into s. */
static char *trim(char *s)
{
    while (*s && isspace((unsigned char)*s))
        s++;
    size_t n = strlen(s);
    while (n && isspace((unsigned char)s[n - 1]))
        s[--n] = 0;
    return s;
}
/* Remove one pair of surrounding quotes (drag-and-dropped paths often have them). */
static char *unquote(char *s)
{
    size_t n = strlen(s);
    if (n >= 2 && (s[0] == '"' || s[0] == '\'') && s[n - 1] == s[0])
    {
        s[n - 1] = 0;
        return s + 1;
    }
    return s;
}
/* Print the command list. */
static void tui_help(void)
{
    printf("  /list-models             list models saved in the database\n"
           "  /load <id|file>          load a saved model: a database id, or a model file such as mymodel.bin\n"
           "  /save [id] [name]        save compressed to the database (new id if none given)\n"
           "  /save <file.bin>         save to a model file instead (always used when there is no database)\n"
           "  /delete-model <id>       delete a saved model\n"
           "  /new [layers=4 embd=64 heads=4 seq=64 mixed=on vocab=512 window=32 stride=8 sink=2 optim=adam|muon]  fresh model\n"
           "  /optim [adam|muon]       show or change the optimizer of the current model (normally chosen in /new)\n"
           "  /grow <n> [copy]         add n layers (new ones start as no-ops, or as copies with 'copy')\n"
           "  /layers                  show how many layers the current model has\n"
           "  /train [file|folder] [hours]  training mode; with a file or a FOLDER of documents, train on it now ('db' = stored text).\n"
           "                           with hours (e.g. /train \"corpus.txt\" 3): keep training, pass after pass, until that time is up\n"
           "  /complete                completion mode: type text, the model continues it (no User/Assistant; /chat also works)\n"
           "  /talk                    conversation mode: your line becomes 'User: ...', the model answers as 'Assistant:'\n"
           "  /reset                   forget the conversation so far (talk mode)\n"
           "  /replay <file>           load the original training text so /teach can rehearse on it (less forgetting)\n"
           "  /teach <answer>          talk mode: the last reply was wrong; teach the right answer (the weights really learn it)\n"
           "  /teach <question> | <answer>   teach a new question and answer directly; /save keeps what was taught\n"
           "  /lora <r> [alpha]        freeze the model and train small LoRA adapters (rank r) in /train and /teach; /lora off, /lora merge,\n"
           "                           /lora save <file>, /lora load <file>, /lora (status)\n"
           "  /fact set <key> <value>  store a fact in the database (e.g. /fact set name Casey); /fact del <key>, /fact list, /fact clear\n"
           "  /fact on|off             put matching facts at the top of the prompt in /talk (only for a model trained on Facts: data)\n"
           "  /fact test <question>    show which facts a question would pull in\n"
           "  /distill <lambda>|off    self-distillation: while training/teaching, stay close to the model as it is now (less forgetting)\n"
           "  /curriculum <f1> <f2> .. load text tiers, simplest first; /train introduces them one by one (/set curramp F)\n"
           "  /ingest <files>          add text files to the compressed corpus in the database\n"
           "  /set <steps|lr|batch|temp|len> <value>\n"
           "  /set startfrac F         begin the cosine lr decay F (0..1) along, to resume without the full lr (use the 'sched X%%' of the log: F = X/100; 0 = off)\n"
           "  /set layerdecay F        layer-wise learning rates: each layer below the top uses F x the lr above (1 = off)\n"
           "  /set checkpoint N        save the model every N training steps (0 = off) to the model file, or checkpoint.bin\n"
           "  /set val F | valbatches N   held-out fraction of the text (0 = no validation) / batches per validation loss\n"
           "  /set answeronly 1        learn only 'Assistant:' replies of 'User: ...' text (set BEFORE /train)\n"
           "  /set reverse 1           CHILDES transcripts: child = User, parent = Assistant (0 = parent User, child Assistant); set BEFORE /train\n"
           "  /status   /help   /quit\n");
}
/* /status: describe the model in memory, its saved state and the current settings. */
static void tui_status(Tui *t)
{
    printf("database: %s%s\n", t->dbpath, DB_ON ? "" : " (not available in this build)");
    if (!t->have)
        printf("model: none (use /new or /load <id>)\n");
    else
    {
        printf("model: %d layers, width %d, %d heads, context %d tokens, activations %s, %.2fM params\n", t->M.c.L, t->M.c.C, t->M.c.NH,
               t->M.c.T, t->M.mixed ? "mixed" : "gelu", t->M.n / 1e6);
        printf("optimizer: %s\n", t->M.optim ? "Muon + AdamW" : "AdamW");
        printf("tokens: vocab %d, %d BPE merges%s\n", t->M.c.V, t->M.tok.nm, (t->M.c.V > 256 && !t->M.tok.nm) ? " (learned from the first text you /train on)" : "");
        if (t->M.c.win > 0)
            printf("attention: sparse, window %d + sink %d + every %d-th token\n", t->M.c.win, t->M.c.sink, t->M.c.stride);
        else
            printf("attention: dense\n");
        if (t->cur_id > 0)
            printf("saved as: #%lld '%s'%s\n", t->cur_id, t->cur_name, t->dirty ? " (changed since saving)" : "");
        else if (t->cur_name[0])
            printf("saved as: file %s%s\n", t->cur_name, t->dirty ? " (changed since saving)" : "");
        else
            printf("saved as: not saved yet\n");
    }
    printf("mode: %s\nsettings: steps=%d lr=%g batch=%d temp=%g len=%d\n",
           t->mode == 1 ? "complete" : t->mode == 2 ? "train"
                                   : t->mode == 3   ? "talk"
                                                    : "command",
           t->steps, t->lr, t->B, t->temp, t->len);
    printf("training extras: layerdecay=%g checkpoint=%d val=%g valbatches=%d answeronly=%d reverse=%d startfrac=%g distill=%g curriculum_tiers=%d\n",
           topt.layer_decay, topt.ckpt_every, topt.val_frac, topt.val_batches, topt.mask_answers, topt.reverse_roles, topt.start_frac, topt.distill, ntier);
}
/* Returns 1 if it is fine to replace the model in memory (nothing unsaved, or the user confirms). */
static int tui_guard(Tui *t, const char *action)
{ /* ok to discard the current model? */
    char q[200];
    if (!t->have || !t->dirty)
        return 1;
    snprintf(q, sizeof q, "The current model has unsaved changes that %s will discard. Continue?", action);
    return confirm(q);
}
/* Split the argument of /train into the path and an optional number of hours:
 *     /train "file"        /train "file" 3        /train file.txt 0.5        /train 3  (same text as before)
 * The path may contain spaces, quoted or not: if the whole argument names an existing file or folder it is the path
 * and there are no hours; otherwise a trailing number is the hours. *hours = 0: none given, -1: something unreadable. */
static char *split_train_arg(char *arg, double *hours)
{
    char *a = trim(arg), *end;
    struct stat st;
    *hours = 0;
    if (*a == '"' || *a == '\'') /* quoted path, then maybe hours */
    {
        char *close = strchr(a + 1, *a);
        if (close)
        {
            *close = 0;
            char *rest = trim(close + 1);
            if (*rest)
            {
                double h = strtod(rest, &end);
                *hours = (*trim(end) == 0 && h > 0) ? h : -1;
            }
            return a + 1;
        }
    }
    if (stat(a, &st) == 0)
        return a; /* the whole argument is a path */
    char *sp = strrchr(a, ' '), *num = sp ? sp + 1 : a;
    double h = strtod(num, &end);
    if (end != num && *end == 0 && h > 0)
    {
        *hours = h;
        if (sp)
        {
            *sp = 0;
            return trim(a);
        }
        return a + strlen(a); /* only a number: no path, reuse the loaded text */
    }
    return a;
}

/* Train the current model on `arg`: a file or folder path, or "db" for text stored in the database, optionally followed by a
 * number of hours (see split_train_arg). The text is loaded into the global buffers (data.c), the tokenizer is learned if this
 * fresh model has none yet, the text is tokenized, then one train_steps() run updates all layers: t->steps steps, or, when
 * hours were given, as many steps as fit into that time (timed training, see train.c). */
static void tui_train(Tui *t, char *argument)
{
    int T = t->M.c.T;
    double hours;
    char *arg = split_train_arg(argument, &hours);
    if (hours < 0)
    {
        printf("usage: /train \"file or folder\" [hours]   (hours may be fractional, e.g. 0.5)\n");
        return;
    }
    if (!strcasecmp(arg, "db"))
    {
        if (!DB_ON)
        {
            db_unavailable();
            return;
        }
        if (db_load_text(t->dbpath))
            return;
    }
    else if (!*arg && ndata)
    {
    } /* no argument: train again on the text already loaded */
    else if (try_load_file(arg))
    {
        printf("cannot read '%s' (missing, unreadable or empty)\n", arg);
        return;
    }
    static char ckpath[512]; /* checkpoints go to the model file in use, else checkpoint.bin */
    snprintf(ckpath, sizeof ckpath, "%s", t->cur_id == 0 && t->cur_name[0] ? t->cur_name : "checkpoint.bin");
    topt.ckpt_path = ckpath;
    if (ensure_tokenizer(&t->M))
        t->dirty = 1; /* first text for a fresh model: learn its BPE merges */
    tokenize_data(&t->M.tok);
    if (ndata < (size_t)T + 2)
    {
        printf("that text is too short: need more than %d tokens, got %zu\n", T + 1, ndata);
        return;
    }
    if (hours > 0)
        printf("training on %zu tokens for %g hour(s) (Ctrl-C stops early; the model is saved to %s when time is up)...\n", ndata, hours, topt.ckpt_path);
    else
        printf("training on %zu tokens for %d steps (Ctrl-C stops early)...\n", ndata, t->steps);
    topt.seconds = hours * 3600; /* 0 = normal, step-count training */
    int done = train_steps(&t->M, t->M.c.L, 0, 1, t->steps, t->B, t->accum, t->lr, "train");
    topt.seconds = 0;
    if (done > 0)
        t->dirty = 1;
    printf("trained %d steps. %s\n", done, t->cur_id > 0 ? "Use /save to update the stored model." : "Use /save to keep this model.");
}

/* Models can live in the database (by id) or in a plain model file. A file is used when the argument looks
 * like a path (contains '/' or ends in .bin), and always when this build has no database. */
static int is_model_file(const char *a)
{
    size_t n = strlen(a);
    return n && (!DB_ON || strchr(a, '/') || (n > 4 && !strcasecmp(a + n - 4, ".bin")));
}
/* ---- /teach: learn from the conversation (calls teach_pair in train.c) ----
 *   /teach <correct answer>        the model's LAST reply was wrong or poor: here is what it should have said
 *   /teach <question> | <answer>   teach a new question and answer directly
 * The model then trains on that turn (plus a rehearsal of earlier lessons), and the conversation history is updated to match. */
#define TEACH_STEPS 120
static void tui_teach(Tui *t, char *args)
{
    if (!t->have)
    {
        printf("no model: /new or /load first\n");
        return;
    }
    args = trim(args);
    if (!*args)
    {
        printf("usage: /teach <correct answer>   or   /teach <question> | <answer>\n");
        return;
    }
    char *q = NULL, *a = NULL, *bar = strchr(args, '|');
    char *hist = t->hist ? t->hist : (t->hist = strdup(""));
    size_t keep = strlen(hist); /* where the history stays unchanged */
    if (bar)
    {
        *bar = 0;
        q = strdup(trim(args));
        a = strdup(trim(bar + 1));
        if (!*q || !*a)
        {
            printf("usage: /teach <question> | <answer>\n");
            free(q);
            free(a);
            return;
        }
    }
    else
    {
        const char *last = NULL, *p = hist; /* find the last "User: " that starts a line */
        while ((p = strstr(p, "User: ")) != NULL)
        {
            if (p == hist || p[-1] == '\n')
                last = p;
            p += 6;
        }
        const char *as = last ? strstr(last, "\nAssistant:") : NULL;
        if (!as)
        {
            printf("nothing to correct yet: talk to the model first (/talk), or use /teach <question> | <answer>\n");
            return;
        }
        q = strndup(last + 6, (size_t)(as - last - 6));
        a = strdup(args);
        keep = (size_t)(last - hist); /* the wrong turn is replaced below */
    }
    double l0 = 0, l1 = 0;
    int n = teach_pair(&t->M, q, a, TEACH_STEPS, t->lr * 0.3, &l0, &l1);
    if (n < 0)
    {
        free(q);
        free(a);
        return;
    } /* nothing was trained: keep the history as it was */
    t->dirty = 1;
    printf("learned: loss %.3f -> %.3f in %d steps. Ask again to check; /save keeps it.\n", l0, l1, n);
    size_t need = keep + strlen(q) + strlen(a) + 32;
    char *nh = malloc(need);
    snprintf(nh, need, "%.*sUser: %s\nAssistant: %s\n", (int)keep, hist, q, a);
    free(t->hist);
    t->hist = nh;
    free(q);
    free(a);
}

/* Most commands need a model in memory: print a hint and return 0 when there is none. */
static int need_model(Tui *t)
{
    if (!t->have)
        printf("no model: /new or /load first\n");
    return t->have;
}

/* ---- one function per slash command; tui_command (below) only dispatches ---- */
/* /quit: leave, unless there are unsaved changes the user wants to keep. Returns 1 only to quit. */
static int cmd_quit(Tui *t, char *args)
{
    (void)args;
    if (tui_guard(t, "quitting"))
        return 1;
    printf("cancelled\n");
    return 0;
}

/* /list-models: print the models stored in the database. Returns 1 only to quit. */
static int cmd_list_models(Tui *t, char *args)
{
    (void)args;
    if (!DB_ON)
        db_unavailable();
    else if (!mdb_list(t->db))
        printf("(no saved models yet: /new, /train something, then /save)\n");
    return 0;
}

/* /load <id|file>: replace the model in memory with one from the database (id) or from a model file. Returns 1 only to quit. */
static int cmd_load(Tui *t, char *args)
{
    if (is_model_file(args))
    {
        if (!tui_guard(t, "loading another model"))
        {
            printf("cancelled\n");
            return 0;
        }
        char *path = unquote(trim(args)), err[160];
        size_t n = 0;
        FILE *f = fopen(path, "rb");
        unsigned char *b = NULL;
        if (f)
        {
            fseek(f, 0, SEEK_END);
            long sz = ftell(f);
            fseek(f, 0, SEEK_SET);
            if (sz > 0 && (b = malloc((size_t)sz)) && fread(b, 1, (size_t)sz, f) == (size_t)sz)
                n = (size_t)sz;
            fclose(f);
        }
        Model N;
        if (!n || model_from_buf(&N, b, n, err, sizeof err))
        {
            printf("cannot load '%s': %s\n", path, n ? err : "missing or unreadable");
            free(b);
            return 0;
        }
        free(b);
        if (t->have)
            model_free(&t->M);
        t->M = N;
        t->have = 1;
        t->dirty = 0;
        t->cur_id = 0;
        snprintf(t->cur_name, sizeof t->cur_name, "%s", path);
        printf("loaded %s: %d layers, width %d, context %d, activations %s\n", path, N.c.L, N.c.C, N.c.T, N.mixed ? "mixed" : "gelu");
        return 0;
    }
    char *end;
    long long id = strtoll(args, &end, 10);
    if (!DB_ON)
    {
        db_unavailable();
        return 0;
    }
    if (end == args)
    {
        printf("usage: /load <id>   (see /list-models)\n");
        return 0;
    }
    if (!tui_guard(t, "loading another model"))
    {
        printf("cancelled\n");
        return 0;
    }
    Model N;
    char name[128], err[160];
    if (mdb_load(t->db, id, &N, name, sizeof name, err, sizeof err))
    {
        printf("cannot load: %s\n", err);
        return 0;
    }
    if (t->have)
        model_free(&t->M);
    t->M = N;
    t->have = 1;
    t->dirty = 0;
    t->cur_id = id;
    snprintf(t->cur_name, sizeof t->cur_name, "%s", name);
    printf("loaded #%lld '%s': %d layers, width %d, context %d, activations %s\n", id, name, N.c.L, N.c.C, N.c.T, N.mixed ? "mixed" : "gelu");
    return 0;
}

/* /save [id] [name] | /save <file.bin>: write the model to the database or to a plain model file. Returns 1 only to quit. */
static int cmd_save(Tui *t, char *args)
{
    if (!DB_ON || is_model_file(args)) /* save to a model file */
    {
        if (!t->have)
        {
            printf("no model to save: /new or /load first\n");
            return 0;
        }
        char *path = *args ? unquote(trim(args)) : t->cur_name;
        if (!*path)
        {
            printf("usage: /save <file.bin>\n");
            return 0;
        }
        save_model(&t->M, path);
        snprintf(t->cur_name, sizeof t->cur_name, "%s", path);
        t->dirty = 0;
        return 0;
    }
    if (!DB_ON)
    {
        db_unavailable();
        return 0;
    }
    if (!t->have)
    {
        printf("no model to save: /new or /load first\n");
        return 0;
    }
    char *end;
    long long id = strtoll(args, &end, 10);
    char *name = args;
    if (end == args)
        id = 0;
    else
        name = trim(end);
    if (id < 0)
    {
        printf("ids start at 1\n");
        return 0;
    }
    if (id == 0)
        id = t->cur_id > 0 ? t->cur_id : mdb_next_id(t->db);
    char old[128];
    if (id != t->cur_id && mdb_name(t->db, id, old, sizeof old))
    {
        char q[220];
        snprintf(q, sizeof q, "Model #%lld '%s' already exists. Overwrite it?", id, old);
        if (!confirm(q))
        {
            printf("cancelled\n");
            return 0;
        }
    }
    const char *use_name = name; /* empty = keep the existing name, or "model-<id>" */
    if (!*use_name && id == t->cur_id)
        use_name = t->cur_name;
    char final_name[128];
    if (!mdb_save(t->db, id, use_name, &t->M, final_name, sizeof final_name))
    {
        t->cur_id = id;
        snprintf(t->cur_name, sizeof t->cur_name, "%s", final_name);
        t->dirty = 0;
    }
    return 0;
}

/* /delete-model <id>: remove a stored model (asks first). Returns 1 only to quit. */
static int cmd_delete_model(Tui *t, char *args)
{
    char *end;
    long long id = strtoll(args, &end, 10);
    char nm[128];
    if (!DB_ON)
    {
        db_unavailable();
        return 0;
    }
    if (end == args)
    {
        printf("usage: /delete-model <id>   (see /list-models)\n");
        return 0;
    }
    if (!mdb_name(t->db, id, nm, sizeof nm))
    {
        printf("no model with id %lld\n", id);
        return 0;
    }
    char q[200];
    snprintf(q, sizeof q, "Permanently delete model #%lld '%s'?", id, nm);
    if (!confirm(q))
    {
        printf("cancelled\n");
        return 0;
    }
    mdb_delete(t->db, id);
    printf("deleted #%lld '%s'\n", id, nm);
    if (id == t->cur_id && t->have)
    {
        t->cur_id = 0;
        t->dirty = 1;
        printf("(the copy in memory is kept, but it is no longer saved)\n");
    }
    return 0;
}

/* /new key=value ...: create a fresh, untrained model. Parses the shape options, checks them, then model_init(). Returns 1 only to quit. */
static int cmd_new(Tui *t, char *args)
{
    int optim = 0, layers = 4, embd = 64, heads = 4, seq = 64, mixed = 0, bad = 0, vocab = 512, win = 32, stride = 8, sink = 2;
    /* parse "key=value" words; any unknown key or missing "=" is a usage error */
    for (char *tok = strtok(args, " \t"); tok; tok = strtok(NULL, " \t"))
    {
        char *eq = strchr(tok, '=');
        if (!eq)
        {
            bad = 1;
            break;
        }
        *eq = 0;
        int v = atoi(eq + 1);
        if (!strcmp(tok, "layers"))
            layers = v;
        else if (!strcmp(tok, "embd"))
            embd = v;
        else if (!strcmp(tok, "heads"))
            heads = v;
        else if (!strcmp(tok, "seq"))
            seq = v;
        else if (!strcmp(tok, "vocab"))
            vocab = v;
        else if (!strcmp(tok, "window"))
            win = v;
        else if (!strcmp(tok, "stride"))
            stride = v;
        else if (!strcmp(tok, "sink"))
            sink = v;
        else if (!strcmp(tok, "optim"))
            optim = !strcasecmp(eq + 1, "muon");
        else if (!strcmp(tok, "mixed"))
            mixed = !strcmp(eq + 1, "on") || !strcmp(eq + 1, "yes") || v == 1;
        else
        {
            bad = 1;
            break;
        }
    }
    if (bad || layers < 1 || layers > MAXL || heads < 1 || embd < 8 || embd % heads || (embd / heads) % 2 || seq < 2 || seq > MAXT ||
        vocab < 256 || vocab > MAXV || win < 0 || stride < 0 || sink < 0)
    {
        printf("usage: /new [layers=4 embd=64 heads=4 seq=64 mixed=on vocab=512 window=32 stride=8 sink=2 optim=adam|muon]\n"
               "  embd must divide by heads and embd/heads must be even (RoPE); layers <= %d, seq <= %d, vocab 256..%d;\n"
               "  window=0 gives dense attention; vocab=256 means plain bytes\n",
               MAXL, MAXT, MAXV);
        return 0;
    }
    /* rough parameter count: 12*C^2 per layer (4C^2 attention + 8C^2 MLP) plus the embedding table */
    if ((double)layers * 12.0 * embd * embd + (double)vocab * embd > 5e7)
    {
        printf("that model is too large for this program (limit about 50M parameters)\n");
        return 0;
    }
    if (!tui_guard(t, "creating a new model"))
    {
        printf("cancelled\n");
        return 0;
    }
    Config c = {vocab, seq, embd, heads, layers, win, stride, sink};
    if (t->have)
        model_free(&t->M);
    model_init(&t->M, &c, 0.02);
    set_act_mode(&t->M, mixed);
    t->M.optim = optim;
    t->have = 1;
    t->dirty = 1;
    t->cur_id = 0;
    t->cur_name[0] = 0;
    printf("new model: %d layers, width %d, %d heads, context %d tokens, vocab %d, %s attention, activations %s, %.2fM params.\n",
           layers, embd, heads, seq, vocab, win > 0 ? "sparse" : "dense", mixed ? "mixed" : "gelu", t->M.n / 1e6);
    printf("optimizer: %s\n", optim ? "Muon (weight matrices) + AdamW (the rest)" : "AdamW");
    if (vocab > 256)
        printf("BPE merges are learned from the first text you /train on. /train it, then /save.\n");
    else
        printf("/train it, then /save.\n");
    return 0;
}

/* /optim [adam|muon]: show or change the optimizer used for the weight matrices. Returns 1 only to quit. */
static int cmd_optim(Tui *t, char *args)
{
    if (!t->have)
        printf("no model: /new or /load first\n");
    else if (!*args)
        printf("optimizer: %s\n", t->M.optim ? "Muon (weight matrices) + AdamW (the rest)" : "AdamW");
    else if (!strcasecmp(args, "adam") || !strcasecmp(args, "muon"))
    {
        t->M.optim = !strcasecmp(args, "muon");
        t->dirty = 1;
        printf("optimizer is now %s (the Adam/Muon state restarts at every /train anyway)\n", t->M.optim ? "Muon" : "AdamW");
    }
    else
        printf("usage: /optim [adam|muon]\n");
    return 0;
}

/* /layers: how many layers the model has. Returns 1 only to quit. */
static int cmd_layers(Tui *t, char *args)
{
    (void)args;
    if (!t->have)
        printf("no model: /new or /load first\n");
    else
        printf("%d layers (at most %d)\n", t->M.c.L, MAXL);
    return 0;
}

/* /grow <n> [copy]: add layers (progressive stacking, see stacking.c). Returns 1 only to quit. */
static int cmd_grow(Tui *t, char *args)
{
    if (!need_model(t))
        return 0;
    int copy = strstr(args, "copy") != NULL, add = atoi(args), old = t->M.c.L, n = old + add; /* the argument is how many to ADD */
    if (add < 1 || n > MAXL)
    {
        printf("usage: /grow <layers to add> [copy]   (the model has %d layers now; at most %d in total)\n", old, MAXL);
        return 0;
    }
    /* model_resize enlarges the parameter arrays (new layers identity-initialised); "copy" then duplicates the old layers */
    model_resize(&t->M, n);
    if (copy)
        grow_copy(&t->M, old, n);
    t->dirty = 1;
    printf("added %d layers: %d -> %d (%s). /train to teach the new layers.\n", add, old, n, copy ? "copies of existing layers" : "new layers start as no-ops");
    return 0;
}

/* /train [file|folder|db] [hours]: switch to train mode and, with an argument, train now (tui_train). Returns 1 only to quit. */
static int cmd_train(Tui *t, char *args)
{
    if (!need_model(t))
        return 0;
    t->mode = 2;
    if (*args || ndata)
        tui_train(t, args); /* no argument and text already loaded: train on it again */
    else
        printf("training mode: type a file path to train on it ('db' for stored text), /talk to talk to it, /complete to continue text, /set steps N to change length.\n");
    return 0;
}

/* /complete (alias /chat): plain text continuation mode. Returns 1 only to quit. */
static int cmd_complete(Tui *t, char *args)
{
    (void)args;
    if (!need_model(t))
        return 0;
    t->mode = 1;
    printf("completion mode: type some text and the model continues it (no conversation; use /talk for that). /train to switch back.\n");
    return 0;
}

/* /talk: conversation mode (User:/Assistant: layout; the facts line is added by talk_turn). Returns 1 only to quit. */
static int cmd_talk(Tui *t, char *args)
{
    (void)args;
    if (!need_model(t))
        return 0;
    free(t->hist);
    t->hist = strdup("");
    t->mode = 3;
    printf("talk mode: each line you type is sent as 'User: ...' and the model answers as 'Assistant:'.\n"
           "It only behaves like an assistant if it was trained on text in that layout. /reset forgets the conversation.\n");
    return 0;
}

/* /fact set|del|list|clear|on|off|test: the fact database for retrieval (facts.c). Returns 1 only to quit. */
static int cmd_fact(Tui *t, char *args)
{
    (void)t;
    if (!DB_ON)
    {
        db_unavailable();
        return 0;
    }
    char *a = trim(args), *sp = strchr(a, ' ');
    char sub[16] = "";
    if (sp)
    {
        snprintf(sub, sizeof sub, "%.*s", (int)(sp - a) < 15 ? (int)(sp - a) : 15, a);
        a = trim(sp + 1);
    }
    else
    {
        snprintf(sub, sizeof sub, "%s", a);
        a = "";
    }
    if (!strcmp(sub, "on") || !strcmp(sub, "off"))
    {
        facts_enable(!strcmp(sub, "on"));
        printf("facts %s%s\n", sub, !strcmp(sub, "on") ? ": matching facts now go at the top of each /talk prompt" : "");
    }
    else if (!strcmp(sub, "list") || !*sub)
    {
        printf("facts (%s):\n", facts_enabled() ? "ON" : "off, /fact on to use them");
        if (!facts_list())
            printf("  (none yet: /fact set name Casey)\n");
    }
    else if (!strcmp(sub, "clear"))
    {
        facts_clear();
        printf("all facts deleted\n");
    }
    else if (!strcmp(sub, "del"))
    {
        if (facts_del(a))
            printf("no fact named '%s'\n", a);
        else
            printf("deleted %s\n", a);
    }
    else if (!strcmp(sub, "set"))
    {
        char *vs = strchr(a, ' ');
        if (!vs)
        {
            printf("usage: /fact set <key> <value>   e.g. /fact set teacher Mr. Davis\n");
            return 0;
        }
        *vs = 0;
        char *kw = strstr(vs + 1, " | ");
        if (kw)
        {
            *kw = 0;
            kw += 3;
        }
        if (!facts_set(a, trim(vs + 1), kw))
            printf("%s = %s\n", a, trim(vs + 1));
    }
    else if (!strcmp(sub, "test"))
    {
        char fh[300];
        int was = facts_enabled();
        facts_enable(1);
        printf("%s", facts_select(a, NULL, fh, sizeof fh) ? fh : "(no facts match: the prompt gets no Facts line)\n");
        facts_enable(was);
    }
    else
        printf("usage: /fact set <key> <value> | del <key> | list | clear | on | off | test <question>\n");
    return 0;
}

/* /lora <r> [alpha] | off | merge | save <f> | load <f>: low-rank adapters (lora.c). Returns 1 only to quit. */
static int cmd_lora(Tui *t, char *args)
{
    if (!need_model(t))
        return 0;
    Model *M = &t->M;
    char *a = trim(args), err[200];
    if (!*a)
        printf(M->lora ? "LoRA is ON: rank %d, %.3fM adapter params (base weights frozen)\n" : "LoRA is off. /lora <rank> [alpha] turns it on (try /lora 8)\n", lora_rank(M), lora_params(M) / 1e6);
    else if (!strcmp(a, "off"))
    {
        if (M->lora)
        {
            lora_disable(M);
            printf("LoRA off: base weights restored, adapter discarded\n");
        }
        else
            printf("LoRA is not on\n");
    }
    else if (!strcmp(a, "merge"))
    {
        if (M->lora)
        {
            lora_merge(M);
            t->dirty = 1;
            printf("adapter merged into the weights (permanent; /save to keep)\n");
        }
        else
            printf("LoRA is not on\n");
    }
    else if (!strncmp(a, "save", 4) && (a[4] == ' ' || !a[4]))
    {
        char *p = unquote(trim(a + 4));
        if (!M->lora)
            printf("LoRA is not on\n");
        else if (!*p || lora_save(M, p))
            printf("usage: /lora save <file.lora>\n");
        else
            printf("adapter saved to %s\n", p);
    }
    else if (!strncmp(a, "load", 4) && (a[4] == ' ' || !a[4]))
    {
        char *p = unquote(trim(a + 4));
        if (!*p)
            printf("usage: /lora load <file.lora>\n");
        else if (lora_load(M, p, err, sizeof err))
            printf("cannot load: %s\n", err);
        else
            printf("adapter loaded (rank %d)\n", lora_rank(M));
    }
    else
    {
        int r = atoi(a);
        char *sp = strchr(a, ' ');
        double al = sp ? atof(sp) : 0;
        if (r < 1)
            printf("usage: /lora <rank> [alpha] | off | merge | save <file> | load <file>\n");
        else if (!lora_enable(M, r, al))
        {
            t->dirty = 1;
            printf("from now on /train and /teach change only the adapter; /lora off undoes it\n");
        }
    }
    return 0;
}

/* /replay <file>: load the original text so /teach can rehearse on it (less forgetting). Returns 1 only to quit. */
static int cmd_replay(Tui *t, char *args)
{
    if (!need_model(t))
        return 0;
    char *path = unquote(trim(args));
    topt.mask_answers = 1; /* rehearse on replies only, like the main training */
    if (!*path || try_load_file(path))
    {
        printf("usage: /replay <training text file>\n");
        return 0;
    }
    ensure_tokenizer(&t->M);
    tokenize_data(&t->M.tok);
    printf("replay text loaded: /teach will now rehearse on it so old knowledge is kept\n");
    return 0;
}

/* /reset: forget the conversation so far. Returns 1 only to quit. */
static int cmd_reset(Tui *t, char *args)
{
    (void)args;
    free(t->hist);
    t->hist = strdup("");
    printf("conversation cleared\n");
    return 0;
}

/* /ingest <files>: add text files to the compressed corpus in the database. Returns 1 only to quit. */
static int cmd_ingest(Tui *t, char *args)
{
    if (!DB_ON)
    {
        db_unavailable();
        return 0;
    }
    char *files[64];
    int nf = 0;
    for (char *tok = strtok(args, " \t"); tok && nf < 64; tok = strtok(NULL, " \t"))
        files[nf++] = unquote(tok);
    if (!nf)
    {
        printf("usage: /ingest <file> [file...]\n");
        return 0;
    }
    db_ingest(t->dbpath, files, nf, 10);
    return 0;
}

/* /distill <lambda>|off: self-distillation for the next /train and /teach (distill.c). */
static int cmd_distill(Tui *t, char *args)
{
    (void)t;
    double v = atof(args);
    if (!strcmp(args, "off") || (*args == '0' && v == 0))
    {
        topt.distill = 0;
        printf("self-distillation off\n");
    }
    else if (v > 0 && v <= 100)
    {
        topt.distill = v;
        printf("self-distillation on, lambda %g: the next /train and /teach keep the model close to how it is NOW (+30%% time)\n", v);
    }
    else
        printf("usage: /distill <lambda>|off   (try 0.5; the status shows the current value)\n");
    return 0;
}
/* /curriculum <file1> <file2> ...: load the tiers coarse to fine; /train then introduces them over the first part of the run. */
static int cmd_curriculum(Tui *t, char *args)
{
    if (!need_model(t))
        return 0;
    char *paths[8];
    int np = 0;
    for (char *tok = strtok(args, " \t"); tok && np < 8; tok = strtok(NULL, " \t"))
        paths[np++] = unquote(tok);
    if (np < 2 || data_load_tiers(paths, np))
    {
        printf("usage: /curriculum <coarse.txt> <finer.txt> [more...]   (2 to 8 files, simplest first)\n");
        return 0;
    }
    ensure_tokenizer(&t->M);
    tokenize_data(&t->M.tok);
    printf("curriculum loaded: /train now starts with the first tier and adds the others as it goes (/set curramp F: fraction of the run, default 0.6)\n");
    return 0;
}
/* /set <name> <value>: change a training or generation setting. Returns 1 only to quit. */
static int cmd_set(Tui *t, char *args)
{
    char key[32] = "";
    double v = 0;
    if (sscanf(args, "%31s %lf", key, &v) != 2)
    {
        printf("usage: /set <steps|lr|batch|temp|len|layerdecay|checkpoint|val|valbatches|answeronly|reverse|startfrac> <value>\n");
        return 0;
    }
    if (!strcmp(key, "steps") && v >= 1)
        t->steps = (int)v;
    else if (!strcmp(key, "lr") && v > 0)
        t->lr = v;
    else if (!strcmp(key, "batch") && v >= 1 && v <= 256)
        t->B = (int)v;
    else if (!strcmp(key, "temp") && v > 0)
        t->temp = v;
    else if (!strcmp(key, "len") && v >= 1 && v <= 5000)
        t->len = (int)v;
    else if (!strcmp(key, "layerdecay") && v > 0 && v <= 1)
        topt.layer_decay = v; /* 1 = same lr for every layer */
    else if (!strcmp(key, "checkpoint") && v >= 0)
        topt.ckpt_every = (int)v; /* save every N steps, 0 = off */
    else if (!strcmp(key, "val") && v >= 0 && v < 0.5)
        topt.val_frac = v; /* held-out fraction of the text */
    else if (!strcmp(key, "valbatches") && v >= 0 && v <= 100)
        topt.val_batches = (int)v;
    else if (!strcmp(key, "startfrac") && v >= 0 && v < 1)
        topt.start_frac = v; /* where on the cosine decay the NEXT /train begins */
    else if (!strcmp(key, "curramp") && v >= 0 && v <= 1)
        topt.curr_ramp = v; /* share of the run over which curriculum tiers open */
    else if (!strcmp(key, "answeronly") && (v == 0 || v == 1))
        topt.mask_answers = (int)v;
    else if (!strcmp(key, "reverse") && (v == 0 || v == 1))
        topt.reverse_roles = (int)v; /* applies to the NEXT /train "folder" */
    else
    {
        printf("cannot set '%s' to %g\n", key, v);
        return 0;
    }
    printf("%s = %g\n", key, v);

    return 0;
}

/* Execute one slash command: split the command word from its arguments, lower-case it and call the cmd_* handler
 * (one function per command, above). Handlers print a usage message and return 0 on bad input; returns 1 to quit. */
static int tui_command(Tui *t, char *line)
{
    char *cmd = line, *sp = line;
    while (*sp && !isspace((unsigned char)*sp))
        sp++;
    char *args = sp;
    if (*sp)
    {
        *sp = 0;
        args = trim(sp + 1);
    }
    for (char *p = cmd; *p; p++)
        *p = (char)tolower((unsigned char)*p); /* commands are case-insensitive */

    if (!strcmp(cmd, "/help") || !strcmp(cmd, "/?"))
        tui_help();
    else if (!strcmp(cmd, "/quit") || !strcmp(cmd, "/exit"))
        return cmd_quit(t, args);
    else if (!strcmp(cmd, "/status"))
        tui_status(t);
    else if (!strcmp(cmd, "/list-models") || !strcmp(cmd, "/list") || !strcmp(cmd, "/models"))
        return cmd_list_models(t, args);
    else if (!strcmp(cmd, "/load"))
        return cmd_load(t, args);
    else if (!strcmp(cmd, "/save"))
        return cmd_save(t, args);
    else if (!strcmp(cmd, "/delete-model") || !strcmp(cmd, "/delete"))
        return cmd_delete_model(t, args);
    else if (!strcmp(cmd, "/new"))
        return cmd_new(t, args);
    else if (!strcmp(cmd, "/optim"))
        return cmd_optim(t, args);
    else if (!strcmp(cmd, "/layers"))
        return cmd_layers(t, args);
    else if (!strcmp(cmd, "/grow"))
        return cmd_grow(t, args);
    else if (!strcmp(cmd, "/train"))
        return cmd_train(t, args);
    else if (!strcmp(cmd, "/complete") || !strcmp(cmd, "/chat"))
        return cmd_complete(t, args);
    else if (!strcmp(cmd, "/talk"))
        return cmd_talk(t, args);
    else if (!strcmp(cmd, "/teach"))
        tui_teach(t, args);
    else if (!strcmp(cmd, "/fact"))
        return cmd_fact(t, args);
    else if (!strcmp(cmd, "/lora"))
        return cmd_lora(t, args);
    else if (!strcmp(cmd, "/replay"))
        return cmd_replay(t, args);
    else if (!strcmp(cmd, "/reset"))
        return cmd_reset(t, args);
    else if (!strcmp(cmd, "/ingest"))
        return cmd_ingest(t, args);
    else if (!strcmp(cmd, "/distill"))
        return cmd_distill(t, args);
    else if (!strcmp(cmd, "/curriculum"))
        return cmd_curriculum(t, args);
    else if (!strcmp(cmd, "/set"))
        return cmd_set(t, args);
    else
        printf("unknown command %s (try /help)\n", cmd);
    return 0;
}

/* Entry point for --tui: open the database, install the Ctrl-C handler and run the read-eval loop. The prompt shows
 * the mode and whether the model is saved (#id), unsaved, or modified (*). */
int tui(const char *dbpath, int B, int accum, double lr, double temp, int len, const char *script)
{
    Tui t;
    memset(&t, 0, sizeof t);
    t.dbpath = dbpath;
    t.steps = 300;
    t.B = B;
    t.accum = accum;
    t.lr = lr;
    t.temp = temp;
    t.len = len;
    if (DB_ON)
    {
        t.db = db_open(dbpath);
        facts_use(t.db);
    }
    signal(SIGINT, on_sigint);
    printf("stacked_gpt text UI. Models are stored compressed in %s. Type /help for commands.\n", dbpath);
    if (!DB_ON)
        printf("(built without database support: /save, /load etc. are unavailable)\n");
    char line[4096], tag[200];
    FILE *src = stdin; /* --script FILE: run these commands first, then read the keyboard */
    if (script && !(src = fopen(script, "r")))
    {
        printf("cannot open script %s\n", script);
        src = stdin;
    }
    for (;;)
    {
        if (!t.have)
            snprintf(tag, sizeof tag, "no model");
        else if (t.cur_id > 0)
            snprintf(tag, sizeof tag, "#%lld %.40s%s", t.cur_id, t.cur_name, t.dirty ? "*" : "");
        else if (t.cur_name[0])
            snprintf(tag, sizeof tag, "%.60s%s", t.cur_name, t.dirty ? "*" : "");
        else
            snprintf(tag, sizeof tag, "unsaved*");
        printf("[%s | %s] > ", t.mode == 1 ? "complete" : t.mode == 2 ? "train"
                                                      : t.mode == 3   ? "talk"
                                                                      : "cmd",
               tag);
        fflush(stdout);
        if (!fgets(line, sizeof line, src))
        {
            if (src != stdin)
            {
                fclose(src);
                src = stdin;
                printf("\n(end of script)\n");
                continue;
            }
            printf("\n");
            break;
        }
        if (src != stdin)
            printf("%s", line); /* echo script lines so the log reads like a session */
        char *in = trim(line);
        if (!*in)
            continue;
        if (in[0] == '/')
        {
            if (tui_command(&t, in))
                break;
        }
        else if (t.mode == 1)
            generate(&t.M, in, t.len, t.temp, 0);
        else if (t.mode == 3)
            talk_turn(&t.M, &t.hist, in, t.len, t.temp);
        else if (t.mode == 2)
            tui_train(&t, in);
        else
            printf("Type a command (try /help). Use /talk to talk to the model or /train to teach it.\n");
    }
    if (t.have)
        model_free(&t.M);
    free(t.hist);
    return 0;
}
