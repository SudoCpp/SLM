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
    Model model;
    char *history;
    int have, dirty, mode; /* mode: 0 = idle, 1 = chat, 2 = train */
    long long current_id;
    char current_name[128];
    int steps, batch_size, accumulate, reply_length;
    double lr, temperature;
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
static int confirm(const char *question)
{
    char buf[64];
    printf("%s (y/N) ", question);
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
           "  /set autoact N            while training, every N steps let each node pick its own activation (try 200; 0 = off)\n"
           "  /explain TEXT             show tokens, attention, per-layer guesses and next-token probabilities\n"
           "  /set topk N | topp P      limit sampling to likely tokens (0 | 1 = off)\n"
           "  /set repeat R             make repeated tokens less likely, e.g. 1.2 (1 = off)\n"
           "  /set optstate 1           keep the optimizer's memory between /train runs and save it with /save\n"
           "  /prefer PAIRS [steps] [TEXT]  preference training on Good/Bad pairs, anchored with TEXT\n"
           "  /seed N                   set the random seed\n"
           "  /stop add TEXT            also end replies at TEXT; /stop blank off keeps blank lines; /stop list | clear\n"
           "  /explainsave FILE TEXT    save the /explain details for tools/learn_report.py\n"
           "  /acts                     show how many nodes of each layer use each activation\n"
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
        printf("model: %d layers, width %d, %d heads, context %d tokens, activations %s, %.2fM params\n", t->model.config.num_layers, t->model.config.embed_dim, t->model.config.num_heads,
               t->model.config.seq_len, act_mode_name(&t->model), t->model.param_count / 1e6);
        printf("optimizer: %s\n", t->model.optimizer ? "Muon + AdamW" : "AdamW");
        printf("tokens: vocab %d, %d BPE merges%s\n", t->model.config.vocab_size, t->model.tokenizer.num_merges, (t->model.config.vocab_size > 256 && !t->model.tokenizer.num_merges) ? " (learned from the first text you /train on)" : "");
        if (t->model.config.window > 0)
            printf("attention: sparse, window %d + sink %d + every %d-th token\n", t->model.config.window, t->model.config.sink_count, t->model.config.stride);
        else
            printf("attention: dense\n");
        if (t->current_id > 0)
            printf("saved as: #%lld '%s'%s\n", t->current_id, t->current_name, t->dirty ? " (changed since saving)" : "");
        else if (t->current_name[0])
            printf("saved as: file %s%s\n", t->current_name, t->dirty ? " (changed since saving)" : "");
        else
            printf("saved as: not saved yet\n");
    }
    printf("mode: %s\nsettings: steps=%d lr=%g batch=%d temp=%g len=%d\n",
           t->mode == 1 ? "complete" : t->mode == 2 ? "train"
                                   : t->mode == 3   ? "talk"
                                                    : "command",
           t->steps, t->lr, t->batch_size, t->temperature, t->reply_length);
    printf("training extras: layerdecay=%g checkpoint=%d val=%g valbatches=%d answeronly=%d reverse=%d startfrac=%g distill=%g curriculum_tiers=%d\n",
           train_options.layer_decay, train_options.ckpt_every, train_options.val_frac, train_options.val_batches, train_options.mask_answers, train_options.reverse_roles, train_options.start_frac, train_options.distill, tier_count);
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
    char *trimmed = trim(arg), *end;
    struct stat st;
    *hours = 0;
    if (*trimmed == '"' || *trimmed == '\'') /* quoted path, then maybe hours */
    {
        char *close = strchr(trimmed + 1, *trimmed);
        if (close)
        {
            *close = 0;
            char *rest = trim(close + 1);
            if (*rest)
            {
                double hours_value = strtod(rest, &end);
                *hours = (*trim(end) == 0 && hours_value > 0) ? hours_value : -1;
            }
            return trimmed + 1;
        }
    }
    if (stat(trimmed, &st) == 0)
        return trimmed; /* the whole argument is a path */
    char *last_space = strrchr(trimmed, ' '), *number = last_space ? last_space + 1 : trimmed;
    double hours_value = strtod(number, &end);
    if (end != number && *end == 0 && hours_value > 0)
    {
        *hours = hours_value;
        if (last_space)
        {
            *last_space = 0;
            return trim(trimmed);
        }
        return trimmed + strlen(trimmed); /* only a number: no path, reuse the loaded text */
    }
    return trimmed;
}

/* Train the current model on `arg`: a file or folder path, or "db" for text stored in the database, optionally followed by a
 * number of hours (see split_train_arg). The text is loaded into the global buffers (data.c), the tokenizer is learned if this
 * fresh model has none yet, the text is tokenized, then one train_steps() run updates all layers: t->steps steps, or, when
 * hours were given, as many steps as fit into that time (timed training, see train.c). */
static void tui_train(Tui *t, char *argument)
{
    int seq_len = t->model.config.seq_len;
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
    else if (!*arg && token_count)
    {
    } /* no argument: train again on the text already loaded */
    else if (try_load_file(arg))
    {
        printf("cannot read '%s' (missing, unreadable or empty)\n", arg);
        return;
    }
    static char ckpath[512]; /* checkpoints go to the model file in use, else checkpoint.bin */
    snprintf(ckpath, sizeof ckpath, "%s", t->current_id == 0 && t->current_name[0] ? t->current_name : "checkpoint.bin");
    train_options.ckpt_path = ckpath;
    if (ensure_tokenizer(&t->model))
        t->dirty = 1; /* first text for a fresh model: learn its BPE merges */
    tokenize_data(&t->model.tokenizer);
    if (token_count < (size_t)seq_len + 2)
    {
        printf("that text is too short: need more than %d tokens, got %zu\n", seq_len + 1, token_count);
        return;
    }
    if (hours > 0)
        printf("training on %zu tokens for %g hour(s) (Ctrl-C stops early; the model is saved to %s when time is up)...\n", token_count, hours, train_options.ckpt_path);
    else
        printf("training on %zu tokens for %d steps (Ctrl-C stops early)...\n", token_count, t->steps);
    train_options.seconds = hours * 3600; /* 0 = normal, step-count training */
    int done = train_steps(&t->model, t->model.config.num_layers, 0, 1, t->steps, t->batch_size, t->accumulate, t->lr, "train");
    train_options.seconds = 0;
    if (done > 0)
        t->dirty = 1;
    printf("trained %d steps. %s\n", done, t->current_id > 0 ? "Use /save to update the stored model." : "Use /save to keep this model.");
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
    char *question = NULL, *answer = NULL, *bar = strchr(args, '|');
    char *hist = t->history ? t->history : (t->history = strdup(""));
    size_t keep = strlen(hist); /* where the history stays unchanged */
    if (bar)
    {
        *bar = 0;
        question = strdup(trim(args));
        answer = strdup(trim(bar + 1));
        if (!*question || !*answer)
        {
            printf("usage: /teach <question> | <answer>\n");
            free(question);
            free(answer);
            return;
        }
    }
    else
    {
        const char *last = NULL, *search = hist; /* find the last "User: " that starts a line */
        while ((search = strstr(search, "User: ")) != NULL)
        {
            if (search == hist || search[-1] == '\n')
                last = search;
            search += 6;
        }
        const char *answer_line = last ? strstr(last, "\nAssistant:") : NULL;
        if (!answer_line)
        {
            printf("nothing to correct yet: talk to the model first (/talk), or use /teach <question> | <answer>\n");
            return;
        }
        question = strndup(last + 6, (size_t)(answer_line - last - 6));
        answer = strdup(args);
        keep = (size_t)(last - hist); /* the wrong turn is replaced below */
    }
    double first_loss = 0, last_loss = 0;
    int num_steps = teach_pair(&t->model, question, answer, TEACH_STEPS, t->lr * 0.3, &first_loss, &last_loss);
    if (num_steps < 0)
    {
        free(question);
        free(answer);
        return;
    } /* nothing was trained: keep the history as it was */
    t->dirty = 1;
    printf("learned: loss %.3f -> %.3f in %d steps. Ask again to check; /save keeps it.\n", first_loss, last_loss, num_steps);
    size_t need = keep + strlen(question) + strlen(answer) + 32;
    char *new_history = malloc(need);
    snprintf(new_history, need, "%.*sUser: %s\nAssistant: %s\n", (int)keep, hist, question, answer);
    free(t->history);
    t->history = new_history;
    free(question);
    free(answer);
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
        char *path = unquote(trim(args)), error[160];
        size_t length = 0;
        FILE *file = fopen(path, "rb");
        unsigned char *buffer = NULL;
        if (file)
        {
            fseek(file, 0, SEEK_END);
            long file_size = ftell(file);
            fseek(file, 0, SEEK_SET);
            if (file_size > 0 && (buffer = malloc((size_t)file_size)) && fread(buffer, 1, (size_t)file_size, file) == (size_t)file_size)
                length = (size_t)file_size;
            fclose(file);
        }
        Model loaded;
        if (!length || model_from_buf(&loaded, buffer, length, error, sizeof error))
        {
            printf("cannot load '%s': %s\n", path, length ? error : "missing or unreadable");
            free(buffer);
            return 0;
        }
        free(buffer);
        if (t->have)
            model_free(&t->model);
        t->model = loaded;
        t->have = 1;
        t->dirty = 0;
        t->current_id = 0;
        snprintf(t->current_name, sizeof t->current_name, "%s", path);
        static char opt_source[4096];
        snprintf(opt_source, sizeof opt_source, "%s", path);
        train_options.opt_load = opt_source; /* used by the next /train if optstate is 1 */
        printf("loaded %s: %d layers, width %d, context %d, activations %s\n", path, loaded.config.num_layers, loaded.config.embed_dim, loaded.config.seq_len, act_mode_name(&loaded));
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
    Model loaded;
    char name[128], error[160];
    if (mdb_load(t->db, id, &loaded, name, sizeof name, error, sizeof error))
    {
        printf("cannot load: %s\n", error);
        return 0;
    }
    if (t->have)
        model_free(&t->model);
    t->model = loaded;
    t->have = 1;
    t->dirty = 0;
    t->current_id = id;
    snprintf(t->current_name, sizeof t->current_name, "%s", name);
    printf("loaded #%lld '%s': %d layers, width %d, context %d, activations %s\n", id, name, loaded.config.num_layers, loaded.config.embed_dim, loaded.config.seq_len, act_mode_name(&loaded));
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
        char *path = *args ? unquote(trim(args)) : t->current_name;
        if (!*path)
        {
            printf("usage: /save <file.bin>\n");
            return 0;
        }
        save_model(&t->model, path);
        if (train_options.opt_state && t->model.adam_steps > 0)
            opt_state_save(&t->model, path, t->model.adam_steps);
        snprintf(t->current_name, sizeof t->current_name, "%s", path);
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
        id = t->current_id > 0 ? t->current_id : mdb_next_id(t->db);
    char old[128];
    if (id != t->current_id && mdb_name(t->db, id, old, sizeof old))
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
    if (!*use_name && id == t->current_id)
        use_name = t->current_name;
    char final_name[128];
    if (!mdb_save(t->db, id, use_name, &t->model, final_name, sizeof final_name))
    {
        t->current_id = id;
        snprintf(t->current_name, sizeof t->current_name, "%s", final_name);
        t->dirty = 0;
    }
    return 0;
}

/* /delete-model <id>: remove a stored model (asks first). Returns 1 only to quit. */
static int cmd_delete_model(Tui *t, char *args)
{
    char *end;
    long long id = strtoll(args, &end, 10);
    char name[128];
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
    if (!mdb_name(t->db, id, name, sizeof name))
    {
        printf("no model with id %lld\n", id);
        return 0;
    }
    char q[200];
    snprintf(q, sizeof q, "Permanently delete model #%lld '%s'?", id, name);
    if (!confirm(q))
    {
        printf("cancelled\n");
        return 0;
    }
    mdb_delete(t->db, id);
    printf("deleted #%lld '%s'\n", id, name);
    if (id == t->current_id && t->have)
    {
        t->current_id = 0;
        t->dirty = 1;
        printf("(the copy in memory is kept, but it is no longer saved)\n");
    }
    return 0;
}

/* /new key=value ...: create a fresh, untrained model. Parses the shape options, checks them, then model_init(). Returns 1 only to quit. */
static int cmd_new(Tui *t, char *args)
{
    int optim = 0, layers = 4, embed_dim = 64, num_heads = 4, seq_len = 64, mixed = 0, failed = 0, vocab = 512, window = 32, stride = 8, sink = 2;
    /* parse "key=value" words; any unknown key or missing "=" is a usage error */
    for (char *word = strtok(args, " \t"); word; word = strtok(NULL, " \t"))
    {
        char *equals_sign = strchr(word, '=');
        if (!equals_sign)
        {
            failed = 1;
            break;
        }
        *equals_sign = 0;
        int value = atoi(equals_sign + 1);
        if (!strcmp(word, "layers"))
            layers = value;
        else if (!strcmp(word, "embd"))
            embed_dim = value;
        else if (!strcmp(word, "heads"))
            num_heads = value;
        else if (!strcmp(word, "seq"))
            seq_len = value;
        else if (!strcmp(word, "vocab"))
            vocab = value;
        else if (!strcmp(word, "window"))
            window = value;
        else if (!strcmp(word, "stride"))
            stride = value;
        else if (!strcmp(word, "sink"))
            sink = value;
        else if (!strcmp(word, "optim"))
            optim = !strcasecmp(equals_sign + 1, "muon");
        else if (!strcmp(word, "mixed"))
            mixed = !strcmp(equals_sign + 1, "on") || !strcmp(equals_sign + 1, "yes") || value == 1;
        else
        {
            failed = 1;
            break;
        }
    }
    if (failed || layers < 1 || layers > MAX_LAYERS || num_heads < 1 || embed_dim < 8 || embed_dim % num_heads || (embed_dim / num_heads) % 2 || seq_len < 2 || seq_len > MAX_SEQ_LEN ||
        vocab < 256 || vocab > MAX_VOCAB || window < 0 || stride < 0 || sink < 0)
    {
        printf("usage: /new [layers=4 embd=64 heads=4 seq=64 mixed=on vocab=512 window=32 stride=8 sink=2 optim=adam|muon]\n"
               "  embd must divide by heads and embd/heads must be even (RoPE); layers <= %d, seq <= %d, vocab 256..%d;\n"
               "  window=0 gives dense attention; vocab=256 means plain bytes\n",
               MAX_LAYERS, MAX_SEQ_LEN, MAX_VOCAB);
        return 0;
    }
    /* rough parameter count: 12*C^2 per layer (4C^2 attention + 8C^2 MLP) plus the embedding table */
    if ((double)layers * 12.0 * embed_dim * embed_dim + (double)vocab * embed_dim > 5e7)
    {
        printf("that model is too large for this program (limit about 50M parameters)\n");
        return 0;
    }
    if (!tui_guard(t, "creating a new model"))
    {
        printf("cancelled\n");
        return 0;
    }
    Config config = {vocab, seq_len, embed_dim, num_heads, layers, window, stride, sink};
    if (t->have)
        model_free(&t->model);
    model_init(&t->model, &config, 0.02);
    set_act_mode(&t->model, mixed);
    t->model.optimizer = optim;
    t->have = 1;
    t->dirty = 1;
    t->current_id = 0;
    t->current_name[0] = 0;
    printf("new model: %d layers, width %d, %d heads, context %d tokens, vocab %d, %s attention, activations %s, %.2fM params.\n",
           layers, embed_dim, num_heads, seq_len, vocab, window > 0 ? "sparse" : "dense", mixed ? "mixed" : "gelu", t->model.param_count / 1e6);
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
        printf("optimizer: %s\n", t->model.optimizer ? "Muon (weight matrices) + AdamW (the rest)" : "AdamW");
    else if (!strcasecmp(args, "adam") || !strcasecmp(args, "muon"))
    {
        t->model.optimizer = !strcasecmp(args, "muon");
        t->dirty = 1;
        printf("optimizer is now %s (the Adam/Muon state restarts at every /train anyway)\n", t->model.optimizer ? "Muon" : "AdamW");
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
        printf("%d layers (at most %d)\n", t->model.config.num_layers, MAX_LAYERS);
    return 0;
}

/* /grow <n> [copy]: add layers (progressive stacking, see stacking.c). Returns 1 only to quit. */
static int cmd_grow(Tui *t, char *args)
{
    if (!need_model(t))
        return 0;
    int copy = strstr(args, "copy") != NULL, extra_layers = atoi(args), old_layers = t->model.config.num_layers, new_layers = old_layers + extra_layers; /* the argument is how many to ADD */
    if (extra_layers < 1 || new_layers > MAX_LAYERS)
    {
        printf("usage: /grow <layers to add> [copy]   (the model has %d layers now; at most %d in total)\n", old_layers, MAX_LAYERS);
        return 0;
    }
    /* model_resize enlarges the parameter arrays (new layers identity-initialised); "copy" then duplicates the old layers */
    model_resize(&t->model, new_layers);
    if (copy)
        grow_copy(&t->model, old_layers, new_layers);
    t->dirty = 1;
    printf("added %d layers: %d -> %d (%s). /train to teach the new layers.\n", extra_layers, old_layers, new_layers, copy ? "copies of existing layers" : "new layers start as no-ops");
    return 0;
}

/* /train [file|folder|db] [hours]: switch to train mode and, with an argument, train now (tui_train). Returns 1 only to quit. */
static int cmd_train(Tui *t, char *args)
{
    if (!need_model(t))
        return 0;
    t->mode = 2;
    if (*args || token_count)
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
    free(t->history);
    t->history = strdup("");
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
    char *text = trim(args), *space = strchr(text, ' ');
    char subcommand[16] = "";
    if (space)
    {
        snprintf(subcommand, sizeof subcommand, "%.*s", (int)(space - text) < 15 ? (int)(space - text) : 15, text);
        text = trim(space + 1);
    }
    else
    {
        snprintf(subcommand, sizeof subcommand, "%s", text);
        text = "";
    }
    if (!strcmp(subcommand, "on") || !strcmp(subcommand, "off"))
    {
        facts_enable(!strcmp(subcommand, "on"));
        printf("facts %s%s\n", subcommand, !strcmp(subcommand, "on") ? ": matching facts now go at the top of each /talk prompt" : "");
    }
    else if (!strcmp(subcommand, "list") || !*subcommand)
    {
        printf("facts (%s):\n", facts_enabled() ? "ON" : "off, /fact on to use them");
        if (!facts_list())
            printf("  (none yet: /fact set name Casey)\n");
    }
    else if (!strcmp(subcommand, "clear"))
    {
        facts_clear();
        printf("all facts deleted\n");
    }
    else if (!strcmp(subcommand, "del"))
    {
        if (facts_del(text))
            printf("no fact named '%s'\n", text);
        else
            printf("deleted %s\n", text);
    }
    else if (!strcmp(subcommand, "set"))
    {
        char *value_start = strchr(text, ' ');
        if (!value_start)
        {
            printf("usage: /fact set <key> <value>   e.g. /fact set teacher Mr. Davis\n");
            return 0;
        }
        *value_start = 0;
        char *keywords = strstr(value_start + 1, " | ");
        if (keywords)
        {
            *keywords = 0;
            keywords += 3;
        }
        if (!facts_set(text, trim(value_start + 1), keywords))
            printf("%s = %s\n", text, trim(value_start + 1));
    }
    else if (!strcmp(subcommand, "test"))
    {
        char fact_header[300];
        int was_enabled = facts_enabled();
        facts_enable(1);
        printf("%s", facts_select(text, NULL, fact_header, sizeof fact_header) ? fact_header : "(no facts match: the prompt gets no Facts line)\n");
        facts_enable(was_enabled);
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
    Model *model = &t->model;
    char *text = trim(args), error[200];
    if (!*text)
        printf(model->lora ? "LoRA is ON: rank %d, %.3fM adapter params (base weights frozen)\n" : "LoRA is off. /lora <rank> [alpha] turns it on (try /lora 8)\n", lora_rank(model), lora_params(model) / 1e6);
    else if (!strcmp(text, "off"))
    {
        if (model->lora)
        {
            lora_disable(model);
            printf("LoRA off: base weights restored, adapter discarded\n");
        }
        else
            printf("LoRA is not on\n");
    }
    else if (!strcmp(text, "merge"))
    {
        if (model->lora)
        {
            lora_merge(model);
            t->dirty = 1;
            printf("adapter merged into the weights (permanent; /save to keep)\n");
        }
        else
            printf("LoRA is not on\n");
    }
    else if (!strncmp(text, "save", 4) && (text[4] == ' ' || !text[4]))
    {
        char *path = unquote(trim(text + 4));
        if (!model->lora)
            printf("LoRA is not on\n");
        else if (!*path || lora_save(model, path))
            printf("usage: /lora save <file.lora>\n");
        else
            printf("adapter saved to %s\n", path);
    }
    else if (!strncmp(text, "load", 4) && (text[4] == ' ' || !text[4]))
    {
        char *path = unquote(trim(text + 4));
        if (!*path)
            printf("usage: /lora load <file.lora>\n");
        else if (lora_load(model, path, error, sizeof error))
            printf("cannot load: %s\n", error);
        else
            printf("adapter loaded (rank %d)\n", lora_rank(model));
    }
    else
    {
        int rank = atoi(text);
        char *space = strchr(text, ' ');
        double alpha = space ? atof(space) : 0;
        if (rank < 1)
            printf("usage: /lora <rank> [alpha] | off | merge | save <file> | load <file>\n");
        else if (!lora_enable(model, rank, alpha))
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
    train_options.mask_answers = 1; /* rehearse on replies only, like the main training */
    if (!*path || try_load_file(path))
    {
        printf("usage: /replay <training text file>\n");
        return 0;
    }
    ensure_tokenizer(&t->model);
    tokenize_data(&t->model.tokenizer);
    printf("replay text loaded: /teach will now rehearse on it so old knowledge is kept\n");
    return 0;
}

/* /reset: forget the conversation so far. Returns 1 only to quit. */
static int cmd_reset(Tui *t, char *args)
{
    (void)args;
    free(t->history);
    t->history = strdup("");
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
    int num_files = 0;
    for (char *word = strtok(args, " \t"); word && num_files < 64; word = strtok(NULL, " \t"))
        files[num_files++] = unquote(word);
    if (!num_files)
    {
        printf("usage: /ingest <file> [file...]\n");
        return 0;
    }
    db_ingest(t->dbpath, files, num_files, 10);
    return 0;
}

/* /distill <lambda>|off: self-distillation for the next /train and /teach (distill.c). */
static int cmd_distill(Tui *t, char *args)
{
    (void)t;
    double v = atof(args);
    if (!strcmp(args, "off") || (*args == '0' && v == 0))
    {
        train_options.distill = 0;
        printf("self-distillation off\n");
    }
    else if (v > 0 && v <= 100)
    {
        train_options.distill = v;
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
    int num_paths = 0;
    for (char *word = strtok(args, " \t"); word && num_paths < 8; word = strtok(NULL, " \t"))
        paths[num_paths++] = unquote(word);
    if (num_paths < 2 || data_load_tiers(paths, num_paths))
    {
        printf("usage: /curriculum <coarse.txt> <finer.txt> [more...]   (2 to 8 files, simplest first)\n");
        return 0;
    }
    ensure_tokenizer(&t->model);
    tokenize_data(&t->model.tokenizer);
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
        printf("usage: /set <steps|lr|batch|temp|len|layerdecay|checkpoint|val|valbatches|answeronly|reverse|startfrac|autoact|topk|topp|repeat|repeatlast|optstate> <value>\n");
        return 0;
    }
    if (!strcmp(key, "steps") && v >= 1)
        t->steps = (int)v;
    else if (!strcmp(key, "lr") && v > 0)
        t->lr = v;
    else if (!strcmp(key, "batch") && v >= 1 && v <= 256)
        t->batch_size = (int)v;
    else if (!strcmp(key, "temp") && v > 0)
        t->temperature = v;
    else if (!strcmp(key, "len") && v >= 1 && v <= 5000)
        t->reply_length = (int)v;
    else if (!strcmp(key, "layerdecay") && v > 0 && v <= 1)
        train_options.layer_decay = v; /* 1 = same lr for every layer */
    else if (!strcmp(key, "checkpoint") && v >= 0)
        train_options.ckpt_every = (int)v; /* save every N steps, 0 = off */
    else if (!strcmp(key, "val") && v >= 0 && v < 0.5)
        train_options.val_frac = v; /* held-out fraction of the text */
    else if (!strcmp(key, "valbatches") && v >= 0 && v <= 100)
        train_options.val_batches = (int)v;
    else if (!strcmp(key, "startfrac") && v >= 0 && v < 1)
        train_options.start_frac = v; /* where on the cosine decay the NEXT /train begins */
    else if (!strcmp(key, "curramp") && v >= 0 && v <= 1)
        train_options.curr_ramp = v; /* share of the run over which curriculum tiers open */
    else if (!strcmp(key, "answeronly") && (v == 0 || v == 1))
        train_options.mask_answers = (int)v;
    else if (!strcmp(key, "reverse") && (v == 0 || v == 1))
        train_options.reverse_roles = (int)v; /* applies to the NEXT /train "folder" */
    else if (!strcmp(key, "topk") && v >= 0 && v <= 1000000)
        sample_options.top_k = (int)v; /* 0 = off */
    else if (!strcmp(key, "topp") && v > 0 && v <= 1)
        sample_options.top_p = v; /* 1 = off */
    else if (!strcmp(key, "repeat") && v >= 1 && v <= 10)
        sample_options.repeat_penalty = v; /* 1 = off */
    else if (!strcmp(key, "repeatlast") && v >= 1 && v <= 100000)
        sample_options.repeat_last = (int)v;
    else if (!strcmp(key, "optstate") && (v == 0 || v == 1))
        train_options.opt_state = (int)v;
    else if (!strcmp(key, "autoact") && v >= 0 && v <= 1000000)
        train_options.auto_act_every = (int)v; /* 0 = off */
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
    else if (!strcmp(cmd, "/explain"))
    {
        if (!t->have)
            printf("no model (use /new or /load)\n");
        else
            explain_text(&t->model, args, t->temperature);
    }
    else if (!strcmp(cmd, "/prefer")) /* /prefer PAIRS [steps] [anchor text] */
    {
        char path[1024], anchor[1024] = "";
        int steps = 100;
        if (!t->have)
            printf("no model (use /new or /load)\n");
        else if (sscanf(args, "%1023s %d %1023s", path, &steps, anchor) < 1 || steps < 1)
            printf("usage: /prefer <pairs file> [steps] [anchor text file]\n");
        else if (!preference_train(&t->model, path, anchor[0] ? anchor : NULL, steps, 1e-5, 1.0))
            t->dirty = 1;
    }
    else if (!strcmp(cmd, "/seed"))
    {
        if (*args)
        {
            seed_random(strtoull(args, NULL, 10));
            printf("seed set\n");
        }
        else
            printf("usage: /seed N\n");
    }
    else if (!strcmp(cmd, "/stop")) /* /stop add TEXT | blank on|off | clear | list */
    {
        if (!strncmp(args, "add ", 4))
        {
            if (!stop_rules_add(args + 4))
                printf("cannot add that stop\n");
        }
        else if (!strcmp(args, "blank off"))
            stop_rules.keep_blank_lines = 1;
        else if (!strcmp(args, "blank on"))
            stop_rules.keep_blank_lines = 0;
        else if (!strcmp(args, "clear"))
        {
            stop_rules.count = 0;
            stop_rules.keep_blank_lines = 0;
        }
        else if (*args && strcmp(args, "list"))
            printf("usage: /stop add TEXT | blank on|off | clear | list\n");
        printf("a reply ends at the next \"User:\"%s", stop_rules.keep_blank_lines ? "" : ", a blank line");
        for (int i = 0; i < stop_rules.count; i++)
        {
            printf(", \"");
            for (const char *p = stop_rules.text[i]; *p; p++)
                if (*p == '\n')
                    printf("\\n");
                else
                    putchar(*p);
            printf("\"");
        }
        printf("\n");
    }
    else if (!strcmp(cmd, "/explainsave")) /* /explainsave FILE.json TEXT */
    {
        char path[1024];
        int used = 0;
        if (!t->have)
            printf("no model (use /new or /load)\n");
        else if (sscanf(args, "%1023s %n", path, &used) < 1 || !args[used])
            printf("usage: /explainsave <file.json> <text>\n");
        else
            explain_write_json(&t->model, args + used, path);
    }
    else if (!strcmp(cmd, "/acts"))
    {
        if (!t->have)
            printf("no model (use /new or /load)\n");
        else
            act_print_summary(&t->model, t->model.config.num_layers);
    }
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
int tui(const char *dbpath, int batch_size, int accumulate, double lr, double temp, int reply_length, const char *script)
{
    Tui t;
    memset(&t, 0, sizeof t);
    t.dbpath = dbpath;
    t.steps = 300;
    t.batch_size = batch_size;
    t.accumulate = accumulate;
    t.lr = lr;
    t.temperature = temp;
    t.reply_length = reply_length;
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
        else if (t.current_id > 0)
            snprintf(tag, sizeof tag, "#%lld %.40s%s", t.current_id, t.current_name, t.dirty ? "*" : "");
        else if (t.current_name[0])
            snprintf(tag, sizeof tag, "%.60s%s", t.current_name, t.dirty ? "*" : "");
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
            generate(&t.model, in, t.reply_length, t.temperature, 0);
        else if (t.mode == 3)
            talk_turn(&t.model, &t.history, in, t.reply_length, t.temperature);
        else if (t.mode == 2)
            tui_train(&t, in);
        else
            printf("Type a command (try /help). Use /talk to talk to the model or /train to teach it.\n");
    }
    if (t.have)
        model_free(&t.model);
    free(t.history);
    return 0;
}
