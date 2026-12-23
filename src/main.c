/*
 * main.c - Command-line parsing and the staged training driver.
 * (part of the stacked GPT program; shared declarations are in sgpt.h)
 *
 * COMMAND LINE (all optional; "N" = number, "F" = file)
 *   Training schedule
 *     --stages 2,4,8     layer count of each stage; must not shrink (default 2,4,8)
 *     --steps 300,300,600  optimizer steps per stage, same count as --stages
 *     --init copy        when growing, copy the old layers into the new ones (progressive
 *                        stacking). Without it the new layers keep their identity init.
 *     --freeze-layers    when growing, train only the new layers (and not the embedding)
 *     --lora-r N         LoRA: freeze the model and train small rank-N adapters instead (needs --load; see lora.c)
 *     --lora-alpha F     LoRA strength, scale = alpha / r (default 2r)
 *     --lora-load FILE   start from a saved adapter (.lora) and keep training it
 *     --lora-save FILE   write the adapter (small file) after training; --save then writes the merged model
 *     --batch N --accum N  sequences per batch, and gradient-accumulation micro-batches
 *     --lr N             peak learning rate (default 3e-3)
 *   Model shape (ignored with --load, the file already knows)
 *     --seq N --embd N --heads N   context length T, width C, attention heads NH
 *     --vocab N          tokenizer size, 256 = plain bytes; 256 + merges
 *     --window N --stride N --sink N --dense   sparse attention pattern (--dense = window 0)
 *     --mixed-act        use 6 different activation functions across hidden units
 *   Data / model files
 *     --data F           training text (else synthetic text); F may also be a FOLDER of .doc/.rtf/.htm/.txt/.cha files
 *                        (converted, de-duplicated and stripped of repeated headers/footers in memory, see doc2txt.c)
 *     --save F / --load F
 *     --convert SRC DST  convert a folder of documents to clean .txt files in DST (doc2txt.c); with
 *                        --combine FILE also one shuffled training file; --min-chars N (200);
 *                        --boiler N: delete lines that occur in >= N documents (20; 0 = keep everything)
 *   Optimizer (optimizer.c)
 *     --optim adam|muon  adam (default): AdamW for every weight. muon: the hidden weight matrices are updated by Muon
 *                        (orthogonalized momentum), the rest by AdamW. Chosen when the model is created and saved in the model file.
 *   Training extras (train.c)
 *     --layer-decay F    layer-wise learning rates: each layer below the top uses F times the lr of the one above (0.7..0.9; 1 = off)
 *     --checkpoint N     save the model every N steps (to the --save file, else checkpoint.bin); continue later with --load
 *     --val-frac F       hold out this fraction of the tokens (default 0.01) and print the held-out loss; --val-batches N (4; 0 = off)
 *     --start-frac F     begin the cosine learning-rate decay F (0..1) of the way along instead of at the top: when continuing a
 *                        stopped run use the "sched X%" in its log, F = X/100, so the lr does not jump back up to the full value
 *     --reverse-roles    CHILDES (.cha) transcripts: child = User, parent = Assistant (default: parent = User, child = Assistant)
 *     --answer-only      learn only the assistant's replies in "User: ...\nAssistant: ..." text
 *   Using the model
 *     --talk             conversation loop in "User:/Assistant:" form (the model must be trained on that layout)
 *     --complete         interactive prompt loop (text completion; --chat is the old name);  --temp N sampling temperature;  --len N tokens to generate
 *     --analyze [--eval-seqs N]   ablation analysis of hidden units
 *     --tui              interactive text UI (tui.c); --script FILE runs the commands in FILE first, then reads the keyboard
 *     --selftest         run the consistency / gradient checks and exit (selftest.c)
 *   Database (needs a build with -DHAVE_DB)
 *     --db F             database file; --ingest FILES... store text files in it
 *     --db-stats, --db-export F, --use-db (train on text stored in the db), --zstd-level 1..22
 */
#include "sgpt.h"

/* ------------------------------------------------------------------ main */
/* Parse "2,4,8" into out[] and return how many numbers there were (a very simple strtok split). */
static int parse_list(const char *s, int *out) /* out has room for MAXL entries */
{
    int n = 0;
    size_t len = strlen(s) + 1;
    char *buf = malloc(len);
    memcpy(buf, s, len);
    for (char *t = strtok(buf, ","); t; t = strtok(NULL, ","))
    {
        if (n >= MAXL)
        {
            fprintf(stderr, "too many entries in a list (at most %d)\n", MAXL);
            exit(1);
        }
        out[n++] = atoi(t);
    }
    free(buf);
    return n;
}

/* ------------------------------------------------------------------ helpers used by main() */
/* --fact / --fact-del / --facts-list / --facts-show / --facts: open the fact table in the --db file and act on it (facts.c).
 * Returns an exit code (0 or 1) when nothing else is left to do after the edits, or -1 to carry on (talking, training). */
static int facts_cli(const char *dbpath, const char **sets, int nset, const char **dels, int ndel, int list, const char *show, const char *prev)
{
    if (!DB_ON)
    {
        db_unavailable();
        return 1;
    }
    const char *path = dbpath ? dbpath : "stacked_gpt.db";
    facts_use(db_open(path));
    facts_enable(1);
    for (int i = 0; i < nset; i++)
    {
        char buf[200];
        snprintf(buf, sizeof buf, "%s", sets[i]);
        char *eq = strchr(buf, '=');
        if (!eq)
        {
            fprintf(stderr, "--fact needs key=value, got '%s'\n", sets[i]);
            return 1;
        }
        *eq = 0;
        if (facts_set(buf, eq + 1, NULL))
            return 1;
    }
    for (int i = 0; i < ndel; i++)
        if (facts_del(dels[i]))
            fprintf(stderr, "no fact named %s\n", dels[i]);
    if (list || nset || ndel)
    {
        printf("facts in %s:\n", path);
        if (!facts_list())
            printf("  (none)\n");
    }
    if (show)
    {
        char fh[300];
        int n = facts_select(show, prev, fh, sizeof fh);
        printf("%s", n ? fh : "(no facts match this question: the prompt gets no Facts line)\n");
    }
    return -1;
}

/* --lora-load FILE / --lora-r N: put the (already loaded or created) model into LoRA mode before training (lora.c). 0 = ok. */
static int setup_lora(Model *M, int r, double alpha, const char *loadfile)
{
    if (loadfile)
    {
        char err[200];
        if (lora_load(M, loadfile, err, sizeof err))
        {
            fprintf(stderr, "--lora-load: %s\n", err);
            return 1;
        }
        printf("loaded LoRA adapter %s (rank %d)\n", loadfile, lora_rank(M));
        return 0;
    }
    return r > 0 ? lora_enable(M, r, alpha) : 0;
}

/* The staged schedule: for every stage, grow to that depth (progressive stacking, stacking.c), optionally copy the old
 * layers upward and freeze them, then train (train.c). `prev` = layers active before the first stage. */
static void run_stages(Model *M, const int *stages, const int *steps, int ns, int prev, int freeze, int copy, int B, int accum, double lr)
{
    for (int s = 0; s < ns; s++)
    {
        /* depth = layers active this stage; ft = first trainable layer (--freeze-layers trains only the newly added ones) */
        int depth = stages[s], grows = depth > prev;
        int ft = (freeze && prev && grows) ? prev : 0;
        /* copy the previous layers into the new ones before training (progressive stacking) */
        if (grows && prev && copy)
            grow_copy(M, prev, depth);
        char label[32];
        snprintf(label, sizeof label, "stage %d", s + 1);
        /* the embedding is trained only when nothing is frozen */
        train_steps(M, depth, ft, ft == 0, steps[s], B, accum, lr, label);
        prev = depth;
    }
}

/*
 * MAP OF THE PROGRAM
 *   1. parse arguments (loop below); --selftest and --tui leave immediately.
 *   2. database-only commands (ingest / stats / export) run and exit unless --use-db.
 *   3. build or load the model:
 *        fresh : ensure_data() loads text (data.c) -> tok_train() learns BPE merges
 *                (tokenizer.c) -> model_init() allocates the model at its FINAL depth
 *                (the last entry of --stages) with identity init (model.c), so extra layers
 *                start as no-ops and the small network inside computes the same function.
 *        --load: load_model() (save_load.c); the model may be grown with model_resize().
 *   4. progressive stacking: for each stage s, train_steps() (train.c) trains the first
 *      stages[s] layers for steps[s] steps. Between stages the depth grows, 2 -> 4 -> 8:
 *      with --init copy, grow_copy() (stacking.c) duplicates the trained layers into the
 *      new ones so the deeper net starts from the shallow net's knowledge instead of from
 *      scratch; train_steps itself runs forward/backward (forward_backward.c, kernels_*.c)
 *      and AdamW (optimizer.c). Training small first is cheap, so most steps are spent
 *      where they cost least.
 *   5. optionally save_model(), analyze() (analyze.c), then chat_loop() or one sample
 *      through generate() (kv_generate.c).
 */
int main(int argc, char **argv)
{
    const char *datafile = NULL, *stages_s = NULL, *steps_s = NULL, *savefile = NULL, *loadfile = NULL;
    const char *dbpath = NULL, *exportfile = NULL;
    char **ingest = malloc(sizeof(char *) * (size_t)argc);
    int nif = 0;
    int copy = 0, freeze = 0, chat = 0, talk = 0, genlen = 200, B = 8, T = 64, C = 64, NH = 4, accum = 1;
    int mixed = 0, do_analyze = 0, eval_seqs = 4, use_db = 0, db_stats_flag = 0, zlevel = 10, tui_flag = 0;
    int vocab = 512, win = 32, stride = 8, sink = 2, attn_given = 0;
    const char *optim_s = NULL; /* --optim adam|muon (default adam; a loaded model keeps its own) */
    const char *conv_src = NULL, *conv_dst = NULL, *combine = NULL, *script = NULL;
    int min_chars = 200, boiler = 20;
    double lr = 3e-3, temp = 0.8;
    const char *curriculum_s = NULL; /* --curriculum a.txt,b.txt,c.txt (data.c) */
    int use_facts = 0, nfact = 0, ndel = 0, facts_list_flag = 0;
    const char *fact_args[64], *fact_dels[64], *facts_show = NULL, *facts_prev = NULL; /* facts.c */
    int lora_r = 0;
    double lora_alpha = 0;
    const char *lora_loadf = NULL, *lora_savef = NULL; /* LoRA adapters, see lora.c */
    /* hand-rolled option parser: flags take no value; `more` guards options that need the next argv entry */
    for (int i = 1; i < argc; i++)
    {
        const char *k = argv[i];
        int more = i + 1 < argc;
        if (!strcmp(k, "--selftest"))
            return selftest();
        else if (!strcmp(k, "--freeze-layers") || !strcmp(k, "--freeze-old"))
            freeze = 1; /* --freeze-old = old name, kept as alias */
        else if (more && !strcmp(k, "--distill"))
            topt.distill = atof(argv[++i]);
        else if (more && !strcmp(k, "--curriculum"))
            curriculum_s = argv[++i];
        else if (more && !strcmp(k, "--curriculum-ramp"))
            topt.curr_ramp = atof(argv[++i]);
        else if (more && !strcmp(k, "--lora-r"))
            lora_r = atoi(argv[++i]);
        else if (more && !strcmp(k, "--lora-alpha"))
            lora_alpha = atof(argv[++i]);
        else if (more && !strcmp(k, "--lora-load"))
            lora_loadf = argv[++i];
        else if (more && !strcmp(k, "--lora-save"))
            lora_savef = argv[++i];
        else if (!strcmp(k, "--complete") || !strcmp(k, "--chat"))
            chat = 1;
        else if (!strcmp(k, "--talk"))
            talk = 1;
        else if (!strcmp(k, "--facts"))
            use_facts = 1;
        else if (more && !strcmp(k, "--fact") && nfact < 64)
            fact_args[nfact++] = argv[++i];
        else if (more && !strcmp(k, "--fact-del") && ndel < 64)
            fact_dels[ndel++] = argv[++i];
        else if (!strcmp(k, "--facts-list"))
            facts_list_flag = 1;
        else if (more && !strcmp(k, "--facts-show"))
            facts_show = argv[++i];
        else if (more && !strcmp(k, "--facts-prev"))
            facts_prev = argv[++i];
        else if (more && !strcmp(k, "--optim"))
            optim_s = argv[++i];
        else if (!strcmp(k, "--tui"))
            tui_flag = 1;
        else if (i + 2 < argc && !strcmp(k, "--convert"))
        {
            conv_src = argv[i + 1];
            conv_dst = argv[i + 2];
            i += 2;
        }
        else if (more && !strcmp(k, "--combine"))
            combine = argv[++i];
        else if (more && !strcmp(k, "--min-chars"))
            min_chars = atoi(argv[++i]);
        else if (more && !strcmp(k, "--boiler"))
            boiler = atoi(argv[++i]);
        else if (more && !strcmp(k, "--script"))
            script = argv[++i];
        else if (more && !strcmp(k, "--layer-decay"))
            topt.layer_decay = atof(argv[++i]);
        else if (more && !strcmp(k, "--checkpoint"))
            topt.ckpt_every = atoi(argv[++i]);
        else if (!strcmp(k, "--opt-state"))
            topt.opt_state = 1;
        else if (more && !strcmp(k, "--start-frac"))
            topt.start_frac = atof(argv[++i]);
        else if (more && !strcmp(k, "--hours"))
            topt.seconds = atof(argv[++i]) * 3600.0; /* timed run: ignores --steps; use ONE stage */
        else if (more && !strcmp(k, "--val-frac"))
            topt.val_frac = atof(argv[++i]);
        else if (more && !strcmp(k, "--val-batches"))
            topt.val_batches = atoi(argv[++i]);
        else if (!strcmp(k, "--answer-only"))
            topt.mask_answers = 1;
        else if (!strcmp(k, "--reverse-roles"))
            topt.reverse_roles = 1;
        else if (!strcmp(k, "--mixed-act"))
            mixed = 1;
        else if (!strcmp(k, "--analyze"))
            do_analyze = 1;
        else if (!strcmp(k, "--use-db"))
            use_db = 1;
        else if (!strcmp(k, "--db-stats"))
            db_stats_flag = 1;
        else if (!strcmp(k, "--dense"))
        {
            win = 0;
            attn_given = 1;
        }
        else if (!strcmp(k, "--ingest"))
            while (i + 1 < argc && strncmp(argv[i + 1], "--", 2))
                ingest[nif++] = argv[++i];
        else if (more && !strcmp(k, "--db"))
            dbpath = argv[++i];
        else if (more && !strcmp(k, "--db-export"))
            exportfile = argv[++i];
        else if (more && !strcmp(k, "--zstd-level"))
            zlevel = atoi(argv[++i]);
        else if (more && !strcmp(k, "--eval-seqs"))
            eval_seqs = atoi(argv[++i]);
        else if (more && !strcmp(k, "--init"))
            copy = !strcmp(argv[++i], "copy");
        else if (more && !strcmp(k, "--data"))
            datafile = argv[++i];
        else if (more && !strcmp(k, "--save"))
            savefile = argv[++i];
        else if (more && !strcmp(k, "--load"))
            loadfile = argv[++i];
        else if (more && !strcmp(k, "--stages"))
            stages_s = argv[++i];
        else if (more && !strcmp(k, "--steps"))
            steps_s = argv[++i];
        else if (more && !strcmp(k, "--batch"))
            B = atoi(argv[++i]);
        else if (more && !strcmp(k, "--seq"))
            T = atoi(argv[++i]);
        else if (more && !strcmp(k, "--embd"))
            C = atoi(argv[++i]);
        else if (more && !strcmp(k, "--heads"))
            NH = atoi(argv[++i]);
        else if (more && !strcmp(k, "--vocab"))
            vocab = atoi(argv[++i]);
        else if (more && !strcmp(k, "--window"))
        {
            win = atoi(argv[++i]);
            attn_given = 1;
        }
        else if (more && !strcmp(k, "--stride"))
        {
            stride = atoi(argv[++i]);
            attn_given = 1;
        }
        else if (more && !strcmp(k, "--sink"))
        {
            sink = atoi(argv[++i]);
            attn_given = 1;
        }
        else if (more && !strcmp(k, "--accum"))
            accum = atoi(argv[++i]);
        else if (more && !strcmp(k, "--lr"))
            lr = atof(argv[++i]);
        else if (more && !strcmp(k, "--temp"))
            temp = atof(argv[++i]);
        else if (more && !strcmp(k, "--len"))
            genlen = atoi(argv[++i]);
        else
        {
            fprintf(stderr, "unknown or incomplete argument: %s\n", k);
            return 1;
        }
    }

    /* the TUI does its own training/loading, so nothing below applies */
    if (!topt.ckpt_path)
        topt.ckpt_path = savefile; /* checkpoints go to the --save file (checkpoint.bin if none) */
    if (conv_src)
        return convert_tree(conv_src, conv_dst, combine, min_chars, boiler);
    if (tui_flag)
        return tui(dbpath ? dbpath : "stacked_gpt.db", B, accum, lr, temp, genlen, script);

    /* ---- curriculum (data.c): several text files, coarse to fine, instead of one --data file ---- */
    if (curriculum_s)
    {
        char *list = strdup(curriculum_s), *paths[8];
        int np = 0;
        for (char *tok = strtok(list, ","); tok && np < 8; tok = strtok(NULL, ","))
            paths[np++] = tok;
        if (np < 2 || data_load_tiers(paths, np))
        {
            fprintf(stderr, "--curriculum needs 2 to 8 readable files, e.g. tier1.txt,tier2.txt,tier3.txt\n");
            return 1;
        }
    }

    /* ---- facts (facts.c): edit / list / preview the fact table, and switch it on for --talk ---- */
    if (use_facts || nfact || ndel || facts_list_flag || facts_show)
    {
        int rc = facts_cli(dbpath, fact_args, nfact, fact_dels, ndel, facts_list_flag, facts_show, facts_prev);
        if (rc >= 0)
            return rc; /* only managing facts: done */
        if (!talk && !loadfile && !stages_s && !steps_s)
            return 0;
    }

    /* ---- database commands (act, then exit unless --use-db is also given) ---- */
    if (nif || db_stats_flag || exportfile || use_db)
    {
        if (!dbpath)
        {
            fprintf(stderr, "database options need --db FILE\n");
            return 1;
        }
        if (zlevel < 1 || zlevel > 22)
        {
            fprintf(stderr, "--zstd-level must be 1..22\n");
            return 1;
        }
        if (nif)
            db_ingest(dbpath, ingest, nif, zlevel);
        if (db_stats_flag)
            db_stats(dbpath);
        if (exportfile)
            db_export(dbpath, exportfile);
        if (!use_db)
            return 0;
    }

    Model M;
    int stages[MAXL], steps[MAXL], ns = 0, prev = 0, do_train = 1;
    if (loadfile)
    {
        topt.opt_load = loadfile;
        load_model(&M, loadfile);
        prev = M.c.L;
        T = M.c.T;
        if (optim_s)
            M.optim = !strcasecmp(optim_s, "muon");
        printf("loaded %s: %d layers, width %d, context %d, vocab %d\n", loadfile, M.c.L, M.c.C, M.c.T, M.c.V);
        if (mixed && !M.mixed)
            printf("note: this model was trained with plain gelu, so --mixed-act is ignored\n");
        if (attn_given)
            printf("note: the attention pattern is part of the model file, so --window/--stride/--sink/--dense are ignored\n");
        /* training a loaded model continues from its depth; a stage list defaults to its current depth */
        do_train = stages_s || steps_s; /* load alone = just chat/sample/analyze */
        if (do_train)
        {
            if (!steps_s)
            {
                fprintf(stderr, "--stages needs --steps too\n");
                return 1;
            }
            if (!stages_s)
            {
                stages[0] = M.c.L;
                ns = 1;
            }
            else
                ns = parse_list(stages_s, stages);
        }
    }
    else
    {
        /* fresh model: defaults give 2 -> 4 -> 8 layers, 300/300/600 steps */
        if (!stages_s)
            stages_s = "2,4,8";
        if (!steps_s)
            steps_s = "300,300,600";
        ns = parse_list(stages_s, stages);
        /* RoPE rotates pairs of channels, so the head size must be even */
        if (T < 2 || T > MAXT || C % NH || NH < 1 || (C / NH) % 2)
        {
            fprintf(stderr, "bad config (seq 2..%d; embd must be divisible by heads, and embd/heads must be even for RoPE)\n", MAXT);
            return 1;
        }
        if (vocab < 256 || vocab > MAXV)
        {
            fprintf(stderr, "--vocab must be 256..%d (256 = plain bytes)\n", MAXV);
            return 1;
        }
        if (win < 0 || stride < 0 || sink < 0)
        {
            fprintf(stderr, "--window, --stride and --sink must not be negative\n");
            return 1;
        }
        ensure_data(datafile, use_db, dbpath); /* the tokenizer is learned from the text, so load it first */
        Tokenizer tk;
        memset(&tk, 0, sizeof tk);
        tok_train(&tk, raw, nraw, vocab - 256, 1);
        /* vocab = 256 byte tokens + the merges actually learned (may be fewer than requested); L = deepest stage */
        Config c = {256 + tk.nm, T, C, NH, stages[ns - 1], win, stride, sink};
        model_init(&M, &c, 0.02);
        M.tok = tk;
        set_act_mode(&M, mixed);
        M.optim = optim_s && !strcasecmp(optim_s, "muon");
    }
    printf("optimizer: %s\n", M.optim ? "Muon for weight matrices, AdamW for the rest" : "AdamW");
    printf("activations: %s\n", M.mixed ? "mixed per unit (gelu relu2 tanh silu linear sigmoid)" : "gelu");
    if (M.c.win > 0)
        printf("attention: sparse (last %d tokens + first %d + every %d-th back), at most %d of %d keys per query\n",
               M.c.win, M.c.sink, M.c.stride, sparse_km(M.c.T, M.c.win, M.c.stride, M.c.sink), M.c.T);
    else
        printf("attention: dense (every token sees every earlier token in the context)\n");

    if (do_train)
    { /* the staged schedule */
        int nt = parse_list(steps_s, steps);
        if (ns != nt || ns < 1)
        {
            fprintf(stderr, "--stages and --steps need the same number of entries\n");
            return 1;
        }
        for (int s = 0; s < ns; s++)
            if (stages[s] < (s ? stages[s - 1] : prev) || stages[s] > MAXL)
            {
                fprintf(stderr, "stages must not shrink the model (it has %d layers) and be <= %d\n", prev, MAXL);
                return 1;
            }
        if (stages[ns - 1] > M.c.L)
        {
            model_resize(&M, stages[ns - 1]);
            printf("grew model to %d layers\n", M.c.L);
        }
        ensure_data(datafile, use_db, dbpath);
        ensure_tokenizer(&M); /* only acts on a loaded model that never saw text */
        tokenize_data(&M.tok);
        if (ndata < (size_t)T + 2)
        {
            fprintf(stderr, "training text is too short (need more than %d tokens, got %zu)\n", T + 1, ndata);
            return 1;
        }
        if (setup_lora(&M, lora_r, lora_alpha, lora_loadf))
            return 1;
        const Config *c = &M.c; /* for the summary line below */
        printf("model: %d layers max, width %d, vocab %d, %.2fM params, %zu tokens of data\n", c->L, c->C, c->V, M.n / 1e6, ndata);
        run_stages(&M, stages, steps, ns, prev, freeze, copy, B, accum, lr);
    }
    if (lora_savef && M.lora)
    {
        if (lora_save(&M, lora_savef))
            fprintf(stderr, "cannot write %s\n", lora_savef);
        else
            printf("saved LoRA adapter to %s\n", lora_savef);
    }
    if (savefile)
        save_model(&M, savefile);
    if (do_analyze)
    {
        ensure_data(datafile, use_db, dbpath);
        ensure_tokenizer(&M);
        if (!ndata)
            tokenize_data(&M.tok);
        if (ndata < (size_t)M.c.T + 2)
        {
            fprintf(stderr, "need more text to analyze (pass the same --data you trained on)\n");
            return 1;
        }
        analyze(&M, eval_seqs);
    }
    /* no flags at all: show one sample so a plain run ends with something to look at */
    if (talk)
        talk_loop(&M, temp, genlen);
    else if (chat)
        chat_loop(&M, temp, genlen);
    else if (!do_analyze)
    {
        printf("sample: ");
        generate(&M, "the ", genlen, temp, 1);
    }
    return 0;
}
