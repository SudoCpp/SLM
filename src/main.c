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
 *     --explain "TEXT"   show tokens, attention, per-layer guesses and next-token probabilities (explain.c)
 *     --explain-json F   also save it for tools/learn_report.py (attention heatmap)
 *     --top-k N          sample only from the N most likely tokens (0 = off)
 *     --top-p P          sample only from the likeliest tokens totalling probability P, e.g. 0.9 (1 = off)
 *     --repeat-penalty R make tokens already in the reply less likely, e.g. 1.2 (1 = off); --repeat-last N (64)
 *     --seed N           random seed (default 1337): same seed, same run
 *     --stop TEXT        also end a reply at TEXT (repeatable; \n and \t understood), e.g. --stop "<end>"
 *     --keep-blank-lines a blank line no longer ends a chat reply
 *     --prefer FILE      preference training on Good/Bad pairs (needs --load; preference.c)
 *                        --prefer-steps N (100), --prefer-lr F (1e-5), --prefer-beta F (1); --data FILE anchors it
 *     --auto-act N       every N training steps, let each node of each layer pick its own activation (try 200; auto_act.c)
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
static int parse_list(const char *text, int *values) /* out has room for MAX_LAYERS entries */
{
    int count = 0;
    size_t length = strlen(text) + 1;
    char *copy = malloc(length);
    memcpy(copy, text, length);
    for (char *item = strtok(copy, ","); item; item = strtok(NULL, ","))
    {
        if (count >= MAX_LAYERS)
        {
            fprintf(stderr, "too many entries in a list (at most %d)\n", MAX_LAYERS);
            exit(1);
        }
        values[count++] = atoi(item);
    }
    free(copy);
    return count;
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
        char *equals_sign = strchr(buf, '=');
        if (!equals_sign)
        {
            fprintf(stderr, "--fact needs key=value, got '%s'\n", sets[i]);
            return 1;
        }
        *equals_sign = 0;
        if (facts_set(buf, equals_sign + 1, NULL))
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
        char fact_header[300];
        int length = facts_select(show, prev, fact_header, sizeof fact_header);
        printf("%s", length ? fact_header : "(no facts match this question: the prompt gets no Facts line)\n");
    }
    return -1;
}

/* --lora-load FILE / --lora-r N: put the (already loaded or created) model into LoRA mode before training (lora.c). 0 = ok. */
static int setup_lora(Model *model, int rank, double alpha, const char *loadfile)
{
    if (loadfile)
    {
        char error[200];
        if (lora_load(model, loadfile, error, sizeof error))
        {
            fprintf(stderr, "--lora-load: %s\n", error);
            return 1;
        }
        printf("loaded LoRA adapter %s (rank %d)\n", loadfile, lora_rank(model));
        return 0;
    }
    return rank > 0 ? lora_enable(model, rank, alpha) : 0;
}

/* The staged schedule: for every stage, grow to that depth (progressive stacking, stacking.c), optionally copy the old
 * layers upward and freeze them, then train (train.c). `prev` = layers active before the first stage. */
static void run_stages(Model *model, const int *stages, const int *steps, int num_stages, int prev, int freeze, int copy, int batch_size, int accum, double lr)
{
    for (int stage = 0; stage < num_stages; stage++)
    {
        /* depth = layers active this stage; ft = first trainable layer (--freeze-layers trains only the newly added ones) */
        int depth = stages[stage], grows = depth > prev;
        int first_trained = (freeze && prev && grows) ? prev : 0;
        /* copy the previous layers into the new ones before training (progressive stacking) */
        if (grows && prev && copy)
            grow_copy(model, prev, depth);
        char label[32];
        snprintf(label, sizeof label, "stage %d", stage + 1);
        /* the embedding is trained only when nothing is frozen */
        train_steps(model, depth, first_trained, first_trained == 0, steps[stage], batch_size, accum, lr, label);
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
    const char *explain = NULL;      /* --explain TEXT */
    const char *explain_json = NULL; /* --explain-json FILE: save what --explain sees */
    const char *prefer = NULL;
    int prefer_steps = 100;
    double prefer_lr = 1e-5, prefer_beta = 1.0; /* gentle: larger rates damaged other skills in testing */
    const char *datafile = NULL, *stages_s = NULL, *steps_s = NULL, *savefile = NULL, *loadfile = NULL;
    const char *dbpath = NULL, *exportfile = NULL;
    char **ingest = malloc(sizeof(char *) * (size_t)argc);
    int num_ingest_files = 0;
    int copy = 0, freeze = 0, chat = 0, talk = 0, generate_length = 200, batch_size = 8, seq_len = 64, embed_dim = 64, num_heads = 4, accumulate = 1;
    int mixed = 0, do_analyze = 0, eval_seqs = 4, use_db = 0, db_stats_flag = 0, zlevel = 10, tui_flag = 0;
    int vocab = 512, window = 32, stride = 8, sink = 2, attn_given = 0;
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
            train_options.distill = atof(argv[++i]);
        else if (more && !strcmp(k, "--curriculum"))
            curriculum_s = argv[++i];
        else if (more && !strcmp(k, "--curriculum-ramp"))
            train_options.curr_ramp = atof(argv[++i]);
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
            train_options.layer_decay = atof(argv[++i]);
        else if (more && !strcmp(k, "--checkpoint"))
            train_options.ckpt_every = atoi(argv[++i]);
        else if (!strcmp(k, "--opt-state"))
            train_options.opt_state = 1;
        else if (more && !strcmp(k, "--start-frac"))
            train_options.start_frac = atof(argv[++i]);
        else if (more && !strcmp(k, "--hours"))
            train_options.seconds = atof(argv[++i]) * 3600.0; /* timed run: ignores --steps; use ONE stage */
        else if (more && !strcmp(k, "--val-frac"))
            train_options.val_frac = atof(argv[++i]);
        else if (more && !strcmp(k, "--val-batches"))
            train_options.val_batches = atoi(argv[++i]);
        else if (!strcmp(k, "--answer-only"))
            train_options.mask_answers = 1;
        else if (!strcmp(k, "--reverse-roles"))
            train_options.reverse_roles = 1;
        else if (!strcmp(k, "--mixed-act"))
            mixed = 1;
        else if (more && !strcmp(k, "--auto-act"))
        {
            train_options.auto_act_every = atoi(argv[++i]);
            if (train_options.auto_act_every < 1)
            {
                fprintf(stderr, "--auto-act needs a number of steps, at least 1 (try 200)\n");
                return 1;
            }
        }
        else if (!strcmp(k, "--analyze"))
            do_analyze = 1;
        else if (!strcmp(k, "--use-db"))
            use_db = 1;
        else if (!strcmp(k, "--db-stats"))
            db_stats_flag = 1;
        else if (!strcmp(k, "--dense"))
        {
            window = 0;
            attn_given = 1;
        }
        else if (!strcmp(k, "--ingest"))
            while (i + 1 < argc && strncmp(argv[i + 1], "--", 2))
                ingest[num_ingest_files++] = argv[++i];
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
            batch_size = atoi(argv[++i]);
        else if (more && !strcmp(k, "--seq"))
            seq_len = atoi(argv[++i]);
        else if (more && !strcmp(k, "--embd"))
            embed_dim = atoi(argv[++i]);
        else if (more && !strcmp(k, "--heads"))
            num_heads = atoi(argv[++i]);
        else if (more && !strcmp(k, "--vocab"))
            vocab = atoi(argv[++i]);
        else if (more && !strcmp(k, "--window"))
        {
            window = atoi(argv[++i]);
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
            accumulate = atoi(argv[++i]);
        else if (more && !strcmp(k, "--lr"))
            lr = atof(argv[++i]);
        else if (more && !strcmp(k, "--temp"))
            temp = atof(argv[++i]);
        else if (more && !strcmp(k, "--explain"))
            explain = argv[++i];
        else if (more && !strcmp(k, "--explain-json"))
            explain_json = argv[++i];
        else if (more && !strcmp(k, "--seed"))
            seed_random(strtoull(argv[++i], NULL, 10));
        else if (more && !strcmp(k, "--stop"))
        {
            if (!stop_rules_add(argv[++i]))
            {
                fprintf(stderr, "--stop: at most %d stops of 1 to 64 bytes\n", MAX_STOPS);
                return 1;
            }
        }
        else if (!strcmp(k, "--keep-blank-lines"))
            stop_rules.keep_blank_lines = 1;
        else if (more && !strcmp(k, "--prefer"))
            prefer = argv[++i];
        else if (more && !strcmp(k, "--prefer-steps"))
            prefer_steps = atoi(argv[++i]);
        else if (more && !strcmp(k, "--prefer-lr"))
            prefer_lr = atof(argv[++i]);
        else if (more && !strcmp(k, "--prefer-beta"))
            prefer_beta = atof(argv[++i]);
        else if (more && !strcmp(k, "--top-k"))
            sample_options.top_k = atoi(argv[++i]);
        else if (more && !strcmp(k, "--top-p"))
            sample_options.top_p = atof(argv[++i]);
        else if (more && !strcmp(k, "--repeat-penalty"))
            sample_options.repeat_penalty = atof(argv[++i]);
        else if (more && !strcmp(k, "--repeat-last"))
            sample_options.repeat_last = atoi(argv[++i]);
        else if (more && !strcmp(k, "--len"))
            generate_length = atoi(argv[++i]);
        else
        {
            fprintf(stderr, "unknown or incomplete argument: %s\n", k);
            return 1;
        }
    }

    /* the TUI does its own training/loading, so nothing below applies */
    if (!train_options.ckpt_path)
        train_options.ckpt_path = savefile; /* checkpoints go to the --save file (checkpoint.bin if none) */
    if (conv_src)
        return convert_tree(conv_src, conv_dst, combine, min_chars, boiler);
    if (tui_flag)
        return tui(dbpath ? dbpath : "stacked_gpt.db", batch_size, accumulate, lr, temp, generate_length, script);

    /* ---- curriculum (data.c): several text files, coarse to fine, instead of one --data file ---- */
    if (curriculum_s)
    {
        char *list = strdup(curriculum_s), *paths[8];
        int num_paths = 0;
        for (char *path = strtok(list, ","); path && num_paths < 8; path = strtok(NULL, ","))
            paths[num_paths++] = path;
        if (num_paths < 2 || data_load_tiers(paths, num_paths))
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
    if (num_ingest_files || db_stats_flag || exportfile || use_db)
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
        if (num_ingest_files)
            db_ingest(dbpath, ingest, num_ingest_files, zlevel);
        if (db_stats_flag)
            db_stats(dbpath);
        if (exportfile)
            db_export(dbpath, exportfile);
        if (!use_db)
            return 0;
    }

    Model model;
    int stages[MAX_LAYERS], steps[MAX_LAYERS], num_stages = 0, prev = 0, do_train = 1;
    if (loadfile)
    {
        train_options.opt_load = loadfile;
        load_model(&model, loadfile);
        prev = model.config.num_layers;
        seq_len = model.config.seq_len;
        if (optim_s)
            model.optimizer = !strcasecmp(optim_s, "muon");
        printf("loaded %s: %d layers, width %d, context %d, vocab %d\n", loadfile, model.config.num_layers, model.config.embed_dim, model.config.seq_len, model.config.vocab_size);
        if (mixed && !model.activation_mode)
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
                stages[0] = model.config.num_layers;
                num_stages = 1;
            }
            else
                num_stages = parse_list(stages_s, stages);
        }
    }
    else
    {
        /* fresh model: defaults give 2 -> 4 -> 8 layers, 300/300/600 steps */
        if (!stages_s)
            stages_s = "2,4,8";
        if (!steps_s)
            steps_s = "300,300,600";
        num_stages = parse_list(stages_s, stages);
        /* RoPE rotates pairs of channels, so the head size must be even */
        if (seq_len < 2 || seq_len > MAX_SEQ_LEN || embed_dim % num_heads || num_heads < 1 || (embed_dim / num_heads) % 2)
        {
            fprintf(stderr, "bad config (seq 2..%d; embd must be divisible by heads, and embd/heads must be even for RoPE)\n", MAX_SEQ_LEN);
            return 1;
        }
        if (vocab < 256 || vocab > MAX_VOCAB)
        {
            fprintf(stderr, "--vocab must be 256..%d (256 = plain bytes)\n", MAX_VOCAB);
            return 1;
        }
        if (window < 0 || stride < 0 || sink < 0)
        {
            fprintf(stderr, "--window, --stride and --sink must not be negative\n");
            return 1;
        }
        ensure_data(datafile, use_db, dbpath); /* the tokenizer is learned from the text, so load it first */
        Tokenizer tokenizer;
        memset(&tokenizer, 0, sizeof tokenizer);
        tok_train(&tokenizer, text_bytes, text_length, vocab - 256, 1);
        /* vocab = 256 byte tokens + the merges actually learned (may be fewer than requested); L = deepest stage */
        Config config = {256 + tokenizer.num_merges, seq_len, embed_dim, num_heads, stages[num_stages - 1], window, stride, sink};
        model_init(&model, &config, 0.02);
        model.tokenizer = tokenizer;
        set_act_mode(&model, mixed);
        model.optimizer = optim_s && !strcasecmp(optim_s, "muon");
    }
    printf("optimizer: %s\n", model.optimizer ? "Muon for weight matrices, AdamW for the rest" : "AdamW");
    printf("activations: %s%s\n", act_mode_name(&model), train_options.auto_act_every ? ", re-picked node by node while training (--auto-act)" : "");
    if (model.config.window > 0)
        printf("attention: sparse (last %d tokens + first %d + every %d-th back), at most %d of %d keys per query\n",
               model.config.window, model.config.sink_count, model.config.stride, sparse_km(model.config.seq_len, model.config.window, model.config.stride, model.config.sink_count), model.config.seq_len);
    else
        printf("attention: dense (every token sees every earlier token in the context)\n");

    if (do_train)
    { /* the staged schedule */
        int nt = parse_list(steps_s, steps);
        if (num_stages != nt || num_stages < 1)
        {
            fprintf(stderr, "--stages and --steps need the same number of entries\n");
            return 1;
        }
        for (int s = 0; s < num_stages; s++)
            if (stages[s] < (s ? stages[s - 1] : prev) || stages[s] > MAX_LAYERS)
            {
                fprintf(stderr, "stages must not shrink the model (it has %d layers) and be <= %d\n", prev, MAX_LAYERS);
                return 1;
            }
        if (stages[num_stages - 1] > model.config.num_layers)
        {
            model_resize(&model, stages[num_stages - 1]);
            printf("grew model to %d layers\n", model.config.num_layers);
        }
        ensure_data(datafile, use_db, dbpath);
        ensure_tokenizer(&model); /* only acts on a loaded model that never saw text */
        tokenize_data(&model.tokenizer);
        if (token_count < (size_t)seq_len + 2)
        {
            fprintf(stderr, "training text is too short (need more than %d tokens, got %zu)\n", seq_len + 1, token_count);
            return 1;
        }
        if (setup_lora(&model, lora_r, lora_alpha, lora_loadf))
            return 1;
        const Config *config = &model.config; /* for the summary line below */
        printf("model: %d layers max, width %d, vocab %d, %.2fM params, %zu tokens of data\n", config->num_layers, config->embed_dim, config->vocab_size, model.param_count / 1e6, token_count);
        run_stages(&model, stages, steps, num_stages, prev, freeze, copy, batch_size, accumulate, lr);
    }
    if (prefer)
    {
        if (!loadfile && !do_train)
        {
            fprintf(stderr, "--prefer needs a trained model: use --load\n");
            return 1;
        }
        if (preference_train(&model, prefer, datafile, prefer_steps, prefer_lr, prefer_beta))
            return 1;
    }
    if (lora_savef && model.lora)
    {
        if (lora_save(&model, lora_savef))
            fprintf(stderr, "cannot write %s\n", lora_savef);
        else
            printf("saved LoRA adapter to %s\n", lora_savef);
    }
    if (savefile)
        save_model(&model, savefile);
    if (do_analyze)
    {
        ensure_data(datafile, use_db, dbpath);
        ensure_tokenizer(&model);
        if (!token_count)
            tokenize_data(&model.tokenizer);
        if (token_count < (size_t)model.config.seq_len + 2)
        {
            fprintf(stderr, "need more text to analyze (pass the same --data you trained on)\n");
            return 1;
        }
        analyze(&model, eval_seqs);
    }
    /* no flags at all: show one sample so a plain run ends with something to look at */
    if (sample_options.top_p <= 0 || sample_options.top_p > 1)
        sample_options.top_p = 1.0;
    if (explain)
        explain_text(&model, explain, temp);
    if (explain && explain_json && explain_write_json(&model, explain, explain_json))
        return 1;
    if (explain_json && !explain)
        fprintf(stderr, "--explain-json needs --explain \"TEXT\" as well\n");
    if (talk)
        talk_loop(&model, temp, generate_length);
    else if (chat)
        chat_loop(&model, temp, generate_length);
    else if (!do_analyze && !explain && !prefer)
    {
        printf("sample: ");
        generate(&model, "the ", generate_length, temp, 1);
    }
    return 0;
}
