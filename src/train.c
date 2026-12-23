/*
 * train.c - One training run: train_steps() for a stage of the stacking schedule.
 * (part of the stacked GPT program; shared declarations are in sgpt.h)
 *
 * One optimizer step ("step"):
 *   1. zero the gradient array
 *   2. repeat `accum` times: sample a batch of B sequences of T tokens, forward (loss), then
 *      backward with gscale = 1/accum so the gradients average over the micro-batches.
 *      Effective batch = B * accum sequences while only B sequences of activations exist.
 *   3. one AdamW step with the scheduled learning rate and gradient clipping at norm 1.0.
 * The printed loss is that of the LAST micro-batch only (cheap, so it is a noisy estimate).
 *
 * LEARNING-RATE SCHEDULE: lr_t = lr * warm * cs, where
 *   warm = min(1, (t+1)/warmup)    linear warm-up (50 steps; fewer on short runs): Adam's
 *                                  moment estimates are unreliable at first, so big steps
 *                                  are avoided.
 *   cs   = 0.1 + 0.9 * 0.5 * (1 + cos(pi t / steps))   cosine decay from 1 down to about 0.1
 *                                  of the base lr over the stage (it never reaches 0).
 * The schedule restarts at every stage. Weight decay is 0 here.
 * RESUMING (topt.start_frac, --start-frac, /set startfrac): the cosine need not start at the top. With start_frac = s the
 * position on the curve is  pos = s + (1 - s) * progress  (progress = 0..1 through THIS run), so a run continued from a
 * checkpoint that was 60% through its decay starts at the lr it had stopped at instead of jumping back to the full lr.
 * The warm-up still applies, which makes the restart gentle. Every log line prints the position ("sched X%") and the lr.
 *
 * EXTRAS (all controlled by the global `topt`, see TrainOpts in sgpt.h):
 *   - layer-wise learning rates: the lr of layer l is multiplied by layer_decay^(depth-1-l) (optimizer.c);
 *   - validation: the last val_frac of the tokens is never trained on; every 50 steps the loss on a few fixed
 *     held-out batches is printed next to the (noisy) training loss. Training loss falling while val loss
 *     rises means the model is memorising; val loss is the number to trust;
 *   - checkpoints: every ckpt_every steps (and when stopped with Ctrl-C) the weights are written to ckpt_path;
 *   - answer-only loss: positions outside assistant replies have target -1 and contribute nothing.
 *
 * Stage parameters: depth = layers active, ft = first trainable layer (layers below are
 * frozen), train_emb = whether the embedding/output matrix wte trains.
 */
#include "sgpt.h"

/* ------------------------------------------------------------------ one training run */
volatile sig_atomic_t g_stop = 0;                                          /* set by Ctrl-C in the TUI to stop training early */
TrainOpts topt = {.layer_decay = 1.0, .val_frac = 0.01, .val_batches = 4}; /* every field not named is 0 / NULL */

/* ---- OPTIMIZER STATE (--opt-state) ----
 * AdamW's running averages (m, v) and its step count are not part of the model file, so a resumed run normally starts
 * the optimizer from zero. With --opt-state they are written next to the model as "<model>.opt" and read back on --load.
 * Layout: magic "SGPTOPT1", then 4 uint64 (sizeof(real), n, step, hash of the weights), then n reals m, n reals v.
 * The hash ties the file to exactly one set of weights: a stale or mismatched .opt file is ignored, never applied. */
static uint64_t params_hash(const Model *M) { return fnv1a((const unsigned char *)M->params, M->n * sizeof(real)); }
static char *opt_name(const char *model_path)
{
    size_t n = strlen(model_path) + 5;
    char *s = malloc(n);
    if (s)
        snprintf(s, n, "%s.opt", model_path);
    return s;
}
static void opt_save(const Model *M, const char *model_path, long step)
{
    size_t pb = M->n * sizeof(real), len = 8 + 4 * sizeof(uint64_t) + 2 * pb;
    unsigned char *b = malloc(len);
    char *name = opt_name(model_path);
    if (b && name)
    {
        uint64_t h[4] = {sizeof(real), M->n, (uint64_t)step, params_hash(M)};
        memcpy(b, "SGPTOPT1", 8);
        memcpy(b + 8, h, sizeof h);
        memcpy(b + 8 + sizeof h, M->m, pb);
        memcpy(b + 8 + sizeof h + pb, M->v, pb);
    }
    if (!b || !name || write_file_atomic(name, b, len))
        printf("  optimizer state NOT saved for %s\n", model_path);
    free(b);
    free(name);
}
/* Fill M->m and M->v from "<model_path>.opt". Returns the step count stored there, or 0 if nothing was restored. */
static long opt_restore(Model *M, const char *model_path)
{
    char *name = opt_name(model_path);
    FILE *f = name ? fopen(name, "rb") : NULL;
    if (!f)
    {
        printf("optimizer state: no %s.opt, starting fresh\n", model_path);
        free(name);
        return 0;
    }
    char magic[8];
    uint64_t h[4];
    long step = 0;
    if (fread(magic, 1, 8, f) == 8 && !memcmp(magic, "SGPTOPT1", 8) && fread(h, sizeof h, 1, f) == 1 &&
        h[0] == sizeof(real) && h[1] == M->n && h[3] == params_hash(M) &&
        fread(M->m, sizeof(real), M->n, f) == M->n && fread(M->v, sizeof(real), M->n, f) == M->n)
    {
        step = (long)h[2];
        printf("optimizer state restored from %s (step %ld)\n", name, step);
    }
    else
    {
        memset(M->m, 0, M->n * sizeof(real));
        memset(M->v, 0, M->n * sizeof(real));
        printf("optimizer state: %s does not match this model, starting fresh\n", name);
    }
    fclose(f);
    free(name);
    return step;
}

/* Write the model to topt.ckpt_path without ever leaving a half-written file there: write path.tmp, then rename. */
/* Percentage of positions (that have a target) where the model's single most likely token was the right one. Must be called after
 * forward() and BEFORE backward(), because backward overwrites a->probs with the gradient. */
static double top1_acc(const Acts *a, const int *y, int n, int V)
{
    long ok = 0, cnt = 0;
    for (int i = 0; i < n; i++)
    {
        if (y[i] < 0)
            continue;
        const real *p = a->probs + (size_t)i * V;
        int best = 0;
        for (int v = 1; v < V; v++)
            if (p[v] > p[best])
                best = v;
        ok += best == y[i];
        cnt++;
    }
    return cnt ? 100.0 * (double)ok / (double)cnt : 0;
}
static double g_sched; /* position on the cosine curve (0..1) at the latest step, for the checkpoint message */
static double now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}
static void hms(double s, char *out, size_t n) /* seconds -> h:mm:ss */
{
    long t = (long)(s + 0.5);
    snprintf(out, n, "%ld:%02ld:%02ld", t / 3600, t / 60 % 60, t % 60);
}

static void checkpoint(const Model *M, int step, int steps, long opt_step)
{
    const char *path = topt.ckpt_path ? topt.ckpt_path : "checkpoint.bin";
    size_t len = 0;
    unsigned char *b = model_to_buf(M, &len);
    if (b && write_file_atomic(path, b, len) == 0)
    {
        if (topt.opt_state && !M->lora)
            opt_save(M, path, opt_step);
        if (steps > 0)
            printf("  checkpoint: step %d/%d saved to %s (schedule at %.1f%%: resume with --load and --start-frac %.3f)\n", step, steps, path, 100 * g_sched, g_sched);
        else
            printf("  checkpoint: step %d saved to %s (schedule at %.1f%%: resume with --load and --start-frac %.3f)\n", step, path, 100 * g_sched, g_sched);
    }
    else
        printf("  checkpoint FAILED: cannot write %s\n", path);
    free(b);
}

/* Mean loss on the held-out batches. forward() reuses the training activation buffers, which is safe: the
 * next training step runs its own forward() first. Nothing is trained or changed here. */
/* *bpb gets BITS PER BYTE: total surprise in bits divided by the bytes of text it was spent on. Unlike loss (per token) it can be
 * compared between models with different vocabularies, on the same validation text and the same --answer-only setting. */
static double val_loss(Model *M, Acts *a, int *x, int *y, int B, int T, double *bpb)
{
    double s = 0, nats = 0, bytes = 0;
    for (int j = 0; j < topt.val_batches; j++)
    {
        get_val_batch(x, y, B, T, j);
        double l = (double)forward(M, a, x, y);
        s += l;
        long cnt = 0; /* bytes spelled by the target tokens that were scored */
        for (int i = 0; i < B * T; i++)
            if (y[i] >= 0)
            {
                cnt++;
                bytes += M->tok.slen ? M->tok.slen[y[i]] : 1;
            }
        nats += l * (double)cnt;
    }
    *bpb = bytes > 0 ? nats / log(2.0) / bytes : 0;
    return s / topt.val_batches;
}

/* Train layers [ft, depth) (plus the final LN, plus wte if train_emb) for `steps` steps with a fresh AdamW. Returns the steps actually done. */
int train_steps(Model *M, int depth, int ft, int train_emb, int steps, int B, int accum, double lr, const char *label)
{
    const Config *c = &M->c;
    int T = c->T, done = 0;
    if (M->lora)
    {
        train_emb = 0;
        ft = 0;
    } /* LoRA: only the adapters train (embedding and old layers stay frozen) */
    int *x = malloc(sizeof(int) * B * T), *y = malloc(sizeof(int) * B * T);
    Range r[MAXR];
    /* a new stage changes which weights matter, so stale moment estimates would mislead Adam */
    memset(M->m, 0, M->n * sizeof(real));
    memset(M->v, 0, M->n * sizeof(real));
    lora_reset_opt(M); /* fresh optimizer */
    /* --opt-state: continue the averages of the loaded model instead. t0_opt = optimizer steps already taken (for bias correction) */
    long t0_opt = 0;
    if (topt.opt_state && topt.opt_load && !M->lora)
        t0_opt = opt_restore(M, topt.opt_load);
    topt.opt_load = NULL; /* only the first stage starts from the loaded weights */
    /* frozen layers (< ft) get one shared scratch; trainable ones keep their activations for backward */
    Acts a;
    acts_alloc(&a, c, B, T, depth, ft, 1);
    g_stop = 0;
    data_split(T); /* hold out the validation tail, if the text is long enough */
    if (nval)
        printf("validation: the last %zu tokens are held out (%d batches per check)\n", nval, topt.val_batches);
    int nr = trainable_ranges(M, ft, depth, train_emb, r);
    size_t ntrain = 0;
    for (int k = 0; k < nr; k++)
        ntrain += r[k].len;
    if (M->lora)
        ntrain = lora_params(M);
    printf("=== %s: %d layers active, %.2fM trainable params, %.1f MB activations ===\n", label, depth, ntrain / 1e6, a.bytes / 1e6);
    /* self-distillation (distill.c): the teacher is the model as it is RIGHT NOW, before any update of this run */
    Teacher *tch = topt.distill > 0 ? teacher_new(M, B, T, depth) : NULL;
    double klv = 0;
    if (tch)
        printf("  self-distillation on: lambda %g, the teacher is a frozen copy of the model as it is now\n", topt.distill);
    if (ntier > 1)
        printf("  curriculum: %d tiers, coarse to fine, introduced over the first %.0f%% of the run\n", ntier, 100 * (topt.curr_ramp > 0 ? topt.curr_ramp : 0.6));
    /* TIMED TRAINING (topt.seconds > 0): `steps` is ignored and training runs, pass after pass over the text, until the time is up.
     * The learning-rate schedule is then driven by elapsed time: warm-up for 50 steps, then the same cosine decay as below with
     * progress = elapsed / total, so the lr is smallest exactly when time runs out. The time limit ends the run through the same
     * exit as Ctrl-C (the check at the top of the loop), and a final checkpoint is always written, since such runs are long. */
    int timed = topt.seconds > 0;
    double secs = topt.seconds, t0 = now_sec();
    int warmup = /* length of the linear warm-up, in steps */ timed ? 50 : steps < 100 ? steps / 4 + 1
                                                                                       : 50;
    char e1[32], e2[32];
    double sf = topt.start_frac;
    if (!(sf > 0))
        sf = 0;
    if (sf > 0.99)
        sf = 0.99; /* where on the cosine curve this run begins */
    g_sched = sf;
    if (sf > 0)
        printf("  learning-rate schedule starts at %.1f%% of the cosine decay (lr factor %.3f)\n", 100 * sf, 0.1 + 0.9 * 0.5 * (1 + cos(PI_ * sf)));
    if (timed)
    {
        hms(secs, e1, sizeof e1);
        printf("  timed run: training until %s have passed (Ctrl-C stops earlier)\n", e1);
    }
    for (int step = 0; timed || step < steps; step++)
    {
        double el = timed ? now_sec() - t0 : 0;
        int timeup = timed && el >= secs;
        if (g_stop || timeup)
        {
            if (timeup)
                printf("  time limit reached after %d steps\n", step);
            else
                printf("  stopped early at step %d\n", step);
            if (done > 0 && (timed || topt.ckpt_every > 0))
                checkpoint(M, step, timed ? 0 : steps, t0_opt + done);
            break;
        }
        double warm = (step + 1.0) / warmup;
        if (warm > 1)
            warm = 1;
        double frac = timed ? el / secs : (double)step / steps;
        double pos = sf + (1 - sf) * frac;
        g_sched = pos;
        data_set_progress(pos); /* position on the curve: 0 = full lr, 1 = the 10% floor; the curriculum follows it too */
        double cs = 0.1 + 0.9 * 0.5 * (1 + cos(PI_ * pos));
        /* gradients are += accumulated, so clear them once per optimizer step */
        memset(M->grads, 0, M->n * sizeof(real));
        real loss = 0;
        int logstep = step % 50 == 0 || (!timed && step == steps - 1);
        double acc = 0;
        for (int k = 0; k < accum; k++)
        {
            get_batch(x, y, B, T);
            loss = forward(M, &a, x, y);
            if (tch)
                teacher_apply(tch, &a, x, y, topt.distill, 0); /* the teacher sees the same batch */
            if (logstep && k == accum - 1)
                acc = top1_acc(&a, y, B * T, M->c.V); /* before backward overwrites the probabilities */
            if (tch && logstep && k == accum - 1)
                klv = teacher_kl(&a, y, M->c.V, 0);
            backward(M, &a, x, y, train_emb, (real)1 / accum);
        }
        /* step+1: Adam bias correction needs t to start at 1; wd = 0, clip = 1.0 */
        double cur_lr = lr * warm * cs;
        if (M->lora)
            lora_step(M, (real)cur_lr, step + 1, 1.0);
        else
            adamw_step(M, r, nr, (real)cur_lr, (int)(t0_opt + step + 1), 0, 1.0);
        done++;
        if (logstep)
        {
            char head[96];
            if (timed)
            {
                hms(el, e1, sizeof e1);
                hms(secs - el, e2, sizeof e2);
                snprintf(head, sizeof head, "step %d (%s elapsed, %s left)", step + 1, e1, e2);
            }
            else
                snprintf(head, sizeof head, "step %d/%d", step + 1, steps);
            char sc[64];
            snprintf(sc, sizeof sc, " sched %.1f%% lr %.2e", 100 * pos, cur_lr);
            char gn[80];
            snprintf(gn, sizeof gn, "  gnorm %.2f (max %.2f, clipped %ld%%)", opt_gnorm, opt_gmax, opt_steps ? 100 * opt_clipped / opt_steps : 0L);
            opt_gmax = 0;
            opt_clipped = opt_steps = 0;
            /* loss = mean of -ln(p), p = the probability given to the correct token, so exp(-loss) is that probability on average:
             * "conf". acc = how often the top choice was the right token. Random guessing gives conf = 100/V % (0.1% for V = 1024). */
            double lv = (double)loss;
            char cf[96];
            snprintf(cf, sizeof cf, " (conf %.1f%%, acc %.1f%%)", 100 * exp(-lv), acc);
            if (tch)
            {
                size_t l = strlen(cf);
                snprintf(cf + l, sizeof cf - l, " kl %.3f", klv);
            } /* how far the student has drifted from the teacher */
            if (ntier > 1)
            {
                size_t l = strlen(sc);
                snprintf(sc + l, sizeof sc - l, " tiers %d/%d", data_tiers_open(), ntier);
            }
            if (nval)
            {
                double bpb = 0, vl = val_loss(M, &a, x, y, B, T, &bpb);
                printf("  [d%d] %s%s loss %.4f%s  val %.4f (conf %.1f%%, bpb %.3f)%s\n", depth, head, sc, lv, cf, vl, 100 * exp(-vl), bpb, gn);
            }
            else
                printf("  [d%d] %s%s loss %.4f%s%s\n", depth, head, sc, lv, cf, gn);
            fflush(stdout);
        }
        if (topt.ckpt_every > 0 && (step + 1) % topt.ckpt_every == 0 && (timed || step + 1 < steps))
            checkpoint(M, step + 1, timed ? 0 : steps, t0_opt + done);
    }
    if (timed && done > 0)
    {
        double passes = (double)done * B * T * accum / (double)(ndata - nval);
        hms(now_sec() - t0, e1, sizeof e1);
        printf("  timed run finished: %d steps in %s, about %.2f passes over the training text, schedule ended at %.1f%%", done, e1, passes, 100 * g_sched);
        if (nval)
        {
            double bpb = 0, vl = val_loss(M, &a, x, y, B, T, &bpb);
            printf(", final val loss %.4f (conf %.1f%%, bpb %.3f)", vl, 100 * exp(-vl), bpb);
        }
        printf("\n");
    }
    if (topt.opt_state && !M->lora && done > 0)
        opt_save(M, topt.ckpt_path ? topt.ckpt_path : "checkpoint.bin", t0_opt + done); /* matches the final weights */
    teacher_free(tch);
    acts_free(&a);
    free(x);
    free(y);
    return done;
}

/* ------------------------------------------------------------------ teaching while talking (/teach in the TUI)
 * LEARNING FROM ONE CONVERSATION TURN. A person teaches a child by saying the same thing a few times, not by saying it once.
 * A gradient step on a single example barely changes a model, and too many steps on it alone makes the model forget
 * everything else (it only learns "answer with this"). So teach_pair does what the main training does, in miniature:
 *   - the taught turn "User: q\nAssistant: a\n\n" is shown over and over (up to `steps` small steps, with a fresh optimizer);
 *   - each batch also holds "rehearsal" rows so new lessons do not erase old knowledge: windows of the ORIGINAL training text
 *     when it is loaded (/replay FILE in the TUI), and one EARLIER taught turn picked at random;
 *   - only the answer is trained on (same answer-only loss as the corpus), and the learning rate is small;
 *   - it stops early once the loss on the taught answer is under 0.1.
 * The weights really change: /save keeps what was taught. */
#define TEACH_KEEP 64
static char *teach_mem[TEACH_KEEP];
static int teach_n;

/* One row of a batch from `text`: T inputs and T targets; positions outside the answer, and padding, get target -1. */
static void teach_row(const Model *M, const char *text, int *x, int *y, int T)
{
    size_t n = strlen(text);
    int *ids = malloc((n + 1) * sizeof(int));
    size_t m = tok_encode(&M->tok, (const unsigned char *)text, n, ids);
    const char *p = strstr(text, "\nAssistant:");
    size_t ans = p ? (size_t)(p - text) + 11 : 0, pos = 0;
    unsigned char *in_ans = calloc(m + 1, 1);
    for (size_t k = 0; k < m; k++)
    {
        in_ans[k] = pos >= ans;
        pos += (size_t)M->tok.slen[ids[k]];
    }
    for (int t = 0; t < T; t++)
    {
        x[t] = (size_t)t < m ? ids[t] : 0;
        y[t] = ((size_t)t + 1 < m && in_ans[t + 1]) ? ids[t + 1] : -1;
    }
    free(ids);
    free(in_ans);
}

/* Loss on the taught turn ALONE: its row is filled normally and every other row has all targets masked (-1), so forward()
 * averages over the taught answer only. This is what tells us whether the lesson has been learned. */
static double teach_loss(Model *M, Acts *ac, const char *text, int *x, int *y, int B, int T)
{
    teach_row(M, text, x, y, T);
    for (int i = T; i < B * T; i++)
    {
        x[i] = 0;
        y[i] = -1;
    }
    return (double)forward(M, ac, x, y);
}

/* Returns the number of steps done. loss_first / loss_last (may be NULL) are the loss on the taught answer before and after. */
int teach_pair(Model *M, const char *q, const char *a, int steps, double lr, double *loss_first, double *loss_last)
{
    if (!M->tok.slen)
        tok_finalize(&M->tok);
    const Config *c = &M->c;
    int T = c->T, depth = c->L;
    size_t need = strlen(q) + strlen(a) + 40;
    char *text = malloc(need);
    snprintf(text, need, "User: %s\nAssistant: %s\n\n", q, a);
    /* the whole lesson must fit in the context, or (part of) the answer would never be trained on. -1 = nothing was done. */
    int *probe = malloc((strlen(text) + 1) * sizeof(int));
    size_t ntok = tok_encode(&M->tok, (const unsigned char *)text, strlen(text), probe);
    free(probe);
    if (ntok > (size_t)T + 1)
    {
        printf("lesson is too long: %zu tokens, but the context holds %d. Shorten the question or answer.\n", ntok, T);
        free(text);
        return -1;
    }
    int use_c = ndata > (size_t)T + nval + 2; /* the original text is loaded and tokenized: rehearse on it too */
    int B = use_c ? 4 : (teach_n + 1 > 4 ? 4 : teach_n + 1);
    int *x = malloc(sizeof(int) * B * T), *y = malloc(sizeof(int) * B * T);
    Range r[MAXR];
    memset(M->m, 0, M->n * sizeof(real));
    memset(M->v, 0, M->n * sizeof(real));
    lora_reset_opt(M); /* fresh optimizer */
    Acts ac;
    acts_alloc(&ac, c, B, T, depth, 0, 1);
    int nr = trainable_ranges(M, 0, depth, 1, r), done = 0;
    Teacher *tch = (topt.distill > 0 && B > 2) ? teacher_new(M, B, T, depth) : NULL; /* rows >= 2 (rehearsal) stay close to the model as it was */
    double l0 = teach_loss(M, &ac, text, x, y, B, T), l1 = l0;
    for (int s = 0; s < steps && l1 >= 0.1; s++)
    {
        if (use_c)
            get_batch(x, y, B, T);   /* rows of the old text, overwritten below where needed */
        teach_row(M, text, x, y, T); /* row 0: what is being taught ... */
        if (B > 1)
            teach_row(M, text, x + T, y + T, T); /* ... row 1 too, so it is half of every batch */
        for (int b = 2; b < B; b++)
            if (teach_n && (!use_c || b == 2))
                teach_row(M, teach_mem[rnd32() % (unsigned)teach_n], x + b * T, y + b * T, T); /* rehearse an earlier lesson */
        memset(M->grads, 0, M->n * sizeof(real));
        forward(M, &ac, x, y);
        if (tch)
            teacher_apply(tch, &ac, x, y, topt.distill, 2);
        backward(M, &ac, x, y, M->lora ? 0 : 1, 1);
        if (M->lora)
            lora_step(M, (real)lr, s + 1, 1.0);
        else
            adamw_step(M, r, nr, (real)lr, s + 1, 0, 1.0);
        done++;
        if (s % 3 == 2)
            l1 = teach_loss(M, &ac, text, x, y, B, T); /* is the answer learned yet? */
    }
    l1 = teach_loss(M, &ac, text, x, y, B, T);
    if (loss_first)
        *loss_first = l0;
    if (loss_last)
        *loss_last = l1;
    if (teach_n < TEACH_KEEP)
        teach_mem[teach_n++] = text; /* remember it for rehearsal */
    else
    {
        int k = (int)(rnd32() % TEACH_KEEP);
        free(teach_mem[k]);
        teach_mem[k] = text;
    }
    teacher_free(tch);
    ac.tq = NULL;
    acts_free(&ac);
    free(x);
    free(y);
    return done;
}
