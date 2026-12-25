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
 * RESUMING (train_options.start_frac, --start-frac, /set startfrac): the cosine need not start at the top. With start_frac = s the
 * position on the curve is  pos = s + (1 - s) * progress  (progress = 0..1 through THIS run), so a run continued from a
 * checkpoint that was 60% through its decay starts at the lr it had stopped at instead of jumping back to the full lr.
 * The warm-up still applies, which makes the restart gentle. Every log line prints the position ("sched X%") and the lr.
 *
 * EXTRAS (all controlled by the global `train_options`, see TrainOpts in sgpt.h):
 *   - layer-wise learning rates: the lr of layer l is multiplied by layer_decay^(depth-1-l) (optimizer.c);
 *   - validation: the last val_frac of the tokens is never trained on; every 50 steps the loss on a few fixed
 *     held-out batches is printed next to the (noisy) training loss. Training loss falling while val loss
 *     rises means the model is memorising; val loss is the number to trust;
 *   - checkpoints: every ckpt_every steps (and when stopped with Ctrl-C) the weights are written to ckpt_path;
 *   - answer-only loss: positions outside assistant replies have target -1 and contribute nothing.
 *
 * Stage parameters: depth = layers active, ft = first trainable layer (layers below are
 * frozen), train_emb = whether the embedding/output matrix token_embedding trains.
 */
#include "sgpt.h"

/* ------------------------------------------------------------------ one training run */
volatile sig_atomic_t g_stop = 0;                                                   /* set by Ctrl-C in the TUI to stop training early */
TrainOpts train_options = {.layer_decay = 1.0, .val_frac = 0.01, .val_batches = 4}; /* every field not named is 0 / NULL */

/* ---- OPTIMIZER STATE (--opt-state) ----
 * AdamW's running averages (m, v) and its step count are not part of the model file, so a resumed run normally starts
 * the optimizer from zero. With --opt-state they are written next to the model as "<model>.opt" and read back on --load.
 * Layout: magic "SGPTOPT1", then 4 uint64 (sizeof(real), n, step, hash of the weights), then n reals m, n reals v.
 * The hash ties the file to exactly one set of weights: a stale or mismatched .opt file is ignored, never applied. */
static uint64_t params_hash(const Model *model) { return fnv1a((const unsigned char *)model->params, model->param_count * sizeof(real)); }
static char *opt_name(const char *model_path)
{
    size_t size = strlen(model_path) + 5;
    char *name = malloc(size);
    if (name)
        snprintf(name, size, "%s.opt", model_path);
    return name;
}
void opt_state_save(const Model *model, const char *model_path, long step)
{
    size_t param_bytes = model->param_count * sizeof(real), length = 8 + 4 * sizeof(uint64_t) + 2 * param_bytes;
    unsigned char *buffer = malloc(length);
    char *name = opt_name(model_path);
    if (buffer && name)
    {
        uint64_t header[4] = {sizeof(real), model->param_count, (uint64_t)step, params_hash(model)};
        memcpy(buffer, "SGPTOPT1", 8);
        memcpy(buffer + 8, header, sizeof header);
        memcpy(buffer + 8 + sizeof header, model->adam_mean, param_bytes);
        memcpy(buffer + 8 + sizeof header + param_bytes, model->adam_variance, param_bytes);
    }
    if (!buffer || !name || write_file_atomic(name, buffer, length))
        printf("  optimizer state NOT saved for %s\n", model_path);
    free(buffer);
    free(name);
}
/* Fill M->m and M->v from "<model_path>.opt". Returns the step count stored there, or 0 if nothing was restored. */
static long opt_restore(Model *model, const char *model_path)
{
    char *name = opt_name(model_path);
    FILE *file = name ? fopen(name, "rb") : NULL;
    if (!file)
    {
        printf("optimizer state: no %s.opt, starting fresh\n", model_path);
        free(name);
        return 0;
    }
    char magic[8];
    uint64_t header[4];
    long step = 0;
    if (fread(magic, 1, 8, file) == 8 && !memcmp(magic, "SGPTOPT1", 8) && fread(header, sizeof header, 1, file) == 1 &&
        header[0] == sizeof(real) && header[1] == model->param_count && header[3] == params_hash(model) &&
        fread(model->adam_mean, sizeof(real), model->param_count, file) == model->param_count && fread(model->adam_variance, sizeof(real), model->param_count, file) == model->param_count)
    {
        step = (long)header[2];
        printf("optimizer state restored from %s (step %ld)\n", name, step);
    }
    else
    {
        memset(model->adam_mean, 0, model->param_count * sizeof(real));
        memset(model->adam_variance, 0, model->param_count * sizeof(real));
        printf("optimizer state: %s does not match this model, starting fresh\n", name);
    }
    fclose(file);
    free(name);
    return step;
}

/* Write the model to train_options.ckpt_path without ever leaving a half-written file there: write path.tmp, then rename. */
/* Percentage of positions (that have a target) where the model's single most likely token was the right one. Must be called after
 * forward() and BEFORE backward(), because backward overwrites a->probs with the gradient. */
static double top1_acc(const Acts *acts, const int *targets, int count, int vocab_size)
{
    long correct = 0, scored = 0;
    for (int i = 0; i < count; i++)
    {
        if (targets[i] < 0)
            continue;
        const real *probs_row = acts->probs + (size_t)i * vocab_size;
        int best = 0;
        for (int token = 1; token < vocab_size; token++)
            if (probs_row[token] > probs_row[best])
                best = token;
        correct += best == targets[i];
        scored++;
    }
    return scored ? 100.0 * (double)correct / (double)scored : 0;
}
static double g_sched; /* position on the cosine curve (0..1) at the latest step, for the checkpoint message */
static double now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}
static void hms(double seconds, char *out, size_t size) /* seconds -> h:mm:ss */
{
    long whole = (long)(seconds + 0.5);
    snprintf(out, size, "%ld:%02ld:%02ld", whole / 3600, whole / 60 % 60, whole % 60);
}

static void checkpoint(const Model *model, int step, int steps, long opt_step)
{
    const char *path = train_options.ckpt_path ? train_options.ckpt_path : "checkpoint.bin";
    size_t length = 0;
    unsigned char *buffer = model_to_buf(model, &length);
    if (buffer && write_file_atomic(path, buffer, length) == 0)
    {
        if (train_options.opt_state && !model->lora)
            opt_state_save(model, path, opt_step);
        if (steps > 0)
            printf("  checkpoint: step %d/%d saved to %s (schedule at %.1f%%: resume with --load and --start-frac %.3f)\n", step, steps, path, 100 * g_sched, g_sched);
        else
            printf("  checkpoint: step %d saved to %s (schedule at %.1f%%: resume with --load and --start-frac %.3f)\n", step, path, 100 * g_sched, g_sched);
    }
    else
        printf("  checkpoint FAILED: cannot write %s\n", path);
    free(buffer);
}

/* Mean loss on the held-out batches. forward() reuses the training activation buffers, which is safe: the
 * next training step runs its own forward() first. Nothing is trained or changed here. */
/* *bpb gets BITS PER BYTE: total surprise in bits divided by the bytes of text it was spent on. Unlike loss (per token) it can be
 * compared between models with different vocabularies, on the same validation text and the same --answer-only setting. */
static double val_loss(Model *model, Acts *acts, int *inputs, int *targets, int batch_size, int seq_len, double *bits_per_byte)
{
    double loss_sum = 0, nats = 0, bytes = 0;
    for (int batch_num = 0; batch_num < train_options.val_batches; batch_num++)
    {
        get_val_batch(inputs, targets, batch_size, seq_len, batch_num);
        double loss = (double)forward(model, acts, inputs, targets);
        loss_sum += loss;
        long scored = 0; /* bytes spelled by the target tokens that were scored */
        for (int i = 0; i < batch_size * seq_len; i++)
            if (targets[i] >= 0)
            {
                scored++;
                bytes += model->tokenizer.token_length ? model->tokenizer.token_length[targets[i]] : 1;
            }
        nats += loss * (double)scored;
    }
    *bits_per_byte = bytes > 0 ? nats / log(2.0) / bytes : 0;
    return loss_sum / train_options.val_batches;
}

/* Train layers [ft, depth) (plus the final LN, plus token_embedding if train_emb) for `steps` steps with a fresh AdamW. Returns the steps actually done. */
int train_steps(Model *model, int depth, int first_trained, int train_emb, int steps, int batch_size, int accum, double lr, const char *label)
{
    const Config *config = &model->config;
    int seq_len = config->seq_len, done = 0;
    if (model->lora)
    {
        train_emb = 0;
        first_trained = 0;
    } /* LoRA: only the adapters train (embedding and old layers stay frozen) */
    int *inputs = malloc(sizeof(int) * batch_size * seq_len), *targets = malloc(sizeof(int) * batch_size * seq_len);
    Range ranges[MAX_RANGES];
    /* a new stage changes which weights matter, so stale moment estimates would mislead Adam */
    /* --opt-state keeps the averages from the previous run of this model (same session, or restored from "<model>.opt") */
    int keep_averages = train_options.opt_state && !model->lora && model->adam_steps > 0;
    if (!keep_averages)
    {
        memset(model->adam_mean, 0, model->param_count * sizeof(real));
        memset(model->adam_variance, 0, model->param_count * sizeof(real));
    }
    lora_reset_opt(model);
    /* --opt-state: continue the averages of the loaded model instead. t0_opt = optimizer steps already taken (for bias correction) */
    long t0_opt = keep_averages ? model->adam_steps : 0;
    if (!keep_averages && train_options.opt_state && train_options.opt_load && !model->lora)
        t0_opt = opt_restore(model, train_options.opt_load);
    train_options.opt_load = NULL; /* only the first stage starts from the loaded weights */
    /* frozen layers (< ft) get one shared scratch; trainable ones keep their activations for backward */
    Acts acts;
    acts_alloc(&acts, config, batch_size, seq_len, depth, first_trained, 1);
    g_stop = 0;
    data_split(seq_len); /* hold out the validation tail, if the text is long enough */
    if (val_token_count)
        printf("validation: the last %zu tokens are held out (%d batches per check)\n", val_token_count, train_options.val_batches);
    int num_ranges = trainable_ranges(model, first_trained, depth, train_emb, ranges);
    size_t num_trainable = 0;
    for (int range_num = 0; range_num < num_ranges; range_num++)
        num_trainable += ranges[range_num].length;
    if (model->lora)
        num_trainable = lora_params(model);
    printf("=== %s: %d layers active, %.2fM trainable params, %.1f MB activations ===\n", label, depth, num_trainable / 1e6, acts.bytes / 1e6);
    /* self-distillation (distill.c): the teacher is the model as it is RIGHT NOW, before any update of this run */
    Teacher *teacher = train_options.distill > 0 ? teacher_new(model, batch_size, seq_len, depth) : NULL;
    double kl_value = 0;
    if (teacher)
        printf("  self-distillation on: lambda %g, the teacher is a frozen copy of the model as it is now\n", train_options.distill);
    if (tier_count > 1)
        printf("  curriculum: %d tiers, coarse to fine, introduced over the first %.0f%% of the run\n", tier_count, 100 * (train_options.curr_ramp > 0 ? train_options.curr_ramp : 0.6));
    /* TIMED TRAINING (train_options.seconds > 0): `steps` is ignored and training runs, pass after pass over the text, until the time is up.
     * The learning-rate schedule is then driven by elapsed time: warm-up for 50 steps, then the same cosine decay as below with
     * progress = elapsed / total, so the lr is smallest exactly when time runs out. The time limit ends the run through the same
     * exit as Ctrl-C (the check at the top of the loop), and a final checkpoint is always written, since such runs are long. */
    int timed = train_options.seconds > 0;
    double seconds = train_options.seconds, start_time = now_sec();
    int warmup = /* length of the linear warm-up, in steps */ timed ? 50 : steps < 100 ? steps / 4 + 1
                                                                                       : 50;
    char elapsed_text[32], left_text[32];
    double start_frac = train_options.start_frac;
    if (!(start_frac > 0))
        start_frac = 0;
    if (start_frac > 0.99)
        start_frac = 0.99; /* where on the cosine curve this run begins */
    g_sched = start_frac;
    if (start_frac > 0)
        printf("  learning-rate schedule starts at %.1f%% of the cosine decay (lr factor %.3f)\n", 100 * start_frac, 0.1 + 0.9 * 0.5 * (1 + cos(PI_ * start_frac)));
    if (timed)
    {
        hms(seconds, elapsed_text, sizeof elapsed_text);
        printf("  timed run: training until %s have passed (Ctrl-C stops earlier)\n", elapsed_text);
    }
    for (int step = 0; timed || step < steps; step++)
    {
        double elapsed = timed ? now_sec() - start_time : 0;
        int timeup = timed && elapsed >= seconds;
        if (g_stop || timeup)
        {
            if (timeup)
                printf("  time limit reached after %d steps\n", step);
            else
                printf("  stopped early at step %d\n", step);
            if (done > 0 && (timed || train_options.ckpt_every > 0))
                checkpoint(model, step, timed ? 0 : steps, t0_opt + done);
            break;
        }
        double warm = (step + 1.0) / warmup;
        if (warm > 1)
            warm = 1;
        double frac = timed ? elapsed / seconds : (double)step / steps;
        double schedule_pos = start_frac + (1 - start_frac) * frac;
        g_sched = schedule_pos;
        data_set_progress(schedule_pos); /* position on the curve: 0 = full lr, 1 = the 10% floor; the curriculum follows it too */
        double schedule_scale = 0.1 + 0.9 * 0.5 * (1 + cos(PI_ * schedule_pos));
        /* gradients are += accumulated, so clear them once per optimizer step */
        memset(model->grads, 0, model->param_count * sizeof(real));
        real loss = 0;
        int logstep = step % 50 == 0 || (!timed && step == steps - 1);
        double accuracy = 0;
        for (int range_num = 0; range_num < accum; range_num++)
        {
            get_batch(inputs, targets, batch_size, seq_len);
            loss = forward(model, &acts, inputs, targets);
            if (teacher)
                teacher_apply(teacher, &acts, inputs, targets, train_options.distill, 0); /* the teacher sees the same batch */
            if (logstep && range_num == accum - 1)
                accuracy = top1_acc(&acts, targets, batch_size * seq_len, model->config.vocab_size); /* before backward overwrites the probabilities */
            if (teacher && logstep && range_num == accum - 1)
                kl_value = teacher_kl(&acts, targets, model->config.vocab_size, 0);
            backward(model, &acts, inputs, targets, train_emb, (real)1 / accum);
        }
        /* step+1: Adam bias correction needs t to start at 1; wd = 0, clip = 1.0 */
        double cur_lr = lr * warm * schedule_scale;
        if (model->lora)
            lora_step(model, (real)cur_lr, step + 1, 1.0);
        else
            adamw_step(model, ranges, num_ranges, (real)cur_lr, (int)(t0_opt + step + 1), 0, 1.0);
        done++;
        /* --auto-act: every N steps, re-pick activation functions node by node (auto_act.c). Stops at 75% of the run so
         * that the weights have time to settle with the final choice. LoRA runs never change the base model's functions. */
        if (train_options.auto_act_every > 0 && !model->lora && (step + 1) % train_options.auto_act_every == 0 && frac <= 0.75)
        {
            size_t batch_tokens = (size_t)batch_size * seq_len;
            int sample_batches = 8;
            int *sample_inputs = malloc(sample_batches * batch_tokens * sizeof(int)), *sample_targets = malloc(sample_batches * batch_tokens * sizeof(int));
            for (int batch = 0; batch < sample_batches; batch++)
                get_batch(sample_inputs + batch * batch_tokens, sample_targets + batch * batch_tokens, batch_size, seq_len);
            double before, after;
            int switched = auto_act_pass(model, &acts, sample_inputs, sample_targets, sample_batches, &before, &after);
            printf("  [d%d] auto-act: switched %d nodes, loss on sample %.4f -> %.4f\n", depth, switched, before, after);
            free(sample_inputs);
            free(sample_targets);
        }
        if (logstep)
        {
            char head[96];
            if (timed)
            {
                hms(elapsed, elapsed_text, sizeof elapsed_text);
                hms(seconds - elapsed, left_text, sizeof left_text);
                snprintf(head, sizeof head, "step %d (%s elapsed, %s left)", step + 1, elapsed_text, left_text);
            }
            else
                snprintf(head, sizeof head, "step %d/%d", step + 1, steps);
            char schedule_text[64];
            snprintf(schedule_text, sizeof schedule_text, " sched %.1f%% lr %.2e", 100 * schedule_pos, cur_lr);
            char gnorm_text[80];
            snprintf(gnorm_text, sizeof gnorm_text, "  gnorm %.2f (max %.2f, clipped %ld%%)", opt_gnorm, opt_gmax, opt_steps ? 100 * opt_clipped / opt_steps : 0L);
            opt_gmax = 0;
            opt_clipped = opt_steps = 0;
            /* loss = mean of -ln(p), p = the probability given to the correct token, so exp(-loss) is that probability on average:
             * "conf". acc = how often the top choice was the right token. Random guessing gives conf = 100/V % (0.1% for V = 1024). */
            double loss_value = (double)loss;
            char conf_text[96];
            snprintf(conf_text, sizeof conf_text, " (conf %.1f%%, acc %.1f%%)", 100 * exp(-loss_value), accuracy);
            if (teacher)
            {
                size_t length = strlen(conf_text);
                snprintf(conf_text + length, sizeof conf_text - length, " kl %.3f", kl_value);
            } /* how far the student has drifted from the teacher */
            if (tier_count > 1)
            {
                size_t length = strlen(schedule_text);
                snprintf(schedule_text + length, sizeof schedule_text - length, " tiers %d/%d", data_tiers_open(), tier_count);
            }
            if (val_token_count)
            {
                double bits_per_byte = 0, val = val_loss(model, &acts, inputs, targets, batch_size, seq_len, &bits_per_byte);
                printf("  [d%d] %s%s loss %.4f%s  val %.4f (conf %.1f%%, bpb %.3f)%s\n", depth, head, schedule_text, loss_value, conf_text, val, 100 * exp(-val), bits_per_byte, gnorm_text);
            }
            else
                printf("  [d%d] %s%s loss %.4f%s%s\n", depth, head, schedule_text, loss_value, conf_text, gnorm_text);
            fflush(stdout);
        }
        if (train_options.ckpt_every > 0 && (step + 1) % train_options.ckpt_every == 0 && (timed || step + 1 < steps))
            checkpoint(model, step + 1, timed ? 0 : steps, t0_opt + done);
    }
    if (timed && done > 0)
    {
        double passes = (double)done * batch_size * seq_len * accum / (double)(token_count - val_token_count);
        hms(now_sec() - start_time, elapsed_text, sizeof elapsed_text);
        printf("  timed run finished: %d steps in %s, about %.2f passes over the training text, schedule ended at %.1f%%", done, elapsed_text, passes, 100 * g_sched);
        if (val_token_count)
        {
            double bits_per_byte = 0, val = val_loss(model, &acts, inputs, targets, batch_size, seq_len, &bits_per_byte);
            printf(", final val loss %.4f (conf %.1f%%, bpb %.3f)", val, 100 * exp(-val), bits_per_byte);
        }
        printf("\n");
    }
    if (train_options.auto_act_every > 0 && !model->lora && model->activation_mode == ACT_MODE_PER_NODE)
        act_print_summary(model, acts.active_layers);
    if (!model->lora)
        model->adam_steps = t0_opt + done;
    if (train_options.opt_state && !model->lora && done > 0)
        opt_state_save(model, train_options.ckpt_path ? train_options.ckpt_path : "checkpoint.bin", t0_opt + done); /* matches the final weights */
    teacher_free(teacher);
    acts_free(&acts);
    free(inputs);
    free(targets);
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
static void teach_row(const Model *model, const char *text, int *inputs, int *targets, int seq_len)
{
    size_t length = strlen(text);
    int *ids = malloc((length + 1) * sizeof(int));
    size_t num_tokens = tok_encode(&model->tokenizer, (const unsigned char *)text, length, ids);
    const char *found = strstr(text, "\nAssistant:");
    size_t answer_start = found ? (size_t)(found - text) + 11 : 0, pos = 0;
    unsigned char *in_answer = calloc(num_tokens + 1, 1);
    for (size_t i = 0; i < num_tokens; i++)
    {
        in_answer[i] = pos >= answer_start;
        pos += (size_t)model->tokenizer.token_length[ids[i]];
    }
    for (int position = 0; position < seq_len; position++)
    {
        inputs[position] = (size_t)position < num_tokens ? ids[position] : 0;
        targets[position] = ((size_t)position + 1 < num_tokens && in_answer[position + 1]) ? ids[position + 1] : -1;
    }
    free(ids);
    free(in_answer);
}

/* Loss on the taught turn ALONE: its row is filled normally and every other row has all targets masked (-1), so forward()
 * averages over the taught answer only. This is what tells us whether the lesson has been learned. */
static double teach_loss(Model *model, Acts *acts, const char *text, int *inputs, int *targets, int batch_size, int seq_len)
{
    teach_row(model, text, inputs, targets, seq_len);
    for (int i = seq_len; i < batch_size * seq_len; i++)
    {
        inputs[i] = 0;
        targets[i] = -1;
    }
    return (double)forward(model, acts, inputs, targets);
}

/* Returns the number of steps done. loss_first / loss_last (may be NULL) are the loss on the taught answer before and after. */
int teach_pair(Model *model, const char *question, const char *answer, int steps, double lr, double *loss_first, double *loss_last)
{
    if (!model->tokenizer.token_length)
        tok_finalize(&model->tokenizer);
    const Config *config = &model->config;
    int seq_len = config->seq_len, depth = config->num_layers;
    size_t need = strlen(question) + strlen(answer) + 40;
    char *text = malloc(need);
    snprintf(text, need, "User: %s\nAssistant: %s\n\n", question, answer);
    /* the whole lesson must fit in the context, or (part of) the answer would never be trained on. -1 = nothing was done. */
    int *probe = malloc((strlen(text) + 1) * sizeof(int));
    size_t num_tokens = tok_encode(&model->tokenizer, (const unsigned char *)text, strlen(text), probe);
    free(probe);
    if (num_tokens > (size_t)seq_len + 1)
    {
        printf("lesson is too long: %zu tokens, but the context holds %d. Shorten the question or answer.\n", num_tokens, seq_len);
        free(text);
        return -1;
    }
    int use_c = token_count > (size_t)seq_len + val_token_count + 2; /* the original text is loaded and tokenized: rehearse on it too */
    int batch_size = use_c ? 4 : (teach_n + 1 > 4 ? 4 : teach_n + 1);
    int *inputs = malloc(sizeof(int) * batch_size * seq_len), *targets = malloc(sizeof(int) * batch_size * seq_len);
    Range ranges[MAX_RANGES];
    memset(model->adam_mean, 0, model->param_count * sizeof(real));
    memset(model->adam_variance, 0, model->param_count * sizeof(real));
    lora_reset_opt(model); /* fresh optimizer */
    model->adam_steps = 0; /* /teach uses the averages for itself, so they no longer continue a training run */
    Acts acts;
    acts_alloc(&acts, config, batch_size, seq_len, depth, 0, 1);
    int num_ranges = trainable_ranges(model, 0, depth, 1, ranges), done = 0;
    Teacher *tch = (train_options.distill > 0 && batch_size > 2) ? teacher_new(model, batch_size, seq_len, depth) : NULL; /* rows >= 2 (rehearsal) stay close to the model as it was */
    double first_loss = teach_loss(model, &acts, text, inputs, targets, batch_size, seq_len), last_loss = first_loss;
    for (int step = 0; step < steps && last_loss >= 0.1; step++)
    {
        if (use_c)
            get_batch(inputs, targets, batch_size, seq_len); /* rows of the old text, overwritten below where needed */
        teach_row(model, text, inputs, targets, seq_len);    /* row 0: what is being taught ... */
        if (batch_size > 1)
            teach_row(model, text, inputs + seq_len, targets + seq_len, seq_len); /* ... row 1 too, so it is half of every batch */
        for (int row = 2; row < batch_size; row++)
            if (teach_n && (!use_c || row == 2))
                teach_row(model, teach_mem[rnd32() % (unsigned)teach_n], inputs + row * seq_len, targets + row * seq_len, seq_len); /* rehearse an earlier lesson */
        memset(model->grads, 0, model->param_count * sizeof(real));
        forward(model, &acts, inputs, targets);
        if (tch)
            teacher_apply(tch, &acts, inputs, targets, train_options.distill, 2);
        backward(model, &acts, inputs, targets, model->lora ? 0 : 1, 1);
        if (model->lora)
            lora_step(model, (real)lr, step + 1, 1.0);
        else
            adamw_step(model, ranges, num_ranges, (real)lr, step + 1, 0, 1.0);
        done++;
        if (step % 3 == 2)
            last_loss = teach_loss(model, &acts, text, inputs, targets, batch_size, seq_len); /* is the answer learned yet? */
    }
    last_loss = teach_loss(model, &acts, text, inputs, targets, batch_size, seq_len);
    if (loss_first)
        *loss_first = first_loss;
    if (loss_last)
        *loss_last = last_loss;
    if (teach_n < TEACH_KEEP)
        teach_mem[teach_n++] = text; /* remember it for rehearsal */
    else
    {
        int slot = (int)(rnd32() % TEACH_KEEP);
        free(teach_mem[slot]);
        teach_mem[slot] = text;
    }
    teacher_free(tch);
    acts.teacher_probs = NULL;
    acts_free(&acts);
    free(inputs);
    free(targets);
    return done;
}
