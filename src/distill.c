/*
 * distill.c - self-distillation: a frozen copy of "the model as it was" keeps the model honest while it learns.
 *
 * PROBLEM. Training on new text (age 6) changes the weights, and nothing in the loss says "do not forget age 5"
 * unless old text is mixed in. Replay helps, but only on the sentences you happen to replay.
 *
 * IDEA ("learning without forgetting"). Before training starts, snapshot the model: the TEACHER (frozen, never trained). For every
 * batch, run the teacher too and compare what it predicts with what the student (the model being trained) predicts:
 *
 *      loss = CrossEntropy(student, true next token)  +  lambda * KL( teacher || student )
 *
 * KL(q || p) = sum_i q_i ln(q_i / p_i) is zero when the student predicts exactly what the teacher does and grows as they differ,
 * so the second term is a spring that pulls the student toward its past self. The teacher's whole distribution carries more
 * information than the single right answer ("dark knowledge": which wrong answers were nearly right), so this protects knowledge
 * on every context in the batch, not only on the ones that were replayed.
 *
 * MATH. For softmax outputs p = softmax(z) the gradient of cross-entropy w.r.t. the logits is p - onehot, and the gradient of
 * KL(q || p) is p - q (q is constant). So the row of dlogits that backward() starts from just becomes
 *        (p - onehot) + lambda (p - q)  =  (1 + lambda) p - lambda q - onehot
 * and the rest of backpropagation is unchanged. That is why this file is small: teacher_apply() fills Acts.tq (the teacher's
 * probabilities for the same batch) and backward() (forward_backward.c) does the rest.
 *
 * COST AND LIMITS. One extra forward pass per batch (about +30% time) and one extra copy of the weights in memory. The teacher is
 * the model at the moment train_steps()/teach_pair() starts, so a model that has just been created (random) is a useless teacher;
 * use it when CONTINUING a trained model. The spring also resists genuinely new knowledge where the old model was wrong or
 * ignorant, so lambda is a trade-off: 0.1 to 1 is a sensible range; mix replayed old text into the new data for the strongest effect.
 * In /teach, rows 0 and 1 of each batch are the lesson and are NOT pulled toward the teacher (row0 = 2); only the rehearsal rows are.
 */
#include "sgpt.h"

struct Teacher
{
    Model model;
    Acts acts;
    int batch_size, seq_len, num_layers;
};

/* Snapshot M (through the ordinary save format, so weights, tokenizer and settings are all copied) and allocate the activations
 * for batches of B windows of T tokens through `depth` layers. All layers are "frozen" (first_trained_layer = depth): the teacher never
 * runs backward, so every layer shares one scratch buffer. Returns NULL if the snapshot cannot be made. */
Teacher *teacher_new(Model *model, int batch_size, int seq_len, int num_layers)
{
    if (!model->tokenizer.token_length)
        tok_finalize(&model->tokenizer); /* byte-level models: the saved format needs the token table */
    size_t length = 0;
    unsigned char *buffer = model_to_buf(model, &length);
    char error[160] = "";
    Teacher *t = calloc(1, sizeof *t);
    if (!buffer || model_from_buf(&t->model, buffer, length, error, sizeof error))
    {
        fprintf(stderr, "distill: cannot snapshot the model: %s\n", error);
        free(buffer);
        free(t);
        return NULL;
    }
    free(buffer);
    t->batch_size = batch_size;
    t->seq_len = seq_len;
    t->num_layers = num_layers;
    acts_alloc(&t->acts, &t->model.config, batch_size, seq_len, num_layers, num_layers, 0);
    return t;
}

/* Run the teacher on the batch (x, y) and hand its probabilities to the student's Acts for backward(). */
void teacher_apply(Teacher *teacher, Acts *student, const int *inputs, const int *targets, double weight, int first_row)
{
    forward(&teacher->model, &teacher->acts, inputs, targets); /* y selects the rows that count; masked rows are never read by backward */
    student->teacher_probs = teacher->acts.probs;
    student->distill_weight = (real)weight;
    student->distill_first_row = first_row;
}

/* Mean KL(teacher || student) over the counted rows >= row0, for the training log. Call after the student's forward and BEFORE
 * backward() (which overwrites student->probs). 0 means "the student still predicts exactly what the teacher does". */
double teacher_kl(const Acts *student, const int *targets, int vocab_size, int first_row)
{
    if (!student->teacher_probs)
        return 0;
    double total_kl = 0;
    int count = 0, seq_len = student->seq_len;
    for (int row = first_row * seq_len; row < student->batch_size * seq_len; row++)
    {
        if (targets[row] < 0)
            continue;
        const real *teacher_row = student->teacher_probs + (size_t)row * vocab_size, *student_row = student->probs + (size_t)row * vocab_size;
        for (int i = 0; i < vocab_size; i++)
            if (teacher_row[i] > 1e-12)
                total_kl += (double)teacher_row[i] * (log((double)teacher_row[i]) - log((double)student_row[i] + 1e-30));
        count++;
    }
    return count ? total_kl / count : 0;
}

void teacher_free(Teacher *t)
{
    if (!t)
        return;
    acts_free(&t->acts);
    model_free(&t->model);
    free(t);
}

/* ------------------------------------------------------------------ self test */
/* Finite-difference check that backward() with a teacher really is the gradient of  CE + lambda * KL(teacher || student),
 * and that the KL is 0 when student == teacher. Returns 0 when everything passes. */
int distill_selftest(void)
{
    Config config = {256, 8, 16, 2, 2, 0, 0, 0}; /* 256 = plain bytes: the smallest vocabulary the saved format accepts */
    Model model;
    model_init(&model, &config, 0.1);
    fill_normal(model.params, model.param_count, 0.1);
    int batch_size = 2, seq_len = 8, inputs[16], targets[16];
    double weight = 0.7;
    for (int i = 0; i < 16; i++)
    {
        inputs[i] = rnd32() % 32;
        targets[i] = (i % 5 == 0) ? -1 : (int)(rnd32() % 32);
    }
    Teacher *th = teacher_new(&model, batch_size, seq_len, 2);
    for (size_t i = 0; i < model.param_count; i++)
        model.params[i] += 0.05 * ((double)(rnd32() % 2001) / 1000.0 - 1.0); /* the student drifts away from the teacher */
    Acts acts;
    acts_alloc(&acts, &config, batch_size, seq_len, 2, 0, 1);
    int vocab_size = config.vocab_size;
    teacher_apply(th, &acts, inputs, targets, weight, 0);
/* objective as a function of the student weights: CE + lam * KL, recomputed from scratch */
#define OBJ(out)                                                                            \
    do                                                                                      \
    {                                                                                       \
        real cross_entropy = forward(&model, &acts, inputs, targets);                       \
        (out) = (double)cross_entropy + weight * teacher_kl(&acts, targets, vocab_size, 0); \
    } while (0)
    double base;
    OBJ(base);
    memset(model.grads, 0, model.param_count * sizeof(real));
    real plain_loss = forward(&model, &acts, inputs, targets);
    (void)plain_loss;
    backward(&model, &acts, inputs, targets, 1, 1);
    double epsilon = (sizeof(real) == 8) ? 1e-6 : 1e-2, worst = 0;
    int failures = 0;
    for (int check = 0; check < 40; check++)
    {
        size_t param = rnd32() % model.param_count;
        real keep = model.params[param], analytic = model.grads[param];
        double loss_plus, loss_minus;
        model.params[param] = keep + epsilon;
        OBJ(loss_plus);
        model.params[param] = keep - epsilon;
        OBJ(loss_minus);
        model.params[param] = keep;
        double numeric = (loss_plus - loss_minus) / (2 * epsilon), rel_error = fabs(numeric - analytic) / (fabs(numeric) + fabs(analytic) + 1e-9);
        if (fabs(numeric) + fabs(analytic) < 1e-4)
            continue; /* a gradient this tiny is dominated by rounding noise */
        if (rel_error > worst)
            worst = rel_error;
        if (rel_error > ((sizeof(real) == 8) ? 1e-5 : 5e-2) && (sizeof(real) == 8 || fabs(numeric - analytic) > FLOAT_NOISE_FLOOR))
            failures++;
    }
    printf("[distill] gradient check of CE + lambda*KL: worst relative error %.2e, %d bad\n", worst, failures);
    teacher_free(th);
    th = teacher_new(&model, batch_size, seq_len, 2);
    acts.teacher_probs = NULL;
    teacher_apply(th, &acts, inputs, targets, weight, 0);
    forward(&model, &acts, inputs, targets);
    double kl_at_start = teacher_kl(&acts, targets, vocab_size, 0);
    printf("[distill] KL(teacher || student) when they are the same model: %.2e (should be ~0)\n", kl_at_start);
    (void)base;
    teacher_free(th);
    acts_free(&acts);
    model_free(&model);
    return failures != 0 || kl_at_start > 1e-9;
}
