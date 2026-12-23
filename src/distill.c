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
    Model m;
    Acts a;
    int B, T, depth;
};

/* Snapshot M (through the ordinary save format, so weights, tokenizer and settings are all copied) and allocate the activations
 * for batches of B windows of T tokens through `depth` layers. All layers are "frozen" (first_train = depth): the teacher never
 * runs backward, so every layer shares one scratch buffer. Returns NULL if the snapshot cannot be made. */
Teacher *teacher_new(Model *M, int B, int T, int depth)
{
    if (!M->tok.slen)
        tok_finalize(&M->tok); /* byte-level models: the saved format needs the token table */
    size_t len = 0;
    unsigned char *buf = model_to_buf(M, &len);
    char err[160] = "";
    Teacher *t = calloc(1, sizeof *t);
    if (!buf || model_from_buf(&t->m, buf, len, err, sizeof err))
    {
        fprintf(stderr, "distill: cannot snapshot the model: %s\n", err);
        free(buf);
        free(t);
        return NULL;
    }
    free(buf);
    t->B = B;
    t->T = T;
    t->depth = depth;
    acts_alloc(&t->a, &t->m.c, B, T, depth, depth, 0);
    return t;
}

/* Run the teacher on the batch (x, y) and hand its probabilities to the student's Acts for backward(). */
void teacher_apply(Teacher *t, Acts *student, const int *x, const int *y, double lam, int row0)
{
    forward(&t->m, &t->a, x, y); /* y selects the rows that count; masked rows are never read by backward */
    student->tq = t->a.probs;
    student->lam = (real)lam;
    student->lam_row0 = row0;
}

/* Mean KL(teacher || student) over the counted rows >= row0, for the training log. Call after the student's forward and BEFORE
 * backward() (which overwrites student->probs). 0 means "the student still predicts exactly what the teacher does". */
double teacher_kl(const Acts *student, const int *y, int V, int row0)
{
    if (!student->tq)
        return 0;
    double kl = 0;
    int n = 0, T = student->T;
    for (int r = row0 * T; r < student->B * T; r++)
    {
        if (y[r] < 0)
            continue;
        const real *q = student->tq + (size_t)r * V, *p = student->probs + (size_t)r * V;
        for (int i = 0; i < V; i++)
            if (q[i] > 1e-12)
                kl += (double)q[i] * (log((double)q[i]) - log((double)p[i] + 1e-30));
        n++;
    }
    return n ? kl / n : 0;
}

void teacher_free(Teacher *t)
{
    if (!t)
        return;
    acts_free(&t->a);
    model_free(&t->m);
    free(t);
}

/* ------------------------------------------------------------------ self test */
/* Finite-difference check that backward() with a teacher really is the gradient of  CE + lambda * KL(teacher || student),
 * and that the KL is 0 when student == teacher. Returns 0 when everything passes. */
int distill_selftest(void)
{
    Config c = {256, 8, 16, 2, 2, 0, 0, 0}; /* 256 = plain bytes: the smallest vocabulary the saved format accepts */
    Model M;
    model_init(&M, &c, 0.1);
    fill_normal(M.params, M.n, 0.1);
    int B = 2, T = 8, x[16], y[16];
    double lam = 0.7;
    for (int i = 0; i < 16; i++)
    {
        x[i] = rnd32() % 32;
        y[i] = (i % 5 == 0) ? -1 : (int)(rnd32() % 32);
    }
    Teacher *th = teacher_new(&M, B, T, 2);
    for (size_t i = 0; i < M.n; i++)
        M.params[i] += 0.05 * ((double)(rnd32() % 2001) / 1000.0 - 1.0); /* the student drifts away from the teacher */
    Acts a;
    acts_alloc(&a, &c, B, T, 2, 0, 1);
    int V = c.V;
    teacher_apply(th, &a, x, y, lam, 0);
/* objective as a function of the student weights: CE + lam * KL, recomputed from scratch */
#define OBJ(out)                                            \
    do                                                      \
    {                                                       \
        real ce = forward(&M, &a, x, y);                    \
        (out) = (double)ce + lam * teacher_kl(&a, y, V, 0); \
    } while (0)
    double base;
    OBJ(base);
    memset(M.grads, 0, M.n * sizeof(real));
    real cel = forward(&M, &a, x, y);
    (void)cel;
    backward(&M, &a, x, y, 1, 1);
    double eps = (sizeof(real) == 8) ? 1e-6 : 1e-2, worst = 0;
    int bad = 0;
    for (int k = 0; k < 40; k++)
    {
        size_t j = rnd32() % M.n;
        real keep = M.params[j], ana = M.grads[j];
        double lp, lm;
        M.params[j] = keep + eps;
        OBJ(lp);
        M.params[j] = keep - eps;
        OBJ(lm);
        M.params[j] = keep;
        double num = (lp - lm) / (2 * eps), rel = fabs(num - ana) / (fabs(num) + fabs(ana) + 1e-9);
        if (fabs(num) + fabs(ana) < 1e-4)
            continue; /* a gradient this tiny is dominated by rounding noise */
        if (rel > worst)
            worst = rel;
        if (rel > ((sizeof(real) == 8) ? 1e-5 : 5e-2))
            bad++;
    }
    printf("[distill] gradient check of CE + lambda*KL: worst relative error %.2e, %d bad\n", worst, bad);
    teacher_free(th);
    th = teacher_new(&M, B, T, 2);
    a.tq = NULL;
    teacher_apply(th, &a, x, y, lam, 0);
    forward(&M, &a, x, y);
    double kl0 = teacher_kl(&a, y, V, 0);
    printf("[distill] KL(teacher || student) when they are the same model: %.2e (should be ~0)\n", kl0);
    (void)base;
    teacher_free(th);
    acts_free(&a);
    model_free(&M);
    return bad != 0 || kl0 > 1e-9;
}
