/* ------------------------------------------------------------------ PER-NODE ACTIVATION SELECTION (--auto-act)
 * Every hidden unit ("node") of every layer can have its own activation function. This file picks them during training.
 *
 * Trying all NUM_ACTIVATIONS choices for every node by running the network would cost layers x nodes x choices forward
 * passes. Instead, one selection pass works in two steps:
 *
 *   1. ESTIMATE. Backpropagation already computes g = d(loss)/d(node output) for every node on every token. If a node's
 *      function f_current were replaced by f_k, its output changes by d = f_k(x) - f_current(x), and the loss changes by
 *      about   sum(g * d)  +  1/2 * N * sum((g * d)^2)      (sums over tokens, N = number of scored tokens)
 *      The first term is the slope. The second is a penalty for large changes, because a slope is only reliable for
 *      small ones. A negative total means "this swap should help". (act_score_swaps)
 *   2. VERIFY. Take the most promising swaps in small groups, run the network on the same sample, and keep a group only
 *      if the measured loss really went down. A rejected group is retried at half the size. There is a fixed budget of
 *      TRIALS measurements per pass, so the cost does not grow with the size of the model.
 *
 * Training then continues, so the weights adapt to the new functions. A pass changes only activation choices, never
 * weights. The sample is taken from the TRAINING text; validation text stays untouched as an honest check. */
#include "sgpt.h"

#define TRIALS 20     /* most loss measurements in one selection pass */
#define FIRST_GROUP 8 /* swaps tried together at the start; doubles after success, halves after failure */

/* Add, for every node of one layer and each possible activation k, sum(g*d) to scores[node][k][0] and sum((g*d)^2) to
 * scores[node][k][1].
 * mlp_hidden = node inputs, grad_activated = d(loss)/d(node output), both (num_positions, hidden_dim). */
void act_score_swaps(double *scores, const real *mlp_hidden, const real *grad_activated, int num_positions, int hidden_dim, const unsigned char *activation_ids)
{
#pragma omp parallel for
    for (int unit = 0; unit < hidden_dim; unit++)
        for (int position = 0; position < num_positions; position++)
        {
            size_t index = (size_t)position * hidden_dim + unit;
            double gradient = grad_activated[index];
            if (gradient == 0)
                continue; /* masked positions contribute nothing */
            double current_output = act_f(activation_ids[unit], mlp_hidden[index]);
            for (int activation = 0; activation < NUM_ACTIVATIONS; activation++)
            {
                double change = gradient * (act_f(activation, mlp_hidden[index]) - current_output);
                double *score = scores + ((size_t)unit * NUM_ACTIVATIONS + activation) * 2;
                score[0] += change;
                score[1] += change * change;
            }
        }
}

typedef struct
{
    size_t node;
    unsigned char old_activation, new_activation;
    double predicted_change;
} Swap;

static int compare_swaps(const void *first, const void *second) /* most helpful (most negative) first */
{
    double a = ((const Swap *)first)->predicted_change, b = ((const Swap *)second)->predicted_change;
    return a < b ? -1 : a > b;
}

static double sample_loss(Model *model, Acts *acts, const int *inputs, const int *targets, int num_batches)
{
    size_t batch_tokens = (size_t)acts->batch_size * acts->seq_len;
    double total = 0;
    for (int batch = 0; batch < num_batches; batch++)
        total += forward(model, acts, inputs + batch * batch_tokens, targets + batch * batch_tokens);
    return total / num_batches;
}

/* One selection pass. inputs/targets hold num_batches batches in the shape of `acts`. Only layers that are being trained
 * are touched. Returns the number of nodes switched; loss_before / loss_after receive the loss on the sample.
 * NOTE: overwrites model->grads (the training loop clears them at the start of every step anyway). */
int auto_act_pass(Model *model, Acts *acts, const int *inputs, const int *targets, int num_batches, double *loss_before, double *loss_after)
{
    int hidden_dim = 4 * model->config.embed_dim;
    size_t num_nodes = (size_t)model->config.num_layers * hidden_dim, batch_tokens = (size_t)acts->batch_size * acts->seq_len;
    const real *saved_teacher = acts->teacher_probs;
    acts->teacher_probs = NULL; /* judge on the text alone, no distillation */
    double *scores = calloc(num_nodes * NUM_ACTIVATIONS * 2, sizeof(double));
    Swap *swaps = malloc(num_nodes * sizeof(Swap));
    *loss_before = *loss_after = sample_loss(model, acts, inputs, targets, num_batches);
    if (!scores || !swaps)
    {
        free(scores);
        free(swaps);
        acts->teacher_probs = saved_teacher;
        return 0;
    }

    memset(model->grads, 0, model->param_count * sizeof(real));
    acts->swap_scores = scores; /* backward() now also fills in the estimates */
    for (int batch = 0; batch < num_batches; batch++)
    {
        forward(model, acts, inputs + batch * batch_tokens, targets + batch * batch_tokens);
        backward(model, acts, inputs + batch * batch_tokens, targets + batch * batch_tokens, 0, (real)(1.0 / num_batches));
    }
    acts->swap_scores = NULL;
    memset(model->grads, 0, model->param_count * sizeof(real));

    double num_scored = 0;
    for (size_t i = 0; i < num_batches * batch_tokens; i++)
        num_scored += targets[i] >= 0;
    int num_swaps = 0;
    for (size_t node = (size_t)acts->first_trained_layer * hidden_dim; node < (size_t)acts->active_layers * hidden_dim; node++)
    {
        int current = model->activation_ids[node], best = current;
        double best_change = -1e-7; /* ignore tiny gains */
        for (int activation = 0; activation < NUM_ACTIVATIONS; activation++)
        {
            const double *score = scores + (node * NUM_ACTIVATIONS + activation) * 2;
            double predicted = score[0] + 0.5 * num_scored * score[1];
            if (activation != current && predicted < best_change)
            {
                best_change = predicted;
                best = activation;
            }
        }
        if (best != current)
            swaps[num_swaps++] = (Swap){node, (unsigned char)current, (unsigned char)best, best_change};
    }
    qsort(swaps, num_swaps, sizeof(Swap), compare_swaps);

    int accepted = 0, next = 0, group = FIRST_GROUP;
    double best_loss = *loss_before;
    for (int trial = 0; trial < TRIALS && next < num_swaps; trial++)
    {
        int count = group < num_swaps - next ? group : num_swaps - next;
        for (int i = next; i < next + count; i++)
            model->activation_ids[swaps[i].node] = swaps[i].new_activation;
        double loss = sample_loss(model, acts, inputs, targets, num_batches);
        if (loss < best_loss)
        {
            best_loss = loss;
            accepted += count;
            next += count;
            group *= 2;
            continue;
        }
        for (int i = next; i < next + count; i++)
            model->activation_ids[swaps[i].node] = swaps[i].old_activation; /* undo */
        if (count > 1)
            group = count / 2;
        else
            next++; /* a single swap that fails is skipped */
    }
    *loss_after = best_loss;
    if (accepted)
        model->activation_mode = ACT_MODE_PER_NODE;
    free(scores);
    free(swaps);
    acts->teacher_probs = saved_teacher;
    return accepted;
}

const char *act_mode_name(const Model *model)
{
    return model->activation_mode == ACT_MODE_PER_NODE ? "per node" : model->activation_mode == ACT_MODE_MIXED ? "mixed"
                                                                                                               : "gelu";
}

/* Print how many nodes use each activation, layer by layer (first num_layers layers). */
void act_print_summary(const Model *model, int num_layers)
{
    int hidden_dim = 4 * model->config.embed_dim;
    printf("activation per node (%d nodes per layer):\n%-6s", hidden_dim, "layer");
    for (int activation = 0; activation < NUM_ACTIVATIONS; activation++)
        printf("%9s", ACT_NAMES[activation]);
    printf("\n");
    for (int layer = 0; layer < num_layers; layer++)
    {
        int counts[NUM_ACTIVATIONS] = {0};
        for (int unit = 0; unit < hidden_dim; unit++)
            counts[model->activation_ids[(size_t)layer * hidden_dim + unit]]++;
        printf("%-6d", layer + 1);
        for (int activation = 0; activation < NUM_ACTIVATIONS; activation++)
            printf("%9d", counts[activation]);
        printf("\n");
    }
}

/* Self-test: gradients with a different function on every node, save/load, growing, and a selection pass. */
int auto_act_selftest(void)
{
    Config config = {256, 8, 16, 2, 2, 0, 0, 0};
    Model model;
    model_init(&model, &config, 0.1);
    fill_normal(model.params, model.param_count, 0.1);
    int hidden_dim = 64, num_nodes = 2 * hidden_dim, failures = 0;
    for (int node = 0; node < num_nodes; node++)
        model.activation_ids[node] = (unsigned char)(rnd32() % NUM_ACTIVATIONS);
    model.activation_mode = ACT_MODE_PER_NODE;
    int inputs[16], targets[16];
    for (int i = 0; i < 16; i++)
    {
        inputs[i] = rnd32() % 32;
        targets[i] = rnd32() % 32;
    }
    Acts acts;
    acts_alloc(&acts, &config, 2, 8, 2, 0, 1);

    int gradient_failures = 0;
    if (sizeof(real) == 8)
    {
        memset(model.grads, 0, model.param_count * sizeof(real));
        forward(&model, &acts, inputs, targets);
        backward(&model, &acts, inputs, targets, 1, 1.0);
        for (int check = 0; check < 40; check++)
        {
            size_t param = rnd32() % model.param_count;
            real keep = model.params[param];
            double epsilon = 1e-6;
            model.params[param] = keep + epsilon;
            double loss_plus = forward(&model, &acts, inputs, targets);
            model.params[param] = keep - epsilon;
            double loss_minus = forward(&model, &acts, inputs, targets);
            model.params[param] = keep;
            double numeric = (loss_plus - loss_minus) / (2 * epsilon), analytic = model.grads[param];
            if (fabs(numeric - analytic) / (fabs(numeric) + fabs(analytic) + 1e-6) > 1e-3)
                gradient_failures++; /* the floor ignores rounding noise */
        }
    }
    failures += gradient_failures;

    size_t length = 0;
    unsigned char *buffer = model_to_buf(&model, &length);
    Model reloaded;
    char error[128];
    int roundtrip_bad = !buffer || model_from_buf(&reloaded, buffer, length, error, sizeof error);
    if (!roundtrip_bad)
    {
        roundtrip_bad = reloaded.activation_mode != ACT_MODE_PER_NODE || memcmp(reloaded.activation_ids, model.activation_ids, num_nodes);
        model_resize(&reloaded, 3);
        if (memcmp(reloaded.activation_ids, model.activation_ids, num_nodes))
            roundtrip_bad = 1;
        model_free(&reloaded);
    }
    free(buffer);
    failures += roundtrip_bad;

    double before, after;
    int switched = auto_act_pass(&model, &acts, inputs, targets, 1, &before, &after);
    int pass_bad = after > before || fabs((double)forward(&model, &acts, inputs, targets) - after) > 1e-4;
    failures += pass_bad;
    printf("  per-node activations: gradient %s, save/load/grow %s, selection pass %s (%d nodes, loss %.4f -> %.4f)\n",
           gradient_failures ? "FAIL" : "ok", roundtrip_bad ? "FAIL" : "ok", pass_bad ? "FAIL" : "ok", switched, before, after);
    acts_free(&acts);
    model_free(&model);
    return failures;
}
