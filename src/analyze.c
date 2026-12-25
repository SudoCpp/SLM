/*
 * analyze.c - Activation analysis: ablate each hidden unit and report which activation matters.
 * (part of the stacked GPT program; shared declarations are in sgpt.h)
 *
 * With --mixed-act, hidden unit j of every MLP uses activation j % NUM_ACTIVATIONS (see model.c), so the
 * model has units of several kinds (gelu, relu, ...). To see which kinds the trained network
 * actually depends on, we ABLATE units: take a fixed batch, compute the baseline loss, then for
 * every hidden unit (layer l, index j) set its post-activation output to 0 for all positions
 * (the hook is M->ablate_layer/ablate_unit inside forward()), recompute the loss, and record
 *       delta = loss_ablated - loss_baseline          (in nats; shown x1000 as milli-nats).
 * A large mean delta for an activation type means the model relies on those units. This costs
 * one forward pass per unit (L * 4C passes), which is why the batch is small.
 * Caveats: it measures reliance, not quality; units can compensate each other; and results on
 * only a few sequences are noisy.
 */
#include "sgpt.h"

/* ------------------------------------------------------------------ activation analysis */
/* Silence every hidden unit in turn (output set to 0) and record how much the loss rises.
 * Units are grouped by activation type, so the table shows which activations the model relies on. */
void analyze(Model *model, int num_batches)
{
    if (!model->activation_mode)
    {
        printf("analyze: every unit uses gelu in this model; train with --mixed-act to compare activations\n");
        return;
    }
    int seq_len = model->config.seq_len, hidden_dim = 4 * model->config.embed_dim, num_layers = model->config.num_layers;
    if (num_batches < 1)
        num_batches = 1;
    int *inputs = malloc(sizeof(int) * num_batches * seq_len), *targets = malloc(sizeof(int) * num_batches * seq_len);
    get_batch(inputs, targets, num_batches, seq_len);
    /* inference-only buffers: first_trained_layer = L means every layer shares the scratch, no gradient buffers */
    Acts acts;
    acts_alloc(&acts, &model->config, num_batches, seq_len, num_layers, num_layers, 0);
    model->ablate_layer = -1;
    double base = forward(model, &acts, inputs, targets);
    /* sum[l][k]: total loss increase over all units of activation type k in layer l */
    static double totals[MAX_LAYERS][NUM_ACTIVATIONS];
    static int unit_counts[MAX_LAYERS][NUM_ACTIVATIONS];
    memset(totals, 0, sizeof totals);
    memset(unit_counts, 0, sizeof unit_counts);
    for (int layer = 0; layer < num_layers; layer++)
        for (int unit = 0; unit < hidden_dim; unit++)
            unit_counts[layer][model->activation_ids[(size_t)layer * hidden_dim + unit]]++;
    printf("analyzing %d layers x %d units on %d sequences of %d tokens (%d forward passes)...\n", num_layers, hidden_dim, num_batches, seq_len, num_layers * hidden_dim);
    for (int layer = 0; layer < num_layers; layer++)
    {
        /* forward() zeroes unit ablate_unit of layer ablate_layer; the same batch is reused so differences are exact */
        for (int unit = 0; unit < hidden_dim; unit++)
        {
            model->ablate_layer = layer;
            model->ablate_unit = unit;
            totals[layer][model->activation_ids[(size_t)layer * hidden_dim + unit]] += (double)forward(model, &acts, inputs, targets) - base;
        }
        printf("  layer %d/%d done\n", layer + 1, num_layers);
        fflush(stdout);
    }
    model->ablate_layer = -1;
    printf("\nbaseline loss %.4f. Mean loss increase per silenced unit, in milli-nats (higher = model relies on it more):\n", base);
    printf("%-7s", "layer");
    for (int activation = 0; activation < NUM_ACTIVATIONS; activation++)
        printf("%9s", ACT_NAMES[activation]);
    printf("   most relied on\n");
    /* last row ("all") averages the per-layer means; each per-layer cell is divided by that type's unit count */
    double column_totals[NUM_ACTIVATIONS] = {0};
    for (int layer = 0; layer <= num_layers; layer++)
    {
        double row_values[NUM_ACTIVATIONS];
        int best = 0;
        for (int activation = 0; activation < NUM_ACTIVATIONS; activation++)
        {
            row_values[activation] = layer < num_layers ? totals[layer][activation] : column_totals[activation] / num_layers;
            if (layer < num_layers)
            {
                row_values[activation] = (unit_counts[layer][activation] ? row_values[activation] / unit_counts[layer][activation] : 0); /* 0 = no node uses it */
                column_totals[activation] += row_values[activation];
            }
            if (row_values[activation] > row_values[best])
                best = activation;
        }
        if (layer < num_layers)
            printf("%-7d", layer + 1);
        else
            printf("%-7s", "all");
        for (int activation = 0; activation < NUM_ACTIVATIONS; activation++)
            printf("%9.2f", row_values[activation] * 1000);
        printf("   %s\n", ACT_NAMES[best]);
    }
    act_print_summary(model, num_layers);
    printf("Note: this measures reliance, not optimality, and a few sequences are noisy. Use --eval-seqs 16 or more for a firmer read.\n");
    acts_free(&acts);
    free(inputs);
    free(targets);
}
void ensure_data(const char *datafile, int use_db, const char *dbpath)
{
    if (text_length)
        return;
    if (use_db)
    {
        if (db_load_text(dbpath))
            exit(1);
    }
    else if (datafile)
        load_file(datafile);
    else
        make_synthetic(300000);
}
