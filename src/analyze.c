/*
 * analyze.c - Activation analysis: ablate each hidden unit and report which activation matters.
 * (part of the stacked GPT program; shared declarations are in sgpt.h)
 *
 * With --mixed-act, hidden unit j of every MLP uses activation j % NACT (see model.c), so the
 * model has units of several kinds (gelu, relu, ...). To see which kinds the trained network
 * actually depends on, we ABLATE units: take a fixed batch, compute the baseline loss, then for
 * every hidden unit (layer l, index j) set its post-activation output to 0 for all positions
 * (the hook is M->abl_l/abl_j inside forward()), recompute the loss, and record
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
void analyze(Model *M, int Be)
{
    if (!M->mixed)
    {
        printf("analyze: every unit uses gelu in this model; train with --mixed-act to compare activations\n");
        return;
    }
    int T = M->c.T, H = 4 * M->c.C, L = M->c.L;
    if (Be < 1)
        Be = 1;
    int *x = malloc(sizeof(int) * Be * T), *y = malloc(sizeof(int) * Be * T);
    get_batch(x, y, Be, T);
    /* inference-only buffers: first_train = L means every layer shares the scratch, no gradient buffers */
    Acts a;
    acts_alloc(&a, &M->c, Be, T, L, L, 0);
    M->abl_l = -1;
    double base = forward(M, &a, x, y);
    /* sum[l][k]: total loss increase over all units of activation type k in layer l */
    static double sum[MAXL][NACT];
    static int cnt[NACT];
    memset(sum, 0, sizeof sum);
    memset(cnt, 0, sizeof cnt);
    for (int j = 0; j < H; j++)
        cnt[M->act[j]]++;
    printf("analyzing %d layers x %d units on %d sequences of %d tokens (%d forward passes)...\n", L, H, Be, T, L * H);
    for (int l = 0; l < L; l++)
    {
        /* forward() zeroes unit abl_j of layer abl_l; the same batch is reused so differences are exact */
        for (int j = 0; j < H; j++)
        {
            M->abl_l = l;
            M->abl_j = j;
            sum[l][M->act[j]] += (double)forward(M, &a, x, y) - base;
        }
        printf("  layer %d/%d done\n", l + 1, L);
        fflush(stdout);
    }
    M->abl_l = -1;
    printf("\nbaseline loss %.4f. Mean loss increase per silenced unit, in milli-nats (higher = model relies on it more):\n", base);
    printf("%-7s", "layer");
    for (int k = 0; k < NACT; k++)
        printf("%9s", ACT_NAMES[k]);
    printf("   most relied on\n");
    /* last row ("all") averages the per-layer means; each per-layer cell is divided by that type's unit count */
    double tot[NACT] = {0};
    for (int l = 0; l <= L; l++)
    {
        double v[NACT];
        int best = 0;
        for (int k = 0; k < NACT; k++)
        {
            v[k] = l < L ? sum[l][k] : tot[k] / L;
            if (l < L)
            {
                v[k] = v[k] / cnt[k];
                tot[k] += v[k];
            }
            if (v[k] > v[best])
                best = k;
        }
        if (l < L)
            printf("%-7d", l + 1);
        else
            printf("%-7s", "all");
        for (int k = 0; k < NACT; k++)
            printf("%9.2f", v[k] * 1000);
        printf("   %s\n", ACT_NAMES[best]);
    }
    printf("(units per activation: ");
    for (int k = 0; k < NACT; k++)
        printf("%s=%d ", ACT_NAMES[k], cnt[k]);
    printf(")\n");
    printf("Note: this measures reliance, not optimality, and a few sequences are noisy. Use --eval-seqs 16 or more for a firmer read.\n");
    acts_free(&a);
    free(x);
    free(y);
}
void ensure_data(const char *datafile, int use_db, const char *dbpath)
{
    if (nraw)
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
