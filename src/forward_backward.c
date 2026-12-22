/*
 * forward_backward.c - Whole-network forward pass (loss) and backward pass (gradients).
 * (part of the stacked GPT program; shared declarations are in sgpt.h)
 *
 * NOTATION. B = batch size, T = sequence length, N = B*T rows, C = width, NH = heads,
 * V = vocabulary. Every activation is a row-major matrix with one row per token position.
 *
 * ======================= FORWARD PASS (forward) =======================
 * Input: tok [B*T] token ids (and tgt [B*T], the next token at every position).
 *
 *  1. Embedding lookup:  x0[n] = wte[tok[n]]                          [N][C]
 *  2. For each layer l (a pre-LN transformer block), with x the residual stream:
 *       h1   = LayerNorm(x)                 (ln1)                      [N][C]
 *       qkv  = h1 Wqkv^T + bqkv                                        [N][3C]  (q|k|v)
 *       q,k  = RoPE(q), RoPE(k)             rotate each pair of channels by an angle that
 *                                           depends on position, so q.k depends on the
 *                                           RELATIVE distance (no learned position table)
 *       y    = Attention(q,k,v)             per head: softmax(q k^T / sqrt(hs)) v, causal
 *                                           (and sparse if configured), hs = C/NH   [N][C]
 *       ap   = y Wap^T + bap                output projection                      [N][C]
 *       x2   = x + ap                       residual add (res2)
 *       h2   = LayerNorm(x2)                (ln2)
 *       fch  = h2 Wfc^T + bfc               MLP up-projection to 4C                [N][4C]
 *       fchg = act(fch)                     per-unit activation (GELU or mixed)
 *       fp   = fchg Wfp^T + bfp             down-projection back to C              [N][C]
 *       x3   = x2 + fp                      residual add (res3), input of next layer
 *  3. Final LayerNorm:  xf = LN(x_L)                                   [N][C]
 *  4. Logits = xf wte^T                     (weight tying: the embedding matrix doubles as
 *                                           the output head, no bias)  [N][V]
 *  5. Softmax per row: p_i = exp(z_i - max z) / sum_j exp(z_j - max z)
 *     (subtracting the max avoids overflow and does not change the result).
 *  6. Cross-entropy: loss_n = -log p[tgt[n]]; the returned loss is the MEAN over all N
 *     tokens, loss = (1/N) sum_n loss_n. It is in nats; a uniform guess gives log V.
 *
 * Every intermediate tensor of every layer is kept (LayerActs) because backward needs them:
 * e.g. the gradient of a matmul needs its input, the gradient of a layernorm needs the
 * input, mean and rstd, the gradient of attention needs the softmax probabilities.
 *
 * ======================= BACKWARD PASS (backward) =======================
 * Reverse-mode autodiff written by hand: walk the forward steps in reverse order and apply
 * the chain rule, dL/dinput = (local Jacobian)^T dL/doutput, adding the weight gradients
 * dL/dW into M->grads on the way.
 *
 *  - Softmax + cross-entropy together have a very simple gradient w.r.t. the logits:
 *        dL/dz_i = p_i - [i == target]            (probs minus one-hot)
 *    and since the loss is a mean over N tokens, every row is divided by N.
 *    backward overwrites `probs` in place with this dlogits, multiplied by gscale.
 *  - gscale = 1/accum implements GRADIENT ACCUMULATION: with `accum` micro-batches per
 *    optimizer step, each micro-batch's gradient is scaled by 1/accum and summed (the kernels
 *    use +=), which equals the gradient of the mean loss over the big effective batch while
 *    only one micro-batch of activations is in memory at a time.
 *  - Residual connections: x3 = x2 + fp means dL/dx2 = dL/dx3 (passes straight through)
 *    PLUS the gradient coming back through the MLP branch. The code keeps the stream
 *    gradient in `dres`; each branch computes its own gradient and the layernorm_backward
 *    ACCUMULATES it into dres, which is exactly "gradient splits at a fork, and sums at the
 *    join in reverse". This also is why deep nets train: the identity path carries gradient
 *    unchanged all the way down.
 *  - The tied matrix wte receives gradient twice: from the output head (here, first) and
 *    from the embedding lookup (encoder_backward, last).
 *  - Backward STOPS at layer first_train (progressive stacking): frozen layers below it
 *    need no weight gradients, and the embedding (if frozen) none either, so the whole
 *    lower part of the network is skipped. Their activations don't need to be stored either.
 */
#include "sgpt.h"

/* ------------------------------------------------------------------ forward / backward */
/* Build the Sparse descriptor and check the activation buffers were sized for this attention pattern. */
static Sparse sparse_of(const Config *c, const Acts *a)
{
    Sparse sp = { c->win, c->stride, c->sink, a->km };
    if (a->km < sparse_km(a->T, c->win, c->stride, c->sink))
    {      /* attention rows would overflow */
        fprintf(stderr, "internal error: activation buffers were allocated for a different attention pattern\n"); abort();
    }
    return sp;
}
/* Runs the network on a batch and returns the mean cross-entropy loss (0 if tgt is NULL,
 * e.g. when only logits are wanted). Fills a->la[*], a->logits and a->probs for backward. */
real forward(Model *M, Acts *a, const int *tok, const int *tgt)
{
    const Config *c = &M->c; const Ptrs *P = &M->P;
    int B = a->B, T = a->T, C = c->C, V = c->V, NH = c->NH, BT = B * T;
    Sparse sp = sparse_of(c, a);
    encoder_forward(a->enc, tok, P->wte, B, T, C);
    real *inp = a->enc;                                     /* residual stream entering layer l */
    for (int l = 0; l < a->n_act; l++)
    {                    /* only the active depth runs */
        LayerActs *L = a->la[l];                            /* frozen layers all share one scratch */
        layernorm_forward(L->ln1, L->ln1m, L->ln1r, inp, P->l[l].ln1w, P->l[l].ln1b, BT, C);
        matmul_forward(L->qkv, L->ln1, P->l[l].qkvw, P->l[l].qkvb, BT, C, 3 * C);
        rope_rows(L->qkv, B, T, C, NH, M->rcos, M->rsin, 1);       /* q and k now carry their position */
        attention_forward(L->atty, L->att, L->qkv, B, T, C, NH, sp);
        matmul_forward(L->ap, L->atty, P->l[l].apw, P->l[l].apb, BT, C, C);
        residual_forward(L->res2, inp, L->ap, (size_t)BT * C);   /* last use of inp: scratch aliasing is safe */
        layernorm_forward(L->ln2, L->ln2m, L->ln2r, L->res2, P->l[l].ln2w, P->l[l].ln2b, BT, C);
        matmul_forward(L->fch, L->ln2, P->l[l].fcw, P->l[l].fcb, BT, C, 4 * C);
        act_forward(L->fchg, L->fch, BT, 4 * C, M->act);
        if (M->abl_l == l)                                   /* analysis: silence one hidden unit */
            for (int n = 0; n < BT; n++) L->fchg[(size_t)n * 4 * C + M->abl_j] = 0;
        matmul_forward(L->fp, L->fchg, P->l[l].fpw, P->l[l].fpb, BT, 4 * C, C);
        residual_forward(L->res3, L->res2, L->fp, (size_t)BT * C);
        inp = L->res3;
    }
    a->last = inp;                                           /* remember x_L for backward */
    layernorm_forward(a->lnf, a->lnfm, a->lnfr, inp, P->lnfw, P->lnfb, BT, C);
    matmul_forward(a->logits, a->lnf, P->wte, NULL, BT, C, V);     /* tied output head */
    if (!tgt) return 0;
    real loss = 0; int nv = 0;                               /* softmax + cross-entropy, row by row */
    for (int n = 0; n < BT; n++)
    {
        if (tgt[n] < 0) continue;                            /* target -1 = "do not train on this position" (answer-only loss) */
        nv++;
        const real *x = a->logits + (size_t)n * V; real *pr = a->probs + (size_t)n * V, mx = x[0], sum = 0;
        for (int i = 1; i < V; i++) if (x[i] > mx) mx = x[i];
        for (int i = 0; i < V; i++)
        {
            pr[i] = exp(x[i] - mx); sum += pr[i];
        }
        for (int i = 0; i < V; i++) pr[i] /= sum;
        loss -= log(pr[tgt[n]]);
    }
    return nv ? loss / nv : 0;                               /* mean over the positions that count (all of them normally) */
}

/* Gradients ACCUMULATE (+=) into M->grads (caller zeroes them once per optimizer step).
 * Must follow a forward() on the same Acts and batch: it consumes the cached activations and
 * destroys a->probs. Stops at layer first_train; embeddings only if train_emb.
 * gscale scales the whole gradient (1/accum for gradient accumulation). */
void backward(Model *M, Acts *a, const int *tok, const int *tgt, int train_emb, real gscale)
{
    const Config *c = &M->c; const Ptrs *P = &M->P, *G = &M->G;
    int B = a->B, T = a->T, C = c->C, V = c->V, NH = c->NH, BT = B * T, ft = a->first_train;
    Sparse sp = sparse_of(c, a);
    int nv = 0; for (int n = 0; n < BT; n++) nv += tgt[n] >= 0;
    if (nv == 0) nv = 1;
    for (int n = 0; n < BT; n++)
    {                                   /* dlogits = (p - onehot) / (number of counted positions); masked rows get 0 */
        real *pr = a->probs + (size_t)n * V;
        if (tgt[n] < 0) { memset(pr, 0, (size_t)V * sizeof(real)); continue; }
        /* self-distillation: the gradient of lam * KL(teacher || student) w.r.t. the logits is lam * (p - q), so together with the
         * cross-entropy term the row becomes (1 + lam) p - lam q - onehot (see distill.c) */
        if (a->tq && a->lam > 0 && n / T >= a->lam_row0)
        {
            const real *q = a->tq + (size_t)n * V;
            for (int i = 0; i < V; i++) pr[i] = pr[i] * (1 + a->lam) - a->lam * q[i];
        }
        for (int i = 0; i < V; i++) pr[i] *= gscale / nv;
        pr[tgt[n]] -= gscale / nv;
    }
    /* dlnf receives the gradient of the final LN output; a NULL dW (train_emb = 0) skips the wte gradient */
    memset(a->dlnf, 0, sizeof(real) * BT * C); memset(a->dres, 0, sizeof(real) * BT * C);
    matmul_backward(a->dlnf, train_emb ? G->wte : NULL, NULL, a->probs, a->lnf, P->wte, BT, C, V);
    layernorm_backward(a->dres, G->lnfw, G->lnfb, a->dlnf, a->last, P->lnfw, a->lnfm, a->lnfr, BT, C);
    for (int l = a->n_act - 1; l >= ft; l--)
    {                       /* reverse order; stop at first new block */
        LayerActs *L = a->la[l]; real *inp = (l == 0) ? a->enc : a->la[l - 1]->res3;
        /* --- MLP branch: dres is the gradient at the block output x3 --- */
        memset(a->dfchg, 0, sizeof(real) * BT * 4 * C); memset(a->dln2, 0, sizeof(real) * BT * C);
        matmul_backward(a->dfchg, G->l[l].fpw, G->l[l].fpb, a->dres, L->fchg, P->l[l].fpw, BT, 4 * C, C);
        memset(a->dfch, 0, sizeof(real) * BT * 4 * C);
        act_backward(a->dfch, L->fch, a->dfchg, BT, 4 * C, M->act);
        matmul_backward(a->dln2, G->l[l].fcw, G->l[l].fcb, a->dfch, L->ln2, P->l[l].fcw, BT, C, 4 * C);
        layernorm_backward(a->dres, G->l[l].ln2w, G->l[l].ln2b, a->dln2, L->res2, P->l[l].ln2w, L->ln2m, L->ln2r, BT, C);
        /* --- attention branch: dres is now the gradient at x2 (residual path + MLP path summed) --- */
        memset(a->datty, 0, sizeof(real) * BT * C); memset(a->dqkv, 0, sizeof(real) * BT * 3 * C);
        memset(a->dln1, 0, sizeof(real) * BT * C);
        matmul_backward(a->datty, G->l[l].apw, G->l[l].apb, a->dres, L->atty, P->l[l].apw, BT, C, C);
        attention_backward(a->dqkv, a->datty, L->qkv, L->att, B, T, C, NH, sp);
        /* RoPE is a rotation; its inverse (transpose) is the rotation by the opposite angle */
        rope_rows(a->dqkv, B, T, C, NH, M->rcos, M->rsin, -1);     /* undo the rotation on dq, dk */
        matmul_backward(a->dln1, G->l[l].qkvw, G->l[l].qkvb, a->dqkv, L->ln1, P->l[l].qkvw, BT, C, 3 * C);
        layernorm_backward(a->dres, G->l[l].ln1w, G->l[l].ln1b, a->dln1, inp, P->l[l].ln1w, L->ln1m, L->ln1r, BT, C);
    }
    /* dres is now dL/dx0: scatter-add each row into the embedding row of its token */
    if (train_emb) encoder_backward(G->wte, a->dres, tok, B, T, C);
}
