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
 *  1. Embedding lookup:  x0[n] = token_embedding[tok[n]]                          [N][C]
 *  2. For each layer l (a pre-LN transformer block), with x the residual stream:
 *       h1   = LayerNorm(x)                 (ln1)                      [N][C]
 *       qkv  = h1 Wqkv^T + bqkv                                        [N][3C]  (q|k|v)
 *       q,k  = RoPE(q), RoPE(k)             rotate each pair of channels by an angle that
 *                                           depends on position, so q.k depends on the
 *                                           RELATIVE distance (no learned position table)
 *       y    = Attention(q,k,v)             per head: softmax(q k^T / sqrt(hs)) v, causal
 *                                           (and sparse if configured), hs = C/NH   [N][C]
 *       ap   = y Wap^T + bap                output projection                      [N][C]
 *       x2   = x + ap                       residual add (after_attn)
 *       h2   = LayerNorm(x2)                (ln2)
 *       mlp_hidden  = h2 Wfc^T + bfc               MLP up-projection to 4C                [N][4C]
 *       mlp_activated = act(mlp_hidden)                     per-unit activation (GELU or mixed)
 *       fp   = mlp_activated Wfp^T + bfp             down-projection back to C              [N][C]
 *       x3   = x2 + fp                      residual add (block_out), input of next layer
 *  3. Final LayerNorm:  xf = LN(x_L)                                   [N][C]
 *  4. Logits = xf token_embedding^T                     (weight tying: the embedding matrix doubles as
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
 *    gradient in `grad_residual`; each branch computes its own gradient and the layernorm_backward
 *    ACCUMULATES it into grad_residual, which is exactly "gradient splits at a fork, and sums at the
 *    join in reverse". This also is why deep nets train: the identity path carries gradient
 *    unchanged all the way down.
 *  - The tied matrix token_embedding receives gradient twice: from the output head (here, first) and
 *    from the embedding lookup (encoder_backward, last).
 *  - Backward STOPS at layer first_trained_layer (progressive stacking): frozen layers below it
 *    need no weight gradients, and the embedding (if frozen) none either, so the whole
 *    lower part of the network is skipped. Their activations don't need to be stored either.
 */
#include "sgpt.h"

/* ------------------------------------------------------------------ forward / backward */
/* Build the Sparse descriptor and check the activation buffers were sized for this attention pattern. */
static Sparse sparse_of(const Config *config, const Acts *acts)
{
    Sparse sp = {config->window, config->stride, config->sink_count, acts->max_keys};
    if (acts->max_keys < sparse_km(acts->seq_len, config->window, config->stride, config->sink_count))
    { /* attention rows would overflow */
        fprintf(stderr, "internal error: activation buffers were allocated for a different attention pattern\n");
        abort();
    }
    return sp;
}
/* Runs the network on a batch and returns the mean cross-entropy loss (0 if tgt is NULL,
 * e.g. when only logits are wanted). Fills a->la[*], a->logits and a->probs for backward. */
real forward(Model *model, Acts *acts, const int *tokens, const int *targets)
{
    const Config *config = &model->config;
    const Ptrs *weights = &model->weights;
    int batch_size = acts->batch_size, seq_len = acts->seq_len, embed_dim = config->embed_dim, vocab_size = config->vocab_size, num_heads = config->num_heads, num_positions = batch_size * seq_len;
    Sparse sp = sparse_of(config, acts);
    encoder_forward(acts->embedded, tokens, weights->token_embedding, batch_size, seq_len, embed_dim);
    real *layer_input = acts->embedded; /* residual stream entering layer l */
    for (int layer = 0; layer < acts->active_layers; layer++)
    {                                               /* only the active depth runs */
        LayerActs *layer_acts = acts->layer[layer]; /* frozen layers all share one scratch */
        layernorm_forward(layer_acts->attn_norm_out, layer_acts->attn_norm_mean, layer_acts->attn_norm_inv_std, layer_input, weights->layers[layer].attn_norm_gain, weights->layers[layer].attn_norm_bias, num_positions, embed_dim);
        matmul_forward(layer_acts->qkv, layer_acts->attn_norm_out, weights->layers[layer].qkv_weight, weights->layers[layer].qkv_bias, num_positions, embed_dim, 3 * embed_dim);
        rope_rows(layer_acts->qkv, batch_size, seq_len, embed_dim, num_heads, model->rope_cos, model->rope_sin, 1); /* q and k now carry their position */
        attention_forward(layer_acts->attn_mix, layer_acts->attn_probs, layer_acts->qkv, batch_size, seq_len, embed_dim, num_heads, sp);
        matmul_forward(layer_acts->attn_proj_out, layer_acts->attn_mix, weights->layers[layer].attn_proj_weight, weights->layers[layer].attn_proj_bias, num_positions, embed_dim, embed_dim);
        residual_forward(layer_acts->after_attn, layer_input, layer_acts->attn_proj_out, (size_t)num_positions * embed_dim); /* last use of inp: scratch aliasing is safe */
        layernorm_forward(layer_acts->mlp_norm_out, layer_acts->mlp_norm_mean, layer_acts->mlp_norm_inv_std, layer_acts->after_attn, weights->layers[layer].mlp_norm_gain, weights->layers[layer].mlp_norm_bias, num_positions, embed_dim);
        matmul_forward(layer_acts->mlp_hidden, layer_acts->mlp_norm_out, weights->layers[layer].mlp_up_weight, weights->layers[layer].mlp_up_bias, num_positions, embed_dim, 4 * embed_dim);
        act_forward(layer_acts->mlp_activated, layer_acts->mlp_hidden, num_positions, 4 * embed_dim, model->activation_ids + (size_t)layer * 4 * embed_dim);
        if (model->ablate_layer == layer) /* analysis: silence one hidden unit */
            for (int position = 0; position < num_positions; position++)
                layer_acts->mlp_activated[(size_t)position * 4 * embed_dim + model->ablate_unit] = 0;
        matmul_forward(layer_acts->mlp_out, layer_acts->mlp_activated, weights->layers[layer].mlp_down_weight, weights->layers[layer].mlp_down_bias, num_positions, 4 * embed_dim, embed_dim);
        residual_forward(layer_acts->block_out, layer_acts->after_attn, layer_acts->mlp_out, (size_t)num_positions * embed_dim);
        layer_input = layer_acts->block_out;
    }
    acts->last_block_out = layer_input; /* remember x_L for backward */
    layernorm_forward(acts->final_norm_out, acts->final_norm_mean, acts->final_norm_inv_std, layer_input, weights->final_norm_gain, weights->final_norm_bias, num_positions, embed_dim);
    matmul_forward(acts->logits, acts->final_norm_out, weights->token_embedding, NULL, num_positions, embed_dim, vocab_size); /* tied output head */
    if (!targets)
        return 0;
    real loss = 0;
    int num_targets = 0; /* softmax + cross-entropy, row by row */
    for (int position = 0; position < num_positions; position++)
    {
        if (targets[position] < 0)
            continue; /* target -1 = "do not train on this position" (answer-only loss) */
        num_targets++;
        const real *logits_row = acts->logits + (size_t)position * vocab_size;
        real *probs_row = acts->probs + (size_t)position * vocab_size, max_logit = logits_row[0], total = 0;
        for (int i = 1; i < vocab_size; i++)
            if (logits_row[i] > max_logit)
                max_logit = logits_row[i];
        for (int i = 0; i < vocab_size; i++)
        {
            probs_row[i] = exp(logits_row[i] - max_logit);
            total += probs_row[i];
        }
        for (int i = 0; i < vocab_size; i++)
            probs_row[i] /= total;
        loss -= log(probs_row[targets[position]]);
    }
    return num_targets ? loss / num_targets : 0; /* mean over the positions that count (all of them normally) */
}

/* Gradients ACCUMULATE (+=) into M->grads (caller zeroes them once per optimizer step).
 * Must follow a forward() on the same Acts and batch: it consumes the cached activations and
 * destroys a->probs. Stops at layer first_trained_layer; embeddings only if train_emb.
 * gscale scales the whole gradient (1/accum for gradient accumulation). */
void backward(Model *model, Acts *acts, const int *tokens, const int *targets, int train_embedding, real grad_scale)
{
    const Config *config = &model->config;
    const Ptrs *weights = &model->weights, *grads = &model->weight_grads;
    int batch_size = acts->batch_size, seq_len = acts->seq_len, embed_dim = config->embed_dim, vocab_size = config->vocab_size, num_heads = config->num_heads, num_positions = batch_size * seq_len, first_trained = acts->first_trained_layer;
    Sparse sp = sparse_of(config, acts);
    int num_targets = 0;
    for (int position = 0; position < num_positions; position++)
        num_targets += targets[position] >= 0;
    if (num_targets == 0)
        num_targets = 1;
    for (int position = 0; position < num_positions; position++)
    { /* dlogits = (p - onehot) / (number of counted positions); masked rows get 0 */
        real *probs_row = acts->probs + (size_t)position * vocab_size;
        if (targets[position] < 0)
        {
            memset(probs_row, 0, (size_t)vocab_size * sizeof(real));
            continue;
        }
        /* self-distillation: the gradient of lam * KL(teacher || student) w.r.t. the logits is lam * (p - q), so together with the
         * cross-entropy term the row becomes (1 + lam) p - lam q - onehot (see distill.c) */
        if (acts->teacher_probs && acts->distill_weight > 0 && position / seq_len >= acts->distill_first_row)
        {
            const real *teacher_row = acts->teacher_probs + (size_t)position * vocab_size;
            for (int i = 0; i < vocab_size; i++)
                probs_row[i] = probs_row[i] * (1 + acts->distill_weight) - acts->distill_weight * teacher_row[i];
        }
        for (int i = 0; i < vocab_size; i++)
            probs_row[i] *= grad_scale / num_targets;
        probs_row[targets[position]] -= grad_scale / num_targets;
    }
    /* grad_final_norm receives the gradient of the final LN output; a NULL dW (train_emb = 0) skips the token_embedding gradient */
    memset(acts->grad_final_norm, 0, sizeof(real) * num_positions * embed_dim);
    memset(acts->grad_residual, 0, sizeof(real) * num_positions * embed_dim);
    matmul_backward(acts->grad_final_norm, train_embedding ? grads->token_embedding : NULL, NULL, acts->probs, acts->final_norm_out, weights->token_embedding, num_positions, embed_dim, vocab_size);
    layernorm_backward(acts->grad_residual, grads->final_norm_gain, grads->final_norm_bias, acts->grad_final_norm, acts->last_block_out, weights->final_norm_gain, acts->final_norm_mean, acts->final_norm_inv_std, num_positions, embed_dim);
    for (int layer = acts->active_layers - 1; layer >= first_trained; layer--)
    { /* reverse order; stop at first new block */
        LayerActs *layer_acts = acts->layer[layer];
        real *layer_input = (layer == 0) ? acts->embedded : acts->layer[layer - 1]->block_out;
        /* --- MLP branch: grad_residual is the gradient at the block output x3 --- */
        memset(acts->grad_mlp_activated, 0, sizeof(real) * num_positions * 4 * embed_dim);
        memset(acts->grad_mlp_norm, 0, sizeof(real) * num_positions * embed_dim);
        matmul_backward(acts->grad_mlp_activated, grads->layers[layer].mlp_down_weight, grads->layers[layer].mlp_down_bias, acts->grad_residual, layer_acts->mlp_activated, weights->layers[layer].mlp_down_weight, num_positions, 4 * embed_dim, embed_dim);
        memset(acts->grad_mlp_hidden, 0, sizeof(real) * num_positions * 4 * embed_dim);
        if (acts->swap_scores) /* activation selection pass (auto_act.c) */
            act_score_swaps(acts->swap_scores + (size_t)layer * 4 * embed_dim * NUM_ACTIVATIONS * 2, layer_acts->mlp_hidden, acts->grad_mlp_activated,
                            num_positions, 4 * embed_dim, model->activation_ids + (size_t)layer * 4 * embed_dim);
        act_backward(acts->grad_mlp_hidden, layer_acts->mlp_hidden, acts->grad_mlp_activated, num_positions, 4 * embed_dim, model->activation_ids + (size_t)layer * 4 * embed_dim);
        matmul_backward(acts->grad_mlp_norm, grads->layers[layer].mlp_up_weight, grads->layers[layer].mlp_up_bias, acts->grad_mlp_hidden, layer_acts->mlp_norm_out, weights->layers[layer].mlp_up_weight, num_positions, embed_dim, 4 * embed_dim);
        layernorm_backward(acts->grad_residual, grads->layers[layer].mlp_norm_gain, grads->layers[layer].mlp_norm_bias, acts->grad_mlp_norm, layer_acts->after_attn, weights->layers[layer].mlp_norm_gain, layer_acts->mlp_norm_mean, layer_acts->mlp_norm_inv_std, num_positions, embed_dim);
        /* --- attention branch: grad_residual is now the gradient at x2 (residual path + MLP path summed) --- */
        memset(acts->grad_attn_mix, 0, sizeof(real) * num_positions * embed_dim);
        memset(acts->grad_qkv, 0, sizeof(real) * num_positions * 3 * embed_dim);
        memset(acts->grad_attn_norm, 0, sizeof(real) * num_positions * embed_dim);
        matmul_backward(acts->grad_attn_mix, grads->layers[layer].attn_proj_weight, grads->layers[layer].attn_proj_bias, acts->grad_residual, layer_acts->attn_mix, weights->layers[layer].attn_proj_weight, num_positions, embed_dim, embed_dim);
        attention_backward(acts->grad_qkv, acts->grad_attn_mix, layer_acts->qkv, layer_acts->attn_probs, batch_size, seq_len, embed_dim, num_heads, sp);
        /* RoPE is a rotation; its inverse (transpose) is the rotation by the opposite angle */
        rope_rows(acts->grad_qkv, batch_size, seq_len, embed_dim, num_heads, model->rope_cos, model->rope_sin, -1); /* undo the rotation on dq, dk */
        matmul_backward(acts->grad_attn_norm, grads->layers[layer].qkv_weight, grads->layers[layer].qkv_bias, acts->grad_qkv, layer_acts->attn_norm_out, weights->layers[layer].qkv_weight, num_positions, embed_dim, 3 * embed_dim);
        layernorm_backward(acts->grad_residual, grads->layers[layer].attn_norm_gain, grads->layers[layer].attn_norm_bias, acts->grad_attn_norm, layer_input, weights->layers[layer].attn_norm_gain, layer_acts->attn_norm_mean, layer_acts->attn_norm_inv_std, num_positions, embed_dim);
    }
    /* grad_residual is now dL/dx0: scatter-add each row into the embedding row of its token */
    if (train_embedding)
        encoder_backward(grads->token_embedding, acts->grad_residual, tokens, batch_size, seq_len, embed_dim);
}
