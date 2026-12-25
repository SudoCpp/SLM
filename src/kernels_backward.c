/*
 * kernels_backward.c - Backward kernels: the gradient of each forward kernel.
 * (part of the stacked GPT program; shared declarations are in sgpt.h)
 *
 * Backpropagation applies the chain rule layer by layer from the loss backwards: given
 * dout = dLoss/dout of a kernel, each kernel computes dLoss/dinp (to hand to the previous
 * kernel) and dLoss/dparams. All gradients ACCUMULATE with += (a tensor can be used twice,
 * e.g. the residual stream or the tied token_embedding), so buffers must be zeroed before a backward pass.
 *
 * MATMUL (out = inp W^T + b, inp (N,Ci), W (Co,Ci), out (N,Co)):
 *     out[n,j] = sum_i inp[n,i] W[j,i] + b[j]
 *     dinp[n,i] = sum_j dout[n,j] W[j,i]        i.e. dinp = dout . W
 *     dW[j,i]   = sum_n dout[n,j] inp[n,i]      i.e. dW   = dout^T . inp
 *     dB[j]     = sum_n dout[n,j]               (b is added to every row)
 *
 * LAYERNORM (xhat = (x-m)*s, out = w*xhat + b, s = rstd):
 *     db = sum_n dout,  dw = sum_n dout * xhat           (summed over rows)
 *     let dn = w * dout (gradient w.r.t. xhat). Because m and s themselves depend on every x_i,
 *     dx_i = s * ( dn_i - mean_k(dn_k) - xhat_i * mean_k(dn_k * xhat_k) )
 *     The two mean terms are the gradient paths through the mean and the variance; they
 *     project dn onto the subspace orthogonal to "constant" and to xhat (the two directions
 *     LayerNorm is invariant to). Code: a = mean(dn), b = mean(dn*xhat).
 *
 * ATTENTION (per query t, head h; a = softmax weights, s = raw scaled scores):
 *     y = sum_j a_j v_j
 *     dv_j   += a_j * dy                      (every key's value gets its weight times dy)
 *     da_j    = dy . v_j
 *     softmax backward: ds_j = a_j * (da_j - sum_k a_k da_k)
 *         (Jacobian of softmax is diag(a) - a a^T; the sum_k term is "dot" in the code)
 *     s_j = scale * q . k_j   =>   dq += scale * ds_j * k_j,   dk_j += scale * ds_j * q
 *     The result is the gradient w.r.t. the ROTATED q,k; the caller (forward_backward.c) then
 *     applies rope_rows with sgn = -1 (multiply by R^T) to get gradients w.r.t. the unrotated ones.
 *     Only the sparse key set receives gradient; masked keys had weight exactly 0.
 *
 * ACTIVATION: dinp = f'(pre-activation) * dout, elementwise (see activations.c).
 */
#include "sgpt.h"
#include "blas_helpers.h" /* optional CBLAS path, built only with -DHAVE_BLAS */

/* ------------------------------------------------------------------ kernels (backward) */
/* Embedding backward: scatter-add each position's gradient into the row of the token it came from.
 * Serial on purpose: the same token id can appear many times, so parallel writes would race. */
void encoder_backward(real *grad_embedding, const real *grad_out, const int *tokens, int batch_size, int seq_len, int embed_dim)
{
    for (int batch = 0; batch < batch_size; batch++)
        for (int position = 0; position < seq_len; position++)
        {
            const real *grad_row = grad_out + ((size_t)batch * seq_len + position) * embed_dim;
            real *embedding_grad_row = grad_embedding + (size_t)tokens[batch * seq_len + position] * embed_dim;
            for (int i = 0; i < embed_dim; i++)
                embedding_grad_row[i] += grad_row[i];
        }
}
/* Needs the saved inp, mean and rstd from the forward pass (xhat is recomputed, not stored). */
void layernorm_backward(real *grad_input, real *grad_gain, real *grad_bias, const real *grad_out, const real *input,
                        const real *gain, const real *mean, const real *inv_std, int num_rows, int embed_dim)
{
    for (int row = 0; row < num_rows; row++)
    {
        const real *grad_row = grad_out + (size_t)row * embed_dim, *in_row = input + (size_t)row * embed_dim;
        real *grad_in_row = grad_input + (size_t)row * embed_dim;
        real mean_val = mean[row], inv_std_val = inv_std[row], grad_sum = 0, grad_dot = 0;
        for (int i = 0; i < embed_dim; i++)
        {
            real normalized = (in_row[i] - mean_val) * inv_std_val, grad_normalized = gain[i] * grad_row[i];
            grad_sum += grad_normalized;
            grad_dot += grad_normalized * normalized;
        }
        grad_sum /= embed_dim;
        grad_dot /= embed_dim;
        for (int i = 0; i < embed_dim; i++)
        {
            real normalized = (in_row[i] - mean_val) * inv_std_val, grad_normalized = gain[i] * grad_row[i];
            grad_bias[i] += grad_row[i];
            grad_gain[i] += normalized * grad_row[i];
            grad_in_row[i] += (grad_normalized - grad_sum - normalized * grad_dot) * inv_std_val;
        }
    }
}
/* dW or dB may be NULL (frozen); dinp may be NULL. Everything accumulates (+=). */
void matmul_backward(real *grad_input, real *grad_weight, real *grad_bias, const real *grad_out, const real *input, const real *weight,
                     int num_rows, int in_dim, int out_dim)
{
#ifdef HAVE_BLAS
    if (grad_input)
        sgpt_gemm(CblasNoTrans, CblasNoTrans, num_rows, in_dim, out_dim,
                  (real)1.0, grad_out, out_dim, weight, in_dim, (real)1.0, grad_input, in_dim);
    if (grad_weight)
        sgpt_gemm(CblasTrans, CblasNoTrans, out_dim, in_dim, num_rows,
                  (real)1.0, grad_out, out_dim, input, in_dim, (real)1.0, grad_weight, in_dim);
    if (grad_bias)
    {
#pragma omp parallel for if ((size_t)num_rows * out_dim > 65536)
        for (int out_col = 0; out_col < out_dim; out_col++)
        {
            double total = 0.0;
            for (int row = 0; row < num_rows; row++)
                total += (double)grad_out[(size_t)row * out_dim + out_col];
            grad_bias[out_col] += (real)total;
        }
    }
#else
    if (grad_input)
    { /* dinp = dout . W; parallel over rows n (no write conflicts) */
#pragma omp parallel for
        for (int row = 0; row < num_rows; row++)
        {
            real *grad_in_row = grad_input + (size_t)row * in_dim;
            const real *grad_out_row = grad_out + (size_t)row * out_dim;
            /* SPEED: add ROWS_PER_PASS weight rows per pass, so grad_in_row is read and written a quarter as often */
            int out_col = 0;
            for (; out_col + ROWS_PER_PASS <= out_dim; out_col += ROWS_PER_PASS)
            {
                const real *weight_row_0 = weight + (size_t)out_col * in_dim, *weight_row_1 = weight_row_0 + in_dim;
                const real *weight_row_2 = weight_row_1 + in_dim, *weight_row_3 = weight_row_2 + in_dim;
                real grad_0 = grad_out_row[out_col], grad_1 = grad_out_row[out_col + 1], grad_2 = grad_out_row[out_col + 2], grad_3 = grad_out_row[out_col + 3];
#pragma omp simd
                for (int i = 0; i < in_dim; i++)
                    grad_in_row[i] += grad_0 * weight_row_0[i] + grad_1 * weight_row_1[i] + grad_2 * weight_row_2[i] + grad_3 * weight_row_3[i];
            }
            for (; out_col < out_dim; out_col++) /* the 1 to 3 outputs left over */
            {
                real grad = grad_out[(size_t)row * out_dim + out_col];
                const real *weight_row = weight + (size_t)out_col * in_dim;
                for (int i = 0; i < in_dim; i++)
                    grad_in_row[i] += grad * weight_row[i];
            }
        }
    }
    if (grad_weight || grad_bias)
    { /* dW = dout^T . inp, dB = column sums of dout;
       * parallel over output units j so each thread owns row j of dW */
#pragma omp parallel for
        for (int out_col = 0; out_col < out_dim; out_col++)
        {
            real *grad_weight_row = grad_weight ? grad_weight + (size_t)out_col * in_dim : NULL, bias_sum = 0;
            /* SPEED: same idea for the weight gradient, four input rows per pass */
            int row = 0;
            for (; grad_weight_row && row + ROWS_PER_PASS <= num_rows; row += ROWS_PER_PASS)
            {
                real grad_0 = grad_out[(size_t)row * out_dim + out_col], grad_1 = grad_out[(size_t)(row + 1) * out_dim + out_col];
                real grad_2 = grad_out[(size_t)(row + 2) * out_dim + out_col], grad_3 = grad_out[(size_t)(row + 3) * out_dim + out_col];
                const real *input_row_0 = input + (size_t)row * in_dim, *input_row_1 = input_row_0 + in_dim;
                const real *input_row_2 = input_row_1 + in_dim, *input_row_3 = input_row_2 + in_dim;
                bias_sum += grad_0 + grad_1 + grad_2 + grad_3;
#pragma omp simd
                for (int i = 0; i < in_dim; i++)
                    grad_weight_row[i] += grad_0 * input_row_0[i] + grad_1 * input_row_1[i] + grad_2 * input_row_2[i] + grad_3 * input_row_3[i];
            }
            for (; row < num_rows; row++) /* left-over rows (all rows if only the bias is wanted) */
            {
                real grad = grad_out[(size_t)row * out_dim + out_col];
                bias_sum += grad;
                if (grad_weight_row)
                {
                    const real *in_row = input + (size_t)row * in_dim;
                    for (int i = 0; i < in_dim; i++)
                        grad_weight_row[i] += grad * in_row[i];
                }
            }
            if (grad_bias)
                grad_bias[out_col] += bias_sum;
        }
    }
#endif
}
/* Gradient w.r.t. the (already rotated) q, k and v, accumulated into grad_qkv (B,T,3C).
 * The caller undoes the rotation on dq, dk. Needs the saved qkv and att (softmax weights).
 * Parallel over (b,h) only: a key position receives gradient from many later queries, so
 * splitting over t would race on dk/dv; within one (b,h) the loop over t is serial. */
void attention_backward(real *grad_qkv, const real *grad_out, const real *qkv, const real *attn_probs, int batch_size, int seq_len, int embed_dim, int num_heads, Sparse sparse)
{
    int head_size = embed_dim / num_heads;
    real scale = 1 / sqrt((real)head_size);
#pragma omp parallel for collapse(2)
    for (int batch = 0; batch < batch_size; batch++)
        for (int head = 0; head < num_heads; head++)
        {
            real grad_probs[MAX_SEQ_LEN];
            int key_indices[MAX_SEQ_LEN];
            for (int position = 0; position < seq_len; position++)
            {
                int num_keys = sparse_keys(position, sparse.window, sparse.stride, sparse.sink_count, key_indices);
                const real *probs = attn_probs + (((size_t)batch * num_heads + head) * seq_len + position) * sparse.max_keys;
                const real *grad_row = grad_out + ((size_t)batch * seq_len + position) * embed_dim + head * head_size;
                const real *query = qkv + ((size_t)batch * seq_len + position) * 3 * embed_dim + head * head_size;
                real *grad_query = grad_qkv + ((size_t)batch * seq_len + position) * 3 * embed_dim + head * head_size;
                real weighted_sum = 0; /* sum_k a_k * da_k, the softmax-backward correction */
                for (int key_num = 0; key_num < num_keys; key_num++)
                {
                    const real *value = qkv + ((size_t)batch * seq_len + key_indices[key_num]) * 3 * embed_dim + 2 * embed_dim + head * head_size;
                    real *grad_value = grad_qkv + ((size_t)batch * seq_len + key_indices[key_num]) * 3 * embed_dim + 2 * embed_dim + head * head_size;
                    real sum = 0;
                    for (int i = 0; i < head_size; i++)
                    {
                        sum += grad_row[i] * value[i];
                        grad_value[i] += probs[key_num] * grad_row[i];
                    }
                    grad_probs[key_num] = sum;
                    weighted_sum += probs[key_num] * sum;
                }
                for (int key_num = 0; key_num < num_keys; key_num++)
                {
                    const real *key = qkv + ((size_t)batch * seq_len + key_indices[key_num]) * 3 * embed_dim + embed_dim + head * head_size;
                    real *grad_key = grad_qkv + ((size_t)batch * seq_len + key_indices[key_num]) * 3 * embed_dim + embed_dim + head * head_size;
                    real grad_score = probs[key_num] * (grad_probs[key_num] - weighted_sum) * scale; /* softmax backward, then scale */
                    for (int i = 0; i < head_size; i++)
                    {
                        grad_query[i] += grad_score * key[i];
                        grad_key[i] += grad_score * query[i];
                    }
                }
            }
        }
}
/* dinp += f'(inp) * dout elementwise; inp is the saved PRE-activation (mlp_hidden). */
void act_backward(real *grad_input, const real *input, const real *grad_out, int rows, int hidden_dim, const unsigned char *activation_ids)
{
#pragma omp parallel for
    for (int row = 0; row < rows; row++)
    {
        size_t offset = (size_t)row * hidden_dim;
        for (int unit = 0; unit < hidden_dim; unit++)
            grad_input[offset + unit] += act_d(activation_ids[unit], input[offset + unit]) * grad_out[offset + unit];
    }
}
