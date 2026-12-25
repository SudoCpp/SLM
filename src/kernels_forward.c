/*
 * kernels_forward.c - Forward kernels: embedding, RoPE, layernorm, matmul, attention, activation, residual.
 * (part of the stacked GPT program; shared declarations are in sgpt.h)
 *
 * Tensor conventions: activations are row-major (B,T,feature); "N" below means B*T rows of
 * C (or other) features. Weight matrices are stored W[out][in] (one row per output unit),
 * the PyTorch nn.Linear convention, so out = inp . W^T + bias.
 *
 * LAYERNORM. For one row x of C features:
 *     mean = (1/C) sum x_i,  var = (1/C) sum (x_i - mean)^2,  rstd = 1/sqrt(var + eps)
 *     xhat_i = (x_i - mean) * rstd            (zero mean, unit variance)
 *     out_i  = xhat_i * w_i + b_i             (learned per-channel scale and shift)
 * It keeps the residual stream's scale under control so each sub-layer sees well-conditioned
 * input. mean and rstd are saved for the backward pass.
 *
 * ROPE (rotary position embedding). Instead of adding a position vector to the input, the
 * q and k vectors of each head are ROTATED by a position-dependent angle. Dimensions are
 * grouped into pairs (x_i, x_{i+hs/2}) ("split-half" layout: first half paired with second
 * half, not neighbours). Pair i at position pos is rotated by angle
 *     theta = pos * base^(-2i/hs)             (base = ROPE_BASE = 10000)
 * i.e. a 2x2 rotation   [x_i ]   [ cos -sin ] [x_i ]
 *                       [x_i+h2] = [ sin  cos ] [x_i+h2]
 * Low i rotates fast (fine position), high i slowly (coarse position). The dot product of two
 * rotated vectors is  q_t . k_j = q^T R(t)^T R(j) k = q^T R(j - t) k  because rotations
 * compose by adding angles and R^T = R^-1. So the score depends on the two positions only
 * through their RELATIVE distance, and no absolute position embedding is needed. Only q and k
 * are rotated, not v. The cos/sin tables (Model.rcos, rope_sin, [T][hs/2]) are built in model.c.
 * Backward: R is orthogonal, so the gradient passes through it by multiplying with R^T = R(-theta),
 * i.e. the same routine with sgn = -1.
 *
 * ATTENTION forward is described in the block-architecture comment in sparse_attention.c; here it
 * is fused per (batch, position, head): scores -> softmax -> weighted sum of v, over the sparse key list.
 */
#include "sgpt.h"
#include "blas_helpers.h" /* optional CBLAS path, built only with -DHAVE_BLAS */

/* ------------------------------------------------------------------ kernels (forward) */
/* Token embedding lookup: out[b,t,:] = token_embedding[tok[b,t], :].  out is (B,T,C), token_embedding is (V,C). */
void encoder_forward(real *out, const int *tokens, const real *token_embedding, int batch_size, int seq_len, int embed_dim)
{
    for (int batch = 0; batch < batch_size; batch++)
        for (int position = 0; position < seq_len; position++)
        {
            real *dest = out + ((size_t)batch * seq_len + position) * embed_dim;
            const real *embedding_row = token_embedding + (size_t)tokens[batch * seq_len + position] * embed_dim;
            for (int i = 0; i < embed_dim; i++)
                dest[i] = embedding_row[i];
        }
}
/* Rotate one head vector (hs dims = hs/2 pairs, split-half layout) by the angle in cs/sn.
 * sgn = +1 rotates forward, -1 undoes it (used on gradients: the inverse of a rotation is its transpose). */
void rope_head(real *vec, int head_size, const real *cos_table, const real *sin_table, real direction)
{
    int half_head = head_size / 2;
    for (int i = 0; i < half_head; i++)
    {
        real first = vec[i], second = vec[i + half_head], cos_val = cos_table[i], sin_val = direction * sin_table[i];
        vec[i] = first * cos_val - second * sin_val;
        vec[i + half_head] = first * sin_val + second * cos_val;
    }
}
/* Rotate the q and k parts of every row of a (B,T,3C) qkv buffer, in place. */
void rope_rows(real *qkv, int batch_size, int seq_len, int embed_dim, int num_heads, const real *cos_table, const real *sin_table, real direction)
{
    int head_size = embed_dim / num_heads, half_head = head_size / 2;
#pragma omp parallel for collapse(2)
    for (int batch = 0; batch < batch_size; batch++)
        for (int position = 0; position < seq_len; position++)
        {
            real *row = qkv + ((size_t)batch * seq_len + position) * 3 * embed_dim;
            for (int head = 0; head < num_heads; head++)
            {
                rope_head(row + head * head_size, head_size, cos_table + (size_t)position * half_head, sin_table + (size_t)position * half_head, direction);
                rope_head(row + embed_dim + head * head_size, head_size, cos_table + (size_t)position * half_head, sin_table + (size_t)position * half_head, direction);
            }
        }
}
/* LayerNorm over the last axis of N rows of C. Saves mean[n] and rstd[n] for backward.
 * eps = 1e-5 avoids dividing by zero for constant rows. Rows are independent, hence parallel. */
void layernorm_forward(real *out, real *mean_out, real *inv_std_out, const real *input, const real *gain, const real *bias, int num_rows, int embed_dim)
{
#pragma omp parallel for
    for (int row = 0; row < num_rows; row++)
    {
        const real *in_row = input + (size_t)row * embed_dim;
        real mean_val = 0, sq_sum = 0;
        for (int i = 0; i < embed_dim; i++)
            mean_val += in_row[i];
        mean_val /= embed_dim;
        for (int i = 0; i < embed_dim; i++)
            sq_sum += (in_row[i] - mean_val) * (in_row[i] - mean_val);
        real inv_std = 1 / sqrt(sq_sum / embed_dim + (real)1e-5);
        real *out_row = out + (size_t)row * embed_dim;
        for (int i = 0; i < embed_dim; i++)
            out_row[i] = (in_row[i] - mean_val) * inv_std * gain[i] + bias[i];
        mean_out[row] = mean_val;
        inv_std_out[row] = inv_std;
    }
}
/* out[n,j] = sum_i inp[n,i] * W[j,i] + bias[j]      (W is stored (Cout, Cin))
 * inp (N,Ci), out (N,Co). bias may be NULL (the tied output head has none). Each output is a
 * dot product of an input row with a weight row, both contiguous in memory, so it vectorizes. */
void matmul_forward(real *out, const real *input, const real *weight, const real *bias, int num_rows, int in_dim, int out_dim)
{
#ifdef HAVE_BLAS
    sgpt_gemm(CblasNoTrans, CblasTrans, num_rows, out_dim, in_dim,
              (real)1.0, input, in_dim, weight, in_dim, (real)0.0, out, out_dim);
    if (bias)
    {
#pragma omp parallel for if ((size_t)num_rows * out_dim > 65536)
        for (int row = 0; row < num_rows; row++)
        {
            real *out_row = out + (size_t)row * out_dim;
            for (int out_col = 0; out_col < out_dim; out_col++)
                out_row[out_col] += bias[out_col];
        }
    }
#else
#pragma omp parallel for
    for (int row = 0; row < num_rows; row++)
    {
        const real *in_row = input + (size_t)row * in_dim;
        real *out_row = out + (size_t)row * out_dim;
        /* SPEED: compute ROWS_PER_PASS outputs at once. Each input value is then loaded once and used four times,
         * instead of the whole input row being read again for every output. The arithmetic is the same. */
        int out_col = 0;
        for (; out_col + ROWS_PER_PASS <= out_dim; out_col += ROWS_PER_PASS)
        {
            const real *weight_row_0 = weight + (size_t)out_col * in_dim, *weight_row_1 = weight_row_0 + in_dim;
            const real *weight_row_2 = weight_row_1 + in_dim, *weight_row_3 = weight_row_2 + in_dim;
            real sum_0 = 0, sum_1 = 0, sum_2 = 0, sum_3 = 0;
#pragma omp simd reduction(+ : sum_0, sum_1, sum_2, sum_3)
            for (int i = 0; i < in_dim; i++)
            {
                real input_value = in_row[i];
                sum_0 += input_value * weight_row_0[i];
                sum_1 += input_value * weight_row_1[i];
                sum_2 += input_value * weight_row_2[i];
                sum_3 += input_value * weight_row_3[i];
            }
            out_row[out_col] = sum_0 + (bias ? bias[out_col] : 0);
            out_row[out_col + 1] = sum_1 + (bias ? bias[out_col + 1] : 0);
            out_row[out_col + 2] = sum_2 + (bias ? bias[out_col + 2] : 0);
            out_row[out_col + 3] = sum_3 + (bias ? bias[out_col + 3] : 0);
        }
        for (; out_col < out_dim; out_col++) /* the 1 to 3 outputs left over */
        {
            const real *weight_row = weight + (size_t)out_col * in_dim;
            real sum = bias ? bias[out_col] : 0;
#pragma omp simd reduction(+ : sum)
            for (int i = 0; i < in_dim; i++)
                sum += in_row[i] * weight_row[i];
            out_row[out_col] = sum;
        }
    }
#endif
}
/* Sparse causal attention. qkv is (B,T,3C) AFTER RoPE on q and k; out is (B,T,C) (heads concatenated).
 * att holds, for every (b, head, t), the softmax weights of that query's
 * selected keys only: row length sp.km instead of T (n <= km entries are used). */
void attention_forward(real *out, real *attn_probs, const real *qkv, int batch_size, int seq_len, int embed_dim, int num_heads, Sparse sparse)
{
    int head_size = embed_dim / num_heads;
    real scale = 1 / sqrt((real)head_size);
#pragma omp parallel for collapse(3)
    for (int batch = 0; batch < batch_size; batch++)
        for (int position = 0; position < seq_len; position++)
            for (int head = 0; head < num_heads; head++)
            {
                int key_indices[MAX_SEQ_LEN];
                int num_keys = sparse_keys(position, sparse.window, sparse.stride, sparse.sink_count, key_indices);
                const real *query = qkv + ((size_t)batch * seq_len + position) * 3 * embed_dim + head * head_size;
                real *probs = attn_probs + (((size_t)batch * num_heads + head) * seq_len + position) * sparse.max_keys;
                real max_score = -1e30; /* running max, for a numerically stable softmax */
                for (int key_num = 0; key_num < num_keys; key_num++)
                {
                    const real *key = qkv + ((size_t)batch * seq_len + key_indices[key_num]) * 3 * embed_dim + embed_dim + head * head_size;
                    real score = 0;
                    for (int i = 0; i < head_size; i++)
                        score += query[i] * key[i];
                    probs[key_num] = score * scale;
                    if (probs[key_num] > max_score)
                        max_score = probs[key_num];
                }
                real total = 0; /* softmax(s) = exp(s - max) / sum exp(s - max) */
                for (int key_num = 0; key_num < num_keys; key_num++)
                {
                    probs[key_num] = exp(probs[key_num] - max_score);
                    total += probs[key_num];
                }
                for (int key_num = 0; key_num < num_keys; key_num++)
                    probs[key_num] /= total;
                real *out_vec = out + ((size_t)batch * seq_len + position) * embed_dim + head * head_size; /* y_t = sum_j w(t,j) v_j */
                for (int i = 0; i < head_size; i++)
                    out_vec[i] = 0;
                for (int key_num = 0; key_num < num_keys; key_num++)
                {
                    const real *value = qkv + ((size_t)batch * seq_len + key_indices[key_num]) * 3 * embed_dim + 2 * embed_dim + head * head_size;
                    for (int i = 0; i < head_size; i++)
                        out_vec[i] += probs[key_num] * value[i];
                }
            }
}
/* Apply the per-unit activations to a (rows,H) matrix; column j uses activation act[j]. */
void act_forward(real *out, const real *input, int rows, int hidden_dim, const unsigned char *activation_ids)
{
#pragma omp parallel for
    for (int row = 0; row < rows; row++)
    {
        const real *in_row = input + (size_t)row * hidden_dim;
        real *out_row = out + (size_t)row * hidden_dim;
        for (int unit = 0; unit < hidden_dim; unit++)
            out_row[unit] = act_f(activation_ids[unit], in_row[unit]);
    }
}
/* out = a + b over N elements: the residual (skip) connection. */
void residual_forward(real *out, const real *first, const real *second, size_t count)
{
    for (size_t i = 0; i < count; i++)
        out[i] = first[i] + second[i];
}
