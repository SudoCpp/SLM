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
 * are rotated, not v. The cos/sin tables (Model.rcos, rsin, [T][hs/2]) are built in model.c.
 * Backward: R is orthogonal, so the gradient passes through it by multiplying with R^T = R(-theta),
 * i.e. the same routine with sgn = -1.
 *
 * ATTENTION forward is described in the block-architecture comment in sparse_attention.c; here it
 * is fused per (batch, position, head): scores -> softmax -> weighted sum of v, over the sparse key list.
 */
#include "sgpt.h"
#include "blas_helpers.h" /* optional CBLAS path, built only with -DHAVE_BLAS */

/* ------------------------------------------------------------------ kernels (forward) */
/* Token embedding lookup: out[b,t,:] = wte[tok[b,t], :].  out is (B,T,C), wte is (V,C). */
void encoder_forward(real *out, const int *tok, const real *wte, int B, int T, int C)
{
    for (int b = 0; b < B; b++)
        for (int t = 0; t < T; t++)
        {
            real *o = out + ((size_t)b * T + t) * C;
            const real *e = wte + (size_t)tok[b * T + t] * C;
            for (int i = 0; i < C; i++)
                o[i] = e[i];
        }
}
/* Rotate one head vector (hs dims = hs/2 pairs, split-half layout) by the angle in cs/sn.
 * sgn = +1 rotates forward, -1 undoes it (used on gradients: the inverse of a rotation is its transpose). */
void rope_head(real *x, int hs, const real *cs, const real *sn, real sgn)
{
    int h2 = hs / 2;
    for (int i = 0; i < h2; i++)
    {
        real a = x[i], b = x[i + h2], c = cs[i], s = sgn * sn[i];
        x[i] = a * c - b * s;
        x[i + h2] = a * s + b * c;
    }
}
/* Rotate the q and k parts of every row of a (B,T,3C) qkv buffer, in place. */
void rope_rows(real *qkv, int B, int T, int C, int NH, const real *cs, const real *sn, real sgn)
{
    int hs = C / NH, h2 = hs / 2;
#pragma omp parallel for collapse(2)
    for (int b = 0; b < B; b++)
        for (int t = 0; t < T; t++)
        {
            real *row = qkv + ((size_t)b * T + t) * 3 * C;
            for (int h = 0; h < NH; h++)
            {
                rope_head(row + h * hs, hs, cs + (size_t)t * h2, sn + (size_t)t * h2, sgn);
                rope_head(row + C + h * hs, hs, cs + (size_t)t * h2, sn + (size_t)t * h2, sgn);
            }
        }
}
/* LayerNorm over the last axis of N rows of C. Saves mean[n] and rstd[n] for backward.
 * eps = 1e-5 avoids dividing by zero for constant rows. Rows are independent, hence parallel. */
void layernorm_forward(real *out, real *mean, real *rstd, const real *inp, const real *w, const real *b, int N, int C)
{
#pragma omp parallel for
    for (int n = 0; n < N; n++)
    {
        const real *x = inp + (size_t)n * C;
        real m = 0, v = 0;
        for (int i = 0; i < C; i++)
            m += x[i];
        m /= C;
        for (int i = 0; i < C; i++)
            v += (x[i] - m) * (x[i] - m);
        real s = 1 / sqrt(v / C + (real)1e-5);
        real *o = out + (size_t)n * C;
        for (int i = 0; i < C; i++)
            o[i] = (x[i] - m) * s * w[i] + b[i];
        mean[n] = m;
        rstd[n] = s;
    }
}
/* out[n,j] = sum_i inp[n,i] * W[j,i] + bias[j]      (W is stored (Cout, Cin))
 * inp (N,Ci), out (N,Co). bias may be NULL (the tied output head has none). Each output is a
 * dot product of an input row with a weight row, both contiguous in memory, so it vectorizes. */
void matmul_forward(real *out, const real *inp, const real *W, const real *bias, int N, int Ci, int Co)
{
#ifdef HAVE_BLAS
    sgpt_gemm(CblasNoTrans, CblasTrans, N, Co, Ci,
              (real)1.0, inp, Ci, W, Ci, (real)0.0, out, Co);
    if (bias)
    {
#pragma omp parallel for if ((size_t)N * Co > 65536)
        for (int n = 0; n < N; n++)
        {
            real *o = out + (size_t)n * Co;
            for (int j = 0; j < Co; j++)
                o[j] += bias[j];
        }
    }
#else
#pragma omp parallel for
    for (int n = 0; n < N; n++)
    {
        const real *x = inp + (size_t)n * Ci;
        real *o = out + (size_t)n * Co;
        for (int j = 0; j < Co; j++)
        {
            const real *w = W + (size_t)j * Ci;
            real s = bias ? bias[j] : 0;
#pragma omp simd reduction(+ : s)
            for (int i = 0; i < Ci; i++)
                s += x[i] * w[i];
            o[j] = s;
        }
    }
#endif
}
/* Sparse causal attention. qkv is (B,T,3C) AFTER RoPE on q and k; out is (B,T,C) (heads concatenated).
 * att holds, for every (b, head, t), the softmax weights of that query's
 * selected keys only: row length sp.km instead of T (n <= km entries are used). */
void attention_forward(real *out, real *att, const real *qkv, int B, int T, int C, int NH, Sparse sp)
{
    int hs = C / NH;
    real scale = 1 / sqrt((real)hs);
#pragma omp parallel for collapse(3)
    for (int b = 0; b < B; b++)
        for (int t = 0; t < T; t++)
            for (int h = 0; h < NH; h++)
            {
                int idx[MAXT];
                int n = sparse_keys(t, sp.win, sp.stride, sp.sink, idx);
                const real *q = qkv + ((size_t)b * T + t) * 3 * C + h * hs;
                real *a = att + (((size_t)b * NH + h) * T + t) * sp.km;
                real mx = -1e30; /* running max, for a numerically stable softmax */
                for (int ci = 0; ci < n; ci++)
                {
                    const real *k = qkv + ((size_t)b * T + idx[ci]) * 3 * C + C + h * hs;
                    real s = 0;
                    for (int i = 0; i < hs; i++)
                        s += q[i] * k[i];
                    a[ci] = s * scale;
                    if (a[ci] > mx)
                        mx = a[ci];
                }
                real sum = 0; /* softmax(s) = exp(s - max) / sum exp(s - max) */
                for (int ci = 0; ci < n; ci++)
                {
                    a[ci] = exp(a[ci] - mx);
                    sum += a[ci];
                }
                for (int ci = 0; ci < n; ci++)
                    a[ci] /= sum;
                real *o = out + ((size_t)b * T + t) * C + h * hs; /* y_t = sum_j w(t,j) v_j */
                for (int i = 0; i < hs; i++)
                    o[i] = 0;
                for (int ci = 0; ci < n; ci++)
                {
                    const real *v = qkv + ((size_t)b * T + idx[ci]) * 3 * C + 2 * C + h * hs;
                    for (int i = 0; i < hs; i++)
                        o[i] += a[ci] * v[i];
                }
            }
}
/* Apply the per-unit activations to a (rows,H) matrix; column j uses activation act[j]. */
void act_forward(real *out, const real *inp, int rows, int H, const unsigned char *act)
{
#pragma omp parallel for
    for (int r = 0; r < rows; r++)
    {
        const real *x = inp + (size_t)r * H;
        real *o = out + (size_t)r * H;
        for (int j = 0; j < H; j++)
            o[j] = act_f(act[j], x[j]);
    }
}
/* out = a + b over N elements: the residual (skip) connection. */
void residual_forward(real *out, const real *a, const real *b, size_t N)
{
    for (size_t i = 0; i < N; i++)
        out[i] = a[i] + b[i];
}
