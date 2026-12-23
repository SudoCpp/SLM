/*
 * kernels_backward.c - Backward kernels: the gradient of each forward kernel.
 * (part of the stacked GPT program; shared declarations are in sgpt.h)
 *
 * Backpropagation applies the chain rule layer by layer from the loss backwards: given
 * dout = dLoss/dout of a kernel, each kernel computes dLoss/dinp (to hand to the previous
 * kernel) and dLoss/dparams. All gradients ACCUMULATE with += (a tensor can be used twice,
 * e.g. the residual stream or the tied wte), so buffers must be zeroed before a backward pass.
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
void encoder_backward(real *dwte, const real *dout, const int *tok, int B, int T, int C)
{
    for (int b = 0; b < B; b++)
        for (int t = 0; t < T; t++)
        {
            const real *d = dout + ((size_t)b * T + t) * C;
            real *e = dwte + (size_t)tok[b * T + t] * C;
            for (int i = 0; i < C; i++)
                e[i] += d[i];
        }
}
/* Needs the saved inp, mean and rstd from the forward pass (xhat is recomputed, not stored). */
void layernorm_backward(real *dinp, real *dw, real *db, const real *dout, const real *inp,
                        const real *w, const real *mean, const real *rstd, int N, int C)
{
    for (int n = 0; n < N; n++)
    {
        const real *d = dout + (size_t)n * C, *x = inp + (size_t)n * C;
        real *di = dinp + (size_t)n * C;
        real m = mean[n], s = rstd[n], a = 0, b = 0;
        for (int i = 0; i < C; i++)
        {
            real nm = (x[i] - m) * s, dn = w[i] * d[i];
            a += dn;
            b += dn * nm;
        }
        a /= C;
        b /= C;
        for (int i = 0; i < C; i++)
        {
            real nm = (x[i] - m) * s, dn = w[i] * d[i];
            db[i] += d[i];
            dw[i] += nm * d[i];
            di[i] += (dn - a - nm * b) * s;
        }
    }
}
/* dW or dB may be NULL (frozen); dinp may be NULL. Everything accumulates (+=). */
void matmul_backward(real *dinp, real *dW, real *dB, const real *dout, const real *inp, const real *W,
                     int N, int Ci, int Co)
{
#ifdef HAVE_BLAS
    if (dinp)
        sgpt_gemm(CblasNoTrans, CblasNoTrans, N, Ci, Co,
                  (real)1.0, dout, Co, W, Ci, (real)1.0, dinp, Ci);
    if (dW)
        sgpt_gemm(CblasTrans, CblasNoTrans, Co, Ci, N,
                  (real)1.0, dout, Co, inp, Ci, (real)1.0, dW, Ci);
    if (dB)
    {
#pragma omp parallel for if ((size_t)N * Co > 65536)
        for (int j = 0; j < Co; j++)
        {
            double sum = 0.0;
            for (int n = 0; n < N; n++)
                sum += (double)dout[(size_t)n * Co + j];
            dB[j] += (real)sum;
        }
    }
#else
    if (dinp)
    { /* dinp = dout . W; parallel over rows n (no write conflicts) */
#pragma omp parallel for
        for (int n = 0; n < N; n++)
        {
            real *di = dinp + (size_t)n * Ci;
            for (int j = 0; j < Co; j++)
            {
                real g = dout[(size_t)n * Co + j];
                const real *w = W + (size_t)j * Ci;
                for (int i = 0; i < Ci; i++)
                    di[i] += g * w[i];
            }
        }
    }
    if (dW || dB)
    { /* dW = dout^T . inp, dB = column sums of dout;
       * parallel over output units j so each thread owns row j of dW */
#pragma omp parallel for
        for (int j = 0; j < Co; j++)
        {
            real *dw = dW ? dW + (size_t)j * Ci : NULL, db = 0;
            for (int n = 0; n < N; n++)
            {
                real g = dout[(size_t)n * Co + j];
                db += g;
                if (dw)
                {
                    const real *x = inp + (size_t)n * Ci;
                    for (int i = 0; i < Ci; i++)
                        dw[i] += g * x[i];
                }
            }
            if (dB)
                dB[j] += db;
        }
    }
#endif
}
/* Gradient w.r.t. the (already rotated) q, k and v, accumulated into dqkv (B,T,3C).
 * The caller undoes the rotation on dq, dk. Needs the saved qkv and att (softmax weights).
 * Parallel over (b,h) only: a key position receives gradient from many later queries, so
 * splitting over t would race on dk/dv; within one (b,h) the loop over t is serial. */
void attention_backward(real *dqkv, const real *dout, const real *qkv, const real *att, int B, int T, int C, int NH, Sparse sp)
{
    int hs = C / NH;
    real scale = 1 / sqrt((real)hs);
#pragma omp parallel for collapse(2)
    for (int b = 0; b < B; b++)
        for (int h = 0; h < NH; h++)
        {
            real datt[MAXT];
            int idx[MAXT];
            for (int t = 0; t < T; t++)
            {
                int n = sparse_keys(t, sp.win, sp.stride, sp.sink, idx);
                const real *a = att + (((size_t)b * NH + h) * T + t) * sp.km;
                const real *d = dout + ((size_t)b * T + t) * C + h * hs;
                const real *q = qkv + ((size_t)b * T + t) * 3 * C + h * hs;
                real *dq = dqkv + ((size_t)b * T + t) * 3 * C + h * hs;
                real dot = 0; /* sum_k a_k * da_k, the softmax-backward correction */
                for (int ci = 0; ci < n; ci++)
                {
                    const real *v = qkv + ((size_t)b * T + idx[ci]) * 3 * C + 2 * C + h * hs;
                    real *dv = dqkv + ((size_t)b * T + idx[ci]) * 3 * C + 2 * C + h * hs;
                    real s = 0;
                    for (int i = 0; i < hs; i++)
                    {
                        s += d[i] * v[i];
                        dv[i] += a[ci] * d[i];
                    }
                    datt[ci] = s;
                    dot += a[ci] * s;
                }
                for (int ci = 0; ci < n; ci++)
                {
                    const real *k = qkv + ((size_t)b * T + idx[ci]) * 3 * C + C + h * hs;
                    real *dk = dqkv + ((size_t)b * T + idx[ci]) * 3 * C + C + h * hs;
                    real g = a[ci] * (datt[ci] - dot) * scale; /* softmax backward, then scale */
                    for (int i = 0; i < hs; i++)
                    {
                        dq[i] += g * k[i];
                        dk[i] += g * q[i];
                    }
                }
            }
        }
}
/* dinp += f'(inp) * dout elementwise; inp is the saved PRE-activation (fch). */
void act_backward(real *dinp, const real *inp, const real *dout, int rows, int H, const unsigned char *act)
{
#pragma omp parallel for
    for (int r = 0; r < rows; r++)
    {
        size_t o = (size_t)r * H;
        for (int j = 0; j < H; j++)
            dinp[o + j] += act_d(act[j], inp[o + j]) * dout[o + j];
    }
}
