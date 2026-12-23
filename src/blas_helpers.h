#ifndef SGPT_BLAS_HELPERS_H
#define SGPT_BLAS_HELPERS_H

#include "sgpt.h"

#ifdef HAVE_BLAS
#include <cblas.h>

static inline void sgpt_gemm(CBLAS_TRANSPOSE transA, CBLAS_TRANSPOSE transB,
                             int m, int n, int k,
                             real alpha, const real *A, int lda,
                             const real *B, int ldb,
                             real beta, real *C, int ldc)
{
#ifdef USE_FLOAT32
    cblas_sgemm(CblasRowMajor, transA, transB, m, n, k,
                alpha, A, lda, B, ldb, beta, C, ldc);
#else
    cblas_dgemm(CblasRowMajor, transA, transB, m, n, k,
                alpha, A, lda, B, ldb, beta, C, ldc);
#endif
}

static inline void sgpt_gemv(CBLAS_TRANSPOSE transA, int m, int n,
                             real alpha, const real *A, int lda,
                             const real *x, int incx,
                             real beta, real *y, int incy)
{
#ifdef USE_FLOAT32
    cblas_sgemv(CblasRowMajor, transA, m, n, alpha, A, lda, x, incx, beta, y, incy);
#else
    cblas_dgemv(CblasRowMajor, transA, m, n, alpha, A, lda, x, incx, beta, y, incy);
#endif
}
#endif /* HAVE_BLAS */

#endif /* SGPT_BLAS_HELPERS_H */