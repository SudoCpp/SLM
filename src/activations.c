/*
 * activations.c - Per-unit activation functions (gelu, relu2, tanh, silu, linear, sigmoid) and derivatives.
 * (part of the stacked GPT program; shared declarations are in sgpt.h)
 *
 * The MLP of each block is  fc (C -> 4C),  activation,  proj (4C -> C). The nonlinearity between
 * the two matmuls is what lets the MLP compute anything beyond a linear map. Normally every
 * hidden unit uses GELU. In "mixed" mode (Model.mixed) hidden unit j uses activation j % NUM_ACTIVATIONS,
 * so the 4C units are split evenly among six different shapes. The per-unit id table is
 * Model.act[j], shared by all layers (act_forward / act_backward in the kernels files).
 * Why mix? Different shapes give the network different building blocks (gated/saturating
 * tanh and sigmoid, sparse and polynomial relu2, a pure linear pass-through that keeps a
 * path without nonlinearity, smooth gelu/silu) and make units specialise; the analysis
 * code (analyze.c) can then ablate units by type.
 *
 *   id name     f(x)                                          f'(x)
 *   0  gelu     0.5 x (1 + tanh(k (x + 0.044715 x^3)))        0.5(1+th) + 0.5 x (1-th^2) k (1 + 3*0.044715 x^2)
 *               with k = sqrt(2/pi) = 0.79788..., th = tanh(k (x + 0.044715 x^3))
 *               (the tanh approximation of x * Phi(x), Phi = normal CDF; product + chain rule)
 *   1  relu2    x > 0 ? x^2 : 0                               x > 0 ? 2x : 0
 *   2  tanh     tanh(x)                                       1 - tanh(x)^2
 *   3  silu     x * sigmoid(x)                                s (1 + x (1 - s)),  s = sigmoid(x)
 *   4  linear   x                                             1
 *   5  sigmoid  1 / (1 + e^-x)                                s (1 - s)
 *
 * The backward pass needs f'(x) at the PRE-activation input x, which is why the MLP saves
 * mlp_hidden (pre-activation) as well as mlp_activated (post-activation) in acts_memory.c.
 */
#include "sgpt.h"

/* ------------------------------------------------------------------ per-unit activation functions */
const char *ACT_NAMES[NUM_ACTIVATIONS] = { "gelu", "relu2", "tanh", "silu", "linear", "sigmoid" };

/* Apply activation number a to a scalar x. Unknown ids fall through to sigmoid (id 5). */
real act_f(int activation, real x)
{
    switch (activation)
    {
    case 0: return (real)0.5 * x * (1 + tanh((real)0.7978845608028654 * (x + (real)0.044715 * x * x * x)));
    case 1: return x > 0 ? x * x : 0;                                  /* squared ReLU */
    case 2: return tanh(x);
    case 3: return x / (1 + exp(-x));                                  /* SiLU / swish */
    case 4: return x;                                                  /* linear */
    default: return 1 / (1 + exp(-x));                                 /* sigmoid */
    }
}
/* Derivative of activation a at (pre-activation) x. The GELU derivative is the product rule on
 * 0.5 x (1 + th): 0.5(1+th) + 0.5 x d(th)/dx, with d(th)/dx = (1 - th^2) k (1 + 3*0.044715 x^2).
 * SiLU: d/dx [x s] = s + x s (1 - s) = s (1 + x (1 - s)). */
real act_d(int activation, real x)
{                                     /* derivative wrt x */
    switch (activation)
    {
    case 0:
    {
        real tanh_term = tanh((real)0.7978845608028654 * (x + (real)0.044715 * x * x * x));
        return (real)0.5 * (1 + tanh_term) + x * (real)0.5 * (1 - tanh_term * tanh_term) * (real)0.7978845608028654
               * (1 + 3 * (real)0.044715 * x * x);
    }
    case 1: return x > 0 ? 2 * x : 0;
    case 2:
    {
        real tanh_x = tanh(x); return 1 - tanh_x * tanh_x;
    }
    case 3:
    {
        real sigmoid_x = 1 / (1 + exp(-x)); return sigmoid_x * (1 + x * (1 - sigmoid_x));
    }
    case 4: return 1;
    default:
    {
        real sigmoid_x = 1 / (1 + exp(-x)); return sigmoid_x * (1 - sigmoid_x);
    }
    }
}
