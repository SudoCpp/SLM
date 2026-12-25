/*
 * rng.c - Random numbers (xorshift) and the FNV-1a hash.
 * (part of the stacked GPT program; shared declarations are in sgpt.h)
 *
 * We use our own tiny generator instead of rand() so that runs are reproducible on every
 * platform: the same seed gives the same weight init, the same batches, the same samples.
 * The whole generator state is one 64-bit global (rng_state); it must never be 0.
 * Consumers: weight init (rnd_normal), batch sampling (rnd32), text sampling, synthetic data.
 */
#include "sgpt.h"

/* ------------------------------------------------------------------ rng */
uint64_t rng_state = 1337;
/* --seed N: the same seed repeats a run exactly (on the same machine, build and thread count); another seed gives another
 * random start, other batches and other samples. The generator cannot start from 0, so 0 is replaced. */
void seed_random(unsigned long long seed) { rng_state = seed ? (uint64_t)seed : 0x9E3779B97F4A7C15ULL; }
/* xorshift64* : three xor-shifts scramble the state, then a multiplication improves the
 * low-quality low bits; we return the best (top) 32 bits. Period 2^64 - 1. */
uint32_t rnd32(void)
{
    rng_state ^= rng_state >> 12;
    rng_state ^= rng_state << 25;
    rng_state ^= rng_state >> 27;
    return (uint32_t)((rng_state * 0x2545F4914F6CDD1DULL) >> 32);
}
/* Uniform in (0,1), never exactly 0 or 1 (so log() below is safe): (r + 1) / (2^32 + 1). */
double rnd_uniform(void)
{
    return (rnd32() + 1.0) / 4294967297.0;
}
/* Standard normal N(0,1) by the Box-Muller transform: for u1,u2 uniform,
 *   z = sqrt(-2 ln u1) * cos(2 pi u2)
 * is normally distributed. (The sin partner is thrown away; speed does not matter here.) */
double rnd_normal(void)
{
    return sqrt(-2.0 * log(rnd_uniform())) * cos(2.0 * PI_ * rnd_uniform());
}

/* FNV-1a 64-bit hash of n bytes: h = (h xor byte) * prime, starting from a fixed offset basis.
 * Simple and good enough for hash tables of text chunks (see tokenizer.c). */
uint64_t fnv1a(const unsigned char *bytes, size_t length)
{
    uint64_t hash = 1469598103934665603ULL;
    for (size_t i = 0; i < length; i++)
    {
        hash ^= bytes[i];
        hash *= 1099511628211ULL;
    }
    return hash;
}
