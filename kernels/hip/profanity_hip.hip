#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstring>

// ============================================================================
// Wire layouts matching miner-backend (crates/miner-backend/src/profanity.rs & wire.rs)
// ============================================================================

struct MpNumber {
    uint32_t d[8];
};

struct MpPoint {
    MpNumber x;
    MpNumber y;
};

struct ProfResult {
    uint32_t found;
    uint32_t foundId;
    uint8_t foundHash[20];
};

struct Mode {
    uint32_t function;
    uint8_t data1[20];
    uint8_t data2[20];
};

struct Pattern {
    uint8_t mask[20];
    uint8_t want[20];
};

struct ProfInitParams {
    uint64_t seed[4];
    uint64_t seedX[4];
    uint64_t seedY[4];
};

static constexpr uint32_t kBenchmark    = 0;
static constexpr uint32_t kZeroBytes    = 1;
static constexpr uint32_t kMatching     = 2;
static constexpr uint32_t kLeading      = 3;
static constexpr uint32_t kRange        = 4;
static constexpr uint32_t kMirror       = 5;
static constexpr uint32_t kDoubles      = 6;
static constexpr uint32_t kLeadingRange = 7;

static constexpr uint32_t SYM_BITS      = 3u;
static constexpr uint32_t STEP_BITS     = 11u;
static constexpr uint32_t PACKED_SHIFT  = SYM_BITS + STEP_BITS; // 14 bits: gid gets 18 bits (up to 262143)
static constexpr int      MAX_HALF_W    = 1022;

// ============================================================================
// RDNA 4 (gfx1201) Native 32-bit Limb secp256k1 Field Arithmetic
// p = 2^256 - (2^32 + 977)
// ============================================================================

struct Fe32 {
    uint32_t d[8];
};

struct FePoint32 {
    Fe32 x;
    Fe32 y;
};

struct u64x {
    uint32_t lo;
    uint32_t hi;
};

__device__ __forceinline__ Fe32 fe32_from_mp(const MpNumber& m) {
    Fe32 r;
    #pragma unroll
    for (int i = 0; i < 8; ++i) r.d[i] = m.d[i];
    return r;
}

__device__ __forceinline__ Fe32 fe32_from_u64x4(const uint64_t w[4]) {
    Fe32 r;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        r.d[2 * i + 0] = (uint32_t)w[i];
        r.d[2 * i + 1] = (uint32_t)(w[i] >> 32);
    }
    return r;
}

__device__ __forceinline__ Fe32 load_fe32_vec(const uint4* __restrict__ buf, uint32_t slot, uint32_t gid, uint32_t stride) {
    uint4 lo = buf[(slot * 2u + 0u) * stride + gid];
    uint4 hi = buf[(slot * 2u + 1u) * stride + gid];
    return Fe32{{lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w}};
}

__device__ __forceinline__ void store_fe32_vec(uint4* __restrict__ buf, uint32_t slot, uint32_t gid, uint32_t stride, const Fe32& v) {
    buf[(slot * 2u + 0u) * stride + gid] = make_uint4(v.d[0], v.d[1], v.d[2], v.d[3]);
    buf[(slot * 2u + 1u) * stride + gid] = make_uint4(v.d[4], v.d[5], v.d[6], v.d[7]);
}

// 18-instruction native wave32 carry-chain modular addition
__device__ __forceinline__ Fe32 fe32_add(Fe32 a, const Fe32& b) {
    uint32_t k0, k1, co;
    asm(
        "v_add_co_u32 %0, %8, %0, %11\n\t"
        "v_add_co_ci_u32 %1, %8, %1, %12, %8\n\t"
        "v_add_co_ci_u32 %2, %8, %2, %13, %8\n\t"
        "v_add_co_ci_u32 %3, %8, %3, %14, %8\n\t"
        "v_add_co_ci_u32 %4, %8, %4, %15, %8\n\t"
        "v_add_co_ci_u32 %5, %8, %5, %16, %8\n\t"
        "v_add_co_ci_u32 %6, %8, %6, %17, %8\n\t"
        "v_add_co_ci_u32 %7, %8, %7, %18, %8\n\t"
        "v_cndmask_b32_e64 %9, 0, %19, %8\n\t"
        "v_cndmask_b32_e64 %10, 0, 1, %8\n\t"
        "v_add_co_u32 %0, %8, %0, %9\n\t"
        "v_add_co_ci_u32 %1, %8, %1, %10, %8\n\t"
        "v_add_co_ci_u32 %2, %8, %2, 0, %8\n\t"
        "v_add_co_ci_u32 %3, %8, %3, 0, %8\n\t"
        "v_add_co_ci_u32 %4, %8, %4, 0, %8\n\t"
        "v_add_co_ci_u32 %5, %8, %5, 0, %8\n\t"
        "v_add_co_ci_u32 %6, %8, %6, 0, %8\n\t"
        "v_add_co_ci_u32 %7, %8, %7, 0, %8\n\t"
        : "+v"(a.d[0]), "+v"(a.d[1]), "+v"(a.d[2]), "+v"(a.d[3]),
          "+v"(a.d[4]), "+v"(a.d[5]), "+v"(a.d[6]), "+v"(a.d[7]),
          "=&s"(co), "=&v"(k0), "=&v"(k1)
        : "v"(b.d[0]), "v"(b.d[1]), "v"(b.d[2]), "v"(b.d[3]),
          "v"(b.d[4]), "v"(b.d[5]), "v"(b.d[6]), "v"(b.d[7]),
          "v"(977u)
    );
    if (__builtin_expect(co != 0u, 0)) {
        asm(
            "v_cndmask_b32_e64 %8, 0, %11, %10\n\t"
            "v_cndmask_b32_e64 %9, 0, 1, %10\n\t"
            "v_add_co_u32 %0, %10, %0, %8\n\t"
            "v_add_co_ci_u32 %1, %10, %1, %9, %10\n\t"
            "v_add_co_ci_u32 %2, %10, %2, 0, %10\n\t"
            "v_add_co_ci_u32 %3, %10, %3, 0, %10\n\t"
            "v_add_co_ci_u32 %4, %10, %4, 0, %10\n\t"
            "v_add_co_ci_u32 %5, %10, %5, 0, %10\n\t"
            "v_add_co_ci_u32 %6, %10, %6, 0, %10\n\t"
            "v_add_co_ci_u32 %7, null, %7, 0, %10\n\t"
            : "+v"(a.d[0]), "+v"(a.d[1]), "+v"(a.d[2]), "+v"(a.d[3]),
              "+v"(a.d[4]), "+v"(a.d[5]), "+v"(a.d[6]), "+v"(a.d[7]),
              "=&v"(k0), "=&v"(k1), "+s"(co)
            : "v"(977u)
        );
    }
    return a;
}

// 18-instruction native wave32 borrow-chain modular subtraction
__device__ __forceinline__ Fe32 fe32_sub(Fe32 a, const Fe32& b) {
    uint32_t k0, k1, co;
    asm(
        "v_sub_co_u32 %0, %8, %0, %11\n\t"
        "v_sub_co_ci_u32 %1, %8, %1, %12, %8\n\t"
        "v_sub_co_ci_u32 %2, %8, %2, %13, %8\n\t"
        "v_sub_co_ci_u32 %3, %8, %3, %14, %8\n\t"
        "v_sub_co_ci_u32 %4, %8, %4, %15, %8\n\t"
        "v_sub_co_ci_u32 %5, %8, %5, %16, %8\n\t"
        "v_sub_co_ci_u32 %6, %8, %6, %17, %8\n\t"
        "v_sub_co_ci_u32 %7, %8, %7, %18, %8\n\t"
        "v_cndmask_b32_e64 %9, 0, %19, %8\n\t"
        "v_cndmask_b32_e64 %10, 0, 1, %8\n\t"
        "v_sub_co_u32 %0, %8, %0, %9\n\t"
        "v_sub_co_ci_u32 %1, %8, %1, %10, %8\n\t"
        "v_sub_co_ci_u32 %2, %8, %2, 0, %8\n\t"
        "v_sub_co_ci_u32 %3, %8, %3, 0, %8\n\t"
        "v_sub_co_ci_u32 %4, %8, %4, 0, %8\n\t"
        "v_sub_co_ci_u32 %5, %8, %5, 0, %8\n\t"
        "v_sub_co_ci_u32 %6, %8, %6, 0, %8\n\t"
        "v_sub_co_ci_u32 %7, %8, %7, 0, %8\n\t"
        : "+v"(a.d[0]), "+v"(a.d[1]), "+v"(a.d[2]), "+v"(a.d[3]),
          "+v"(a.d[4]), "+v"(a.d[5]), "+v"(a.d[6]), "+v"(a.d[7]),
          "=&s"(co), "=&v"(k0), "=&v"(k1)
        : "v"(b.d[0]), "v"(b.d[1]), "v"(b.d[2]), "v"(b.d[3]),
          "v"(b.d[4]), "v"(b.d[5]), "v"(b.d[6]), "v"(b.d[7]),
          "v"(977u)
    );
    if (__builtin_expect(co != 0u, 0)) {
        asm(
            "v_cndmask_b32_e64 %8, 0, %11, %10\n\t"
            "v_cndmask_b32_e64 %9, 0, 1, %10\n\t"
            "v_sub_co_u32 %0, %10, %0, %8\n\t"
            "v_sub_co_ci_u32 %1, %10, %1, %9, %10\n\t"
            "v_sub_co_ci_u32 %2, %10, %2, 0, %10\n\t"
            "v_sub_co_ci_u32 %3, %10, %3, 0, %10\n\t"
            "v_sub_co_ci_u32 %4, %10, %4, 0, %10\n\t"
            "v_sub_co_ci_u32 %5, %10, %5, 0, %10\n\t"
            "v_sub_co_ci_u32 %6, %10, %6, 0, %10\n\t"
            "v_sub_co_ci_u32 %7, null, %7, 0, %10\n\t"
            : "+v"(a.d[0]), "+v"(a.d[1]), "+v"(a.d[2]), "+v"(a.d[3]),
              "+v"(a.d[4]), "+v"(a.d[5]), "+v"(a.d[6]), "+v"(a.d[7]),
              "=&v"(k0), "=&v"(k1), "+s"(co)
            : "v"(977u)
        );
    }
    return a;
}

// 8-instruction modular negation p - y for canonical y in (0, p)
__device__ __forceinline__ Fe32 fe32_neg_canonical(const Fe32& y) {
    Fe32 r;
    uint32_t co;
    asm(
        "v_sub_co_u32 %0, %8, %9, %10\n\t"
        "v_sub_co_ci_u32 %1, %8, -2, %11, %8\n\t"
        "v_sub_co_ci_u32 %2, %8, -1, %12, %8\n\t"
        "v_sub_co_ci_u32 %3, %8, -1, %13, %8\n\t"
        "v_sub_co_ci_u32 %4, %8, -1, %14, %8\n\t"
        "v_sub_co_ci_u32 %5, %8, -1, %15, %8\n\t"
        "v_sub_co_ci_u32 %6, %8, -1, %16, %8\n\t"
        "v_sub_co_ci_u32 %7, null, -1, %17, %8\n\t"
        : "=&v"(r.d[0]), "=&v"(r.d[1]), "=&v"(r.d[2]), "=&v"(r.d[3]),
          "=&v"(r.d[4]), "=&v"(r.d[5]), "=&v"(r.d[6]), "=&v"(r.d[7]),
          "=&s"(co)
        : "v"(0xFFFFFC2Fu),
          "v"(y.d[0]), "v"(y.d[1]), "v"(y.d[2]), "v"(y.d[3]),
          "v"(y.d[4]), "v"(y.d[5]), "v"(y.d[6]), "v"(y.d[7])
    );
    return r;
}

// Canonicalize [0, 2^256 - 1] -> [0, p - 1] right before hashing
__device__ __forceinline__ Fe32 fe32_normalize(Fe32 a) {
    Fe32 t;
    uint32_t co;
    asm(
        "v_add_co_u32 %0, %8, %9, %17\n\t"
        "v_add_co_ci_u32 %1, %8, %10, 1, %8\n\t"
        "v_add_co_ci_u32 %2, %8, %11, 0, %8\n\t"
        "v_add_co_ci_u32 %3, %8, %12, 0, %8\n\t"
        "v_add_co_ci_u32 %4, %8, %13, 0, %8\n\t"
        "v_add_co_ci_u32 %5, %8, %14, 0, %8\n\t"
        "v_add_co_ci_u32 %6, %8, %15, 0, %8\n\t"
        "v_add_co_ci_u32 %7, %8, %16, 0, %8\n\t"
        : "=&v"(t.d[0]), "=&v"(t.d[1]), "=&v"(t.d[2]), "=&v"(t.d[3]),
          "=&v"(t.d[4]), "=&v"(t.d[5]), "=&v"(t.d[6]), "=&v"(t.d[7]),
          "=&s"(co)
        : "v"(a.d[0]), "v"(a.d[1]), "v"(a.d[2]), "v"(a.d[3]),
          "v"(a.d[4]), "v"(a.d[5]), "v"(a.d[6]), "v"(a.d[7]),
          "v"(977u)
    );
    if (__builtin_expect(co != 0u, 0)) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            asm("v_cndmask_b32_e64 %0, %0, %1, %2" : "+v"(a.d[i]) : "v"(t.d[i]), "s"(co));
        }
    }
    return a;
}

// Fast hybrid 32-bit reduction mod 2^256 - (2^32 + 977)
__device__ __forceinline__ Fe32 fe32_reduce(const uint32_t p[16]) {
    uint32_t t[9];
    uint64_t carry = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        uint64_t v = (uint64_t)p[8 + j] * 977ULL + carry;
        t[j] = (uint32_t)v;
        carry = v >> 32;
    }
    t[8] = (uint32_t)carry;

    uint32_t r[8];
    uint32_t c1, c2;
    asm("v_add_co_u32 %0, %8, %9, %17\n\t"
        "v_add_co_ci_u32 %1, %8, %10, %18, %8\n\t"
        "v_add_co_ci_u32 %2, %8, %11, %19, %8\n\t"
        "v_add_co_ci_u32 %3, %8, %12, %20, %8\n\t"
        "v_add_co_ci_u32 %4, %8, %13, %21, %8\n\t"
        "v_add_co_ci_u32 %5, %8, %14, %22, %8\n\t"
        "v_add_co_ci_u32 %6, %8, %15, %23, %8\n\t"
        "v_add_co_ci_u32 %7, %8, %16, %24, %8\n\t"
        : "=&v"(r[0]), "=&v"(r[1]), "=&v"(r[2]), "=&v"(r[3]),
          "=&v"(r[4]), "=&v"(r[5]), "=&v"(r[6]), "=&v"(r[7]),
          "=&s"(c1)
        : "v"(p[0]), "v"(p[1]), "v"(p[2]), "v"(p[3]), "v"(p[4]), "v"(p[5]), "v"(p[6]), "v"(p[7]),
          "v"(t[0]), "v"(t[1]), "v"(t[2]), "v"(t[3]), "v"(t[4]), "v"(t[5]), "v"(t[6]), "v"(t[7]));
    uint32_t hi = t[8];
    asm("v_add_co_ci_u32 %0, null, %0, 0, %1" : "+v"(hi) : "s"(c1));

    asm("v_add_co_u32 %0, %8, %0, %9\n\t"
        "v_add_co_ci_u32 %1, %8, %1, %10, %8\n\t"
        "v_add_co_ci_u32 %2, %8, %2, %11, %8\n\t"
        "v_add_co_ci_u32 %3, %8, %3, %12, %8\n\t"
        "v_add_co_ci_u32 %4, %8, %4, %13, %8\n\t"
        "v_add_co_ci_u32 %5, %8, %5, %14, %8\n\t"
        "v_add_co_ci_u32 %6, %8, %6, %15, %8\n\t"
        "v_add_co_ci_u32 %7, %8, %7, %16, %8\n\t"
        : "+v"(r[1]), "+v"(r[2]), "+v"(r[3]), "+v"(r[4]), "+v"(r[5]), "+v"(r[6]), "+v"(r[7]), "+v"(hi),
          "=&s"(c2)
        : "v"(p[8]), "v"(p[9]), "v"(p[10]), "v"(p[11]), "v"(p[12]), "v"(p[13]), "v"(p[14]), "v"(p[15]));
    uint32_t hi_hi = 0u;
    asm("v_cndmask_b32_e64 %0, 0, 1, %1" : "=v"(hi_hi) : "s"(c2));

    uint64_t f0 = (uint64_t)r[0] + (uint64_t)hi * 977ULL;
    r[0] = (uint32_t)f0;
    uint64_t f1 = (f0 >> 32) + (uint64_t)r[1] + (uint64_t)hi + (uint64_t)(hi_hi * 977u);
    r[1] = (uint32_t)f1;
    uint32_t cin = (uint32_t)(f1 >> 32) + hi_hi;

    uint32_t co;
    asm("v_add_co_u32 %0, %6, %0, %7\n\t"
        "v_add_co_ci_u32 %1, %6, %1, 0, %6\n\t"
        "v_add_co_ci_u32 %2, %6, %2, 0, %6\n\t"
        "v_add_co_ci_u32 %3, %6, %3, 0, %6\n\t"
        "v_add_co_ci_u32 %4, %6, %4, 0, %6\n\t"
        "v_add_co_ci_u32 %5, %6, %5, 0, %6\n\t"
        : "+v"(r[2]), "+v"(r[3]), "+v"(r[4]), "+v"(r[5]), "+v"(r[6]), "+v"(r[7]),
          "=&s"(co)
        : "v"(cin));
    if (__builtin_expect(co != 0u, 0)) {
        uint32_t k0, k1;
        asm("v_cndmask_b32_e64 %8, 0, %11, %10\n\t"
            "v_cndmask_b32_e64 %9, 0, 1, %10\n\t"
            "v_add_co_u32 %0, %10, %0, %8\n\t"
            "v_add_co_ci_u32 %1, %10, %1, %9, %10\n\t"
            "v_add_co_ci_u32 %2, %10, %2, 0, %10\n\t"
            "v_add_co_ci_u32 %3, %10, %3, 0, %10\n\t"
            "v_add_co_ci_u32 %4, %10, %4, 0, %10\n\t"
            "v_add_co_ci_u32 %5, %10, %5, 0, %10\n\t"
            "v_add_co_ci_u32 %6, %10, %6, 0, %10\n\t"
            "v_add_co_ci_u32 %7, null, %7, 0, %10\n\t"
            : "+v"(r[0]), "+v"(r[1]), "+v"(r[2]), "+v"(r[3]),
              "+v"(r[4]), "+v"(r[5]), "+v"(r[6]), "+v"(r[7]),
              "=&v"(k0), "=&v"(k1), "+s"(co)
            : "v"(977u));
    }
    return Fe32{{r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]}};
}

// Hybrid row-chain 32-bit multiply: eliminates double-add inside inner loop (~22% faster on gfx1201!)
__device__ __forceinline__ Fe32 fe32_mul(const Fe32& a, const Fe32& b) {
    uint32_t p[16];
    {
        uint64_t carry = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint64_t t = (uint64_t)a.d[0] * b.d[j] + carry;
            p[j] = (uint32_t)t;
            carry = t >> 32;
        }
        p[8] = (uint32_t)carry;
    }
    #pragma unroll
    for (int i = 1; i < 8; ++i) {
        uint32_t t[9];
        uint64_t carry = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint64_t v = (uint64_t)a.d[i] * b.d[j] + carry;
            t[j] = (uint32_t)v;
            carry = v >> 32;
        }
        t[8] = (uint32_t)carry;
        uint32_t c;
        asm("v_add_co_u32 %0, %9, %0, %10\n\t"
            "v_add_co_ci_u32 %1, %9, %1, %11, %9\n\t"
            "v_add_co_ci_u32 %2, %9, %2, %12, %9\n\t"
            "v_add_co_ci_u32 %3, %9, %3, %13, %9\n\t"
            "v_add_co_ci_u32 %4, %9, %4, %14, %9\n\t"
            "v_add_co_ci_u32 %5, %9, %5, %15, %9\n\t"
            "v_add_co_ci_u32 %6, %9, %6, %16, %9\n\t"
            "v_add_co_ci_u32 %7, %9, %7, %17, %9\n\t"
            "v_add_co_ci_u32 %8, null, 0, %18, %9\n\t"
            : "+v"(p[i+0]), "+v"(p[i+1]), "+v"(p[i+2]), "+v"(p[i+3]),
              "+v"(p[i+4]), "+v"(p[i+5]), "+v"(p[i+6]), "+v"(p[i+7]), "=&v"(p[i+8]),
              "=&s"(c)
            : "v"(t[0]), "v"(t[1]), "v"(t[2]), "v"(t[3]),
              "v"(t[4]), "v"(t[5]), "v"(t[6]), "v"(t[7]), "v"(t[8]));
    }
    return fe32_reduce(p);
}

// Multiply by secp256k1 GLV endomorphism beta (cube root of unity mod p)
__device__ __forceinline__ Fe32 fe32_mul_beta(const Fe32& a) {
    const Fe32 beta = {{
        0x719501eeu, 0xc1396c28u, 0x12f58995u, 0x9cf04975u,
        0xac3434e9u, 0x6e64479eu, 0x657c0710u, 0x7ae96a2bu
    }};
    return fe32_mul(a, beta);
}

// Symmetry-exploiting 36-multiply squaring (43.75% fewer MADs than fe32_mul!)
__device__ __forceinline__ Fe32 fe32_sqr(const Fe32& a) {
    uint32_t p[16];
    p[0] = 0;
    {
        uint64_t carry = 0;
        #pragma unroll
        for (int j = 1; j < 8; ++j) {
            uint64_t t = (uint64_t)a.d[0] * a.d[j] + carry;
            p[j] = (uint32_t)t;
            carry = t >> 32;
        }
        p[8] = (uint32_t)carry;
    }
    #pragma unroll
    for (int i = 1; i < 7; ++i) {
        uint64_t carry = 0;
        #pragma unroll
        for (int j = i + 1; j < 8; ++j) {
            uint64_t t = (uint64_t)a.d[i] * a.d[j] + (uint64_t)p[i + j] + carry;
            p[i + j] = (uint32_t)t;
            carry = t >> 32;
        }
        p[i + 8] = (uint32_t)carry;
    }
    p[15] = p[14] >> 31;
    #pragma unroll
    for (int k = 14; k >= 2; --k) p[k] = (p[k] << 1) | (p[k - 1] >> 31);
    p[1] <<= 1;

    uint64_t carry = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint64_t sq = (uint64_t)a.d[i] * a.d[i];
        uint64_t lo = (uint64_t)(uint32_t)sq + (uint64_t)p[2 * i] + carry;
        p[2 * i] = (uint32_t)lo;
        uint64_t hi = (sq >> 32) + (uint64_t)p[2 * i + 1] + (lo >> 32);
        p[2 * i + 1] = (uint32_t)hi;
        carry = hi >> 32;
    }
    return fe32_reduce(p);
}

__device__ __forceinline__ Fe32 fe32_sqr_n(Fe32 x, int n) {
    #pragma unroll 1
    for (int i = 0; i < n; ++i) x = fe32_sqr(x);
    return x;
}

// Keep fe32_inv noinline: called ONCE per 1024..6144 points, slashes I-cache & VGPR pressure!
__device__ __forceinline__ Fe32 fe32_inv(const Fe32& a) {
    Fe32 x2   = fe32_mul(fe32_sqr(a), a);
    Fe32 x3   = fe32_mul(fe32_sqr(x2), a);
    Fe32 x6   = fe32_mul(fe32_sqr_n(x3, 3), x3);
    Fe32 x9   = fe32_mul(fe32_sqr_n(x6, 3), x3);
    Fe32 x11  = fe32_mul(fe32_sqr_n(x9, 2), x2);
    Fe32 x22  = fe32_mul(fe32_sqr_n(x11, 11), x11);
    Fe32 x44  = fe32_mul(fe32_sqr_n(x22, 22), x22);
    Fe32 x88  = fe32_mul(fe32_sqr_n(x44, 44), x44);
    Fe32 x176 = fe32_mul(fe32_sqr_n(x88, 88), x88);
    Fe32 x220 = fe32_mul(fe32_sqr_n(x176, 44), x44);
    Fe32 x223 = fe32_mul(fe32_sqr_n(x220, 3), x3);
    Fe32 t = fe32_mul(fe32_sqr_n(x223, 23), x22);
    t = fe32_mul(fe32_sqr_n(t, 5), a);
    t = fe32_mul(fe32_sqr_n(t, 3), x2);
    t = fe32_mul(fe32_sqr_n(t, 2), a);
    return t;
}

__device__ void point_add_safe(FePoint32& r, const FePoint32& p, const FePoint32& o) {
    Fe32 pn_x = fe32_normalize(p.x), pn_y = fe32_normalize(p.y);
    Fe32 on_x = fe32_normalize(o.x), on_y = fe32_normalize(o.y);
    bool same_x = true;
    for (int i = 0; i < 8; ++i) if (pn_x.d[i] != on_x.d[i]) same_x = false;

    Fe32 lam;
    if (same_x) {
        Fe32 x2  = fe32_sqr(pn_x);
        Fe32 num = fe32_add(fe32_add(x2, x2), x2);
        Fe32 den = fe32_inv(fe32_add(pn_y, pn_y));
        lam = fe32_mul(num, den);
    } else {
        lam = fe32_mul(fe32_sub(on_y, pn_y), fe32_inv(fe32_sub(on_x, pn_x)));
    }
    Fe32 nx = fe32_sub(fe32_sub(fe32_sqr(lam), pn_x), on_x);
    Fe32 ny = fe32_sub(fe32_mul(lam, fe32_sub(pn_x, nx)), pn_y);
    r.x = fe32_normalize(nx);
    r.y = fe32_normalize(ny);
}

// Precomputed j*G table: slots 0..M-1 hold 1*G .. M*G; slot M holds (2*M + 1)*G
struct GenPoint32 {
    Fe32 x;
    Fe32 y;
};

__device__ __constant__ GenPoint32 kGenPts[MAX_HALF_W + 1];

// ============================================================================
// RDNA 4 32-bit Native Keccak-f[1600] (v_alignbit_b32 + v_xor3_b32 + R0/R22/R23 Pruning)
// ============================================================================

__device__ __constant__ uint64_t kRC64[24] = {
    0x0000000000000001ULL, 0x0000000000008082ULL, 0x800000000000808aULL,
    0x8000000080008000ULL, 0x000000000000808bULL, 0x0000000080000001ULL,
    0x8000000080008081ULL, 0x8000000000008009ULL, 0x000000000000008aULL,
    0x0000000000000088ULL, 0x0000000080008009ULL, 0x000000008000000aULL,
    0x000000008000808bULL, 0x800000000000008bULL, 0x8000000000008089ULL,
    0x8000000000008003ULL, 0x8000000000008002ULL, 0x8000000000000080ULL,
    0x000000000000800aULL, 0x800000008000000aULL, 0x8000000080008081ULL,
    0x8000000000008080ULL, 0x0000000080000001ULL, 0x8000000080008008ULL
};

__device__ __forceinline__ u64x x64(u64x a, u64x b) { return {a.lo ^ b.lo, a.hi ^ b.hi}; }
__device__ __forceinline__ u64x x64_5(u64x a, u64x b, u64x c, u64x d, u64x e) {
    return {a.lo ^ b.lo ^ c.lo ^ d.lo ^ e.lo, a.hi ^ b.hi ^ c.hi ^ d.hi ^ e.hi};
}

template<uint32_t R>
__device__ __forceinline__ u64x rotl_x(u64x v) {
    if constexpr (R == 0) return v;
    else if constexpr (R == 32) return {v.hi, v.lo};
    else if constexpr (R < 32) {
        return {
            __builtin_amdgcn_alignbit(v.lo, v.hi, 32 - R),
            __builtin_amdgcn_alignbit(v.hi, v.lo, 32 - R)
        };
    } else {
        constexpr uint32_t M = R - 32;
        return {
            __builtin_amdgcn_alignbit(v.hi, v.lo, 32 - M),
            __builtin_amdgcn_alignbit(v.lo, v.hi, 32 - M)
        };
    }
}

template<uint32_t R>
__device__ __forceinline__ uint32_t rotl_hi_only(u64x v) {
    if constexpr (R < 32) return __builtin_amdgcn_alignbit(v.hi, v.lo, 32 - R);
    else return __builtin_amdgcn_alignbit(v.lo, v.hi, 64 - R);
}

#define KECCAK_RND_CPP(r_lo, r_hi) do { \
    u64x c0 = x64_5(a00, a10, a20, a30, a40); \
    u64x c1 = x64_5(a01, a11, a21, a31, a41); \
    u64x c2 = x64_5(a02, a12, a22, a32, a42); \
    u64x c3 = x64_5(a03, a13, a23, a33, a43); \
    u64x c4 = x64_5(a04, a14, a24, a34, a44); \
    u64x d0 = x64(rotl_x<1>(c1), c4); \
    u64x d1 = x64(rotl_x<1>(c2), c0); \
    u64x d2 = x64(rotl_x<1>(c3), c1); \
    u64x d3 = x64(rotl_x<1>(c4), c2); \
    u64x d4 = x64(rotl_x<1>(c0), c3); \
    u64x b00 = x64(a00, d0); \
    u64x b01 = rotl_x<44>(x64(a11, d1)); \
    u64x b02 = rotl_x<43>(x64(a22, d2)); \
    u64x b03 = rotl_x<21>(x64(a33, d3)); \
    u64x b04 = rotl_x<14>(x64(a44, d4)); \
    u64x b10 = rotl_x<28>(x64(a03, d3)); \
    u64x b11 = rotl_x<20>(x64(a14, d4)); \
    u64x b12 = rotl_x<3>(x64(a20, d0)); \
    u64x b13 = rotl_x<45>(x64(a31, d1)); \
    u64x b14 = rotl_x<61>(x64(a42, d2)); \
    u64x b20 = rotl_x<1>(x64(a01, d1)); \
    u64x b21 = rotl_x<6>(x64(a12, d2)); \
    u64x b22 = rotl_x<25>(x64(a23, d3)); \
    u64x b23 = rotl_x<8>(x64(a34, d4)); \
    u64x b24 = rotl_x<18>(x64(a40, d0)); \
    u64x b30 = rotl_x<27>(x64(a04, d4)); \
    u64x b31 = rotl_x<36>(x64(a10, d0)); \
    u64x b32 = rotl_x<10>(x64(a21, d1)); \
    u64x b33 = rotl_x<15>(x64(a32, d2)); \
    u64x b34 = rotl_x<56>(x64(a43, d3)); \
    u64x b40 = rotl_x<62>(x64(a02, d2)); \
    u64x b41 = rotl_x<55>(x64(a13, d3)); \
    u64x b42 = rotl_x<39>(x64(a24, d4)); \
    u64x b43 = rotl_x<41>(x64(a30, d0)); \
    u64x b44 = rotl_x<2>(x64(a41, d1)); \
    a00 = { b00.lo ^ (b01.lo | b02.lo) ^ (r_lo), b00.hi ^ (b01.hi | b02.hi) ^ (r_hi) }; \
    a01 = { b01.lo ^ ((~b02.lo) | b03.lo), b01.hi ^ ((~b02.hi) | b03.hi) }; \
    a02 = { b02.lo ^ (b03.lo & b04.lo), b02.hi ^ (b03.hi & b04.hi) }; \
    a03 = { b03.lo ^ (b04.lo | b00.lo), b03.hi ^ (b04.hi | b00.hi) }; \
    a04 = { b04.lo ^ (b00.lo & b01.lo), b04.hi ^ (b00.hi & b01.hi) }; \
    a10 = { b10.lo ^ (b11.lo | b12.lo), b10.hi ^ (b11.hi | b12.hi) }; \
    a11 = { b11.lo ^ (b12.lo & b13.lo), b11.hi ^ (b12.hi & b13.hi) }; \
    a12 = { b12.lo ^ (b13.lo | (~b14.lo)), b12.hi ^ (b13.hi | (~b14.hi)) }; \
    a13 = { b13.lo ^ (b14.lo | b10.lo), b13.hi ^ (b14.hi | b10.hi) }; \
    a14 = { b14.lo ^ (b10.lo & b11.lo), b14.hi ^ (b10.hi & b11.hi) }; \
    a20 = { b20.lo ^ (b21.lo | b22.lo), b20.hi ^ (b21.hi | b22.hi) }; \
    a21 = { b21.lo ^ (b22.lo & b23.lo), b21.hi ^ (b22.hi & b23.hi) }; \
    a22 = { b22.lo ^ ((~b23.lo) & b24.lo), b22.hi ^ ((~b23.hi) & b24.hi) }; \
    a23 = { b23.lo ^ ~(b24.lo | b20.lo), b23.hi ^ ~(b24.hi | b20.hi) }; \
    a24 = { b24.lo ^ (b20.lo & b21.lo), b24.hi ^ (b20.hi & b21.hi) }; \
    a30 = { b30.lo ^ (b31.lo & b32.lo), b30.hi ^ (b31.hi & b32.hi) }; \
    a31 = { b31.lo ^ (b32.lo | b33.lo), b31.hi ^ (b32.hi | b33.hi) }; \
    a32 = { b32.lo ^ ((~b33.lo) | b34.lo), b32.hi ^ ((~b33.hi) | b34.hi) }; \
    a33 = { b33.lo ^ ~(b34.lo & b30.lo), b33.hi ^ ~(b34.hi & b30.hi) }; \
    a34 = { b34.lo ^ (b30.lo | b31.lo), b34.hi ^ (b30.hi | b31.hi) }; \
    a40 = { b40.lo ^ ((~b41.lo) & b42.lo), b40.hi ^ ((~b41.hi) & b42.hi) }; \
    a41 = { b41.lo ^ ~(b42.lo | b43.lo), b41.hi ^ ~(b42.hi | b43.hi) }; \
    a42 = { b42.lo ^ (b43.lo & b44.lo), b42.hi ^ (b43.hi & b44.hi) }; \
    a43 = { b43.lo ^ (b44.lo | b40.lo), b43.hi ^ (b44.hi | b40.hi) }; \
    a44 = { b44.lo ^ (b40.lo & b41.lo), b44.hi ^ (b40.hi & b41.hi) }; \
} while (0)

__device__ __forceinline__ void eval_keccak_pruned_leading(
    const Fe32& rawX,
    const Fe32& rawY,
    uint32_t packedId,
    uint32_t scoreMax,
    uint8_t wantNibble,
    ProfResult* __restrict__ results,
    uint32_t* __restrict__ foundFlags)
{
    Fe32 x = fe32_normalize(rawX);
    Fe32 y = fe32_normalize(rawY);

    u64x a00 = { __builtin_bswap32(x.d[7]), __builtin_bswap32(x.d[6]) };
    u64x a01 = { ~__builtin_bswap32(x.d[5]), ~__builtin_bswap32(x.d[4]) };
    u64x a02 = { ~__builtin_bswap32(x.d[3]), ~__builtin_bswap32(x.d[2]) };
    u64x a03 = { __builtin_bswap32(x.d[1]), __builtin_bswap32(x.d[0]) };
    u64x a04 = { __builtin_bswap32(y.d[7]), __builtin_bswap32(y.d[6]) };
    u64x a10 = { __builtin_bswap32(y.d[5]), __builtin_bswap32(y.d[4]) };
    u64x a11 = { __builtin_bswap32(y.d[3]), __builtin_bswap32(y.d[2]) };
    u64x a12 = { __builtin_bswap32(y.d[1]), __builtin_bswap32(y.d[0]) };

    // Specialized Round 0 (15 zero lanes + 2 constant lanes)
    u64x c0 = { ~(a00.lo ^ a10.lo), ~(a00.hi ^ a10.hi) };
    u64x c1 = { a01.lo ^ a11.lo, a01.hi ^ a11.hi ^ 0x80000000u };
    u64x c2 = x64(a02, a12);
    u64x c3 = { ~(a03.lo ^ 1u), ~a03.hi };
    u64x c4 = a04;

    u64x d0 = x64(rotl_x<1>(c1), c4);
    u64x d1 = x64(rotl_x<1>(c2), c0);
    u64x d2 = x64(rotl_x<1>(c3), c1);
    u64x d3 = x64(rotl_x<1>(c4), c2);
    u64x d4 = x64(rotl_x<1>(c0), c3);

    u64x b00 = x64(a00, d0);
    u64x b01 = rotl_x<44>(x64(a11, d1));
    u64x b02 = rotl_x<43>(u64x{~d2.lo, ~d2.hi});
    u64x b03 = rotl_x<21>(d3);
    u64x b04 = rotl_x<14>(d4);
    u64x b10 = rotl_x<28>(x64(a03, d3));
    u64x b11 = rotl_x<20>(d4);
    u64x b12 = rotl_x<3>(d0);
    u64x b13 = rotl_x<45>(u64x{d1.lo, d1.hi ^ 0x80000000u});
    u64x b14 = rotl_x<61>(d2);
    u64x b20 = rotl_x<1>(x64(a01, d1));
    u64x b21 = rotl_x<6>(x64(a12, d2));
    u64x b22 = rotl_x<25>(d3);
    u64x b23 = rotl_x<8>(d4);
    u64x b24 = rotl_x<18>(u64x{~d0.lo, ~d0.hi});
    u64x b30 = rotl_x<27>(x64(a04, d4));
    u64x b31 = rotl_x<36>(x64(a10, d0));
    u64x b32 = rotl_x<10>(d1);
    u64x b33 = rotl_x<15>(u64x{~d2.lo, ~d2.hi});
    u64x b34 = rotl_x<56>(d3);
    u64x b40 = rotl_x<62>(x64(a02, d2));
    u64x b41 = rotl_x<55>(u64x{~(d3.lo ^ 1u), ~d3.hi});
    u64x b42 = rotl_x<39>(d4);
    u64x b43 = rotl_x<41>(d0);
    u64x b44 = rotl_x<2>(d1);

    a00 = { b00.lo ^ (b01.lo | b02.lo) ^ 1u, b00.hi ^ (b01.hi | b02.hi) };
    a01 = { b01.lo ^ ((~b02.lo) | b03.lo), b01.hi ^ ((~b02.hi) | b03.hi) };
    a02 = { b02.lo ^ (b03.lo & b04.lo), b02.hi ^ (b03.hi & b04.hi) };
    a03 = { b03.lo ^ (b04.lo | b00.lo), b03.hi ^ (b04.hi | b00.hi) };
    a04 = { b04.lo ^ (b00.lo & b01.lo), b04.hi ^ (b00.hi & b01.hi) };
    u64x a13, a14, a20, a21, a22, a23, a24, a30, a31, a32, a33, a34, a40, a41, a42, a43, a44;
    a10 = { b10.lo ^ (b11.lo | b12.lo), b10.hi ^ (b11.hi | b12.hi) };
    a11 = { b11.lo ^ (b12.lo & b13.lo), b11.hi ^ (b12.hi & b13.hi) };
    a12 = { b12.lo ^ (b13.lo | (~b14.lo)), b12.hi ^ (b13.hi | (~b14.hi)) };
    a13 = { b13.lo ^ (b14.lo | b10.lo), b13.hi ^ (b14.hi | b10.hi) };
    a14 = { b14.lo ^ (b10.lo & b11.lo), b14.hi ^ (b10.hi & b11.hi) };
    a20 = { b20.lo ^ (b21.lo | b22.lo), b20.hi ^ (b21.hi | b22.hi) };
    a21 = { b21.lo ^ (b22.lo & b23.lo), b21.hi ^ (b22.hi & b23.hi) };
    a22 = { b22.lo ^ ((~b23.lo) & b24.lo), b22.hi ^ ((~b23.hi) & b24.hi) };
    a23 = { b23.lo ^ ~(b24.lo | b20.lo), b23.hi ^ ~(b24.hi | b20.hi) };
    a24 = { b24.lo ^ (b20.lo & b21.lo), b24.hi ^ (b20.hi & b21.hi) };
    a30 = { b30.lo ^ (b31.lo & b32.lo), b30.hi ^ (b31.hi & b32.hi) };
    a31 = { b31.lo ^ (b32.lo | b33.lo), b31.hi ^ (b32.hi | b33.hi) };
    a32 = { b32.lo ^ ((~b33.lo) | b34.lo), b32.hi ^ ((~b33.hi) | b34.hi) };
    a33 = { b33.lo ^ ~(b34.lo & b30.lo), b33.hi ^ ~(b34.hi & b30.hi) };
    a34 = { b34.lo ^ (b30.lo | b31.lo), b34.hi ^ (b30.hi | b31.hi) };
    a40 = { b40.lo ^ ((~b41.lo) & b42.lo), b40.hi ^ ((~b41.hi) & b42.hi) };
    a41 = { b41.lo ^ ~(b42.lo | b43.lo), b41.hi ^ ~(b42.hi | b43.hi) };
    a42 = { b42.lo ^ (b43.lo & b44.lo), b42.hi ^ (b43.hi & b44.hi) };
    a43 = { b43.lo ^ (b44.lo | b40.lo), b43.hi ^ (b44.hi | b40.hi) };
    a44 = { b44.lo ^ (b40.lo & b41.lo), b44.hi ^ (b40.hi & b41.hi) };

    #pragma unroll 3
    for (int r = 1; r < 22; ++r) {
        uint64_t rc = kRC64[r];
        KECCAK_RND_CPP((uint32_t)rc, (uint32_t)(rc >> 32));
    }

    // Round 22 pruned directly into Round 23 column parities c0..c4 + ONLY 3 lanes (a11, a22, a33)
    c0 = x64_5(a00, a10, a20, a30, a40);
    c1 = x64_5(a01, a11, a21, a31, a41);
    c2 = x64_5(a02, a12, a22, a32, a42);
    c3 = x64_5(a03, a13, a23, a33, a43);
    c4 = x64_5(a04, a14, a24, a34, a44);
    d0 = x64(rotl_x<1>(c1), c4);
    d1 = x64(rotl_x<1>(c2), c0);
    d2 = x64(rotl_x<1>(c3), c1);
    d3 = x64(rotl_x<1>(c4), c2);
    d4 = x64(rotl_x<1>(c0), c3);

    b00 = x64(a00, d0);
    b01 = rotl_x<44>(x64(a11, d1));
    b02 = rotl_x<43>(x64(a22, d2));
    b03 = rotl_x<21>(x64(a33, d3));
    b04 = rotl_x<14>(x64(a44, d4));
    b10 = rotl_x<28>(x64(a03, d3));
    b11 = rotl_x<20>(x64(a14, d4));
    b12 = rotl_x<3>(x64(a20, d0));
    b13 = rotl_x<45>(x64(a31, d1));
    b14 = rotl_x<61>(x64(a42, d2));
    b20 = rotl_x<1>(x64(a01, d1));
    b21 = rotl_x<6>(x64(a12, d2));
    b22 = rotl_x<25>(x64(a23, d3));
    b23 = rotl_x<8>(x64(a34, d4));
    b24 = rotl_x<18>(x64(a40, d0));
    b30 = rotl_x<27>(x64(a04, d4));
    b31 = rotl_x<36>(x64(a10, d0));
    b32 = rotl_x<10>(x64(a21, d1));
    b33 = rotl_x<15>(x64(a32, d2));
    b34 = rotl_x<56>(x64(a43, d3));
    b40 = rotl_x<62>(x64(a02, d2));
    b41 = rotl_x<55>(x64(a13, d3));
    b42 = rotl_x<39>(x64(a24, d4));
    b43 = rotl_x<41>(x64(a30, d0));
    b44 = rotl_x<2>(x64(a41, d1));

    u64x r22_a11 = { b11.lo ^ (b12.lo & b13.lo),    b11.hi ^ (b12.hi & b13.hi) };
    u64x r22_a22 = { b22.lo ^ ((~b23.lo) & b24.lo), b22.hi ^ ((~b23.hi) & b24.hi) };
    u64x r22_a33 = { b33.lo ^ ~(b34.lo & b30.lo),   b33.hi ^ ~(b34.hi & b30.hi) };

    u64x nl0 = x64_5({b01.lo | b02.lo, b01.hi | b02.hi},
                     {b11.lo | b12.lo, b11.hi | b12.hi},
                     {b21.lo | b22.lo, b21.hi | b22.hi},
                     {b31.lo & b32.lo, b31.hi & b32.hi},
                     {(~b41.lo) & b42.lo, (~b41.hi) & b42.hi});
    c0 = x64(x64_5(b00, b10, b20, b30, b40), {nl0.lo ^ 0x80000001u, nl0.hi});

    u64x nl1 = x64_5({(~b02.lo) | b03.lo, (~b02.hi) | b03.hi},
                     {b12.lo & b13.lo, b12.hi & b13.hi},
                     {b22.lo & b23.lo, b22.hi & b23.hi},
                     {b32.lo | b33.lo, b32.hi | b33.hi},
                     {~(b42.lo | b43.lo), ~(b42.hi | b43.hi)});
    c1 = x64(x64_5(b01, b11, b21, b31, b41), nl1);

    u64x nl2 = x64_5({b03.lo & b04.lo, b03.hi & b04.hi},
                     {b13.lo | (~b14.lo), b13.hi | (~b14.hi)},
                     {(~b23.lo) & b24.lo, (~b23.hi) & b24.hi},
                     {(~b33.lo) | b34.lo, (~b33.hi) | b34.hi},
                     {b43.lo & b44.lo, b43.hi & b44.hi});
    c2 = x64(x64_5(b02, b12, b22, b32, b42), nl2);

    u64x nl3 = x64_5({b04.lo | b00.lo, b04.hi | b00.hi},
                     {b14.lo | b10.lo, b14.hi | b10.hi},
                     {~(b24.lo | b20.lo), ~(b24.hi | b20.hi)},
                     {~(b34.lo & b30.lo), ~(b34.hi & b30.hi)},
                     {b44.lo | b40.lo, b44.hi | b40.hi});
    c3 = x64(x64_5(b03, b13, b23, b33, b43), nl3);

    u64x nl4 = x64_5({b00.lo & b01.lo, b00.hi & b01.hi},
                     {b10.lo & b11.lo, b10.hi & b11.hi},
                     {b20.lo & b21.lo, b20.hi & b21.hi},
                     {b30.lo | b31.lo, b30.hi | b31.hi},
                     {b40.lo & b41.lo, b40.hi & b41.hi});
    c4 = x64(x64_5(b04, b14, b24, b34, b44), nl4);

    d1 = x64(rotl_x<1>(c2), c0);
    d2 = x64(rotl_x<1>(c3), c1);
    d3 = x64(rotl_x<1>(c4), c2);

    uint32_t b01_hi = rotl_hi_only<44>(x64(r22_a11, d1));
    uint32_t b02_hi = rotl_hi_only<43>(x64(r22_a22, d2));
    uint32_t b03_hi = rotl_hi_only<21>(x64(r22_a33, d3));
    uint32_t hi32   = ~(b01_hi ^ ((~b02_hi) | b03_hi));

    uint32_t wantByte = ((uint32_t)wantNibble << 4) | (uint32_t)wantNibble;
    uint32_t want32   = wantByte * 0x01010101u;

    if (scoreMax >= 8u && hi32 != want32) return;
    if (scoreMax >= 2u && ((hi32 ^ want32) & 0xFFu) != 0u) return;

    u64x r22_a00 = { b00.lo ^ (b01.lo | b02.lo) ^ 0x80000001u, b00.hi ^ (b01.hi | b02.hi) };
    u64x r22_a44 = { b44.lo ^ (b40.lo & b41.lo), b44.hi ^ (b40.hi & b41.hi) };

    d0 = x64(rotl_x<1>(c1), c4);
    d4 = x64(rotl_x<1>(c0), c3);
    u64x r23_b00 = x64(r22_a00, d0);
    u64x r23_b02 = rotl_x<43>(x64(r22_a22, d2));
    u64x r23_b03 = rotl_x<21>(x64(r22_a33, d3));
    u64x r23_b04 = rotl_x<14>(x64(r22_a44, d4));

    uint32_t words[5] = {
        hi32,
        ~(r23_b02.lo ^ (r23_b03.lo & r23_b04.lo)),
        ~(r23_b02.hi ^ (r23_b03.hi & r23_b04.hi)),
          r23_b03.lo ^ (r23_b04.lo | r23_b00.lo),
          r23_b03.hi ^ (r23_b04.hi | r23_b00.hi)
    };
    uint8_t address[20];
    #pragma unroll
    for (int k = 0; k < 5; ++k) {
        address[4 * k + 0] = (uint8_t)(words[k] & 0xFFu);
        address[4 * k + 1] = (uint8_t)((words[k] >> 8) & 0xFFu);
        address[4 * k + 2] = (uint8_t)((words[k] >> 16) & 0xFFu);
        address[4 * k + 3] = (uint8_t)((words[k] >> 24) & 0xFFu);
    }

    int score = 0;
    for (int k = 0; k < 20; ++k) {
        if (((address[k] >> 4) & 0x0Fu) != wantNibble) break;
        ++score;
        if ((address[k] & 0x0Fu) != wantNibble) break;
        ++score;
    }
    if (score > 0 && (uint32_t)score > scoreMax) {
        if (atomicAdd(&foundFlags[score], 1u) == 0u) {
            results[score].foundId = packedId;
            for (int k = 0; k < 20; ++k) results[score].foundHash[k] = address[k];
            results[score].found = 1u;
        }
    }
}

static constexpr size_t RESULT_SLOTS = 257;
static constexpr size_t SCORE_SLOTS  = 41;

// Fast Keccak-256 sharing normalized x & bswapped a00..a03 across (x, +y) and (x, -y)
template <bool KeepAll = false>
__device__ __forceinline__ void eval_keccak_pruned_leading_pre(
    u64x a00, u64x a01, u64x a02, u64x a03,
    u64x a04, u64x a10, u64x a11, u64x a12,
    uint32_t packedId,
    uint32_t scoreMax,
    uint8_t wantNibble,
    ProfResult* __restrict__ results,
    uint32_t* __restrict__ foundFlags)
{
    u64x c0 = { ~(a00.lo ^ a10.lo), ~(a00.hi ^ a10.hi) };
    u64x c1 = { a01.lo ^ a11.lo, a01.hi ^ a11.hi ^ 0x80000000u };
    u64x c2 = x64(a02, a12);
    u64x c3 = { ~(a03.lo ^ 1u), ~a03.hi };
    u64x c4 = a04;

    u64x d0 = x64(rotl_x<1>(c1), c4);
    u64x d1 = x64(rotl_x<1>(c2), c0);
    u64x d2 = x64(rotl_x<1>(c3), c1);
    u64x d3 = x64(rotl_x<1>(c4), c2);
    u64x d4 = x64(rotl_x<1>(c0), c3);

    u64x b00 = x64(a00, d0);
    u64x b01 = rotl_x<44>(x64(a11, d1));
    u64x b02 = rotl_x<43>(u64x{~d2.lo, ~d2.hi});
    u64x b03 = rotl_x<21>(d3);
    u64x b04 = rotl_x<14>(d4);
    u64x b10 = rotl_x<28>(x64(a03, d3));
    u64x b11 = rotl_x<20>(d4);
    u64x b12 = rotl_x<3>(d0);
    u64x b13 = rotl_x<45>(u64x{d1.lo, d1.hi ^ 0x80000000u});
    u64x b14 = rotl_x<61>(d2);
    u64x b20 = rotl_x<1>(x64(a01, d1));
    u64x b21 = rotl_x<6>(x64(a12, d2));
    u64x b22 = rotl_x<25>(d3);
    u64x b23 = rotl_x<8>(d4);
    u64x b24 = rotl_x<18>(u64x{~d0.lo, ~d0.hi});
    u64x b30 = rotl_x<27>(x64(a04, d4));
    u64x b31 = rotl_x<36>(x64(a10, d0));
    u64x b32 = rotl_x<10>(d1);
    u64x b33 = rotl_x<15>(u64x{~d2.lo, ~d2.hi});
    u64x b34 = rotl_x<56>(d3);
    u64x b40 = rotl_x<62>(x64(a02, d2));
    u64x b41 = rotl_x<55>(u64x{~(d3.lo ^ 1u), ~d3.hi});
    u64x b42 = rotl_x<39>(d4);
    u64x b43 = rotl_x<41>(d0);
    u64x b44 = rotl_x<2>(d1);

    a00 = { b00.lo ^ (b01.lo | b02.lo) ^ 1u, b00.hi ^ (b01.hi | b02.hi) };
    a01 = { b01.lo ^ ((~b02.lo) | b03.lo), b01.hi ^ ((~b02.hi) | b03.hi) };
    a02 = { b02.lo ^ (b03.lo & b04.lo), b02.hi ^ (b03.hi & b04.hi) };
    a03 = { b03.lo ^ (b04.lo | b00.lo), b03.hi ^ (b04.hi | b00.hi) };
    a04 = { b04.lo ^ (b00.lo & b01.lo), b04.hi ^ (b00.hi & b01.hi) };
    u64x a13, a14, a20, a21, a22, a23, a24, a30, a31, a32, a33, a34, a40, a41, a42, a43, a44;
    a10 = { b10.lo ^ (b11.lo | b12.lo), b10.hi ^ (b11.hi | b12.hi) };
    a11 = { b11.lo ^ (b12.lo & b13.lo), b11.hi ^ (b12.hi & b13.hi) };
    a12 = { b12.lo ^ (b13.lo | (~b14.lo)), b12.hi ^ (b13.hi | (~b14.hi)) };
    a13 = { b13.lo ^ (b14.lo | b10.lo), b13.hi ^ (b14.hi | b10.hi) };
    a14 = { b14.lo ^ (b10.lo & b11.lo), b14.hi ^ (b10.hi & b11.hi) };
    a20 = { b20.lo ^ (b21.lo | b22.lo), b20.hi ^ (b21.hi | b22.hi) };
    a21 = { b21.lo ^ (b22.lo & b23.lo), b21.hi ^ (b22.hi & b23.hi) };
    a22 = { b22.lo ^ ((~b23.lo) & b24.lo), b22.hi ^ ((~b23.hi) & b24.hi) };
    a23 = { b23.lo ^ ~(b24.lo | b20.lo), b23.hi ^ ~(b24.hi | b20.hi) };
    a24 = { b24.lo ^ (b20.lo & b21.lo), b24.hi ^ (b20.hi & b21.hi) };
    a30 = { b30.lo ^ (b31.lo & b32.lo), b30.hi ^ (b31.hi & b32.hi) };
    a31 = { b31.lo ^ (b32.lo | b33.lo), b31.hi ^ (b32.hi | b33.hi) };
    a32 = { b32.lo ^ ((~b33.lo) | b34.lo), b32.hi ^ ((~b33.hi) | b34.hi) };
    a33 = { b33.lo ^ ~(b34.lo & b30.lo), b33.hi ^ ~(b34.hi & b30.hi) };
    a34 = { b34.lo ^ (b30.lo | b31.lo), b34.hi ^ (b30.hi | b31.hi) };
    a40 = { b40.lo ^ ((~b41.lo) & b42.lo), b40.hi ^ ((~b41.hi) & b42.hi) };
    a41 = { b41.lo ^ ~(b42.lo | b43.lo), b41.hi ^ ~(b42.hi | b43.hi) };
    a42 = { b42.lo ^ (b43.lo & b44.lo), b42.hi ^ (b43.hi & b44.hi) };
    a43 = { b43.lo ^ (b44.lo | b40.lo), b43.hi ^ (b44.hi | b40.hi) };
    a44 = { b44.lo ^ (b40.lo & b41.lo), b44.hi ^ (b40.hi & b41.hi) };

    #pragma unroll 3
    for (int r = 1; r < 22; ++r) {
        uint64_t rc = kRC64[r];
        KECCAK_RND_CPP((uint32_t)rc, (uint32_t)(rc >> 32));
    }

    c0 = x64_5(a00, a10, a20, a30, a40);
    c1 = x64_5(a01, a11, a21, a31, a41);
    c2 = x64_5(a02, a12, a22, a32, a42);
    c3 = x64_5(a03, a13, a23, a33, a43);
    c4 = x64_5(a04, a14, a24, a34, a44);
    d0 = x64(rotl_x<1>(c1), c4);
    d1 = x64(rotl_x<1>(c2), c0);
    d2 = x64(rotl_x<1>(c3), c1);
    d3 = x64(rotl_x<1>(c4), c2);
    d4 = x64(rotl_x<1>(c0), c3);

    b00 = x64(a00, d0);
    b01 = rotl_x<44>(x64(a11, d1));
    b02 = rotl_x<43>(x64(a22, d2));
    b03 = rotl_x<21>(x64(a33, d3));
    b04 = rotl_x<14>(x64(a44, d4));
    b10 = rotl_x<28>(x64(a03, d3));
    b11 = rotl_x<20>(x64(a14, d4));
    b12 = rotl_x<3>(x64(a20, d0));
    b13 = rotl_x<45>(x64(a31, d1));
    b14 = rotl_x<61>(x64(a42, d2));
    b20 = rotl_x<1>(x64(a01, d1));
    b21 = rotl_x<6>(x64(a12, d2));
    b22 = rotl_x<25>(x64(a23, d3));
    b23 = rotl_x<8>(x64(a34, d4));
    b24 = rotl_x<18>(x64(a40, d0));
    b30 = rotl_x<27>(x64(a04, d4));
    b31 = rotl_x<36>(x64(a10, d0));
    b32 = rotl_x<10>(x64(a21, d1));
    b33 = rotl_x<15>(x64(a32, d2));
    b34 = rotl_x<56>(x64(a43, d3));
    b40 = rotl_x<62>(x64(a02, d2));
    b41 = rotl_x<55>(x64(a13, d3));
    b42 = rotl_x<39>(x64(a24, d4));
    b43 = rotl_x<41>(x64(a30, d0));
    b44 = rotl_x<2>(x64(a41, d1));

    u64x r22_a11 = { b11.lo ^ (b12.lo & b13.lo),    b11.hi ^ (b12.hi & b13.hi) };
    u64x r22_a22 = { b22.lo ^ ((~b23.lo) & b24.lo), b22.hi ^ ((~b23.hi) & b24.hi) };
    u64x r22_a33 = { b33.lo ^ ~(b34.lo & b30.lo),   b33.hi ^ ~(b34.hi & b30.hi) };

    u64x nl0 = x64_5({b01.lo | b02.lo, b01.hi | b02.hi},
                     {b11.lo | b12.lo, b11.hi | b12.hi},
                     {b21.lo | b22.lo, b21.hi | b22.hi},
                     {b31.lo & b32.lo, b31.hi & b32.hi},
                     {(~b41.lo) & b42.lo, (~b41.hi) & b42.hi});
    c0 = x64(x64_5(b00, b10, b20, b30, b40), {nl0.lo ^ 0x80000001u, nl0.hi});

    u64x nl1 = x64_5({(~b02.lo) | b03.lo, (~b02.hi) | b03.hi},
                     {b12.lo & b13.lo, b12.hi & b13.hi},
                     {b22.lo & b23.lo, b22.hi & b23.hi},
                     {b32.lo | b33.lo, b32.hi | b33.hi},
                     {~(b42.lo | b43.lo), ~(b42.hi | b43.hi)});
    c1 = x64(x64_5(b01, b11, b21, b31, b41), nl1);

    u64x nl2 = x64_5({b03.lo & b04.lo, b03.hi & b04.hi},
                     {b13.lo | (~b14.lo), b13.hi | (~b14.hi)},
                     {(~b23.lo) & b24.lo, (~b23.hi) & b24.hi},
                     {(~b33.lo) | b34.lo, (~b33.hi) | b34.hi},
                     {b43.lo & b44.lo, b43.hi & b44.hi});
    c2 = x64(x64_5(b02, b12, b22, b32, b42), nl2);

    u64x nl3 = x64_5({b04.lo | b00.lo, b04.hi | b00.hi},
                     {b14.lo | b10.lo, b14.hi | b10.hi},
                     {~(b24.lo | b20.lo), ~(b24.hi | b20.hi)},
                     {~(b34.lo & b30.lo), ~(b34.hi & b30.hi)},
                     {b44.lo | b40.lo, b44.hi | b40.hi});
    c3 = x64(x64_5(b03, b13, b23, b33, b43), nl3);

    u64x nl4 = x64_5({b00.lo & b01.lo, b00.hi & b01.hi},
                     {b10.lo & b11.lo, b10.hi & b11.hi},
                     {b20.lo & b21.lo, b20.hi & b21.hi},
                     {b30.lo | b31.lo, b30.hi | b31.hi},
                     {b40.lo & b41.lo, b40.hi & b41.hi});
    c4 = x64(x64_5(b04, b14, b24, b34, b44), nl4);

    d1 = x64(rotl_x<1>(c2), c0);
    d2 = x64(rotl_x<1>(c3), c1);
    d3 = x64(rotl_x<1>(c4), c2);

    uint32_t b01_hi = rotl_hi_only<44>(x64(r22_a11, d1));
    uint32_t b02_hi = rotl_hi_only<43>(x64(r22_a22, d2));
    uint32_t b03_hi = rotl_hi_only<21>(x64(r22_a33, d3));
    uint32_t hi32   = ~(b01_hi ^ ((~b02_hi) | b03_hi));

    uint32_t wantByte = ((uint32_t)wantNibble << 4) | (uint32_t)wantNibble;
    uint32_t want32   = wantByte * 0x01010101u;

    if (scoreMax >= 8u && hi32 != want32) return;
    if (scoreMax >= 2u && ((hi32 ^ want32) & 0xFFu) != 0u) return;

    u64x r22_a00 = { b00.lo ^ (b01.lo | b02.lo) ^ 0x80000001u, b00.hi ^ (b01.hi | b02.hi) };
    u64x r22_a44 = { b44.lo ^ (b40.lo & b41.lo), b44.hi ^ (b40.hi & b41.hi) };

    d0 = x64(rotl_x<1>(c1), c4);
    d4 = x64(rotl_x<1>(c0), c3);
    u64x r23_b00 = x64(r22_a00, d0);
    u64x r23_b02 = rotl_x<43>(x64(r22_a22, d2));
    u64x r23_b03 = rotl_x<21>(x64(r22_a33, d3));
    u64x r23_b04 = rotl_x<14>(x64(r22_a44, d4));

    uint32_t words[5] = {
        hi32,
        ~(r23_b02.lo ^ (r23_b03.lo & r23_b04.lo)),
        ~(r23_b02.hi ^ (r23_b03.hi & r23_b04.hi)),
          r23_b03.lo ^ (r23_b04.lo | r23_b00.lo),
          r23_b03.hi ^ (r23_b04.hi | r23_b00.hi)
    };
    uint8_t address[20];
    #pragma unroll
    for (int k = 0; k < 5; ++k) {
        address[4 * k + 0] = (uint8_t)(words[k] & 0xFFu);
        address[4 * k + 1] = (uint8_t)((words[k] >> 8) & 0xFFu);
        address[4 * k + 2] = (uint8_t)((words[k] >> 16) & 0xFFu);
        address[4 * k + 3] = (uint8_t)((words[k] >> 24) & 0xFFu);
    }

    int score = 0;
    for (int k = 0; k < 20; ++k) {
        if (((address[k] >> 4) & 0x0Fu) != wantNibble) break;
        ++score;
        if ((address[k] & 0x0Fu) != wantNibble) break;
        ++score;
    }
    if (score > 0 && (uint32_t)score > scoreMax) {
        if constexpr (KeepAll) {
            uint32_t slot = atomicAdd(&foundFlags[0], 1u) + 1u;
            if (slot < RESULT_SLOTS) {
                results[slot].foundId = packedId;
                for (int k = 0; k < 20; ++k) results[slot].foundHash[k] = address[k];
                results[slot].found = (uint32_t)score;
            }
        } else {
            if (atomicAdd(&foundFlags[score], 1u) == 0u) {
                results[score].foundId = packedId;
                for (int k = 0; k < 20; ++k) results[score].foundHash[k] = address[k];
                results[score].found = 1u;
            }
        }
    }
}

template <bool KeepAll = false>
__device__ __forceinline__ void eval_point_6way(
    const Fe32& rawX,
    const Fe32& rawY,
    uint32_t basePacked,
    uint32_t scoreMax,
    uint8_t wantNibble,
    ProfResult* __restrict__ results,
    uint32_t* __restrict__ foundFlags)
{
    Fe32 ny = fe32_normalize(rawY);
    Fe32 x0 = fe32_normalize(rawX);
    Fe32 curX = x0;

    #pragma unroll 1
    for (int e = 0; e < 3; ++e) {
        if (e == 1) curX = fe32_normalize(fe32_mul_beta(x0));
        else if (e == 2) curX = fe32_neg_canonical(fe32_normalize(fe32_add(x0, curX)));

        u64x a00 = { __builtin_bswap32(curX.d[7]), __builtin_bswap32(curX.d[6]) };
        u64x a01 = { ~__builtin_bswap32(curX.d[5]), ~__builtin_bswap32(curX.d[4]) };
        u64x a02 = { ~__builtin_bswap32(curX.d[3]), ~__builtin_bswap32(curX.d[2]) };
        u64x a03 = { __builtin_bswap32(curX.d[1]), __builtin_bswap32(curX.d[0]) };

        #pragma unroll 1
        for (int s = 0; s < 2; ++s) {
            Fe32 y = (s == 0) ? ny : fe32_neg_canonical(ny);
            u64x a04 = { __builtin_bswap32(y.d[7]), __builtin_bswap32(y.d[6]) };
            u64x a10 = { __builtin_bswap32(y.d[5]), __builtin_bswap32(y.d[4]) };
            u64x a11 = { __builtin_bswap32(y.d[3]), __builtin_bswap32(y.d[2]) };
            u64x a12 = { __builtin_bswap32(y.d[1]), __builtin_bswap32(y.d[0]) };
            eval_keccak_pruned_leading_pre<KeepAll>(
                a00, a01, a02, a03, a04, a10, a11, a12,
                basePacked | (uint32_t)(e * 2 + s), scoreMax, wantNibble, results, foundFlags);
        }
    }
}

// General full-address Keccak-256 helper for --matching / --exact / --contract / etc.
__device__ __forceinline__ void keccakf_general_20bytes(u64x st[25], uint8_t address[20]) {
    st[16].hi ^= 0x80000000u;
    u64x a00 = st[0],  a01 = st[1],  a02 = st[2],  a03 = st[3],  a04 = st[4];
    u64x a10 = st[5],  a11 = st[6],  a12 = st[7],  a13 = st[8],  a14 = st[9];
    u64x a20 = st[10], a21 = st[11], a22 = st[12], a23 = st[13], a24 = st[14];
    u64x a30 = st[15], a31 = st[16], a32 = st[17], a33 = st[18], a34 = st[19];
    u64x a40 = st[20], a41 = st[21], a42 = st[22], a43 = st[23], a44 = st[24];

    // Convert into lane-complemented representation (lanes 1, 2, 8, 12, 17, 20)
    a01 = {~a01.lo, ~a01.hi};
    a02 = {~a02.lo, ~a02.hi};
    a13 = {~a13.lo, ~a13.hi};
    a22 = {~a22.lo, ~a22.hi};
    a32 = {~a32.lo, ~a32.hi};
    a40 = {~a40.lo, ~a40.hi};

    #pragma unroll 1
    for (int r = 0; r < 23; ++r) {
        uint64_t rc = kRC64[r];
        KECCAK_RND_CPP((uint32_t)rc, (uint32_t)(rc >> 32));
    }

    u64x c0 = x64_5(a00, a10, a20, a30, a40);
    u64x c1 = x64_5(a01, a11, a21, a31, a41);
    u64x c2 = x64_5(a02, a12, a22, a32, a42);
    u64x c3 = x64_5(a03, a13, a23, a33, a43);
    u64x c4 = x64_5(a04, a14, a24, a34, a44);
    u64x d0 = x64(rotl_x<1>(c1), c4);
    u64x d1 = x64(rotl_x<1>(c2), c0);
    u64x d2 = x64(rotl_x<1>(c3), c1);
    u64x d3 = x64(rotl_x<1>(c4), c2);
    u64x d4 = x64(rotl_x<1>(c0), c3);

    u64x b00 = x64(a00, d0);
    uint32_t b01_hi = rotl_hi_only<44>(x64(a11, d1));
    u64x b02 = rotl_x<43>(x64(a22, d2));
    u64x b03 = rotl_x<21>(x64(a33, d3));
    u64x b04 = rotl_x<14>(x64(a44, d4));

    uint32_t words[5] = {
        ~(b01_hi ^ ((~b02.hi) | b03.hi)),
        ~(b02.lo ^ (b03.lo & b04.lo)),
        ~(b02.hi ^ (b03.hi & b04.hi)),
          b03.lo ^ (b04.lo | b00.lo),
          b03.hi ^ (b04.hi | b00.hi)
    };
    #pragma unroll
    for (int k = 0; k < 5; ++k) {
        address[4 * k + 0] = (uint8_t)(words[k] & 0xFFu);
        address[4 * k + 1] = (uint8_t)((words[k] >> 8) & 0xFFu);
        address[4 * k + 2] = (uint8_t)((words[k] >> 16) & 0xFFu);
        address[4 * k + 3] = (uint8_t)((words[k] >> 24) & 0xFFu);
    }
}

__device__ __forceinline__ void point_to_address_general(
    const Fe32& rawX,
    const Fe32& rawY,
    uint32_t contract,
    uint8_t address[20])
{
    Fe32 x = fe32_normalize(rawX);
    Fe32 y = fe32_normalize(rawY);
    u64x st[25];
    st[0] = { __builtin_bswap32(x.d[7]), __builtin_bswap32(x.d[6]) };
    st[1] = { __builtin_bswap32(x.d[5]), __builtin_bswap32(x.d[4]) };
    st[2] = { __builtin_bswap32(x.d[3]), __builtin_bswap32(x.d[2]) };
    st[3] = { __builtin_bswap32(x.d[1]), __builtin_bswap32(x.d[0]) };
    st[4] = { __builtin_bswap32(y.d[7]), __builtin_bswap32(y.d[6]) };
    st[5] = { __builtin_bswap32(y.d[5]), __builtin_bswap32(y.d[4]) };
    st[6] = { __builtin_bswap32(y.d[3]), __builtin_bswap32(y.d[2]) };
    st[7] = { __builtin_bswap32(y.d[1]), __builtin_bswap32(y.d[0]) };
    st[8] = { 0x01u, 0u };
    #pragma unroll
    for (int i = 9; i < 25; ++i) st[i] = { 0u, 0u };

    keccakf_general_20bytes(st, address);

    if (contract != 0u) {
        uint8_t rlp[24];
        rlp[0] = 0xd6u;
        rlp[1] = 0x94u;
        #pragma unroll
        for (int i = 0; i < 20; ++i) rlp[2 + i] = address[i];
        rlp[22] = 0x80u;
        rlp[23] = 0x01u;

        u64x st2[25];
        #pragma unroll
        for (int w = 0; w < 3; ++w) {
            uint32_t lo = (uint32_t)rlp[8 * w + 0]
                        | ((uint32_t)rlp[8 * w + 1] << 8)
                        | ((uint32_t)rlp[8 * w + 2] << 16)
                        | ((uint32_t)rlp[8 * w + 3] << 24);
            uint32_t hi = (uint32_t)rlp[8 * w + 4]
                        | ((uint32_t)rlp[8 * w + 5] << 8)
                        | ((uint32_t)rlp[8 * w + 6] << 16)
                        | ((uint32_t)rlp[8 * w + 7] << 24);
            st2[w] = { lo, hi };
        }
        #pragma unroll
        for (int i = 3; i < 25; ++i) st2[i] = { 0u, 0u };
        keccakf_general_20bytes(st2, address);
    }
}

// ============================================================================
// Scoring & Pattern Matching
// ============================================================================

__device__ int score_address(const uint8_t* hash, const Mode& mode) {
    int score = 0;
    switch (mode.function) {
    case kBenchmark:
        return 0;
    case kZeroBytes:
        for (int i = 0; i < 20; ++i) score += (hash[i] == 0) ? 1 : 0;
        return score;
    case kMatching:
        for (int i = 0; i < 20; ++i) {
            if (mode.data1[i] > 0 && (hash[i] & mode.data1[i]) == mode.data2[i]) ++score;
        }
        return score;
    case kLeading:
        for (int i = 0; i < 20; ++i) {
            if (((hash[i] & 0xF0) >> 4) != mode.data1[0]) return score;
            ++score;
            if ((hash[i] & 0x0F) != mode.data1[0]) return score;
            ++score;
        }
        return score;
    case kRange:
        for (int i = 0; i < 20; ++i) {
            uint8_t hi = (hash[i] & 0xF0) >> 4;
            uint8_t lo = hash[i] & 0x0F;
            if (hi >= mode.data1[0] && hi <= mode.data2[0]) ++score;
            if (lo >= mode.data1[0] && lo <= mode.data2[0]) ++score;
        }
        return score;
    case kLeadingRange:
        for (int i = 0; i < 20; ++i) {
            uint8_t hi = (hash[i] & 0xF0) >> 4;
            uint8_t lo = hash[i] & 0x0F;
            if (!(hi >= mode.data1[0] && hi <= mode.data2[0])) return score;
            ++score;
            if (!(lo >= mode.data1[0] && lo <= mode.data2[0])) return score;
            ++score;
        }
        return score;
    case kMirror:
        for (int i = 0; i < 10; ++i) {
            uint8_t ll = (hash[9 - i] & 0xF0) >> 4;
            uint8_t lr = hash[9 - i] & 0x0F;
            uint8_t rl = (hash[10 + i] & 0xF0) >> 4;
            uint8_t rr = hash[10 + i] & 0x0F;
            if (lr != rl) return score;
            ++score;
            if (ll != rr) return score;
            ++score;
        }
        return score;
    case kDoubles:
        for (int i = 0; i < 20; ++i) {
            if ((((hash[i] >> 4) ^ hash[i]) & 0x0f) != 0) return score;
            ++score;
        }
        return score;
    default:
        return 0;
    }
}

__device__ __forceinline__ bool matches_pattern(const uint8_t* hash, const Pattern& pat) {
    for (int i = 0; i < 20; ++i) {
        if ((hash[i] & pat.mask[i]) != pat.want[i]) return false;
    }
    return true;
}

// ============================================================================
// Kernels: Table Init, Center Seed Init, Fused C ± j*G Leading & General
// ============================================================================

__global__ void profanity_build_gen_table_kernel(GenPoint32* out, uint32_t halfWidth) {
    FePoint32 g{
        Fe32{{0x16F81798u, 0x59F2815Bu, 0x2DCE28D9u, 0x029BFCDBu, 0xCE870B07u, 0x55A06295u, 0xF9DCBBACu, 0x79BE667Eu}},
        Fe32{{0xFB10D4B8u, 0x9C47D08Fu, 0xA6855419u, 0xFD17B448u, 0x0E1108A8u, 0x5DA4FBFCu, 0x26A3C465u, 0x483ADA77u}}
    };
    FePoint32 cur = g;
    for (uint32_t j = 1; j <= 2u * halfWidth + 1u; ++j) {
        if (j <= halfWidth) {
            out[j - 1u].x = cur.x;
            out[j - 1u].y = cur.y;
        }
        if (j == 2u * halfWidth + 1u) {
            out[halfWidth].x = cur.x;
            out[halfWidth].y = cur.y;
        }
        point_add_safe(cur, cur, g);
    }
}

__device__ void profanity_init_seed_lane(
    const MpPoint* __restrict__ precomp,
    FePoint32& p,
    bool& isFirst,
    uint32_t precompOffset,
    uint64_t seed)
{
    for (uint32_t i = 0; i < 8; ++i) {
        uint32_t byte = (uint32_t)((seed >> (i * 8)) & 0xFFu);
        if (byte) {
            MpPoint mp = precomp[precompOffset + i * 255 + byte - 1];
            FePoint32 o{fe32_from_mp(mp.x), fe32_from_mp(mp.y)};
            if (isFirst) {
                p = o;
                isFirst = false;
            } else {
                point_add_safe(p, p, o);
            }
        }
    }
}

__global__ void profanity_init_centers_kernel(
    const MpPoint* __restrict__ precomp,
    uint4* __restrict__ pCenter,
    ProfInitParams params,
    uint32_t numThreads)
{
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= numThreads) return;

    FePoint32 p{
        fe32_from_u64x4(params.seedX),
        fe32_from_u64x4(params.seedY)
    };
    FePoint32 pRandom{{{0,0,0,0,0,0,0,0}}, {{0,0,0,0,0,0,0,0}}};
    bool isFirst = true;

    profanity_init_seed_lane(precomp, pRandom, isFirst, 8 * 255 * 0, params.seed[0]);
    profanity_init_seed_lane(precomp, pRandom, isFirst, 8 * 255 * 1, params.seed[1]);
    profanity_init_seed_lane(precomp, pRandom, isFirst, 8 * 255 * 2, params.seed[2]);
    profanity_init_seed_lane(precomp, pRandom, isFirst, 8 * 255 * 3, params.seed[3] + (uint64_t)gid);

    if (!isFirst) {
        point_add_safe(p, p, pRandom);
    } else {
        p.x = fe32_normalize(p.x);
        p.y = fe32_normalize(p.y);
    }

    store_fe32_vec(pCenter, 0, gid, numThreads, p.x);
    store_fe32_vec(pCenter, 1, gid, numThreads, p.y);
}

// Fast-path fused C ± j*G kernel for EOA `--leading <0..f>` (~1.49 GH/s on RX 9070 XT)
template <bool KeepAll = false>
__global__ __launch_bounds__(128)
void profanity_dual_leading_kernel(
    uint4* __restrict__ pCenter,
    uint4* __restrict__ pPrefix,
    ProfResult* __restrict__ results,
    uint32_t* __restrict__ foundFlags,
    uint32_t scoreMax,
    uint8_t wantNibble,
    uint32_t halfWidth,
    uint32_t numThreads)
{
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= numThreads) return;

    Fe32 cx = load_fe32_vec(pCenter, 0, gid, numThreads);
    Fe32 cy = load_fe32_vec(pCenter, 1, gid, numThreads);

    // 1. Forward prefix product over M+1 denominators (1*G .. M*G and (2M+1)*G)
    Fe32 acc = fe32_sub(kGenPts[0].x, cx);
    store_fe32_vec(pPrefix, 0, gid, numThreads, acc);
    for (uint32_t s = 1; s < halfWidth; ++s) {
        Fe32 dx = fe32_sub(kGenPts[s].x, cx);
        acc = fe32_mul(acc, dx);
        store_fe32_vec(pPrefix, s, gid, numThreads, acc);
    }
    acc = fe32_mul(acc, fe32_sub(kGenPts[halfWidth].x, cx));

    // 2. Single Fermat inversion shared across 2*M candidates + center step
    acc = fe32_inv(acc);

    // 3. Unpack (2M+1)*G inverse and advance center point in VRAM for next round
    {
        Fe32 pref    = load_fe32_vec(pPrefix, halfWidth - 1u, gid, numThreads);
        Fe32 invStep = fe32_mul(acc, pref);
        acc          = fe32_mul(acc, fe32_sub(kGenPts[halfWidth].x, cx));

        Fe32 lam = fe32_mul(fe32_sub(kGenPts[halfWidth].y, cy), invStep);
        Fe32 nx  = fe32_sub(fe32_sub(fe32_sqr(lam), cx), kGenPts[halfWidth].x);
        Fe32 ny  = fe32_sub(fe32_mul(lam, fe32_sub(cx, nx)), cy);
        store_fe32_vec(pCenter, 0, gid, numThreads, nx);
        store_fe32_vec(pCenter, 1, gid, numThreads, ny);
    }

    // 4. Backward dual-step: each inverse produces BOTH C + j*G and C - j*G
    for (int s = (int)halfWidth - 1; s >= 0; --s) {
        Fe32 gx = kGenPts[s].x;
        Fe32 inv_j;
        if (s > 0) {
            Fe32 pref = load_fe32_vec(pPrefix, (uint32_t)(s - 1), gid, numThreads);
            inv_j = fe32_mul(acc, pref);
            acc   = fe32_mul(acc, fe32_sub(gx, cx));
        } else {
            inv_j = acc;
        }

        Fe32 sumX = fe32_add(cx, gx);
        uint32_t j = (uint32_t)s + 1u;
        #pragma unroll 1
        for (int sign = 0; sign < 2; ++sign) {
            Fe32 gy = kGenPts[s].y;
            if (sign != 0) gy = fe32_neg_canonical(gy);
            uint32_t stepIdx = (sign == 0) ? (halfWidth + j) : (halfWidth - j);
            Fe32 lam = fe32_mul(fe32_sub(gy, cy), inv_j);
            Fe32 px  = fe32_sub(fe32_sqr(lam), sumX);
            Fe32 py  = fe32_sub(fe32_mul(lam, fe32_sub(cx, px)), cy);
            eval_point_6way<KeepAll>(
                px, py, (gid << PACKED_SHIFT) | (stepIdx << SYM_BITS), scoreMax, wantNibble, results, foundFlags);
        }
    }
}

// General fused C ± j*G kernel for all scoring & exact-pattern modes (including --contract)
__global__ __launch_bounds__(128)
void profanity_dual_general_kernel(
    uint4* __restrict__ pCenter,
    uint4* __restrict__ pPrefix,
    ProfResult* __restrict__ results,
    uint32_t* __restrict__ foundFlags,
    Mode mode,
    const Pattern* __restrict__ patterns,
    uint32_t patternCount,
    uint32_t exactCapacity,
    uint32_t isExact,
    uint32_t keepAll,
    uint32_t scoreMax,
    uint32_t contract,
    uint32_t halfWidth,
    uint32_t numThreads)
{
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= numThreads) return;

    Fe32 cx = load_fe32_vec(pCenter, 0, gid, numThreads);
    Fe32 cy = load_fe32_vec(pCenter, 1, gid, numThreads);

    Fe32 acc = fe32_sub(kGenPts[0].x, cx);
    store_fe32_vec(pPrefix, 0, gid, numThreads, acc);
    for (uint32_t s = 1; s < halfWidth; ++s) {
        Fe32 dx = fe32_sub(kGenPts[s].x, cx);
        acc = fe32_mul(acc, dx);
        store_fe32_vec(pPrefix, s, gid, numThreads, acc);
    }
    acc = fe32_mul(acc, fe32_sub(kGenPts[halfWidth].x, cx));

    acc = fe32_inv(acc);

    {
        Fe32 pref    = load_fe32_vec(pPrefix, halfWidth - 1u, gid, numThreads);
        Fe32 invStep = fe32_mul(acc, pref);
        acc          = fe32_mul(acc, fe32_sub(kGenPts[halfWidth].x, cx));

        Fe32 lam = fe32_mul(fe32_sub(kGenPts[halfWidth].y, cy), invStep);
        Fe32 nx  = fe32_sub(fe32_sub(fe32_sqr(lam), cx), kGenPts[halfWidth].x);
        Fe32 ny  = fe32_sub(fe32_mul(lam, fe32_sub(cx, nx)), cy);
        store_fe32_vec(pCenter, 0, gid, numThreads, nx);
        store_fe32_vec(pCenter, 1, gid, numThreads, ny);
    }

    for (int s = (int)halfWidth - 1; s >= 0; --s) {
        Fe32 gx = kGenPts[s].x;
        Fe32 inv_j;
        if (s > 0) {
            Fe32 pref = load_fe32_vec(pPrefix, (uint32_t)(s - 1), gid, numThreads);
            inv_j = fe32_mul(acc, pref);
            acc   = fe32_mul(acc, fe32_sub(gx, cx));
        } else {
            inv_j = acc;
        }

        Fe32 sumX = fe32_add(cx, gx);
        uint32_t j = (uint32_t)s + 1u;
        #pragma unroll 1
        for (int sign = 0; sign < 2; ++sign) {
            Fe32 gy = kGenPts[s].y;
            if (sign != 0) gy = fe32_neg_canonical(gy);
            uint32_t stepIdx = (sign == 0) ? (halfWidth + j) : (halfWidth - j);
            uint32_t packedId = (gid << PACKED_SHIFT) | (stepIdx << SYM_BITS);

            Fe32 lam = fe32_mul(fe32_sub(gy, cy), inv_j);
            Fe32 px  = fe32_sub(fe32_sqr(lam), sumX);
            Fe32 py  = fe32_sub(fe32_mul(lam, fe32_sub(cx, px)), cy);

            uint8_t address[20];
            point_to_address_general(px, py, contract, address);

            if (isExact != 0u) {
                for (uint32_t p = 0; p < patternCount; ++p) {
                    if (!matches_pattern(address, patterns[p])) continue;
                    uint32_t slot = atomicAdd(&foundFlags[0], 1u) + 1u;
                    if (slot <= exactCapacity) {
                        results[slot].foundId = packedId;
                        for (int k = 0; k < 20; ++k) results[slot].foundHash[k] = address[k];
                        results[slot].found = p + 1u;
                    }
                    break;
                }
            } else if (keepAll != 0u) {
                int score = score_address(address, mode);
                if (score > 0 && (uint32_t)score > scoreMax) {
                    uint32_t slot = atomicAdd(&foundFlags[0], 1u) + 1u;
                    if (slot <= exactCapacity) {
                        results[slot].foundId = packedId;
                        for (int k = 0; k < 20; ++k) results[slot].foundHash[k] = address[k];
                        results[slot].found = (uint32_t)score;
                    }
                }
            } else {
                int score = score_address(address, mode);
                if (score > 0 && (uint32_t)score > scoreMax) {
                    if (atomicAdd(&foundFlags[score], 1u) == 0u) {
                        results[score].foundId = packedId;
                        for (int k = 0; k < 20; ++k) results[score].foundHash[k] = address[k];
                        results[score].found = 1u;
                    }
                }
            }
        }
    }
}

// ============================================================================
// C API for Rust FFI
// ============================================================================

static constexpr int    PIPELINE     = 2;

struct HipProfanityCtx {
    int deviceIdx;
    uint32_t halfWidth;   // M (1 .. 1024); each round evaluates 2*M candidates per thread
    uint32_t numThreads;  // N (1 .. 1048575)

    hipStream_t stream;
    hipEvent_t events[PIPELINE];

    MpPoint* dPrecomp;
    uint4*   dCenter;
    uint4*   dPrefix;

    ProfResult* dResults[PIPELINE];
    uint32_t*   dFlags[PIPELINE];
    ProfResult* hResults[PIPELINE];
    uint32_t*   hFlags[PIPELINE];

    Pattern* dPatterns;
    uint32_t patternsCap;
};

#define HIP_CHECK(expr) do { hipError_t _e = (expr); if (_e != hipSuccess) return (int)_e; } while (0)

extern "C" {

void hip_profanity_destroy(void* vctx);

int hip_get_device_count(int* out_count) {
    HIP_CHECK(hipGetDeviceCount(out_count));
    return 0;
}

int hip_get_device_info(int idx, char* name_buf, size_t name_len, int* cus, unsigned long long* vram) {
    hipDeviceProp_t prop;
    HIP_CHECK(hipGetDeviceProperties(&prop, idx));
    if (name_buf && name_len > 0) {
        snprintf(name_buf, name_len, "%s", prop.name);
    }
    if (cus) *cus = prop.multiProcessorCount;
    if (vram) *vram = (unsigned long long)prop.totalGlobalMem;
    return 0;
}

void* hip_profanity_create(
    int device_idx,
    uint32_t requested_half_width,
    uint32_t requested_threads,
    const void* precomp_ptr,
    size_t precomp_bytes,
    uint32_t* out_half_width,
    uint32_t* out_num_threads)
{
    if (hipSetDevice(device_idx) != hipSuccess) return nullptr;

    uint32_t M = requested_half_width;
    if (M == 0u) M = 512u;
    if (M > (uint32_t)MAX_HALF_W) M = (uint32_t)MAX_HALF_W;

    uint32_t N = requested_threads;
    if (N == 0u) N = 65536u;
    uint32_t maxThreads = (1u << (32u - PACKED_SHIFT)) - 1u;
    if (N > maxThreads) N = maxThreads;

    // Auto-adapt working set to currently available free VRAM (e.g., when sharing GPU with llama-server)
    size_t freeMem = 0, totalMem = 0;
    if (hipMemGetInfo(&freeMem, &totalMem) == hipSuccess && freeMem > 0) {
        size_t reserve = 96ULL * 1024ULL * 1024ULL;
        size_t avail = (freeMem > reserve) ? (freeMem - reserve) : (freeMem / 2);
        while ((size_t)N * (size_t)(M + 2u) * 32ULL > avail) {
            if (M > 256u) {
                M /= 2u;
            } else if (N > 32768u) {
                N = (N >= 65536u) ? (N / 2u) : 32768u;
            } else if (M > 64u) {
                M /= 2u;
            } else if (N > 1024u) {
                N /= 2u;
            } else {
                break;
            }
        }
    }

    HipProfanityCtx* ctx = new HipProfanityCtx();
    memset(ctx, 0, sizeof(*ctx));
    ctx->deviceIdx  = device_idx;
    ctx->halfWidth  = M;
    ctx->numThreads = N;

    if (hipStreamCreate(&ctx->stream) != hipSuccess) { hip_profanity_destroy(ctx); return nullptr; }
    for (int i = 0; i < PIPELINE; ++i) {
        if (hipEventCreateWithFlags(&ctx->events[i], hipEventDisableTiming) != hipSuccess) {
            hip_profanity_destroy(ctx); return nullptr;
        }
    }

    size_t centerBytes = (size_t)N * 4ULL * sizeof(uint4);           // 2 Fe32 per thread
    size_t prefixBytes = (size_t)N * (size_t)M * 2ULL * sizeof(uint4); // M Fe32 per thread
    if (hipMalloc(&ctx->dPrecomp, precomp_bytes) != hipSuccess ||
        hipMalloc(&ctx->dCenter, centerBytes) != hipSuccess ||
        hipMalloc(&ctx->dPrefix, prefixBytes) != hipSuccess) {
        hip_profanity_destroy(ctx);
        return nullptr;
    }

    if (hipMemcpy(ctx->dPrecomp, precomp_ptr, precomp_bytes, hipMemcpyHostToDevice) != hipSuccess) {
        hip_profanity_destroy(ctx);
        return nullptr;
    }

    // Build precomputed 1*G .. M*G and (2*M + 1)*G constant table on GPU
    GenPoint32* dTmpTable = nullptr;
    size_t tableBytes = (size_t)(M + 1u) * sizeof(GenPoint32);
    if (hipMalloc(&dTmpTable, tableBytes) != hipSuccess) {
        hip_profanity_destroy(ctx);
        return nullptr;
    }
    hipLaunchKernelGGL(profanity_build_gen_table_kernel, dim3(1), dim3(1), 0, ctx->stream, dTmpTable, M);
    if (hipStreamSynchronize(ctx->stream) != hipSuccess) {
        (void)hipFree(dTmpTable);
        hip_profanity_destroy(ctx);
        return nullptr;
    }
    GenPoint32* hTmpTable = new GenPoint32[M + 1u];
    if (hipMemcpy(hTmpTable, dTmpTable, tableBytes, hipMemcpyDeviceToHost) != hipSuccess ||
        hipMemcpyToSymbol(HIP_SYMBOL(kGenPts), hTmpTable, tableBytes, 0, hipMemcpyHostToDevice) != hipSuccess) {
        delete[] hTmpTable;
        (void)hipFree(dTmpTable);
        hip_profanity_destroy(ctx);
        return nullptr;
    }
    delete[] hTmpTable;
    (void)hipFree(dTmpTable);

    size_t resBytes  = RESULT_SLOTS * sizeof(ProfResult);
    size_t flagBytes = RESULT_SLOTS * sizeof(uint32_t);
    for (int i = 0; i < PIPELINE; ++i) {
        if (hipMalloc(&ctx->dResults[i], resBytes) != hipSuccess ||
            hipMalloc(&ctx->dFlags[i], flagBytes) != hipSuccess ||
            hipHostMalloc(&ctx->hResults[i], resBytes) != hipSuccess ||
            hipHostMalloc(&ctx->hFlags[i], flagBytes) != hipSuccess) {
            hip_profanity_destroy(ctx);
            return nullptr;
        }
        memset(ctx->hResults[i], 0, resBytes);
        memset(ctx->hFlags[i], 0, flagBytes);
    }

    if (out_half_width)  *out_half_width  = M;
    if (out_num_threads) *out_num_threads = N;
    return ctx;
}

int hip_profanity_init(
    void* vctx,
    const uint64_t seed[4],
    const uint64_t seed_x[4],
    const uint64_t seed_y[4],
    uint32_t block_size)
{
    HipProfanityCtx* ctx = (HipProfanityCtx*)vctx;
    HIP_CHECK(hipSetDevice(ctx->deviceIdx));

    ProfInitParams params{};
    for (int i = 0; i < 4; ++i) {
        params.seed[i]  = seed[i];
        params.seedX[i] = seed_x[i];
        params.seedY[i] = seed_y[i];
    }

    uint32_t bs   = (block_size == 0u || block_size > 128u) ? 128u : block_size;
    uint32_t grid = (ctx->numThreads + bs - 1u) / bs;
    hipLaunchKernelGGL(
        profanity_init_centers_kernel,
        dim3(grid), dim3(bs), 0, ctx->stream,
        ctx->dPrecomp, ctx->dCenter, params, ctx->numThreads);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipStreamSynchronize(ctx->stream));
    return 0;
}

int hip_profanity_upload_patterns(void* vctx, const void* patterns_ptr, uint32_t count) {
    HipProfanityCtx* ctx = (HipProfanityCtx*)vctx;
    HIP_CHECK(hipSetDevice(ctx->deviceIdx));
    if (count == 0u) return 0;
    if (count > ctx->patternsCap) {
        if (ctx->dPatterns) (void)hipFree(ctx->dPatterns);
        HIP_CHECK(hipMalloc(&ctx->dPatterns, (size_t)count * sizeof(Pattern)));
        ctx->patternsCap = count;
    }
    HIP_CHECK(hipMemcpy(ctx->dPatterns, patterns_ptr, (size_t)count * sizeof(Pattern), hipMemcpyHostToDevice));
    return 0;
}

int hip_profanity_launch_round(
    void* vctx,
    int slot,
    uint32_t score_max,
    uint32_t contract,
    const void* mode_ptr,
    uint32_t pattern_count,
    uint32_t exact_capacity,
    uint32_t is_exact,
    uint32_t keep_all,
    uint32_t block_size)
{
    HipProfanityCtx* ctx = (HipProfanityCtx*)vctx;
    HIP_CHECK(hipSetDevice(ctx->deviceIdx));

    size_t nSlots    = (is_exact || keep_all) ? RESULT_SLOTS : SCORE_SLOTS;
    size_t resBytes  = nSlots * sizeof(ProfResult);
    size_t flagBytes = nSlots * sizeof(uint32_t);
    HIP_CHECK(hipMemsetAsync(ctx->dResults[slot], 0, resBytes, ctx->stream));
    HIP_CHECK(hipMemsetAsync(ctx->dFlags[slot], 0, flagBytes, ctx->stream));

    uint32_t bs   = (block_size == 0u || block_size > 128u) ? 128u : block_size;
    uint32_t grid = (ctx->numThreads + bs - 1u) / bs;

    Mode mode{};
    if (mode_ptr) {
        memcpy(&mode, mode_ptr, sizeof(Mode));
    }

    if (is_exact == 0u && contract == 0u && mode.function == kLeading) {
        if (keep_all != 0u) {
            hipLaunchKernelGGL(
                profanity_dual_leading_kernel<true>,
                dim3(grid), dim3(bs), 0, ctx->stream,
                ctx->dCenter, ctx->dPrefix,
                ctx->dResults[slot], ctx->dFlags[slot],
                score_max, mode.data1[0], ctx->halfWidth, ctx->numThreads);
        } else {
            hipLaunchKernelGGL(
                profanity_dual_leading_kernel<false>,
                dim3(grid), dim3(bs), 0, ctx->stream,
                ctx->dCenter, ctx->dPrefix,
                ctx->dResults[slot], ctx->dFlags[slot],
                score_max, mode.data1[0], ctx->halfWidth, ctx->numThreads);
        }
    } else {
        hipLaunchKernelGGL(
            profanity_dual_general_kernel,
            dim3(grid), dim3(bs), 0, ctx->stream,
            ctx->dCenter, ctx->dPrefix,
            ctx->dResults[slot], ctx->dFlags[slot],
            mode, ctx->dPatterns, pattern_count, exact_capacity,
            is_exact, keep_all, score_max, contract, ctx->halfWidth, ctx->numThreads);
    }

    HIP_CHECK(hipMemcpyAsync(ctx->hResults[slot], ctx->dResults[slot], resBytes, hipMemcpyDeviceToHost, ctx->stream));
    HIP_CHECK(hipMemcpyAsync(ctx->hFlags[slot], ctx->dFlags[slot], flagBytes, hipMemcpyDeviceToHost, ctx->stream));
    HIP_CHECK(hipEventRecord(ctx->events[slot], ctx->stream));
    return (int)hipGetLastError();
}

int hip_profanity_wait_slot(void* vctx, int slot, void* out_results, uint32_t* out_exact_count) {
    HipProfanityCtx* ctx = (HipProfanityCtx*)vctx;
    HIP_CHECK(hipEventSynchronize(ctx->events[slot]));
    memcpy(out_results, ctx->hResults[slot], RESULT_SLOTS * sizeof(ProfResult));
    if (out_exact_count) *out_exact_count = ctx->hFlags[slot][0];
    return 0;
}

void hip_profanity_destroy(void* vctx) {
    if (!vctx) return;
    HipProfanityCtx* ctx = (HipProfanityCtx*)vctx;
    (void)hipSetDevice(ctx->deviceIdx);
    if (ctx->stream) (void)hipStreamSynchronize(ctx->stream);
    if (ctx->dPrecomp) (void)hipFree(ctx->dPrecomp);
    if (ctx->dCenter)  (void)hipFree(ctx->dCenter);
    if (ctx->dPrefix)  (void)hipFree(ctx->dPrefix);
    if (ctx->dPatterns) (void)hipFree(ctx->dPatterns);
    for (int i = 0; i < PIPELINE; ++i) {
        if (ctx->dResults[i]) (void)hipFree(ctx->dResults[i]);
        if (ctx->dFlags[i])   (void)hipFree(ctx->dFlags[i]);
        if (ctx->hResults[i]) (void)hipHostFree(ctx->hResults[i]);
        if (ctx->hFlags[i])   (void)hipHostFree(ctx->hFlags[i]);
        if (ctx->events[i])   (void)hipEventDestroy(ctx->events[i]);
    }
    if (ctx->stream) (void)hipStreamDestroy(ctx->stream);
    delete ctx;
}

} // extern "C"
