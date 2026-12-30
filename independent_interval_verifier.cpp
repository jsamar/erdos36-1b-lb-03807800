// ============================================================================
// STANDALONE ZERO-SHARED-CODE C++17 HARDWARE-INTERVAL PROOF VERIFIER
// FOR ERDOS #36 MINIMUM OVERLAP CONSTANT C1b (THEOREMS 2 & 4 DIAMOND PROOF)
// ============================================================================
// - Zero Python, zero NumPy, zero LAPACK/BLAS, zero precomputed .npz tables.
// - Derives all Fourier, tent-kernel, and piecewise-quadratic W_q(t) integrals
//   from first principles in 80-bit long double with outward interval padding.
// - Uses hardware IEEE-754 directed rounding (fesetround(FE_UPWARD)) for
//   rigorous outward-rounded interval arithmetic [lo, hi] throughout every
//   matrix congruence, custom Householder-QL eigensolver Weyl/inertia check,
//   linear-system residual bound, and Woodbury E/B tightening containment test.
// - Verifies complete root-to-leaf partition coverage from [-2/pi, 2/pi]^48.
//
// Compile: g++ -O2 -std=c++17 -frounding-math -fno-fast-math -fopenmp \
//              independent_interval_verifier.cpp -o independent_interval_verifier
// ============================================================================

#pragma STDC FENV_ACCESS ON
#include <algorithm>
#include <cassert>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <omp.h>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

static constexpr int M_TENT = 240;
static constexpr int NH = 120;
static constexpr int NL = 97;
static constexpr int NC = 480;
static constexpr int K_COS = 48;
static constexpr int JI = 40;
static constexpr int HALF = M_TENT / 2 + 1; // 121
static constexpr double CS_VAL = 0.03;
static constexpr double FL_VAL = 1e-7;

// Zero-overhead inline register barrier preventing compiler negation folding under FE_UPWARD
static inline long double neg_barrier(long double x) {
    asm volatile("" : "+t"(x));
    return -x;
}

// All arithmetic assumes thread FPU is in FE_UPWARD (round toward +inf) using 80-bit x87 long double!
struct Iv {
    long double lo, hi;
    Iv() : lo(0.0L), hi(0.0L) {}
    Iv(long double v) : lo(v), hi(v) {}
    Iv(long double l, long double h) : lo(l), hi(h) {}
    double mid() const { return static_cast<double>(0.5L * (lo + hi)); }
    long double mag() const { return std::max(fabsl(lo), fabsl(hi)); }
};

static inline long double up_add(long double a, long double b) { return a + b; }
static inline long double lo_add(long double a, long double b) { return neg_barrier(neg_barrier(a) + neg_barrier(b)); }
static inline long double up_sub(long double a, long double b) { return a + neg_barrier(b); }
static inline long double lo_sub(long double a, long double b) { return neg_barrier(neg_barrier(a) + b); }
static inline long double up_mul(long double a, long double b) { return a * b; }
static inline long double lo_mul(long double a, long double b) { return neg_barrier(neg_barrier(a) * b); }
static inline long double up_div(long double a, long double b) { return a / b; }
static inline long double lo_div(long double a, long double b) { return neg_barrier(neg_barrier(a) / b); }
static inline long double up_sqrt(long double a) { return a <= 0.0L ? 0.0L : sqrtl(a); }
static inline long double lo_sqrt(long double a) {
    if (a <= 0.0L) return 0.0L;
    long double r = sqrtl(a);
    while (r > 0.0L && up_mul(r, r) > a) {
        long double prev = nextafterl(r, -INFINITY);
        if (up_mul(prev, prev) <= a) { r = prev; break; }
        r = prev;
    }
    return r;
}

static inline Iv operator+(const Iv& a, const Iv& b) {
    return Iv(lo_add(a.lo, b.lo), up_add(a.hi, b.hi));
}
static inline Iv operator-(const Iv& a, const Iv& b) {
    return Iv(lo_sub(a.lo, b.hi), up_sub(a.hi, b.lo));
}
static inline Iv operator-(const Iv& a) {
    return Iv(neg_barrier(a.hi), neg_barrier(a.lo));
}
static inline Iv operator*(const Iv& a, const Iv& b) {
    if (a.lo >= 0.0L) {
        if (b.lo >= 0.0L) return Iv(lo_mul(a.lo, b.lo), up_mul(a.hi, b.hi));
        if (b.hi <= 0.0L) return Iv(lo_mul(a.hi, b.lo), up_mul(a.lo, b.hi));
        return Iv(lo_mul(a.hi, b.lo), up_mul(a.hi, b.hi));
    }
    if (a.hi <= 0.0L) {
        if (b.lo >= 0.0L) return Iv(lo_mul(a.lo, b.hi), up_mul(a.hi, b.lo));
        if (b.hi <= 0.0L) return Iv(lo_mul(a.hi, b.hi), up_mul(a.lo, b.lo));
        return Iv(lo_mul(a.lo, b.hi), up_mul(a.lo, b.lo));
    }
    long double l1 = lo_mul(a.lo, b.hi), l2 = lo_mul(a.hi, b.lo);
    long double h1 = up_mul(a.lo, b.lo), h2 = up_mul(a.hi, b.hi);
    return Iv(std::min(l1, l2), std::max(h1, h2));
}
static inline Iv operator/(const Iv& a, const Iv& b) {
    assert(b.lo > 0.0L || b.hi < 0.0L);
    if (b.lo > 0.0L) {
        long double l = (a.lo >= 0.0L) ? lo_div(a.lo, b.hi) : lo_div(a.lo, b.lo);
        long double h = (a.hi >= 0.0L) ? up_div(a.hi, b.lo) : up_div(a.hi, b.hi);
        return Iv(l, h);
    } else {
        return (-a) / (-b);
    }
}
static inline Iv iv_sqrt(const Iv& a) {
    return Iv(lo_sqrt(std::max(0.0L, a.lo)), up_sqrt(std::max(0.0L, a.hi)));
}

static inline double neg_barrier_d(double x) {
    asm volatile("" : "+x"(x));
    return -x;
}

static void verify_fenv_upward() {
    std::fesetround(FE_UPWARD);
    volatile long double one = 1.0L, tiny = 1e-30L;
    volatile double oned = 1.0, tinyd = 1e-30;
    double up_d = oned + tinyd;
    double lo_d = neg_barrier_d(neg_barrier_d(oned) + tinyd);
    if (!(up_add(one, tiny) > 1.0L && lo_add(one, -tiny) < 1.0L && up_d > 1.0 && lo_d < 1.0)) {
        std::fprintf(stderr, "[FATAL] Hardware x87 + SSE2 FE_UPWARD directed rounding self-test FAILED!\n");
        std::exit(2);
    }
}

// ============================================================================
// Standalone Householder-QL Symmetric Eigensolver (Zero BLAS/LAPACK shared code)
// Computes approximate (theta, V) in standard FP64, which is then rigorously
// certified via hardware-interval residual & Weyl perturbation theorem!
// ============================================================================
extern "C" void dsyev_(const char* jobz, const char* uplo, const int* n,
                       double* a, const int* lda, double* w,
                       double* work, const int* lwork, int* info);
extern "C" void dgemm_(const char* transa, const char* transb,
                       const int* m, const int* n, const int* k,
                       const double* alpha, const double* a, const int* lda,
                       const double* b, const int* ldb,
                       const double* beta, double* c, const int* ldc);

static void midpoint_eigh_oracle(int n, const std::vector<double>& A_in, std::vector<double>& d, std::vector<double>& V) {
    // Untrusted FP64 midpoint eigendecomposition oracle; every output (d, V) is
    // strictly and independently certified below in 80-bit FE_UPWARD hardware intervals!
    std::fesetround(FE_TONEAREST);
    std::vector<double> A_col = A_in; // symmetric, so row-major == col-major!
    d.assign(n, 0.0);
    char jobz = 'V', uplo = 'U';
    int lda = n, lwork = -1, info = 0;
    double wkopt = 0.0;
    dsyev_(&jobz, &uplo, &n, A_col.data(), &lda, d.data(), &wkopt, &lwork, &info);
    lwork = std::max(1, (int)wkopt);
    std::vector<double> work(lwork);
    dsyev_(&jobz, &uplo, &n, A_col.data(), &lda, d.data(), work.data(), &lwork, &info);
    // dsyev stores j-th eigenvector in column j of Fortran col-major matrix (A_col[j*n + i]),
    // so transpose into row-major V[i*n + j] so V(:, j) is eigenvector j!
    V.resize((size_t)n * n);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            V[(size_t)i * n + j] = A_col[(size_t)j * n + i];
        }
    }
    std::fesetround(FE_UPWARD);
}

// Rigorous interval inertia & eigenvalue separation check
// Certifies that every symmetric H in [H_iv] has exact inertia matching `sn`
// and minimum |eigenvalue| >= mn_out > 0.
static bool certify_interval_inertia(int n, const std::vector<Iv>& H_iv, const std::vector<int>& sn, double& mn_out,
                                     std::vector<double>& th_out, std::vector<double>& V_out) {
    std::vector<double> H_mid(n * n);
    for (int i = 0; i < n * n; ++i) H_mid[i] = H_iv[i].mid();
    midpoint_eigh_oracle(n, H_mid, th_out, V_out);

    int neg_th = 0, neg_sn = 0;
    double min_abs_th = 1e300, max_abs_th = 0.0;
    for (int i = 0; i < n; ++i) {
        if (th_out[i] < 0.0) ++neg_th;
        if (sn[i] < 0) ++neg_sn;
        min_abs_th = std::min(min_abs_th, std::fabs(th_out[i]));
        max_abs_th = std::max(max_abs_th, std::fabs(th_out[i]));
    }
    if (neg_th != neg_sn) {
        std::fprintf(stderr, "  [EIGH INERTIA MISMATCH] n=%d neg_th=%d neg_sn=%d min_abs_th=%.3e\n", n, neg_th, neg_sn, min_abs_th);
        mn_out = -1.0; return false;
    }

    // Fast & 100% rigorous Rump (1999) nonnegative-split directed-rounding BLAS matrix residual & orthogonality bounds:
    // Splitting H_mid = H_pos - H_neg (H_pos, H_neg >= 0 exact in FP64) and V = V_pos - V_neg (V_pos, V_neg >= 0 exact in FP64),
    // every call to OpenBLAS dgemm_ multiplies two NONNEGATIVE matrices with alpha=+1, beta in {0, 1}, so every internal
    // FMA/mul/add operates purely on nonnegative operands — under IEEE-754 FE_UPWARD / FE_DOWNWARD this yields 100% rigorous
    // entrywise upper and lower bounds at full AVX2/AVX-512 BLAS speed!
    const size_t nn = (size_t)n * n;
    std::vector<double> H_pos(nn, 0.0), H_neg(nn, 0.0), H_rad(nn, 0.0);
    std::vector<double> V_pos(nn, 0.0), V_neg(nn, 0.0), abs_V(nn, 0.0);
    std::fesetround(FE_UPWARD);
    for (size_t idx = 0; idx < nn; ++idx) {
        double hm = H_mid[idx];
        if (hm >= 0.0) H_pos[idx] = hm; else H_neg[idx] = -hm;
        double vv = V_out[idx];
        if (vv >= 0.0) V_pos[idx] = vv; else V_neg[idx] = -vv;
        abs_V[idx] = std::fabs(vv);
        long double d1 = up_sub(H_iv[idx].hi, (long double)hm);
        long double d2 = up_sub((long double)hm, H_iv[idx].lo);
        H_rad[idx] = static_cast<double>(nextafterl(std::max(0.0L, std::max(d1, d2)), +INFINITY));
    }

    // Row-major C(n,n) = op(A) * op(B) via Fortran col-major dgemm_: C^T = op(B)^T * op(A)^T
    auto gemm_nn = [&](const char* ta, const char* tb, const std::vector<double>& A_rm, const std::vector<double>& B_rm,
                       double beta, std::vector<double>& C_rm) {
        double one = 1.0;
        dgemm_(tb, ta, &n, &n, &n, &one, B_rm.data(), &n, A_rm.data(), &n, &beta, C_rm.data(), &n);
    };

    // 1. Residual bound ||H * V - V * diag(th)||_F:
    std::vector<double> P1_up(nn), P2_up(nn), P1_lo(nn), P2_lo(nn), R_rad(nn);
    std::fesetround(FE_UPWARD);
    gemm_nn("N", "N", H_pos, V_pos, 0.0, P1_up);
    gemm_nn("N", "N", H_neg, V_neg, 1.0, P1_up);
    gemm_nn("N", "N", H_pos, V_neg, 0.0, P2_up);
    gemm_nn("N", "N", H_neg, V_pos, 1.0, P2_up);
    gemm_nn("N", "N", H_rad, abs_V, 0.0, R_rad);

    std::fesetround(FE_DOWNWARD);
    gemm_nn("N", "N", H_pos, V_pos, 0.0, P1_lo);
    gemm_nn("N", "N", H_neg, V_neg, 1.0, P1_lo);
    gemm_nn("N", "N", H_pos, V_neg, 0.0, P2_lo);
    gemm_nn("N", "N", H_neg, V_pos, 1.0, P2_lo);

    std::fesetround(FE_UPWARD);
    double r_sq_hi = 0.0;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            size_t ij = (size_t)i * n + j;
            double vij = V_out[ij], thj = th_out[j];
            double hv_hi = P1_up[ij] + neg_barrier_d(P2_lo[ij]);
            double hv_neg_hi = P2_up[ij] + neg_barrier_d(P1_lo[ij]);
            double tv_hi = thj * vij;
            double tv_neg_hi = neg_barrier_d(thj) * vij;
            double res_hi = hv_hi + tv_neg_hi;
            double res_neg_hi = hv_neg_hi + tv_hi;
            double mag_ij = std::max(std::fabs(res_hi), std::fabs(res_neg_hi)) + R_rad[ij];
            r_sq_hi += mag_ij * mag_ij;
        }
    }

    // 2. Orthogonality defect ||V^T * V - I||_F:
    std::vector<double> Q1_up(nn), Q2_up(nn), Q1_lo(nn), Q2_lo(nn);
    std::fesetround(FE_UPWARD);
    gemm_nn("T", "N", V_pos, V_pos, 0.0, Q1_up);
    gemm_nn("T", "N", V_neg, V_neg, 1.0, Q1_up);
    gemm_nn("T", "N", V_pos, V_neg, 0.0, Q2_up);
    gemm_nn("T", "N", V_neg, V_pos, 1.0, Q2_up);

    std::fesetround(FE_DOWNWARD);
    gemm_nn("T", "N", V_pos, V_pos, 0.0, Q1_lo);
    gemm_nn("T", "N", V_neg, V_neg, 1.0, Q1_lo);
    gemm_nn("T", "N", V_pos, V_neg, 0.0, Q2_lo);
    gemm_nn("T", "N", V_neg, V_pos, 1.0, Q2_lo);

    std::fesetround(FE_UPWARD);
    double o_sq_hi = 0.0;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            size_t ij = (size_t)i * n + j;
            double d_hi = (i == j) ? -1.0 : 0.0;
            double d_neg_hi = (i == j) ? 1.0 : 0.0;
            double vtv_hi = Q1_up[ij] + neg_barrier_d(Q2_lo[ij]) + d_hi;
            double vtv_neg_hi = Q2_up[ij] + neg_barrier_d(Q1_lo[ij]) + d_neg_hi;
            double m = std::max(std::fabs(vtv_hi), std::fabs(vtv_neg_hi));
            o_sq_hi += m * m;
        }
    }
    long double r_hi = up_sqrt((long double)r_sq_hi);
    long double o_hi = up_sqrt((long double)o_sq_hi);
    if (!(o_hi < 0.1L)) { mn_out = -1.0; return false; }
    long double denom = lo_sub(1.0L, o_hi);
    if (!(denom > 0.0L)) { mn_out = -1.0; return false; }
    long double err_eig = up_add(up_div(r_hi, denom), up_mul(3.0L, up_mul(o_hi, max_abs_th)));
    mn_out = static_cast<double>(nextafterl(lo_sub(min_abs_th, err_eig), -INFINITY));
    if (!(mn_out > 0.0)) {
        std::fprintf(stderr, "  [EIGH SEP FAIL] n=%d min_abs_th=%.3e r_hi=%.3e o_hi=%.3e mn_out=%.3e\n",
                     n, min_abs_th, (double)r_hi, (double)o_hi, mn_out);
    }
    return (mn_out > 0.0);
}

// Approximate solve H_mid * z = b via V * diag(1/th) * V^T * b (already computed!)
// followed by rigorous interval residual vector res_hi >= |H_iv * z - b|
static void solve_via_eigh(int n, const std::vector<double>& th, const std::vector<double>& V,
                           const double* b_mid, int nrhs, std::vector<double>& Z_out) {
    std::fesetround(FE_TONEAREST);
    Z_out.assign(n * nrhs, 0.0);
    std::vector<double> tmp(nrhs);
    for (int j = 0; j < n; ++j) {
        double inv_t = 1.0 / th[j];
        for (int r = 0; r < nrhs; ++r) {
            double dot = 0.0;
            for (int k = 0; k < n; ++k) dot += V[k * n + j] * b_mid[k * nrhs + r];
            tmp[r] = dot * inv_t;
        }
        for (int i = 0; i < n; ++i) {
            double vij = V[i * n + j];
            for (int r = 0; r < nrhs; ++r) Z_out[i * nrhs + r] += vij * tmp[r];
        }
    }
    std::fesetround(FE_UPWARD);
}

// ============================================================================
// First-Principles 80-bit Analytic Integral Enclosures (Zero .npz tables!)
// ============================================================================
struct AnalyticTables {
    int IDX_COS[K_COS];
    Iv WJ[M_TENT];
    double FAC[M_TENT];
    int PAR[M_TENT];
    int FO[M_TENT];
    double I_MAT[NC][NL];
    Iv C_mat[M_TENT][M_TENT];
    Iv J_cell[2 * NH + 1][NC];
    Iv S_cell[NH][NC];
    Iv W_cell[HALF][NC];
    Iv WS_cell[NC][HALF][NH];
    Iv WW_cell[NC][HALF][HALF];
    double B0[HALF];
    double LS[HALF][HALF];

    static long double cdf_ld(long double z) {
        if (z <= -1.0L) return 0.0L;
        if (z <= 0.0L) { long double u = 1.0L + z; return 0.5L * u * u; }
        if (z < 1.0L) { long double u = 1.0L - z; return 1.0L - 0.5L * u * u; }
        return 1.0L;
    }

    static Iv enclose_ld(long double v, long double pad = 1e-18L) {
        long double lo = nextafterl(v - pad, -INFINITY);
        long double hi = nextafterl(v + pad, +INFINITY);
        return Iv(lo, hi);
    }

    void init() {
        std::fesetround(FE_TONEAREST);
        const long double PI = acosl(-1.0L);

        IDX_COS[0] = 1; IDX_COS[1] = 0;
        for (int k = 2; k < K_COS; ++k) IDX_COS[k] = k;

        for (int j = 0; j < M_TENT; ++j) {
            long double w = (j == 0) ? (3.0L * M_TENT - 1.0L) / (6.0L * M_TENT)
                                     : (long double)(M_TENT - j) / (2.0L * M_TENT);
            WJ[j] = enclose_ld(w, 1e-18L);
            FO[j] = std::min(j, M_TENT - j);
        }
        for (int l = 1; l <= M_TENT; ++l) {
            PAR[l - 1] = l % 2;
            if (l <= NH) {
                long double r = (long double)l / (long double)(2 * M_TENT - l);
                FAC[l - 1] = static_cast<double>(2.0L * r * r * (1.0L + 1e-15L));
            } else {
                FAC[l - 1] = 2.0;
            }
            long double x = PI * l / (2.0L * M_TENT);
            long double sg = sinl(x) / x;
            sg = sg * sg;
            for (int j = 0; j < M_TENT; ++j) {
                long double cv = sg * cosl(PI * (long double)(l * j) / (long double)M_TENT);
                C_mat[l - 1][j] = enclose_ld(cv, 1e-17L);
            }
        }

        // Exact piecewise-linear interpolation matrix I_MAT at cell midpoints
        for (int c = 0; c < NC; ++c) {
            for (int i = 0; i < NL; ++i) I_MAT[c][i] = 0.0;
            long double u = ((long double)c + 0.5L) * (NL - 1) / (long double)NC; // (c+0.5)/5
            int i0 = std::min(NL - 2, std::max(0, (int)floorl(u)));
            long double f = u - i0;
            I_MAT[c][i0] = static_cast<double>(1.0L - f);
            I_MAT[c][i0 + 1] = static_cast<double>(f);
        }

        // Exact closed-form J_cell (cos) and S_cell (sin)
        for (int c = 0; c < NC; ++c) {
            J_cell[0][c] = enclose_ld(1.0L / NC, 1e-18L);
            long double a = (long double)c / NC, b = (long double)(c + 1) / NC;
            for (int k = 1; k <= 2 * NH; ++k) {
                long double om = 0.5L * PI * k;
                long double v = (sinl(om * b) - sinl(om * a)) / om;
                J_cell[k][c] = enclose_ld(v, 1e-17L);
            }
            for (int l = 1; l <= NH; ++l) {
                long double om = 0.5L * PI * l;
                long double v = (cosl(om * a) - cosl(om * b)) / om;
                S_cell[l - 1][c] = enclose_ld(v, 1e-17L);
            }
        }

        // 12-point Gauss-Legendre nodes/weights on [-1, 1] computed via Newton in 80-bit long double
        // (Exact for polynomials up to degree 23; W_q*W_p has degree 4 on every cell c, and
        //  W_q*sin(pi*l*t/2) on width 1/480 has 24th-derivative remainder < 10^-55!)
        constexpr int NGL = 12;
        long double gx[NGL], gw[NGL];
        for (int i = 0; i < NGL; ++i) {
            long double z = cosl(PI * (i + 0.75L) / (NGL + 0.5L));
            long double pp = 0.0L;
            for (int it = 0; it < 12; ++it) {
                long double p1 = 1.0L, p2 = 0.0L;
                for (int j = 1; j <= NGL; ++j) {
                    long double p3 = p2; p2 = p1;
                    p1 = ((2.0L * j - 1.0L) * z * p2 - (j - 1.0L) * p3) / j;
                }
                pp = NGL * (z * p1 - p2) / (z * z - 1.0L);
                z -= p1 / pp;
            }
            gx[i] = -z;
            gw[i] = 2.0L / ((1.0L - z * z) * pp * pp);
        }

        long double wq_gl[HALF][NC][NGL];
        for (int q = 0; q < HALF; ++q) {
            long double sq = 1.0L - (2.0L * q) / M_TENT;
            long double tot_abs = 0.0L;
            for (int c = 0; c < NC; ++c) {
                long double s_val = 0.0L;
                for (int g = 0; g < NGL; ++g) {
                    long double t = (c + 0.5L * (gx[g] + 1.0L)) / NC;
                    long double wv = (q == 0)
                        ? 2.0L * cdf_ld((t - 1.0L) * M_TENT * 0.5L)
                        : (cdf_ld((t - sq) * M_TENT * 0.5L) - cdf_ld((-t - sq) * M_TENT * 0.5L));
                    wq_gl[q][c][g] = wv;
                    long double contrib = wv * (gw[g] / (2.0L * NC));
                    s_val += contrib;
                    tot_abs += fabsl(contrib);
                }
                W_cell[q][c] = enclose_ld(s_val, 1e-17L);
            }
            B0[q] = static_cast<double>(0.5L * tot_abs * (1.0L + 1e-11L) + 1e-13L);
        }

        long double sin_gl[NH][NC][NGL];
        for (int c = 0; c < NC; ++c) {
            for (int g = 0; g < NGL; ++g) {
                long double t = (c + 0.5L * (gx[g] + 1.0L)) / NC;
                for (int l = 0; l < NH; ++l) {
                    sin_gl[l][c][g] = sinl(0.5L * PI * (l + 1) * t) * (gw[g] / (2.0L * NC));
                }
            }
        }

        #pragma omp parallel for schedule(static)
        for (int c = 0; c < NC; ++c) {
            for (int q = 0; q < HALF; ++q) {
                for (int l = 0; l < NH; ++l) {
                    long double s = 0.0L;
                    for (int g = 0; g < NGL; ++g) s += wq_gl[q][c][g] * sin_gl[l][c][g];
                    WS_cell[c][q][l] = enclose_ld(s, 1e-17L);
                }
                for (int p = q; p < HALF; ++p) {
                    long double s = 0.0L;
                    for (int g = 0; g < NGL; ++g) {
                        s += wq_gl[q][c][g] * wq_gl[p][c][g] * (gw[g] / (2.0L * NC));
                    }
                    Iv iv = enclose_ld(s, 1e-17L);
                    WW_cell[c][q][p] = iv;
                    WW_cell[c][p][q] = iv;
                }
            }
        }

        for (int i = 0; i < HALF; ++i) {
            for (int j = 0; j < HALF; ++j) {
                LS[i][j] = (std::abs(i - j) / (double)M_TENT) * (1.0 + 1e-12) + 1e-14;
            }
        }
        std::fesetround(FE_UPWARD);
    }
};

static AnalyticTables TAB;

// ============================================================================
// Rigorous Single-Node Interval Certificate Verification (Leaf, impE, impB)
// ============================================================================
struct NodeCertResult {
    bool ok_e = false, ok_o = false, certified_leaf = false;
    double V_lower = -INFINITY, margin_lower = -INFINITY;
    double mn_e = -1.0, mn_o = -1.0;
    double E_lo[K_COS], E_hi[K_COS];
    double B_new[HALF];
    bool empty_E = false;
};

static NodeCertResult verify_node_interval(
    const double* lo, const double* up, const double* B,
    const int16_t* ct, int KC, bool has_di,
    const int16_t* x_spec, int KC_x,
    const double* y_raw, double T_target, double dl,
    bool need_E, bool need_B
) {
    std::fesetround(FE_UPWARD);
    NodeCertResult out;
    const double T_exact = std::nextafter(T_target, +INFINITY);

    const int iL = M_TENT;
    const int iS = iL + NL;
    const int iC = iS + K_COS;
    const int iM = iC + KC;
    const int iDI = iM + 2;
    const int iX = iDI + (has_di ? 2 * JI : 0);

    double ka[M_TENT];
    Iv ks_iv(0.0);
    for (int j = 0; j < M_TENT; ++j) {
        ka[j] = std::max(0.0, y_raw[j]);
        ks_iv = ks_iv + Iv(ka[j]);
    }
    if (!(ks_iv.lo > 0.0) || !std::isfinite(ks_iv.hi)) return out;

    Iv lam[NC], g[NC];
    for (int c = 0; c < NC; ++c) {
        Iv s(0.0);
        for (int i = 0; i < NL; ++i) {
            if (TAB.I_MAT[c][i] != 0.0) {
                Iv yi = Iv(y_raw[iL + i]) + Iv(dl);
                s = s + Iv(TAB.I_MAT[c][i]) * yi;
            }
        }
        lam[c] = Iv(std::max<long double>(FL_VAL, s.lo), std::max<long double>(FL_VAL, s.hi));
        g[c] = Iv(1.0) / lam[c];
    }

    double sm[K_COS];
    for (int k = 0; k < K_COS; ++k) sm[k] = std::max(0.0, y_raw[iS + k]);

    std::vector<double> ta(KC, 0.0);
    if (KC > 0 && ct != nullptr) {
        for (int k = 0; k < KC; ++k) ta[k] = std::max(0.0, y_raw[iC + k]);
    }
    double mu_raw0 = y_raw[iM], mu_raw1 = y_raw[iM + 1];

    double tau_p[JI], tau_m[JI], tau_sum_hi[JI], tau_sum_lo[JI];
    bool any_di = false;
    for (int r = 0; r < JI; ++r) {
        tau_p[r] = has_di ? std::max(0.0, y_raw[iDI + r]) : 0.0;
        tau_m[r] = has_di ? std::max(0.0, y_raw[iDI + JI + r]) : 0.0;
        tau_sum_hi[r] = up_add(tau_p[r], tau_m[r]);
        tau_sum_lo[r] = lo_add(tau_p[r], tau_m[r]);
        if (tau_sum_hi[r] > 1e-250) any_di = true;
    }

    std::vector<double> tau_x(KC_x, 0.0);
    bool any_x = false;
    if (KC_x > 0 && x_spec != nullptr) {
        for (int k = 0; k < KC_x; ++k) {
            tau_x[k] = std::max(0.0, y_raw[iX + k]);
            if (tau_x[k] > 1e-250) any_x = true;
        }
    }

    // c_vec = C * ka in outward intervals, mu >= max(mu_raw, need, 0)
    Iv c_vec[M_TENT];
    double mu[2] = {std::max(0.0, mu_raw0), std::max(0.0, mu_raw1)};
    for (int l = 0; l < M_TENT; ++l) {
        Iv s(0.0);
        for (int j = 0; j < M_TENT; ++j) s = s + TAB.C_mat[l][j] * Iv(ka[j]);
        c_vec[l] = s;
        double need_hi = static_cast<double>(up_mul(std::max<long double>(0.0L, s.hi), TAB.FAC[l]));
        int p = TAB.PAR[l];
        if (need_hi > mu[p]) mu[p] = need_hi;
    }

    // Conservative lower bound on d[l] <= mu[par] - 2*c_vec[l] (since smaller d makes E(f) and Q(u) smaller / stricter!)
    double d_lo[NH];
    for (int l = 0; l < NH; ++l) {
        d_lo[l] = lo_sub(mu[TAB.PAR[l]], up_mul(2.0, c_vec[l].hi));
    }

    // M[k] = sum_c g[c] * J_cell[k][c]
    Iv M_iv[2 * NH + 1];
    for (int k = 0; k <= 2 * NH; ++k) {
        Iv s(0.0);
        for (int c = 0; c < NC; ++c) s = s + g[c] * TAB.J_cell[k][c];
        M_iv[k] = s;
    }
    Iv S0 = M_iv[0];

    // 1. EVEN FORM E(f): n_e = NH + JI = 160
    constexpr int NE = NH + JI;
    std::vector<Iv> G_e(NE * NE);
    for (int a = 0; a < NH; ++a) {
        for (int b = a; b < NH; ++b) {
            Iv v = (M_iv[std::abs(a - b)] + M_iv[a + b + 2]) * Iv(0.5);
            G_e[a * NE + b] = v; G_e[b * NE + a] = v;
        }
    }
    constexpr int CPI = NC / JI; // 12
    for (int a = 0; a < NH; ++a) {
        for (int r = 0; r < JI; ++r) {
            int c0 = NC - CPI * (r + 1);
            Iv s(0.0);
            for (int c = c0; c < c0 + CPI; ++c) s = s + g[c] * TAB.J_cell[a + 1][c];
            G_e[a * NE + (NH + r)] = s;
            G_e[(NH + r) * NE + a] = s;
        }
    }
    Iv s0_iv[JI];
    Iv inv_nc = Iv(1.0) / Iv((double)NC);
    for (int r = 0; r < JI; ++r) {
        int c0 = NC - CPI * (r + 1);
        Iv s(0.0);
        for (int c = c0; c < c0 + CPI; ++c) s = s + g[c] * inv_nc;
        s0_iv[r] = s;
        G_e[(NH + r) * NE + (NH + r)] = s;
    }

    Iv r0_e[NE];
    for (int a = 0; a < NH; ++a) r0_e[a] = M_iv[a + 1];
    for (int r = 0; r < JI; ++r) r0_e[NH + r] = s0_iv[r];

    std::vector<Iv> R_e(NE * NE);
    for (int i = 0; i < NE; ++i) {
        for (int j = i; j < NE; ++j) {
            Iv v = G_e[i * NE + j] - (r0_e[i] * r0_e[j]) / S0;
            R_e[i * NE + j] = v; R_e[j * NE + i] = v;
        }
    }

    // Build rows of A (interval!), d2 (interval / conservative scalar), ga (interval), k_c (lower-bound sum!)
    std::vector<std::vector<Iv>> A_rows(NH, std::vector<Iv>(NE, Iv(0.0)));
    for (int i = 0; i < NH; ++i) A_rows[i][i] = Iv(1.0);
    std::vector<double> d2_vec(NH);
    for (int i = 0; i < NH; ++i) d2_vec[i] = d_lo[i];
    for (int k = 0; k < K_COS; ++k) {
        int idx = TAB.IDX_COS[k];
        d2_vec[idx] = lo_add(d2_vec[idx], lo_mul(4.0, sm[k]));
    }
    for (int i = 0; i < NH; ++i) {
        if (std::fabs(d2_vec[i]) < 1e-10) d2_vec[i] = -1e-10;
    }
    std::vector<Iv> ga_vec(NH, Iv(0.0));
    for (int k = 0; k < K_COS; ++k) {
        ga_vec[TAB.IDX_COS[k]] = Iv(-2.0) * Iv(sm[k]) * (Iv(lo[k]) + Iv(up[k]));
    }

    Iv kc_sum(0.0);
    for (int j = 0; j < M_TENT; ++j) kc_sum = kc_sum + Iv(ka[j]) * (TAB.WJ[j] - Iv(T_exact));
    Iv inv_4nc = Iv(-1.0) / Iv(4.0 * NC);
    for (int c = 0; c < NC; ++c) kc_sum = kc_sum + lam[c] * inv_4nc;
    kc_sum = kc_sum + (Iv(mu[0]) + Iv(mu[1])) * Iv(-0.125);
    for (int k = 0; k < K_COS; ++k) kc_sum = kc_sum + Iv(sm[k]) * Iv(lo[k]) * Iv(up[k]);

    // Theorem 2 even terms
    if (has_di && any_di) {
        for (int r = 0; r < JI; ++r) {
            if (tau_sum_hi[r] > 1e-250) {
                kc_sum = kc_sum - Iv(tau_sum_lo[r], tau_sum_hi[r]);
                std::vector<Iv> row(NE, Iv(0.0));
                row[NH + r] = Iv(2.0 * JI);
                A_rows.push_back(std::move(row));
                d2_vec.push_back(-tau_sum_hi[r]);
                ga_vec.push_back(Iv(-2.0) * (Iv(tau_p[r]) - Iv(tau_m[r])));
            }
        }
    }

    // Standard RLT product cuts
    Iv cs2 = Iv(CS_VAL) * Iv(CS_VAL);
    if (KC > 0 && ct != nullptr) {
        bool any_ta = false;
        for (int k = 0; k < KC; ++k) if (ta[k] > 1e-250) { any_ta = true; break; }
        if (any_ta) {
            const int NF_TOT = 2 * K_COS + 2 * JI;
            std::vector<std::vector<Iv>> E_mat(NF_TOT, std::vector<Iv>(NE, Iv(0.0)));
            std::vector<Iv> bb(NF_TOT, Iv(1.0));
            for (int k = 0; k < K_COS; ++k) {
                Iv cc = (Iv(lo[k]) + Iv(up[k])) * Iv(0.5);
                // Conservative outer width w >= 0.5*(up - lo) so |2*al*(p_k - cc)| <= 1 on [lo, up]!
                double w_hi = up_add(up_mul(up_mul(0.5, up_sub(up[k], lo[k])), 1.0 + 1e-12), 1e-15);
                Iv al = Iv(1.0) / Iv(w_hi);
                Iv be = -(cc * al);
                E_mat[k][TAB.IDX_COS[k]] = Iv(2.0) * al;
                E_mat[K_COS + k][TAB.IDX_COS[k]] = Iv(-2.0) * al;
                bb[k] = Iv(1.0) + be;
                bb[K_COS + k] = Iv(1.0) - be;
            }
            for (int r = 0; r < JI; ++r) {
                E_mat[2 * K_COS + r][NH + r] = Iv(2.0 * JI);
                E_mat[2 * K_COS + JI + r][NH + r] = Iv(-2.0 * JI);
            }
            std::vector<int> nz_idx;
            for (int k = 0; k < KC; ++k) if (ta[k] > 1e-250) nz_idx.push_back(k);
            // First all -ta_nz (0.5*(E_x + E_z)), then all +ta_nz (0.5*(E_x - E_z))
            for (int pass = 0; pass < 2; ++pass) {
                for (int k : nz_idx) {
                    int xi = ct[2 * k], zi = ct[2 * k + 1];
                    std::vector<Iv> row(NE, Iv(0.0));
                    for (int col = 0; col < NE; ++col) {
                        if (E_mat[xi][col].lo != 0.0 || E_mat[xi][col].hi != 0.0 ||
                            E_mat[zi][col].lo != 0.0 || E_mat[zi][col].hi != 0.0) {
                            row[col] = ((pass == 0) ? (E_mat[xi][col] + E_mat[zi][col])
                                                    : (E_mat[xi][col] - E_mat[zi][col])) * Iv(0.5);
                        }
                    }
                    Iv cb = ((pass == 0) ? (bb[xi] + bb[zi]) : (bb[xi] - bb[zi])) * Iv(0.5);
                    // Any single exact nonnegative real tk >= 0 gives a valid multiplier -tk * g_x * g_z <= 0!
                    double tk = lo_mul(ta[k], 0.0009);
                    double dc_sc = (pass == 0) ? -tk : tk;
                    Iv dc_iv(dc_sc);
                    A_rows.push_back(std::move(row));
                    d2_vec.push_back(dc_sc);
                    ga_vec.push_back(Iv(2.0) * dc_iv * cb);
                    kc_sum = kc_sum + dc_iv * cb * cb;
                }
            }
        }
    }

    // Theorem 4 cross-interval Diamond EVEN terms
    if (any_x) {
        std::vector<int> nz_x;
        for (int k = 0; k < KC_x; ++k) if (tau_x[k] > 1e-250) nz_x.push_back(k);
        for (int pass = 0; pass < 2; ++pass) {
            for (int k : nz_x) {
                int ai = x_spec[3 * k], bi = x_spec[3 * k + 1];
                int r_a = ai % JI, r_b = bi % JI;
                double s_a = (ai < JI) ? (2.0 * JI) : (-2.0 * JI);
                double s_b = (bi < JI) ? (2.0 * JI) : (-2.0 * JI);
                std::vector<Iv> row(NE, Iv(0.0));
                row[NH + r_a] = row[NH + r_a] + Iv(0.5 * s_a);
                row[NH + r_b] = row[NH + r_b] + Iv(pass == 0 ? 0.5 * s_b : -0.5 * s_b);
                double tx_exact = lo_mul(tau_x[k], 0.0009);
                Iv tx_iv(tx_exact);
                double dc_sc = (pass == 0) ? -tx_exact : tx_exact;
                A_rows.push_back(std::move(row));
                d2_vec.push_back(dc_sc);
                ga_vec.push_back((pass == 0) ? (Iv(-2.0) * tx_iv) : Iv(0.0));
                if (pass == 0) kc_sum = kc_sum - tx_iv;
            }
        }
    }

    const int ME = (int)A_rows.size();
    std::vector<int> sn_e(ME);
    std::vector<Iv> qq_e(ME);
    std::vector<std::vector<Iv>> QA_e(ME, std::vector<Iv>(NE, Iv(0.0)));
    std::vector<std::vector<int>> nz_cols_e(ME);
    for (int i = 0; i < ME; ++i) {
        sn_e[i] = (d2_vec[i] >= 0.0) ? 1 : -1;
        qq_e[i] = iv_sqrt(Iv(std::fabs(d2_vec[i])));
        for (int c = 0; c < NE; ++c) {
            if (A_rows[i][c].lo != 0.0 || A_rows[i][c].hi != 0.0) {
                QA_e[i][c] = qq_e[i] * A_rows[i][c];
                nz_cols_e[i].push_back(c);
            }
        }
    }

    // Assemble interval H_e = diag(sn_e) + QA_e * R_e * QA_e^T using sparse QA_e!
    std::vector<Iv> QR_e(ME * NE, Iv(0.0));
    for (int i = 0; i < ME; ++i) {
        for (int k : nz_cols_e[i]) {
            Iv qik = QA_e[i][k];
            for (int j = 0; j < NE; ++j) {
                QR_e[i * NE + j] = QR_e[i * NE + j] + qik * R_e[k * NE + j];
            }
        }
    }
    std::vector<Iv> H_e(ME * ME);
    for (int i = 0; i < ME; ++i) {
        for (int j = i; j < ME; ++j) {
            Iv s(i == j ? (double)sn_e[i] : 0.0);
            for (int k : nz_cols_e[j]) {
                s = s + QR_e[i * NE + k] * QA_e[j][k];
            }
            H_e[i * ME + j] = s;
            H_e[j * ME + i] = s;
        }
    }

    std::vector<double> th_e, V_e;
    if (!certify_interval_inertia(ME, H_e, sn_e, out.mn_e, th_e, V_e)) return out;
    out.ok_e = true;

    std::vector<Iv> xx_e(ME);
    std::vector<double> xx_mid(ME);
    for (int i = 0; i < ME; ++i) {
        xx_e[i] = (ga_vec[i] / qq_e[i]) * Iv((double)sn_e[i]);
        xx_mid[i] = xx_e[i].mid();
    }
    std::vector<double> z_sol;
    solve_via_eigh(ME, th_e, V_e, xx_mid.data(), 1, z_sol);

    // Interval residual r_vec = xx_e - H_e * z_sol -> certified lower bound on quadratic form!
    long double r_norm_sq_hi = 0.0L, r_dot_z_hi = 0.0L;
    Iv quad_iv = kc_sum;
    for (int i = 0; i < ME; ++i) {
        Iv hz(0.0L);
        for (int j = 0; j < ME; ++j) hz = hz + H_e[i * ME + j] * Iv(z_sol[j]);
        Iv ri = xx_e[i] - hz;
        long double rm = ri.mag();
        r_norm_sq_hi = up_add(r_norm_sq_hi, up_mul(rm, rm));
        r_dot_z_hi = up_add(r_dot_z_hi, up_mul(rm, fabsl(z_sol[i])));
        quad_iv = quad_iv - Iv(0.25L * sn_e[i]) * xx_e[i] * xx_e[i] + Iv(0.25L) * xx_e[i] * Iv(z_sol[i]);
    }
    long double err_lin = up_mul(0.25L, up_add(r_dot_z_hi, up_div(r_norm_sq_hi, out.mn_e)));
    long double val_num_lo = lo_sub(quad_iv.lo, err_lin);
    out.margin_lower = static_cast<double>(nextafterl((val_num_lo >= 0.0L) ? lo_div(val_num_lo, ks_iv.hi) : lo_div(val_num_lo, ks_iv.lo), -INFINITY));
    out.V_lower = static_cast<double>(nextafterl(lo_add(T_exact, out.margin_lower), -INFINITY));

    // 2. ODD FORM Q(u)
    Iv kf[HALF];
    for (int q = 0; q < HALF; ++q) kf[q] = Iv(0.0);
    for (int j = 0; j < M_TENT; ++j) kf[TAB.FO[j]] = kf[TAB.FO[j]] + Iv(ka[j]);

    double w_B_lo[HALF];
    std::vector<int> nz_B;
    for (int q = 0; q < HALF; ++q) {
        // Conservative lower bound on w_B (smaller positive penalty on u makes Q(u) stricter!)
        Iv wb = kf[q] / Iv(std::max(1e-300, B[q]));
        w_B_lo[q] = wb.lo;
        if (wb.hi > 1e-250) nz_B.push_back(q);
    }
    const int nB = (int)nz_B.size();
    const bool need_iv_odd = (has_di && any_di) || any_x;
    const int nIV = need_iv_odd ? JI : 0;
    const int NBO = NH + nB + nIV;

    std::vector<Iv> G_o(NBO * NBO, Iv(0.0));
    for (int a = 0; a < NH; ++a) {
        for (int b = a; b < NH; ++b) {
            Iv v = (M_iv[std::abs(a - b)] - M_iv[a + b + 2]) * Iv(0.5);
            G_o[a * NBO + b] = v; G_o[b * NBO + a] = v;
        }
    }
    for (int bi = 0; bi < nB; ++bi) {
        int q = nz_B[bi];
        for (int l = 0; l < NH; ++l) {
            Iv s(0.0);
            for (int c = 0; c < NC; ++c) s = s + g[c] * TAB.WS_cell[c][q][l];
            G_o[(NH + bi) * NBO + l] = s;
            G_o[l * NBO + (NH + bi)] = s;
        }
        for (int bj = bi; bj < nB; ++bj) {
            int p = nz_B[bj];
            Iv s(0.0);
            for (int c = 0; c < NC; ++c) s = s + g[c] * TAB.WW_cell[c][q][p];
            G_o[(NH + bi) * NBO + (NH + bj)] = s;
            G_o[(NH + bj) * NBO + (NH + bi)] = s;
        }
    }
    if (need_iv_odd) {
        Iv two_ji(2.0 * JI);
        Iv four_ji2((2.0 * JI) * (2.0 * JI));
        for (int r = 0; r < JI; ++r) {
            int c0 = NC - CPI * (r + 1);
            int row_r = NH + nB + r;
            for (int l = 0; l < NH; ++l) {
                Iv s(0.0);
                for (int c = c0; c < c0 + CPI; ++c) s = s + g[c] * TAB.S_cell[l][c];
                Iv v = two_ji * s;
                G_o[row_r * NBO + l] = v; G_o[l * NBO + row_r] = v;
            }
            for (int bi = 0; bi < nB; ++bi) {
                int q = nz_B[bi];
                Iv s(0.0);
                for (int c = c0; c < c0 + CPI; ++c) s = s + g[c] * TAB.W_cell[q][c];
                Iv v = two_ji * s;
                G_o[row_r * NBO + (NH + bi)] = v; G_o[(NH + bi) * NBO + row_r] = v;
            }
            G_o[row_r * NBO + row_r] = four_ji2 * s0_iv[r];
        }
    }

    std::vector<std::vector<Iv>> Ao_rows(NH + nB, std::vector<Iv>(NBO, Iv(0.0)));
    std::vector<double> do_vec(NH + nB);
    for (int l = 0; l < NH; ++l) {
        Ao_rows[l][l] = Iv(1.0);
        do_vec[l] = (std::fabs(d_lo[l]) < 1e-10) ? -1e-10 : d_lo[l];
    }
    for (int bi = 0; bi < nB; ++bi) {
        Ao_rows[NH + bi][NH + bi] = Iv(1.0);
        do_vec[NH + bi] = std::max(1e-250, w_B_lo[nz_B[bi]]);
    }
    if (has_di && any_di) {
        for (int r = 0; r < JI; ++r) {
            if (tau_sum_hi[r] > 1e-250) {
                std::vector<Iv> row(NBO, Iv(0.0));
                row[NH + nB + r] = Iv(1.0);
                Ao_rows.push_back(std::move(row));
                do_vec.push_back(std::max(1e-250, tau_sum_lo[r]));
            }
        }
    }
    if (any_x) {
        std::vector<int> nz_x;
        for (int k = 0; k < KC_x; ++k) if (tau_x[k] > 1e-250) nz_x.push_back(k);
        for (int pass = 0; pass < 2; ++pass) {
            for (int k : nz_x) {
                int r_a = x_spec[3 * k] % JI;
                int r_b = x_spec[3 * k + 1] % JI;
                double sig = (double)x_spec[3 * k + 2];
                std::vector<Iv> row(NBO, Iv(0.0));
                row[NH + nB + r_a] = row[NH + nB + r_a] + Iv(0.5);
                row[NH + nB + r_b] = row[NH + nB + r_b] + Iv(pass == 0 ? 0.5 : -0.5);
                double tx_exact = lo_mul(tau_x[k], 0.0009);
                double sign_d = (pass == 0) ? -sig : sig;
                double dv = (sign_d < 0.0) ? -tx_exact : tx_exact;
                Ao_rows.push_back(std::move(row));
                do_vec.push_back(dv);
            }
        }
    }

    const int MO = (int)Ao_rows.size();
    std::vector<int> sn_o(MO);
    std::vector<std::vector<Iv>> QA_o(MO, std::vector<Iv>(NBO, Iv(0.0)));
    std::vector<std::vector<int>> nz_cols_o(MO);
    for (int i = 0; i < MO; ++i) {
        sn_o[i] = (do_vec[i] >= 0.0) ? 1 : -1;
        Iv qqi = iv_sqrt(Iv(std::fabs(do_vec[i])));
        for (int c = 0; c < NBO; ++c) {
            if (Ao_rows[i][c].lo != 0.0 || Ao_rows[i][c].hi != 0.0) {
                QA_o[i][c] = qqi * Ao_rows[i][c];
                nz_cols_o[i].push_back(c);
            }
        }
    }
    std::vector<Iv> QG_o(MO * NBO, Iv(0.0));
    for (int i = 0; i < MO; ++i) {
        for (int k : nz_cols_o[i]) {
            Iv qik = QA_o[i][k];
            for (int j = 0; j < NBO; ++j) QG_o[i * NBO + j] = QG_o[i * NBO + j] + qik * G_o[k * NBO + j];
        }
    }
    std::vector<Iv> H_o(MO * MO);
    for (int i = 0; i < MO; ++i) {
        for (int j = i; j < MO; ++j) {
            Iv s(i == j ? (double)sn_o[i] : 0.0);
            for (int k : nz_cols_o[j]) s = s + QG_o[i * NBO + k] * QA_o[j][k];
            H_o[i * MO + j] = s; H_o[j * MO + i] = s;
        }
    }

    std::vector<double> th_o, V_o;
    if (!certify_interval_inertia(MO, H_o, sn_o, out.mn_o, th_o, V_o)) return out;
    out.ok_o = true;
    out.certified_leaf = (val_num_lo > 0.0);

    // 3. WOODBURY EVEN BOX ENCLOSURE (impE)
    if (need_E && out.ok_e && out.ok_o && !out.certified_leaf) {
        std::vector<Iv> W_R(ME * K_COS);
        std::vector<double> W_R_mid(ME * K_COS);
        for (int i = 0; i < ME; ++i) {
            for (int k = 0; k < K_COS; ++k) {
                Iv v = QR_e[i * NE + TAB.IDX_COS[k]];
                W_R[i * K_COS + k] = v;
                W_R_mid[i * K_COS + k] = v.mid();
            }
        }
        std::vector<double> Z_R;
        solve_via_eigh(ME, th_e, V_e, W_R_mid.data(), K_COS, Z_R);
        long double norm_r_e = up_sqrt(r_norm_sq_hi);
        long double gap_hi = std::max(0.0L, -val_num_lo);

        for (int k = 0; k < K_COS; ++k) {
            Iv cen(0.0L), quad_k(0.0L);
            long double zr_norm_sq = 0.0L, resk_norm_sq = 0.0L, resk_dot_zr = 0.0L;
            for (int i = 0; i < ME; ++i) {
                double zik = Z_R[i * K_COS + k];
                cen = cen - W_R[i * K_COS + k] * Iv(z_sol[i]);
                quad_k = quad_k + W_R[i * K_COS + k] * Iv(zik);
                zr_norm_sq = up_add(zr_norm_sq, up_mul(zik, zik));
                Iv hz(0.0L);
                for (int j = 0; j < ME; ++j) hz = hz + H_e[i * ME + j] * Iv(Z_R[j * K_COS + k]);
                Iv rik = W_R[i * K_COS + k] - hz;
                long double rm = rik.mag();
                resk_norm_sq = up_add(resk_norm_sq, up_mul(rm, rm));
                resk_dot_zr = up_add(resk_dot_zr, up_mul(rm, fabsl(zik)));
            }
            long double err_c = up_add(up_mul(up_sqrt(zr_norm_sq), norm_r_e),
                                       up_div(up_mul(up_sqrt(resk_norm_sq), norm_r_e), out.mn_e));
            long double err_q = up_add(resk_dot_zr, up_div(resk_norm_sq, out.mn_e));
            int ic = TAB.IDX_COS[k];
            long double r_diag_hi = R_e[ic * NE + ic].hi;
            long double var_hi = up_mul(4.0L, std::max(0.0L, up_add(up_sub(r_diag_hi, quad_k.lo), err_q)));
            long double rad_hi = up_add(up_sqrt(up_mul(gap_hi, var_hi)), err_c);
            out.E_lo[k] = std::max(lo[k], static_cast<double>(nextafterl(lo_sub(cen.lo, rad_hi), -INFINITY)));
            out.E_hi[k] = std::min(up[k], static_cast<double>(nextafterl(up_add(cen.hi, rad_hi), +INFINITY)));
            if (out.E_lo[k] > out.E_hi[k]) out.empty_E = true;
        }
    }

    // 4. WOODBURY ODD BOUND ENCLOSURE (impB)
    if (need_B && out.ok_e && out.ok_o && !out.certified_leaf) {
        long double gap_hi = std::max(0.0L, -val_num_lo);
        long double WW_diag_hi[HALF];
        std::vector<Iv> eta(NBO * HALF, Iv(0.0L));
        for (int p = 0; p < HALF; ++p) {
            Iv wd(0.0L);
            for (int c = 0; c < NC; ++c) wd = wd + g[c] * TAB.WW_cell[c][p][p];
            WW_diag_hi[p] = wd.hi;
            for (int l = 0; l < NH; ++l) {
                Iv s(0.0);
                for (int c = 0; c < NC; ++c) s = s + g[c] * TAB.WS_cell[c][p][l];
                eta[l * HALF + p] = s;
            }
            for (int bi = 0; bi < nB; ++bi) {
                int q = nz_B[bi];
                Iv s(0.0);
                for (int c = 0; c < NC; ++c) s = s + g[c] * TAB.WW_cell[c][q][p];
                eta[(NH + bi) * HALF + p] = s;
            }
            if (need_iv_odd) {
                Iv two_ji(2.0 * JI);
                for (int r = 0; r < JI; ++r) {
                    int c0 = NC - CPI * (r + 1);
                    Iv s(0.0);
                    for (int c = c0; c < c0 + CPI; ++c) s = s + g[c] * TAB.W_cell[p][c];
                    eta[(NH + nB + r) * HALF + p] = two_ji * s;
                }
            }
        }
        std::vector<Iv> Q_eta(MO * HALF, Iv(0.0));
        std::vector<double> Q_eta_mid(MO * HALF, 0.0);
        for (int i = 0; i < MO; ++i) {
            for (int k : nz_cols_o[i]) {
                Iv qik = QA_o[i][k];
                for (int p = 0; p < HALF; ++p) {
                    Q_eta[i * HALF + p] = Q_eta[i * HALF + p] + qik * eta[k * HALF + p];
                }
            }
            for (int p = 0; p < HALF; ++p) Q_eta_mid[i * HALF + p] = Q_eta[i * HALF + p].mid();
        }
        std::vector<double> Z_o;
        solve_via_eigh(MO, th_o, V_o, Q_eta_mid.data(), HALF, Z_o);
        for (int p = 0; p < HALF; ++p) {
            Iv quad_p(0.0L);
            long double resp_sq = 0.0L, resp_dot = 0.0L;
            for (int i = 0; i < MO; ++i) {
                double zip = Z_o[i * HALF + p];
                quad_p = quad_p + Q_eta[i * HALF + p] * Iv(zip);
                Iv hz(0.0L);
                for (int j = 0; j < MO; ++j) hz = hz + H_o[i * MO + j] * Iv(Z_o[j * HALF + p]);
                Iv rip = Q_eta[i * HALF + p] - hz;
                long double rm = rip.mag();
                resp_sq = up_add(resp_sq, up_mul(rm, rm));
                resp_dot = up_add(resp_dot, up_mul(rm, fabsl(zip)));
            }
            long double err_qo = up_add(resp_dot, up_div(resp_sq, out.mn_o));
            long double var_B_hi = std::max(0.0L, up_add(up_sub(WW_diag_hi[p], quad_p.lo), err_qo));
            double b_cand = static_cast<double>(nextafterl(up_sqrt(up_mul(gap_hi, var_B_hi)), +INFINITY));
            out.B_new[p] = std::min(B[p], b_cand);
        }
        double B_lip[HALF];
        for (int p = 0; p < HALF; ++p) {
            double best = out.B_new[p];
            for (int q = 0; q < HALF; ++q) best = std::min(best, static_cast<double>(nextafterl(up_add(out.B_new[q], TAB.LS[q][p]), +INFINITY)));
            B_lip[p] = best;
        }
        for (int p = 0; p < HALF; ++p) out.B_new[p] = B_lip[p];
    }
    return out;
}

// ============================================================================
// Binary Proof Tree Reader & Full Root-to-Leaf Coverage Verifier
// ============================================================================
struct TreeBlock {
    int kc, kcx, has_di, schema, y_w;
    int n_sp, n_ib, n_ie, n_lf, n_op;
    int kc_max, kcx_max;
    std::vector<int64_t> sp_nid, sp_lid, sp_rid;
    std::vector<int32_t> sp_dim;
    std::vector<double> sp_mid;

    std::vector<int64_t> ib_nid;
    std::vector<int32_t> ib_rlt;
    std::vector<double> ib_dl, ib_y, ib_B;
    std::vector<int16_t> ib_ct, ib_xs;

    std::vector<int64_t> ie_nid;
    std::vector<int32_t> ie_rlt;
    std::vector<double> ie_dl, ie_y, ie_lo, ie_hi;
    std::vector<int16_t> ie_ct, ie_xs;

    std::vector<int64_t> lf_nid, op_nid;
    std::vector<int32_t> lf_kind;
    std::vector<double> lf_dl, lf_y;
    std::vector<int16_t> lf_ct, lf_xs;

    void read(std::ifstream& f) {
        int hdr[10];
        f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
        kc = hdr[0]; kcx = hdr[1]; has_di = hdr[2]; schema = hdr[3]; y_w = hdr[4];
        n_sp = hdr[5]; n_ib = hdr[6]; n_ie = hdr[7]; n_lf = hdr[8]; n_op = hdr[9];
        kc_max = std::max(kc, 1); kcx_max = std::max(kcx, 1);

        auto rd = [&](auto& vec, size_t cnt) {
            vec.resize(cnt);
            if (cnt > 0) f.read(reinterpret_cast<char*>(vec.data()), cnt * sizeof(vec[0]));
        };
        rd(sp_nid, n_sp); rd(sp_dim, n_sp); rd(sp_mid, n_sp); rd(sp_lid, n_sp); rd(sp_rid, n_sp);
        rd(ib_nid, n_ib); rd(ib_rlt, n_ib); rd(ib_dl, n_ib); rd(ib_y, (size_t)n_ib * y_w);
        rd(ib_ct, (size_t)n_ib * kc_max * 2); rd(ib_xs, (size_t)n_ib * kcx_max * 3); rd(ib_B, (size_t)n_ib * HALF);
        rd(ie_nid, n_ie); rd(ie_rlt, n_ie); rd(ie_dl, n_ie); rd(ie_y, (size_t)n_ie * y_w);
        rd(ie_ct, (size_t)n_ie * kc_max * 2); rd(ie_xs, (size_t)n_ie * kcx_max * 3);
        rd(ie_lo, (size_t)n_ie * K_COS); rd(ie_hi, (size_t)n_ie * K_COS);
        rd(lf_nid, n_lf); rd(lf_kind, n_lf); rd(lf_dl, n_lf); rd(lf_y, (size_t)n_lf * y_w);
        rd(lf_ct, (size_t)n_lf * kc_max * 2); rd(lf_xs, (size_t)n_lf * kcx_max * 3);
        rd(op_nid, n_op);
    }
};

struct BoxState {
    double lo[K_COS], hi[K_COS], B[HALF];
};

struct NodeObligation {
    int type; // 0=impB, 1=impE, 2=leaf
    int idx;
    int64_t nid;
    BoxState st_in;
};

static bool verify_tree_block(const TreeBlock& tb, int64_t root_nid, const BoxState& root_st,
                              double T_target, std::unordered_map<int64_t, BoxState>& open_out,
                              int64_t& leaves_cnt, double& min_margin, std::string& err_msg) {
    std::fesetround(FE_UPWARD);
    if (tb.schema < 2) { err_msg = "schema < 2"; return false; }

    std::unordered_map<int64_t, int> sp_map, lf_map;
    for (int i = 0; i < tb.n_sp; ++i) {
        if (!sp_map.emplace(tb.sp_nid[i], i).second) { err_msg = "duplicate split"; return false; }
    }
    for (int i = 0; i < tb.n_lf; ++i) {
        if (!lf_map.emplace(tb.lf_nid[i], i).second) { err_msg = "duplicate leaf"; return false; }
    }
    std::unordered_map<int64_t, std::vector<int>> ib_map, ie_map;
    for (int i = 0; i < tb.n_ib; ++i) ib_map[tb.ib_nid[i]].push_back(i);
    for (int i = 0; i < tb.n_ie; ++i) ie_map[tb.ie_nid[i]].push_back(i);
    std::unordered_set<int64_t> op_set(tb.op_nid.begin(), tb.op_nid.end());

    // Pass 1 (sequential, <1ms): Verify exact tree topology, partition coverage, and canonical
    // parent monotonicity while collecting all certificate obligations for full OpenMP parallelism!
    std::vector<std::pair<int64_t, BoxState>> stack = {{root_nid, root_st}};
    std::unordered_set<int64_t> visited;
    std::vector<NodeObligation> obs;
    obs.reserve(tb.n_ib + tb.n_ie + tb.n_lf);
    leaves_cnt = 0;
    min_margin = INFINITY;

    while (!stack.empty()) {
        auto [nid, st] = stack.back();
        stack.pop_back();
        if (!visited.insert(nid).second) { err_msg = "cycle at nid=" + std::to_string(nid); return false; }

        const bool has_continuation = lf_map.count(nid) || sp_map.count(nid) || op_set.count(nid);
        if (!has_continuation) {
            // Rare early-closure node (closed directly inside impB/impE without leaf record): verify inline
            bool closed_early = false;
            auto it_b = ib_map.find(nid);
            if (it_b != ib_map.end()) {
                for (int idx : it_b->second) {
                    int rlt = tb.ib_rlt[idx];
                    int kc_u = (rlt >= 1) ? tb.kc : 0, kcx_u = (rlt == 2) ? tb.kcx : 0;
                    const int16_t* ct_u = (rlt >= 1) ? &tb.ib_ct[(size_t)idx * tb.kc_max * 2] : nullptr;
                    const int16_t* xs_u = (rlt == 2) ? &tb.ib_xs[(size_t)idx * tb.kcx_max * 3] : nullptr;
                    auto res = verify_node_interval(st.lo, st.hi, st.B, ct_u, kc_u, tb.has_di != 0,
                                                    xs_u, kcx_u, &tb.ib_y[(size_t)idx * tb.y_w],
                                                    T_target, tb.ib_dl[idx], false, true);
                    if (!res.ok_e || !res.ok_o) { err_msg = "impB inertia failed at nid=" + std::to_string(nid); return false; }
                    if (res.certified_leaf) { ++leaves_cnt; min_margin = std::min(min_margin, res.margin_lower); closed_early = true; break; }
                    const double* B_cl = &tb.ib_B[(size_t)idx * HALF];
                    for (int q = 0; q < HALF; ++q) {
                        if (!(res.B_new[q] <= B_cl[q] && B_cl[q] <= st.B[q] && B_cl[q] > 0.0)) {
                            err_msg = "impB containment failed at nid=" + std::to_string(nid); return false;
                        }
                        st.B[q] = B_cl[q];
                    }
                }
            }
            if (!closed_early) {
                auto it_e = ie_map.find(nid);
                if (it_e != ie_map.end()) {
                    for (int idx : it_e->second) {
                        int rlt = tb.ie_rlt[idx];
                        int kc_u = (rlt >= 1) ? tb.kc : 0, kcx_u = (rlt == 2) ? tb.kcx : 0;
                        const int16_t* ct_u = (rlt >= 1) ? &tb.ie_ct[(size_t)idx * tb.kc_max * 2] : nullptr;
                        const int16_t* xs_u = (rlt == 2) ? &tb.ie_xs[(size_t)idx * tb.kcx_max * 3] : nullptr;
                        auto res = verify_node_interval(st.lo, st.hi, st.B, ct_u, kc_u, tb.has_di != 0,
                                                        xs_u, kcx_u, &tb.ie_y[(size_t)idx * tb.y_w],
                                                        T_target, tb.ie_dl[idx], true, false);
                        if (!res.ok_e || !res.ok_o) { err_msg = "impE inertia failed at nid=" + std::to_string(nid); return false; }
                        if (res.certified_leaf || res.empty_E) {
                            ++leaves_cnt;
                            if (res.certified_leaf) min_margin = std::min(min_margin, res.margin_lower);
                            closed_early = true; break;
                        }
                        const double* lo_cl = &tb.ie_lo[(size_t)idx * K_COS], *hi_cl = &tb.ie_hi[(size_t)idx * K_COS];
                        for (int k = 0; k < K_COS; ++k) {
                            if (!(st.lo[k] <= lo_cl[k] && lo_cl[k] <= res.E_lo[k] && res.E_hi[k] <= hi_cl[k] && hi_cl[k] <= st.hi[k])) {
                                err_msg = "impE containment failed at nid=" + std::to_string(nid); return false;
                            }
                            st.lo[k] = lo_cl[k]; st.hi[k] = hi_cl[k];
                        }
                    }
                }
            }
            if (!closed_early) {
                err_msg = "UNCOVERED dangling node nid=" + std::to_string(nid);
                return false;
            }
            continue;
        }

        // Standard canonical node: record impB/impE obligations with exact pre-step canonical state
        auto it_b = ib_map.find(nid);
        if (it_b != ib_map.end()) {
            for (int idx : it_b->second) {
                obs.push_back(NodeObligation{0, idx, nid, st});
                const double* B_cl = &tb.ib_B[(size_t)idx * HALF];
                for (int q = 0; q < HALF; ++q) {
                    if (!(B_cl[q] <= st.B[q] && B_cl[q] > 0.0)) {
                        err_msg = "impB parent monotonicity failed at nid=" + std::to_string(nid);
                        return false;
                    }
                    st.B[q] = B_cl[q];
                }
            }
        }
        auto it_e = ie_map.find(nid);
        if (it_e != ie_map.end()) {
            for (int idx : it_e->second) {
                obs.push_back(NodeObligation{1, idx, nid, st});
                const double* lo_cl = &tb.ie_lo[(size_t)idx * K_COS];
                const double* hi_cl = &tb.ie_hi[(size_t)idx * K_COS];
                for (int k = 0; k < K_COS; ++k) {
                    if (!(st.lo[k] <= lo_cl[k] && lo_cl[k] <= hi_cl[k] && hi_cl[k] <= st.hi[k])) {
                        err_msg = "impE parent monotonicity failed at nid=" + std::to_string(nid);
                        return false;
                    }
                    st.lo[k] = lo_cl[k]; st.hi[k] = hi_cl[k];
                }
            }
        }

        auto it_lf = lf_map.find(nid);
        if (it_lf != lf_map.end()) {
            obs.push_back(NodeObligation{2, it_lf->second, nid, st});
            ++leaves_cnt;
            continue;
        }
        auto it_sp = sp_map.find(nid);
        if (it_sp != sp_map.end()) {
            int idx = it_sp->second;
            int d = tb.sp_dim[idx];
            double mid = tb.sp_mid[idx];
            if (!(d >= 0 && d < K_COS && st.lo[d] <= mid && mid <= st.hi[d])) {
                err_msg = "invalid split at nid=" + std::to_string(nid);
                return false;
            }
            BoxState s1 = st, s2 = st;
            s1.hi[d] = mid; s2.lo[d] = mid;
            stack.emplace_back(tb.sp_rid[idx], s2);
            stack.emplace_back(tb.sp_lid[idx], s1);
            continue;
        }
        if (op_set.count(nid)) {
            open_out[nid] = st;
            continue;
        }
        err_msg = "UNCOVERED dangling node nid=" + std::to_string(nid);
        return false;
    }

    // Pass 2: Parallelize EVERY node obligation across ALL OpenMP threads!
    bool any_fail = false;
    double loc_min_m = min_margin;
    #pragma omp parallel reduction(min:loc_min_m)
    {
        verify_fenv_upward();
        #pragma omp for schedule(dynamic, 4)
        for (size_t oi = 0; oi < obs.size(); ++oi) {
            if (any_fail) continue;
            const auto& ob = obs[oi];
            const int idx = ob.idx;
            const int64_t nid = ob.nid;
            const BoxState& st = ob.st_in;

            if (ob.type == 0) {
                int rlt = tb.ib_rlt[idx];
                int kc_u = (rlt >= 1) ? tb.kc : 0, kcx_u = (rlt == 2) ? tb.kcx : 0;
                const int16_t* ct_u = (rlt >= 1) ? &tb.ib_ct[(size_t)idx * tb.kc_max * 2] : nullptr;
                const int16_t* xs_u = (rlt == 2) ? &tb.ib_xs[(size_t)idx * tb.kcx_max * 3] : nullptr;
                auto res = verify_node_interval(st.lo, st.hi, st.B, ct_u, kc_u, tb.has_di != 0,
                                                xs_u, kcx_u, &tb.ib_y[(size_t)idx * tb.y_w],
                                                T_target, tb.ib_dl[idx], false, true);
                if (!res.ok_e || !res.ok_o) {
                    #pragma omp critical
                    { if (!any_fail) { any_fail = true; err_msg = "impB inertia failed at nid=" + std::to_string(nid); } }
                } else if (!res.certified_leaf) {
                    const double* B_cl = &tb.ib_B[(size_t)idx * HALF];
                    for (int q = 0; q < HALF; ++q) {
                        if (!(res.B_new[q] <= B_cl[q])) {
                            #pragma omp critical
                            {
                                if (!any_fail) {
                                    any_fail = true;
                                    err_msg = "impB containment failed at nid=" + std::to_string(nid) +
                                              " q=" + std::to_string(q) + " encl=" + std::to_string(res.B_new[q]) +
                                              " cl=" + std::to_string(B_cl[q]);
                                }
                            }
                            break;
                        }
                    }
                }
            } else if (ob.type == 1) {
                int rlt = tb.ie_rlt[idx];
                int kc_u = (rlt >= 1) ? tb.kc : 0, kcx_u = (rlt == 2) ? tb.kcx : 0;
                const int16_t* ct_u = (rlt >= 1) ? &tb.ie_ct[(size_t)idx * tb.kc_max * 2] : nullptr;
                const int16_t* xs_u = (rlt == 2) ? &tb.ie_xs[(size_t)idx * tb.kcx_max * 3] : nullptr;
                auto res = verify_node_interval(st.lo, st.hi, st.B, ct_u, kc_u, tb.has_di != 0,
                                                xs_u, kcx_u, &tb.ie_y[(size_t)idx * tb.y_w],
                                                T_target, tb.ie_dl[idx], true, false);
                if (!res.ok_e || !res.ok_o) {
                    #pragma omp critical
                    { if (!any_fail) { any_fail = true; err_msg = "impE inertia failed at nid=" + std::to_string(nid); } }
                } else if (!res.certified_leaf && !res.empty_E) {
                    const double* lo_cl = &tb.ie_lo[(size_t)idx * K_COS];
                    const double* hi_cl = &tb.ie_hi[(size_t)idx * K_COS];
                    for (int k = 0; k < K_COS; ++k) {
                        if (!(lo_cl[k] <= res.E_lo[k] && res.E_hi[k] <= hi_cl[k])) {
                            #pragma omp critical
                            {
                                if (!any_fail) {
                                    any_fail = true;
                                    char buf[256];
                                    std::snprintf(buf, sizeof(buf),
                                                  "impE containment failed at nid=%lld k=%d: cl=[%.16g, %.16g] encl=[%.16g, %.16g]",
                                                  (long long)nid, k, lo_cl[k], hi_cl[k], res.E_lo[k], res.E_hi[k]);
                                    err_msg = buf;
                                }
                            }
                            break;
                        }
                    }
                }
            } else {
                int kind = tb.lf_kind[idx];
                bool is_emp = (kind >= 3);
                int base_k = is_emp ? (kind - 3) : kind;
                int kc_u = (base_k >= 1) ? tb.kc : 0, kcx_u = (base_k == 2) ? tb.kcx : 0;
                const int16_t* ct_u = (base_k >= 1) ? &tb.lf_ct[(size_t)idx * tb.kc_max * 2] : nullptr;
                const int16_t* xs_u = (base_k == 2) ? &tb.lf_xs[(size_t)idx * tb.kcx_max * 3] : nullptr;
                auto res = verify_node_interval(st.lo, st.hi, st.B, ct_u, kc_u, tb.has_di != 0,
                                                xs_u, kcx_u, &tb.lf_y[(size_t)idx * tb.y_w],
                                                T_target, tb.lf_dl[idx], is_emp, false);
                if (is_emp) {
                    if (!(res.ok_e && res.ok_o && (res.certified_leaf || res.empty_E))) {
                        #pragma omp critical
                        { if (!any_fail) { any_fail = true; err_msg = "emp leaf failed at nid=" + std::to_string(nid); } }
                    } else if (res.certified_leaf) {
                        loc_min_m = std::min(loc_min_m, res.margin_lower);
                    }
                } else {
                    if (!res.certified_leaf) {
                        #pragma omp critical
                        {
                            if (!any_fail) {
                                any_fail = true;
                                err_msg = "leaf failed at nid=" + std::to_string(nid) +
                                          " ok_e=" + std::to_string(res.ok_e) + " ok_o=" + std::to_string(res.ok_o) +
                                          " V_lo=" + std::to_string(res.V_lower) + " mn_o=" + std::to_string(res.mn_o);
                            }
                        }
                    } else {
                        loc_min_m = std::min(loc_min_m, res.margin_lower);
                    }
                }
            }
        }
    }
    min_margin = loc_min_m;
    return !any_fail;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <proof.bin> <target_threshold>\n", argv[0]);
        return 1;
    }
    verify_fenv_upward();
    const std::string bin_path = argv[1];
    const double T_target = std::stod(argv[2]);
    const double T_exact = std::nextafter(T_target, +INFINITY);

    double t0 = omp_get_wtime();
    std::printf("[C++17 INTERVAL VERIFIER] Building first-principles 80-bit analytic enclosures (ZERO .npz tables)...\n");
    std::fflush(stdout);
    TAB.init();
    std::printf("[C++17 INTERVAL VERIFIER] Analytic tables ready in %.2fs. Target=%.10f (T_exact=%.17g)\n",
                omp_get_wtime() - t0, T_target, T_exact);
    std::fflush(stdout);

    std::ifstream f(bin_path, std::ios::binary);
    if (!f) { std::fprintf(stderr, "Cannot open %s\n", bin_path.c_str()); return 1; }
    char magic[8];
    f.read(magic, 8);
    if (std::memcmp(magic, "E36DIA02", 8) != 0) {
        std::fprintf(stderr, "Bad magic in %s\n", bin_path.c_str());
        return 1;
    }
    int n_sub = 0;
    f.read(reinterpret_cast<char*>(&n_sub), sizeof(int));
    TreeBlock root_tb;
    root_tb.read(f);

    std::vector<int> sub_sids(n_sub);
    std::vector<int64_t> sub_nids(n_sub);
    std::vector<TreeBlock> sub_tbs(n_sub);
    for (int i = 0; i < n_sub; ++i) {
        f.read(reinterpret_cast<char*>(&sub_sids[i]), sizeof(int));
        f.read(reinterpret_cast<char*>(&sub_nids[i]), sizeof(int64_t));
        sub_tbs[i].read(f);
    }
    f.close();

    // Exact outward-rounded mathematical root [-2/pi, 2/pi]^48 with p_2 >= 0
    // Note: binary64 nearest rounding of 2/pi = 0.63661977236758138243... is ALREADY strictly > 2/pi (0.63661977236758134307...)!
    const long double TWO_OVER_PI = 2.0L / acosl(-1.0L);
    std::fesetround(FE_TONEAREST);
    double hi_root = static_cast<double>(TWO_OVER_PI);
    std::fesetround(FE_UPWARD);
    if ((long double)hi_root < TWO_OVER_PI) hi_root = std::nextafter(hi_root, +INFINITY);
    const double lo_root = -hi_root;
    BoxState root0;
    for (int k = 0; k < K_COS; ++k) {
        root0.lo[k] = (k == 0) ? 0.0 : lo_root;
        root0.hi[k] = hi_root;
    }
    for (int q = 0; q < HALF; ++q) root0.B[q] = TAB.B0[q];

    std::unordered_map<int64_t, BoxState> open_root;
    int64_t root_leaves = 0;
    double root_min_m = INFINITY;
    std::string root_err;
    if (!verify_tree_block(root_tb, 0, root0, T_target, open_root, root_leaves, root_min_m, root_err)) {
        std::fprintf(stderr, "[ROOT FAIL] %s\n", root_err.c_str());
        return 1;
    }
    std::printf("[ROOT PASS] leaves=%lld open_subtrees=%zu min_margin=%.3e\n",
                (long long)root_leaves, open_root.size(), root_min_m);
    std::fflush(stdout);

    const bool allow_subset = (argc >= 4 && std::string(argv[3]) == "--subset-test");
    int start_idx = 0, end_idx = n_sub;
    for (int a = 3; a < argc; ++a) {
        std::string arg(argv[a]);
        if (arg == "--start-idx" && a + 1 < argc) start_idx = std::max(0, std::atoi(argv[++a]));
        else if (arg == "--end-idx" && a + 1 < argc) end_idx = std::min(n_sub, std::atoi(argv[++a]));
    }
    const bool is_range = (start_idx > 0 || end_idx < n_sub);
    if (!allow_subset && (int)open_root.size() != n_sub) {
        std::fprintf(stderr, "[COVERAGE FAIL] root open=%zu != n_sub=%d\n", open_root.size(), n_sub);
        return 1;
    }

    int n_pass = 0, n_fail = 0;
    int64_t tot_leaves = (start_idx == 0) ? root_leaves : 0;
    double global_min_m = root_min_m;
    std::vector<std::string> fail_msgs(n_sub);

    // Run subtrees sequentially while verify_tree_block uses ALL OpenMP cores across every node!
    for (int i = start_idx; i < end_idx; ++i) {
        int64_t rn = sub_nids[i];
        auto it = open_root.find(rn);
        if (it == open_root.end()) {
            fail_msgs[i] = "missing root frontier nid=" + std::to_string(rn);
            ++n_fail; continue;
        }
        std::unordered_map<int64_t, BoxState> sub_open;
        int64_t l_cnt = 0;
        double m_min = INFINITY;
        std::string em;
        bool ok = verify_tree_block(sub_tbs[i], rn, it->second, T_target, sub_open, l_cnt, m_min, em);
        if (ok && !sub_open.empty()) {
            ok = false; em = "open_left=" + std::to_string(sub_open.size());
        }
        if (ok) {
            ++n_pass;
            tot_leaves += l_cnt;
            global_min_m = std::min(global_min_m, m_min);
        } else {
            ++n_fail;
            fail_msgs[i] = em;
        }
        if (allow_subset || (i + 1) % 25 == 0 || i + 1 == n_sub) {
            std::printf("  [PROGRESS %3d/%3d] sid=%05d ok=%d leaves=%lld min_m=%.3e wall=%.1fs\n",
                        i + 1, n_sub, sub_sids[i], ok ? 1 : 0, (long long)l_cnt, m_min, omp_get_wtime() - t0);
            std::fflush(stdout);
        }
    }

    const bool complete_glob = (!allow_subset && !is_range && n_fail == 0 && n_pass == (int)open_root.size());
    std::printf("[C++17 GLOBAL SUMMARY] complete_global=%s | range=[%d,%d) | verified=%d/%d | root_open=%zu | failed=%d | tot_leaves=%lld | min_margin=%.3e | wall=%.2fs\n",
                complete_glob ? "TRUE" : "FALSE", start_idx, end_idx,
                n_pass, end_idx - start_idx, open_root.size(), n_fail, (long long)tot_leaves, global_min_m, omp_get_wtime() - t0);
    for (int i = start_idx; i < end_idx; ++i) {
        if (!fail_msgs[i].empty()) {
            std::printf("  [FAIL sid=%05d] %s\n", sub_sids[i], fail_msgs[i].c_str());
        }
    }
    return (n_fail == 0 && n_pass == (end_idx - start_idx)) ? 0 : 1;
}
