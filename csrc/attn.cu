// Attention forward, causal or not. q, k, v, o: [BH, S, D] fp16, contiguous.
// Math is fp32 everywhere: the target card (GTX 1050, sm_61) runs fp16 arithmetic at 1/64 rate and has no tensor cores.
// scale_log2 = softmax_scale * log2(e), so the softmax can use exp2.
#include <cuda_fp16.h>

#define NEG_INF (-__int_as_float(0x7f800000))

// ---------------------------------------------------------------------------------------------------------------------
// v0: one thread per query row. K and V are read straight from global memory (every thread of a warp reads the same
// address, so the load is a broadcast). Online softmax, so it is "fused" and O(S) memory, but nothing is shared between
// threads and q[] plus acc[] need 2*D registers.
// ---------------------------------------------------------------------------------------------------------------------
template <int D>
__device__ __forceinline__ void row_per_thread(const half* __restrict__ q, const half* __restrict__ k,
                                               const half* __restrict__ v, half* __restrict__ o, int S,
                                               float scale_log2, int causal) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= S) return;
    const size_t base = (size_t)blockIdx.y * S * D;
    const half* qp = q + base + (size_t)row * D;
    const half* kb = k + base;
    const half* vb = v + base;

    float qr[D], acc[D];
#pragma unroll
    for (int d = 0; d < D; d++) {
        qr[d] = __half2float(qp[d]) * scale_log2;
        acc[d] = 0.f;
    }
    float m = NEG_INF, l = 0.f;
    const int end = causal ? row + 1 : S;
    for (int j = 0; j < end; j++) {
        const half2* kr = reinterpret_cast<const half2*>(kb + (size_t)j * D);
        float s = 0.f;
#pragma unroll
        for (int d = 0; d < D / 2; d++) {
            float2 kk = __half22float2(kr[d]);
            s += qr[2 * d] * kk.x + qr[2 * d + 1] * kk.y;
        }
        const float mn = fmaxf(m, s);
        const float a = exp2f(m - mn), p = exp2f(s - mn);
        l = l * a + p;
        const half2* vr = reinterpret_cast<const half2*>(vb + (size_t)j * D);
#pragma unroll
        for (int d = 0; d < D / 2; d++) {
            float2 vv = __half22float2(vr[d]);
            acc[2 * d] = acc[2 * d] * a + p * vv.x;
            acc[2 * d + 1] = acc[2 * d + 1] * a + p * vv.y;
        }
        m = mn;
    }
    half* op = o + base + (size_t)row * D;
    const float inv = 1.f / l;
#pragma unroll
    for (int d = 0; d < D; d++) op[d] = __float2half(acc[d] * inv);
}

// ---------------------------------------------------------------------------------------------------------------------
// v1: FlashAttention-style tiling. One block owns BM query rows. It walks over K/V in tiles of BN keys that all its
// threads share through shared memory, so each K/V element is read from global memory once per block instead of once
// per query row.
//   S = Q K^T     thread grid (BM/SR) x (BN/SC), each thread an SR x SC register tile
//   softmax       online: running max m, running sum l, rescale factor a = exp2(m_old - m_new)
//   O = a*O + P V thread grid (BM/OR) x (D/OC), each thread an OR x OC register tile
// Columns are strided across threads (col = tx + j*(BN/SC)) so consecutive lanes hit consecutive banks. Shared arrays
// are padded by one float so the transposing stores do not all land in one bank.
// SOFTMAX_PAR = false: BM threads each scan a whole row (v1). true: every thread takes a slice of a row and the row max
// and sum are combined with warp shuffles (v2, the change the profile asked for).
// ---------------------------------------------------------------------------------------------------------------------
template <int D, int BM, int BN, int NT, int SR, int SC, int OR, int OC, bool SOFTMAX_PAR>
__device__ __forceinline__ void flash_tiled(const half* __restrict__ q, const half* __restrict__ k,
                                            const half* __restrict__ v, half* __restrict__ o, int S,
                                            float scale_log2, int causal) {
    static_assert((BM / SR) * (BN / SC) == NT, "S tile mapping");
    static_assert((BM / OR) * (D / OC) == NT, "O tile mapping");
    static_assert(BM % BN == 0, "causal loop end assumes BN divides BM");
    constexpr int TPR = NT / BM;  // threads per row in the parallel softmax
    static_assert(!SOFTMAX_PAR || (TPR >= 1 && TPR <= 32 && (TPR & (TPR - 1)) == 0 && BN % TPR == 0), "softmax split");

    __shared__ float Qs[D][BM + 1];  // transposed, pre-scaled
    __shared__ float Ks[D][BN + 1];  // transposed
    __shared__ float Vs[BN][D];
    __shared__ float Ps[BM][BN + 1];
    __shared__ float m_s[BM], l_s[BM], a_s[BM];

    const int t = threadIdx.x;
    const int row0 = blockIdx.x * BM;
    const size_t base = (size_t)blockIdx.y * S * D;

    // Q tile -> Qs (half2 loads, coalesced)
    for (int e = t; e < BM * D / 2; e += NT) {
        const int r = e / (D / 2), c = 2 * (e % (D / 2));
        const float2 x = __half22float2(*reinterpret_cast<const half2*>(q + base + (size_t)(row0 + r) * D + c));
        Qs[c][r] = x.x * scale_log2;
        Qs[c + 1][r] = x.y * scale_log2;
    }
    for (int r = t; r < BM; r += NT) {
        m_s[r] = NEG_INF;
        l_s[r] = 0.f;
    }

    const int ty = t / (BN / SC), tx = t % (BN / SC);  // S phase
    const int oy = t / (D / OC), ox = t % (D / OC);    // O phase
    float acc[OR][OC];
#pragma unroll
    for (int i = 0; i < OR; i++)
#pragma unroll
        for (int j = 0; j < OC; j++) acc[i][j] = 0.f;

    const int kend = causal ? row0 + BM : S;
    for (int n0 = 0; n0 < kend; n0 += BN) {
        __syncthreads();  // the previous tile is no longer read
        for (int e = t; e < BN * D / 2; e += NT) {
            const int r = e / (D / 2), c = 2 * (e % (D / 2));
            const size_t g = base + (size_t)(n0 + r) * D + c;
            const float2 kk = __half22float2(*reinterpret_cast<const half2*>(k + g));
            Ks[c][r] = kk.x;
            Ks[c + 1][r] = kk.y;
            *reinterpret_cast<float2*>(&Vs[r][c]) = __half22float2(*reinterpret_cast<const half2*>(v + g));
        }
        __syncthreads();

        // S = Q K^T for this thread's SR x SC cells
        float s[SR][SC];
#pragma unroll
        for (int i = 0; i < SR; i++)
#pragma unroll
            for (int j = 0; j < SC; j++) s[i][j] = 0.f;
#pragma unroll 8
        for (int d = 0; d < D; d++) {
            float qv[SR], kv[SC];
#pragma unroll
            for (int i = 0; i < SR; i++) qv[i] = Qs[d][ty * SR + i];
#pragma unroll
            for (int j = 0; j < SC; j++) kv[j] = Ks[d][tx + j * (BN / SC)];
#pragma unroll
            for (int i = 0; i < SR; i++)
#pragma unroll
                for (int j = 0; j < SC; j++) s[i][j] += qv[i] * kv[j];
        }
#pragma unroll
        for (int i = 0; i < SR; i++)
#pragma unroll
            for (int j = 0; j < SC; j++) {
                const int r = ty * SR + i, c = tx + j * (BN / SC);
                Ps[r][c] = (causal && n0 + c > row0 + r) ? NEG_INF : s[i][j];
            }
        __syncthreads();

        // online softmax over this tile
        if (!SOFTMAX_PAR) {
            for (int r = t; r < BM; r += NT) {
                const float m_old = m_s[r];
                float mx = m_old;
                for (int j = 0; j < BN; j++) mx = fmaxf(mx, Ps[r][j]);
                float sum = 0.f;
                for (int j = 0; j < BN; j++) {
                    const float p = exp2f(Ps[r][j] - mx);
                    Ps[r][j] = p;
                    sum += p;
                }
                const float a = exp2f(m_old - mx);
                l_s[r] = l_s[r] * a + sum;
                m_s[r] = mx;
                a_s[r] = a;
            }
        } else {
            // TPR consecutive lanes share a row; lane `part` takes columns part, part+TPR, ...
            const int r = t / TPR, part = t % TPR;
            const float m_old = m_s[r];
            float mx = m_old;
#pragma unroll
            for (int j = part; j < BN; j += TPR) mx = fmaxf(mx, Ps[r][j]);
#pragma unroll
            for (int w = TPR / 2; w > 0; w /= 2) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, w));
            float sum = 0.f;
#pragma unroll
            for (int j = part; j < BN; j += TPR) {
                const float p = exp2f(Ps[r][j] - mx);
                Ps[r][j] = p;
                sum += p;
            }
#pragma unroll
            for (int w = TPR / 2; w > 0; w /= 2) sum += __shfl_xor_sync(0xffffffff, sum, w);
            if (part == 0) {
                const float a = exp2f(m_old - mx);
                l_s[r] = l_s[r] * a + sum;
                m_s[r] = mx;
                a_s[r] = a;
            }
        }
        __syncthreads();

        // O = a*O + P V
#pragma unroll
        for (int i = 0; i < OR; i++) {
            const float a = a_s[oy * OR + i];
#pragma unroll
            for (int j = 0; j < OC; j++) acc[i][j] *= a;
        }
#pragma unroll 4
        for (int n = 0; n < BN; n++) {
            float pv[OR], vv[OC];
#pragma unroll
            for (int i = 0; i < OR; i++) pv[i] = Ps[oy * OR + i][n];
#pragma unroll
            for (int j = 0; j < OC; j++) vv[j] = Vs[n][ox + j * (D / OC)];
#pragma unroll
            for (int i = 0; i < OR; i++)
#pragma unroll
                for (int j = 0; j < OC; j++) acc[i][j] += pv[i] * vv[j];
        }
    }

    // l_s was last written before the final __syncthreads above
#pragma unroll
    for (int i = 0; i < OR; i++) {
        const int r = oy * OR + i;
        const float inv = 1.f / l_s[r];
        half* op = o + base + (size_t)(row0 + r) * D;
#pragma unroll
        for (int j = 0; j < OC; j++) op[ox + j * (D / OC)] = __float2half(acc[i][j] * inv);
    }
}

#define ARGS                                                                                             \
    const half *__restrict__ q, const half *__restrict__ k, const half *__restrict__ v, half *__restrict__ o, \
        int S, float scale_log2, int causal
#define PASS q, k, v, o, S, scale_log2, causal

// Entry points (extern "C" so the Python loader can find them by name). Tile shapes and block sizes are mirrored in
// attnlab/cuda_attn.py.
//   D=64 : BM=64, BN=32, 256 threads; shared memory ~42 KB
//   D=128: BM=32, BN=16, 128 threads; shared memory ~36 KB (sm_61 allows 48 KB per block)
extern "C" {
__global__ void __launch_bounds__(128) naive_d64(ARGS) { row_per_thread<64>(PASS); }
__global__ void __launch_bounds__(128) naive_d128(ARGS) { row_per_thread<128>(PASS); }
__global__ void __launch_bounds__(256) flash_v1_d64(ARGS) { flash_tiled<64, 64, 32, 256, 4, 2, 4, 4, false>(PASS); }
__global__ void __launch_bounds__(128) flash_v1_d128(ARGS) { flash_tiled<128, 32, 16, 128, 2, 2, 4, 8, false>(PASS); }
__global__ void __launch_bounds__(256) flash_v2_d64(ARGS) { flash_tiled<64, 64, 32, 256, 4, 2, 4, 4, true>(PASS); }
__global__ void __launch_bounds__(128) flash_v2_d128(ARGS) { flash_tiled<128, 32, 16, 128, 2, 2, 4, 8, true>(PASS); }
// v3: bigger register tiles (fewer shared loads per FMA) where the tile sweep found it pays. D=128's best is v1's.
__global__ void __launch_bounds__(128) flash_v3_d64(ARGS) { flash_tiled<64, 64, 32, 128, 4, 4, 8, 4, false>(PASS); }
__global__ void __launch_bounds__(128) flash_v3_d128(ARGS) { flash_tiled<128, 32, 16, 128, 2, 2, 4, 8, false>(PASS); }
}

// bench/sweep_tiles.py builds one cubin per tile shape with -DSWEEP_D=... and calls this entry point.
#ifdef SWEEP_D
extern "C" __global__ void __launch_bounds__(SWEEP_NT) flash_sweep(ARGS) {
    flash_tiled<SWEEP_D, SWEEP_BM, SWEEP_BN, SWEEP_NT, SWEEP_SR, SWEEP_SC, SWEEP_OR, SWEEP_OC, false>(PASS);
}
#endif
