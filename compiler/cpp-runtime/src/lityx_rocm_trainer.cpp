// Lityx Neural AI (LAI1) — Resident Multi-GPU AMD ROCm / HIP + rocBLAS Trainer
// Compiled optionally into liblityx_rocm.so when hipcc is available (RX 6000/7000, MI100/MI200/MI300).
// Loaded dynamically at runtime via dlopen using the unified lx_gpu_* C ABI.

#include "lityx_gpu_trainer_abi.h"

#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace {

constexpr uint32_t LX_TOK_PAD = 0U;
constexpr float LX_Z_LOSS_COEFF = 1.0e-4f;

__device__ __forceinline__ uint64_t lx_xorshift64(uint64_t& st) {
    uint64_t x = st;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    st = x;
    return x * 2685821657736338717ULL;
}

__device__ __forceinline__ float lx_drop_mask(uint64_t seed, uint64_t idx, uint64_t thresh, float inv_keep) {
    uint64_t st = seed ^ (idx * 0x9E3779B97F4A7C15ULL + 0xBF58476D1CE4E5B9ULL);
    uint64_t r = lx_xorshift64(st) & 0xFFFFFFFFULL;
    return (r < thresh) ? inv_keep : 0.0f;
}

inline bool hip_ok(hipError_t err) { return err == hipSuccess; }

inline bool hip_check_launch(const char* tag) {
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        std::fprintf(stderr, "[ROCm] Kernel launch error (%s): %s\n", tag, hipGetErrorString(err));
        std::fflush(stderr);
        return false;
    }
    return true;
}

template <typename T>
bool alloc_dev(T** ptr, size_t count) {
    *ptr = nullptr;
    if (count == 0) return true;
    return hip_ok(hipMalloc(reinterpret_cast<void**>(ptr), count * sizeof(T)));
}

template <typename T>
void free_dev(T*& ptr) {
    if (ptr) {
        hipFree(ptr);
        ptr = nullptr;
    }
}

__global__ void emb_fwd_kernel(
    const float* __restrict__ tok_emb, const int* __restrict__ tokens,
    float* __restrict__ x_out, float* __restrict__ drop_mask,
    int BT, int D, int V, int use_drop, uint64_t seed, uint64_t drop_thresh, float inv_keep
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= BT * D) return;
    int bt = idx / D;
    int d = idx - bt * D;
    int tid = tokens[bt];
    if (tid < 0 || tid >= V) tid = 0;
    float val = tok_emb[static_cast<size_t>(tid) * D + d];
    if (use_drop) {
        float m = lx_drop_mask(seed, static_cast<uint64_t>(idx), drop_thresh, inv_keep);
        drop_mask[idx] = m;
        val *= m;
    }
    x_out[idx] = val;
}

__global__ void emb_bwd_kernel(
    const float* __restrict__ dx, const float* __restrict__ drop_mask,
    const int* __restrict__ tokens, float* __restrict__ d_tok_emb,
    int BT, int D, int V, int use_drop
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= BT * D) return;
    int bt = idx / D;
    int d = idx - bt * D;
    int tid = tokens[bt];
    if (tid < 0 || tid >= V) tid = 0;
    float g = dx[idx];
    if (use_drop) g *= drop_mask[idx];
    atomicAdd(&d_tok_emb[static_cast<size_t>(tid) * D + d], g);
}

__global__ void rmsnorm_fwd_kernel(
    const float* __restrict__ x, const float* __restrict__ w,
    float* __restrict__ out, float* __restrict__ inv_out,
    int BT, int D, float eps
) {
    extern __shared__ float smem[];
    int bt = blockIdx.x;
    if (bt >= BT) return;
    const float* xr = x + static_cast<size_t>(bt) * D;
    float* nr = out + static_cast<size_t>(bt) * D;
    float sq = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = xr[d];
        sq += v * v;
    }
    smem[threadIdx.x] = sq;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
        __syncthreads();
    }
    float inv = rsqrtf(smem[0] / static_cast<float>(D) + eps);
    if (threadIdx.x == 0) inv_out[bt] = inv;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        nr[d] = xr[d] * inv * w[d];
    }
}

__global__ void rmsnorm_bwd_kernel(
    const float* __restrict__ x, const float* __restrict__ dy,
    const float* __restrict__ w, const float* __restrict__ inv_rms,
    float* __restrict__ dw_partials, float* __restrict__ dx,
    int BT, int D
) {
    extern __shared__ float smem[];
    int bt = blockIdx.x;
    if (bt >= BT) return;
    const float* xr = x + static_cast<size_t>(bt) * D;
    const float* dyr = dy + static_cast<size_t>(bt) * D;
    float* dxr = dx + static_cast<size_t>(bt) * D;
    float inv = inv_rms[bt];
    float dot = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        dot += dyr[d] * w[d] * xr[d];
    }
    smem[threadIdx.x] = dot;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
        __syncthreads();
    }
    float coeff = (smem[0] * inv * inv) / static_cast<float>(D);
    int p_row = bt % 32;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float xval = xr[d];
        float dyval = dyr[d];
        dxr[d] += (dyval * w[d] - xval * coeff) * inv;
        atomicAdd(&dw_partials[static_cast<size_t>(p_row) * D + d], dyval * xval * inv);
    }
}

__global__ void reduce_rms_dw_kernel(float* __restrict__ partials, float* __restrict__ dw, int rows, int D) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    float sum = 0.0f;
    for (int r = 0; r < rows; ++r) {
        sum += partials[static_cast<size_t>(r) * D + d];
        partials[static_cast<size_t>(r) * D + d] = 0.0f;
    }
    dw[d] += sum;
}

__global__ void rope_fwd_kernel(
    float* __restrict__ q, float* __restrict__ k,
    const float* __restrict__ rope_cos, const float* __restrict__ rope_sin,
    int B, int T, int H, int HD
) {
    int half = HD >> 1;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * T * H * half) return;
    int i = idx % half;
    int tmp = idx / half;
    int h = tmp % H;
    tmp /= H;
    int t = tmp % T;
    int b = tmp / T;
    float c = rope_cos[t * half + i];
    float s = rope_sin[t * half + i];
    size_t off = (static_cast<size_t>(b * T + t) * H + h) * HD + (i << 1);
    float q0 = q[off], q1 = q[off + 1];
    q[off]     = q0 * c - q1 * s;
    q[off + 1] = q0 * s + q1 * c;
    float k0 = k[off], k1 = k[off + 1];
    k[off]     = k0 * c - k1 * s;
    k[off + 1] = k0 * s + k1 * c;
}

__global__ void rope_bwd_kernel(
    float* __restrict__ dq, float* __restrict__ dk,
    const float* __restrict__ rope_cos, const float* __restrict__ rope_sin,
    int B, int T, int H, int HD
) {
    int half = HD >> 1;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * T * H * half) return;
    int i = idx % half;
    int tmp = idx / half;
    int h = tmp % H;
    tmp /= H;
    int t = tmp % T;
    int b = tmp / T;
    float c = rope_cos[t * half + i];
    float s = rope_sin[t * half + i];
    size_t off = (static_cast<size_t>(b * T + t) * H + h) * HD + (i << 1);
    float gq0 = dq[off], gq1 = dq[off + 1];
    dq[off]     = gq0 * c + gq1 * s;
    dq[off + 1] = -gq0 * s + gq1 * c;
    float gk0 = dk[off], gk1 = dk[off + 1];
    dk[off]     = gk0 * c + gk1 * s;
    dk[off + 1] = -gk0 * s + gk1 * c;
}

__global__ void attn_fwd_kernel(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    float* __restrict__ ctx, int B, int T, int H, int HD, float scale
) {
    extern __shared__ float smem[];
    int block_id = blockIdx.x;
    int t = block_id % T;
    int tmp = block_id / T;
    int h = tmp % H;
    int b = tmp / H;
    const int D = H * HD;
    const float* qt = q + (static_cast<size_t>(b * T + t) * D) + h * HD;
    float* ct = ctx + (static_cast<size_t>(b * T + t) * D) + h * HD;
    for (int s = threadIdx.x; s <= t; s += blockDim.x) {
        const float* ks = k + (static_cast<size_t>(b * T + s) * D) + h * HD;
        float dot = 0.0f;
        for (int d = 0; d < HD; ++d) dot += qt[d] * ks[d];
        smem[s] = dot * scale;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float mx = smem[0];
        for (int s = 1; s <= t; ++s) if (smem[s] > mx) mx = smem[s];
        float sum = 0.0f;
        for (int s = 0; s <= t; ++s) { float e = expf(smem[s] - mx); smem[s] = e; sum += e; }
        float inv = 1.0f / (sum + 1e-12f);
        for (int s = 0; s <= t; ++s) smem[s] *= inv;
    }
    __syncthreads();
    for (int d = threadIdx.x; d < HD; d += blockDim.x) {
        float acc = 0.0f;
        for (int s = 0; s <= t; ++s) {
            const float* vs = v + (static_cast<size_t>(b * T + s) * D) + h * HD;
            acc += smem[s] * vs[d];
        }
        ct[d] = acc;
    }
}

__global__ void attn_bwd_dq_kernel(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ d_ctx, float* __restrict__ dq,
    int B, int T, int H, int HD, float scale
) {
    extern __shared__ float smem[];
    float* probs = smem;
    float* dscores = smem + T;
    int block_id = blockIdx.x;
    int t = block_id % T;
    int tmp = block_id / T;
    int h = tmp % H;
    int b = tmp / H;
    const int D = H * HD;
    const float* qt = q + (static_cast<size_t>(b * T + t) * D) + h * HD;
    const float* dct = d_ctx + (static_cast<size_t>(b * T + t) * D) + h * HD;
    float* dqt = dq + (static_cast<size_t>(b * T + t) * D) + h * HD;
    for (int s = threadIdx.x; s <= t; s += blockDim.x) {
        const float* ks = k + (static_cast<size_t>(b * T + s) * D) + h * HD;
        float dot = 0.0f;
        for (int d = 0; d < HD; ++d) dot += qt[d] * ks[d];
        probs[s] = dot * scale;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float mx = probs[0];
        for (int s = 1; s <= t; ++s) if (probs[s] > mx) mx = probs[s];
        float sum = 0.0f;
        for (int s = 0; s <= t; ++s) { float e = expf(probs[s] - mx); probs[s] = e; sum += e; }
        float inv = 1.0f / (sum + 1e-12f);
        for (int s = 0; s <= t; ++s) probs[s] *= inv;
    }
    __syncthreads();
    for (int s = threadIdx.x; s <= t; s += blockDim.x) {
        const float* vs = v + (static_cast<size_t>(b * T + s) * D) + h * HD;
        float dp = 0.0f;
        for (int d = 0; d < HD; ++d) dp += dct[d] * vs[d];
        dscores[s] = dp;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float mean_dp = 0.0f;
        for (int s = 0; s <= t; ++s) mean_dp += probs[s] * dscores[s];
        for (int s = 0; s <= t; ++s) dscores[s] = probs[s] * (dscores[s] - mean_dp) * scale;
    }
    __syncthreads();
    for (int d = threadIdx.x; d < HD; d += blockDim.x) {
        float acc = 0.0f;
        for (int s = 0; s <= t; ++s) {
            const float* ks = k + (static_cast<size_t>(b * T + s) * D) + h * HD;
            acc += dscores[s] * ks[d];
        }
        dqt[d] = acc;
    }
}

__global__ void attn_bwd_dkv_kernel(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ d_ctx, float* __restrict__ dk, float* __restrict__ dv,
    int B, int T, int H, int HD, float scale
) {
    extern __shared__ float smem[];
    float* probs = smem;
    float* dscores = smem + T;
    int block_id = blockIdx.x;
    int t = block_id % T;
    int tmp = block_id / T;
    int h = tmp % H;
    int b = tmp / H;
    const int D = H * HD;
    const float* qt = q + (static_cast<size_t>(b * T + t) * D) + h * HD;
    const float* dct = d_ctx + (static_cast<size_t>(b * T + t) * D) + h * HD;
    for (int s = threadIdx.x; s <= t; s += blockDim.x) {
        const float* ks = k + (static_cast<size_t>(b * T + s) * D) + h * HD;
        float dot = 0.0f;
        for (int d = 0; d < HD; ++d) dot += qt[d] * ks[d];
        probs[s] = dot * scale;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float mx = probs[0];
        for (int s = 1; s <= t; ++s) if (probs[s] > mx) mx = probs[s];
        float sum = 0.0f;
        for (int s = 0; s <= t; ++s) { float e = expf(probs[s] - mx); probs[s] = e; sum += e; }
        float inv = 1.0f / (sum + 1e-12f);
        for (int s = 0; s <= t; ++s) probs[s] *= inv;
    }
    __syncthreads();
    for (int s = threadIdx.x; s <= t; s += blockDim.x) {
        const float* vs = v + (static_cast<size_t>(b * T + s) * D) + h * HD;
        float dp = 0.0f;
        for (int d = 0; d < HD; ++d) dp += dct[d] * vs[d];
        dscores[s] = dp;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float mean_dp = 0.0f;
        for (int s = 0; s <= t; ++s) mean_dp += probs[s] * dscores[s];
        for (int s = 0; s <= t; ++s) dscores[s] = probs[s] * (dscores[s] - mean_dp) * scale;
    }
    __syncthreads();
    for (int s = threadIdx.x; s <= t; s += blockDim.x) {
        float p = probs[s];
        float ds = dscores[s];
        float* dks = dk + (static_cast<size_t>(b * T + s) * D) + h * HD;
        float* dvs = dv + (static_cast<size_t>(b * T + s) * D) + h * HD;
        for (int d = 0; d < HD; ++d) {
            atomicAdd(&dks[d], ds * qt[d]);
            atomicAdd(&dvs[d], p * dct[d]);
        }
    }
}

__global__ void swiglu_fwd_kernel(const float* gate, const float* up, float* silu_gate, float* ffn_act, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = gate[i];
    float gc = fmaxf(-30.0f, fminf(30.0f, g));
    float sig = 1.0f / (1.0f + expf(-gc));
    float sg = g * sig;
    silu_gate[i] = sg;
    ffn_act[i] = sg * up[i];
}

__global__ void swiglu_bwd_kernel(const float* gate, const float* up, const float* silu_gate,
                                  const float* d_ffn_act, float* d_gate, float* d_up, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = gate[i];
    float gc = fmaxf(-30.0f, fminf(30.0f, g));
    float sig = 1.0f / (1.0f + expf(-gc));
    float dsilu_dg = sig * (1.0f + gc * (1.0f - sig));
    float df = d_ffn_act[i];
    d_up[i] = df * silu_gate[i];
    d_gate[i] = (df * up[i]) * dsilu_dg;
}

__global__ void residual_add_drop_kernel(const float* x_in, const float* proj, float* x_out, float* drop_mask,
                                         int n, int use_drop, uint64_t seed, uint64_t drop_thresh, float inv_keep) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (use_drop) {
        float m = lx_drop_mask(seed, static_cast<uint64_t>(i), drop_thresh, inv_keep);
        drop_mask[i] = m;
        x_out[i] = x_in[i] + proj[i] * m;
    } else {
        x_out[i] = x_in[i] + proj[i];
    }
}

__global__ void mask_mul_kernel(const float* dx, const float* mask, float* out, int n, int use_drop) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = use_drop ? (dx[i] * mask[i]) : dx[i];
}

__global__ void vec_add_inplace_kernel(float* dst, const float* src, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

__global__ void vec_scale_inplace_kernel(float* dst, float scale, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] *= scale;
}

__global__ void compute_pos_weights_kernel(
    const int* tokens, const int* lens, const int* plens, const uint8_t* mask, int has_mask,
    float* pos_w, float* seq_total_w, int B, int T
) {
    int b = blockIdx.x;
    if (b >= B) return;
    int len = lens[b];
    int plen = plens[b];
    if (len > T) len = T;
    if (plen < 0) plen = 0;
    float total = 0.0f;
    for (int t = 0; t < T; ++t) {
        float w = 0.0f;
        if (t + 1 < len && tokens[b * T + t + 1] != static_cast<int>(LX_TOK_PAD)) {
            if (has_mask && mask) {
                w = mask[b * T + t + 1] ? 1.0f : 0.0f;
            } else {
                w = (t + 1 >= plen) ? 1.0f : 0.0f;
            }
        }
        pos_w[b * T + t] = w;
        total += w;
    }
    seq_total_w[b] = (total > 0.0f) ? total : 1.0f;
}

__global__ void ce_zloss_kernel(
    const float* __restrict__ logits, const int* __restrict__ tokens,
    const float* __restrict__ pos_w, const float* __restrict__ seq_total_w,
    float* __restrict__ d_logits, double* __restrict__ out_loss,
    int B, int T, int V, float label_smoothing, int write_grad
) {
    __shared__ float smem_max[256];
    __shared__ float smem_sum[256];
    __shared__ float smem_sh[256];
    int bt = blockIdx.x;
    int b = bt / T;
    int t = bt - b * T;
    float pw = pos_w[bt];
    float tw = seq_total_w[b];
    float* dlr = d_logits + static_cast<size_t>(bt) * V;
    if (pw <= 0.0f || t + 1 >= T) {
        if (write_grad) {
            for (int v = threadIdx.x; v < V; v += blockDim.x) dlr[v] = 0.0f;
        }
        return;
    }
    const float* lr = logits + static_cast<size_t>(bt) * V;
    int target = tokens[bt + 1];
    if (target < 0 || target >= V) target = 0;

    float lm = -1e30f;
    for (int v = threadIdx.x; v < V; v += blockDim.x) if (lr[v] > lm) lm = lr[v];
    smem_max[threadIdx.x] = lm;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s && smem_max[threadIdx.x + s] > smem_max[threadIdx.x])
            smem_max[threadIdx.x] = smem_max[threadIdx.x + s];
        __syncthreads();
    }
    float max_l = smem_max[0];
    float se = 0.0f, ssh = 0.0f;
    for (int v = threadIdx.x; v < V; v += blockDim.x) {
        float sh = lr[v] - max_l;
        float e = expf(sh);
        se += e;
        ssh += sh;
        if (write_grad) dlr[v] = e;
    }
    smem_sum[threadIdx.x] = se;
    smem_sh[threadIdx.x] = ssh;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            smem_sum[threadIdx.x] += smem_sum[threadIdx.x + s];
            smem_sh[threadIdx.x] += smem_sh[threadIdx.x + s];
        }
        __syncthreads();
    }
    float sum_e = smem_sum[0];
    float sum_sh = smem_sh[0];
    float w = pw / tw;
    float inv_s = 1.0f / (sum_e + 1e-12f);
    float log_z = logf(sum_e + 1e-12f);
    float log_z_full = max_l + log_z;
    float z_clamp = fmaxf(-15.0f, fminf(15.0f, log_z_full));

    if (threadIdx.x == 0) {
        float tgt_sh = lr[target] - max_l;
        float mean_sh = sum_sh / static_cast<float>(V);
        double nll = static_cast<double>(log_z) -
                     (1.0 - static_cast<double>(label_smoothing)) * static_cast<double>(tgt_sh) -
                     static_cast<double>(label_smoothing) * static_cast<double>(mean_sh);
        if (nll < 0.0) nll = 0.0;
        double z_loss = static_cast<double>(LX_Z_LOSS_COEFF) * static_cast<double>(z_clamp) * static_cast<double>(z_clamp);
        atomicAdd(out_loss, static_cast<double>(w) * (nll + z_loss));
    }
    if (write_grad) {
        float z_grad_factor = 1.0f + 2.0f * LX_Z_LOSS_COEFF * z_clamp;
        float ls_other = label_smoothing / static_cast<float>(V);
        float ls_target = 1.0f - label_smoothing + ls_other;
        float base_neg = w * ls_other;
        float w_inv_s = w * inv_s * z_grad_factor;
        for (int v = threadIdx.x; v < V; v += blockDim.x) {
            dlr[v] = dlr[v] * w_inv_s - base_neg;
        }
        __syncthreads();
        if (threadIdx.x == 0) dlr[target] -= w * (ls_target - ls_other);
    }
}

__global__ void adamw_ema_kernel(
    float* W, const float* G, float* M, float* V, float* EMA, const float* WD_mask, size_t n,
    float clip_scale, float beta1, float beta2, float inv_bc1, float inv_bc2,
    float lr, float wd, float eps, int use_ema, float ema_decay
) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = G[i] * clip_scale;
    float m = beta1 * M[i] + (1.0f - beta1) * g;
    float v = beta2 * V[i] + (1.0f - beta2) * (g * g);
    M[i] = m;
    V[i] = v;
    float m_hat = m * inv_bc1;
    float v_hat = v * inv_bc2;
    float w_val = W[i];
    if (WD_mask[i] > 0.5f && wd > 0.0f) w_val -= lr * wd * w_val;
    w_val -= lr * m_hat / (sqrtf(v_hat) + eps);
    W[i] = w_val;
    if (use_ema && EMA) EMA[i] = ema_decay * EMA[i] + (1.0f - ema_decay) * w_val;
}

struct RocmLayerActs {
    float *x_in = nullptr, *x_norm1 = nullptr, *inv_rms1 = nullptr;
    float *q = nullptr, *k = nullptr, *v = nullptr, *attn_ctx = nullptr, *drop_att = nullptr;
    float *x_mid = nullptr, *x_norm2 = nullptr, *inv_rms2 = nullptr;
    float *gate = nullptr, *up = nullptr, *silu_gate = nullptr, *ffn_act = nullptr, *drop_ffn = nullptr;
};

struct RocmGpuState {
    int dev_id = 0;
    int p2p_to_0 = 0;
    rocblas_handle handle = nullptr;
    float *d_W = nullptr, *d_G = nullptr, *d_M = nullptr, *d_V = nullptr;
    float *d_EMA = nullptr, *d_WD_mask = nullptr, *d_G_peer = nullptr;
    float *d_rope_cos = nullptr, *d_rope_sin = nullptr;
    int *d_tokens = nullptr, *d_lens = nullptr, *d_plens = nullptr;
    uint8_t* d_loss_mask = nullptr;
    float *d_pos_w = nullptr, *d_seq_total_w = nullptr;
    double* d_loss = nullptr;
    float *d_x = nullptr, *d_emb_drop = nullptr, *d_attn_proj = nullptr, *d_ffn_out = nullptr;
    float *d_x_before_final = nullptr, *d_x_final = nullptr, *d_inv_rms_final = nullptr;
    float *d_logits = nullptr, *d_d_logits = nullptr, *d_dx_final = nullptr, *d_dx = nullptr;
    float *d_d_x_mid = nullptr, *d_d_ffn_act = nullptr, *d_d_gate = nullptr, *d_d_up = nullptr;
    float *d_d_x_norm2 = nullptr, *d_d_ctx = nullptr, *d_dq = nullptr, *d_dk = nullptr, *d_dv = nullptr;
    float *d_d_x_norm1 = nullptr, *d_rms_dw_partials = nullptr;
    std::vector<RocmLayerActs> acts;
};

struct RocmTrainerCtx {
    int n_gpus = 1, L = 0, D = 0, H = 0, HD = 0, F = 0, V = 0, max_T = 0, max_micro_bs = 1;
    int use_ema_alloc = 0;
    float norm_eps = 1e-5f;
    size_t total_params = 0;
    std::vector<size_t> t_offsets, t_sizes;
    std::vector<float> h_wd_mask, h_sync_buf;
    std::vector<RocmGpuState> gpus;
};

inline bool sgemm_rm(rocblas_handle h, int op, const float* A, const float* B, float* C,
                     int M, int N, int K, bool accumulate) {
    const float alpha = 1.0f;
    const float beta = accumulate ? 1.0f : 0.0f;
    rocblas_operation ta = (op == 1) ? rocblas_operation_transpose : rocblas_operation_none;
    rocblas_operation tb = (op == 2) ? rocblas_operation_transpose : rocblas_operation_none;
    int lda = (op == 1) ? K : N;
    int ldb = (op == 2) ? M : K;
    return rocblas_sgemm(h, ta, tb, N, M, K, &alpha, B, lda, A, ldb, &beta, C, N) == rocblas_status_success;
}

void destroy_gpu(RocmGpuState& gs) {
    hipSetDevice(gs.dev_id);
    free_dev(gs.d_W); free_dev(gs.d_G); free_dev(gs.d_M); free_dev(gs.d_V);
    free_dev(gs.d_EMA); free_dev(gs.d_WD_mask); free_dev(gs.d_G_peer);
    free_dev(gs.d_rope_cos); free_dev(gs.d_rope_sin);
    free_dev(gs.d_tokens); free_dev(gs.d_lens); free_dev(gs.d_plens); free_dev(gs.d_loss_mask);
    free_dev(gs.d_pos_w); free_dev(gs.d_seq_total_w); free_dev(gs.d_loss);
    free_dev(gs.d_x); free_dev(gs.d_emb_drop); free_dev(gs.d_attn_proj); free_dev(gs.d_ffn_out);
    free_dev(gs.d_x_before_final); free_dev(gs.d_x_final); free_dev(gs.d_inv_rms_final);
    free_dev(gs.d_logits); free_dev(gs.d_d_logits); free_dev(gs.d_dx_final); free_dev(gs.d_dx);
    free_dev(gs.d_d_x_mid); free_dev(gs.d_d_ffn_act); free_dev(gs.d_d_gate); free_dev(gs.d_d_up);
    free_dev(gs.d_d_x_norm2); free_dev(gs.d_d_ctx); free_dev(gs.d_dq); free_dev(gs.d_dk); free_dev(gs.d_dv);
    free_dev(gs.d_d_x_norm1); free_dev(gs.d_rms_dw_partials);
    for (auto& ac : gs.acts) {
        free_dev(ac.x_in); free_dev(ac.x_norm1); free_dev(ac.inv_rms1);
        free_dev(ac.q); free_dev(ac.k); free_dev(ac.v); free_dev(ac.attn_ctx); free_dev(ac.drop_att);
        free_dev(ac.x_mid); free_dev(ac.x_norm2); free_dev(ac.inv_rms2);
        free_dev(ac.gate); free_dev(ac.up); free_dev(ac.silu_gate); free_dev(ac.ffn_act); free_dev(ac.drop_ffn);
    }
    gs.acts.clear();
    if (gs.handle) { rocblas_destroy_handle(gs.handle); gs.handle = nullptr; }
}

bool run_micro_batch(
    RocmTrainerCtx& ctx, RocmGpuState& gs, int B, int T,
    const int* h_tokens, const int* h_lens, const int* h_plens, const uint8_t* h_mask, int has_mask,
    float label_smoothing, float dropout_rate, uint64_t drop_seed,
    int do_backward, int use_ema_weights, double& out_loss_sum
) {
    if (B <= 0 || T < 2) return true;
    const int D = ctx.D, H = ctx.H, HD = ctx.HD, F = ctx.F, V = ctx.V, L = ctx.L, BT = B * T;
    const float scale = 1.0f / sqrtf(static_cast<float>(HD));
    const float* W_base = (use_ema_weights && gs.d_EMA) ? gs.d_EMA : gs.d_W;
    const bool use_drop = (do_backward && dropout_rate > 0.001f);
    const float keep_p = 1.0f - std::min(0.45f, dropout_rate);
    const float inv_keep = 1.0f / keep_p;
    const uint64_t drop_thresh = static_cast<uint64_t>(keep_p * static_cast<double>(0xFFFFFFFFU));

    if (!hip_ok(hipMemcpy(gs.d_tokens, h_tokens, static_cast<size_t>(BT) * sizeof(int), hipMemcpyHostToDevice))) return false;
    if (!hip_ok(hipMemcpy(gs.d_lens, h_lens, static_cast<size_t>(B) * sizeof(int), hipMemcpyHostToDevice))) return false;
    if (!hip_ok(hipMemcpy(gs.d_plens, h_plens, static_cast<size_t>(B) * sizeof(int), hipMemcpyHostToDevice))) return false;
    if (has_mask && h_mask) {
        if (!hip_ok(hipMemcpy(gs.d_loss_mask, h_mask, static_cast<size_t>(BT) * sizeof(uint8_t), hipMemcpyHostToDevice))) return false;
    }
    if (!hip_ok(hipMemset(gs.d_loss, 0, sizeof(double)))) return false;

    const float* tok_emb = W_base + ctx.t_offsets[0];
    const float* rms_final = W_base + ctx.t_offsets[1];
    float* d_tok_emb = gs.d_G + ctx.t_offsets[0];
    float* d_rms_final = gs.d_G + ctx.t_offsets[1];

    emb_fwd_kernel<<<(BT * D + 255) / 256, 256>>>(tok_emb, gs.d_tokens, gs.d_x, gs.d_emb_drop, BT, D, V,
                                                  use_drop ? 1 : 0, drop_seed ^ 0x1111ULL, drop_thresh, inv_keep);
    if (!hip_check_launch("emb_fwd_kernel")) return false;

    const int half = HD >> 1;
    const int rope_total = B * T * H * half;
    const int attn_blocks = B * H * T;
    const size_t fwd_smem = static_cast<size_t>(T) * sizeof(float);
    const size_t bwd_smem = static_cast<size_t>(2 * T) * sizeof(float);
    const size_t rms_smem = 256 * sizeof(float);
    const int rms_rows = std::min(BT, 32);

    for (int l = 0; l < L; ++l) {
        const size_t base = 2 + static_cast<size_t>(l) * 9;
        auto& ac = gs.acts[l];
        if (!hip_ok(hipMemcpy(ac.x_in, gs.d_x, static_cast<size_t>(BT) * D * sizeof(float), hipMemcpyDeviceToDevice))) return false;
        rmsnorm_fwd_kernel<<<BT, 256, rms_smem>>>(ac.x_in, W_base + ctx.t_offsets[base + 0], ac.x_norm1, ac.inv_rms1, BT, D, ctx.norm_eps);
        if (!sgemm_rm(gs.handle, 1, ac.x_norm1, W_base + ctx.t_offsets[base + 1], ac.q, BT, D, D, false)) return false;
        if (!sgemm_rm(gs.handle, 1, ac.x_norm1, W_base + ctx.t_offsets[base + 2], ac.k, BT, D, D, false)) return false;
        if (!sgemm_rm(gs.handle, 1, ac.x_norm1, W_base + ctx.t_offsets[base + 3], ac.v, BT, D, D, false)) return false;
        rope_fwd_kernel<<<(rope_total + 255) / 256, 256>>>(ac.q, ac.k, gs.d_rope_cos, gs.d_rope_sin, B, T, H, HD);
        attn_fwd_kernel<<<attn_blocks, 128, fwd_smem>>>(ac.q, ac.k, ac.v, ac.attn_ctx, B, T, H, HD, scale);
        if (!sgemm_rm(gs.handle, 1, ac.attn_ctx, W_base + ctx.t_offsets[base + 4], gs.d_attn_proj, BT, D, D, false)) return false;
        residual_add_drop_kernel<<<(BT * D + 255) / 256, 256>>>(ac.x_in, gs.d_attn_proj, ac.x_mid, ac.drop_att, BT * D,
                                                                use_drop ? 1 : 0, drop_seed ^ ((uint64_t)(l + 1) * 0x22223333ULL), drop_thresh, inv_keep);
        rmsnorm_fwd_kernel<<<BT, 256, rms_smem>>>(ac.x_mid, W_base + ctx.t_offsets[base + 5], ac.x_norm2, ac.inv_rms2, BT, D, ctx.norm_eps);
        if (!sgemm_rm(gs.handle, 1, ac.x_norm2, W_base + ctx.t_offsets[base + 6], ac.gate, BT, F, D, false)) return false;
        if (!sgemm_rm(gs.handle, 1, ac.x_norm2, W_base + ctx.t_offsets[base + 7], ac.up, BT, F, D, false)) return false;
        swiglu_fwd_kernel<<<(BT * F + 255) / 256, 256>>>(ac.gate, ac.up, ac.silu_gate, ac.ffn_act, BT * F);
        if (!sgemm_rm(gs.handle, 1, ac.ffn_act, W_base + ctx.t_offsets[base + 8], gs.d_ffn_out, BT, D, F, false)) return false;
        residual_add_drop_kernel<<<(BT * D + 255) / 256, 256>>>(ac.x_mid, gs.d_ffn_out, gs.d_x, ac.drop_ffn, BT * D,
                                                                use_drop ? 1 : 0, drop_seed ^ ((uint64_t)(l + 1) * 0x44445555ULL), drop_thresh, inv_keep);
    }

    if (!hip_ok(hipMemcpy(gs.d_x_before_final, gs.d_x, static_cast<size_t>(BT) * D * sizeof(float), hipMemcpyDeviceToDevice))) return false;
    rmsnorm_fwd_kernel<<<BT, 256, rms_smem>>>(gs.d_x_before_final, rms_final, gs.d_x_final, gs.d_inv_rms_final, BT, D, ctx.norm_eps);
    if (!sgemm_rm(gs.handle, 1, gs.d_x_final, tok_emb, gs.d_logits, BT, V, D, false)) return false;

    compute_pos_weights_kernel<<<B, 1>>>(gs.d_tokens, gs.d_lens, gs.d_plens, gs.d_loss_mask, has_mask, gs.d_pos_w, gs.d_seq_total_w, B, T);
    ce_zloss_kernel<<<BT, 256>>>(gs.d_logits, gs.d_tokens, gs.d_pos_w, gs.d_seq_total_w, gs.d_d_logits, gs.d_loss, B, T, V, label_smoothing, do_backward);
    if (!hip_check_launch("ce_zloss_kernel")) return false;

    double mb_loss = 0.0;
    if (!hip_ok(hipMemcpy(&mb_loss, gs.d_loss, sizeof(double), hipMemcpyDeviceToHost))) return false;
    out_loss_sum += mb_loss;
    if (!do_backward) return true;

    if (!sgemm_rm(gs.handle, 0, gs.d_d_logits, tok_emb, gs.d_dx_final, BT, D, V, false)) return false;
    if (!sgemm_rm(gs.handle, 2, gs.d_d_logits, gs.d_x_final, d_tok_emb, V, D, BT, true)) return false;
    if (!hip_ok(hipMemset(gs.d_dx, 0, static_cast<size_t>(BT) * D * sizeof(float)))) return false;
    rmsnorm_bwd_kernel<<<BT, 256, rms_smem>>>(gs.d_x_before_final, gs.d_dx_final, rms_final, gs.d_inv_rms_final, gs.d_rms_dw_partials, gs.d_dx, BT, D);
    reduce_rms_dw_kernel<<<(D + 255) / 256, 256>>>(gs.d_rms_dw_partials, d_rms_final, rms_rows, D);

    for (int l = L - 1; l >= 0; --l) {
        const size_t base = 2 + static_cast<size_t>(l) * 9;
        auto& ac = gs.acts[l];
        mask_mul_kernel<<<(BT * D + 255) / 256, 256>>>(gs.d_dx, ac.drop_ffn, gs.d_ffn_out, BT * D, use_drop ? 1 : 0);
        if (!sgemm_rm(gs.handle, 0, gs.d_ffn_out, W_base + ctx.t_offsets[base + 8], gs.d_d_ffn_act, BT, F, D, false)) return false;
        if (!sgemm_rm(gs.handle, 2, gs.d_ffn_out, ac.ffn_act, gs.d_G + ctx.t_offsets[base + 8], D, F, BT, true)) return false;
        swiglu_bwd_kernel<<<(BT * F + 255) / 256, 256>>>(ac.gate, ac.up, ac.silu_gate, gs.d_d_ffn_act, gs.d_d_gate, gs.d_d_up, BT * F);
        if (!sgemm_rm(gs.handle, 0, gs.d_d_gate, W_base + ctx.t_offsets[base + 6], gs.d_d_x_norm2, BT, D, F, false)) return false;
        if (!sgemm_rm(gs.handle, 2, gs.d_d_gate, ac.x_norm2, gs.d_G + ctx.t_offsets[base + 6], F, D, BT, true)) return false;
        if (!sgemm_rm(gs.handle, 0, gs.d_d_up, W_base + ctx.t_offsets[base + 7], gs.d_d_x_norm2, BT, D, F, true)) return false;
        if (!sgemm_rm(gs.handle, 2, gs.d_d_up, ac.x_norm2, gs.d_G + ctx.t_offsets[base + 7], F, D, BT, true)) return false;
        if (!hip_ok(hipMemcpy(gs.d_d_x_mid, gs.d_dx, static_cast<size_t>(BT) * D * sizeof(float), hipMemcpyDeviceToDevice))) return false;
        rmsnorm_bwd_kernel<<<BT, 256, rms_smem>>>(ac.x_mid, gs.d_d_x_norm2, W_base + ctx.t_offsets[base + 5], ac.inv_rms2, gs.d_rms_dw_partials, gs.d_d_x_mid, BT, D);
        reduce_rms_dw_kernel<<<(D + 255) / 256, 256>>>(gs.d_rms_dw_partials, gs.d_G + ctx.t_offsets[base + 5], rms_rows, D);

        mask_mul_kernel<<<(BT * D + 255) / 256, 256>>>(gs.d_d_x_mid, ac.drop_att, gs.d_attn_proj, BT * D, use_drop ? 1 : 0);
        if (!sgemm_rm(gs.handle, 0, gs.d_attn_proj, W_base + ctx.t_offsets[base + 4], gs.d_d_ctx, BT, D, D, false)) return false;
        if (!sgemm_rm(gs.handle, 2, gs.d_attn_proj, ac.attn_ctx, gs.d_G + ctx.t_offsets[base + 4], D, D, BT, true)) return false;
        if (!hip_ok(hipMemset(gs.d_dq, 0, static_cast<size_t>(BT) * D * sizeof(float)))) return false;
        if (!hip_ok(hipMemset(gs.d_dk, 0, static_cast<size_t>(BT) * D * sizeof(float)))) return false;
        if (!hip_ok(hipMemset(gs.d_dv, 0, static_cast<size_t>(BT) * D * sizeof(float)))) return false;
        attn_bwd_dq_kernel<<<attn_blocks, 128, bwd_smem>>>(ac.q, ac.k, ac.v, gs.d_d_ctx, gs.d_dq, B, T, H, HD, scale);
        attn_bwd_dkv_kernel<<<attn_blocks, 128, bwd_smem>>>(ac.q, ac.k, ac.v, gs.d_d_ctx, gs.d_dk, gs.d_dv, B, T, H, HD, scale);
        rope_bwd_kernel<<<(rope_total + 255) / 256, 256>>>(gs.d_dq, gs.d_dk, gs.d_rope_cos, gs.d_rope_sin, B, T, H, HD);

        if (!sgemm_rm(gs.handle, 0, gs.d_dq, W_base + ctx.t_offsets[base + 1], gs.d_d_x_norm1, BT, D, D, false)) return false;
        if (!sgemm_rm(gs.handle, 2, gs.d_dq, ac.x_norm1, gs.d_G + ctx.t_offsets[base + 1], D, D, BT, true)) return false;
        if (!sgemm_rm(gs.handle, 0, gs.d_dk, W_base + ctx.t_offsets[base + 2], gs.d_d_x_norm1, BT, D, D, true)) return false;
        if (!sgemm_rm(gs.handle, 2, gs.d_dk, ac.x_norm1, gs.d_G + ctx.t_offsets[base + 2], D, D, BT, true)) return false;
        if (!sgemm_rm(gs.handle, 0, gs.d_dv, W_base + ctx.t_offsets[base + 3], gs.d_d_x_norm1, BT, D, D, true)) return false;
        if (!sgemm_rm(gs.handle, 2, gs.d_dv, ac.x_norm1, gs.d_G + ctx.t_offsets[base + 3], D, D, BT, true)) return false;
        if (!hip_ok(hipMemcpy(gs.d_dx, gs.d_d_x_mid, static_cast<size_t>(BT) * D * sizeof(float), hipMemcpyDeviceToDevice))) return false;
        rmsnorm_bwd_kernel<<<BT, 256, rms_smem>>>(ac.x_in, gs.d_d_x_norm1, W_base + ctx.t_offsets[base + 0], ac.inv_rms1, gs.d_rms_dw_partials, gs.d_dx, BT, D);
        reduce_rms_dw_kernel<<<(D + 255) / 256, 256>>>(gs.d_rms_dw_partials, gs.d_G + ctx.t_offsets[base + 0], rms_rows, D);
    }
    emb_bwd_kernel<<<(BT * D + 255) / 256, 256>>>(gs.d_dx, gs.d_emb_drop, gs.d_tokens, d_tok_emb, BT, D, V, use_drop ? 1 : 0);
    return hip_check_launch("emb_bwd_kernel");
}

} // namespace

extern "C" {

int lx_gpu_device_count(void) {
    int n = 0;
    return (hip_ok(hipGetDeviceCount(&n)) && n > 0) ? n : 0;
}

int lx_gpu_device_name_vram(char* name_out, size_t name_cap, uint64_t* vram_mb_out) {
    hipDeviceProp_t prop{};
    if (!hip_ok(hipGetDeviceProperties(&prop, 0))) return 0;
    if (name_out && name_cap > 0) std::snprintf(name_out, name_cap, "%s", prop.name);
    if (vram_mb_out) *vram_mb_out = static_cast<uint64_t>(prop.totalGlobalMem / (1024ULL * 1024ULL));
    return 1;
}

void* lx_gpu_create(int n_gpus, int L, int D, int H, int F, int V, int max_T, int max_micro_bs,
                    float norm_eps, int use_ema, const float* rope_cos, const float* rope_sin) {
    if (n_gpus <= 0 || L <= 0 || D <= 0 || H <= 0 || F <= 0 || V <= 0 || max_T < 2 || max_micro_bs <= 0) return nullptr;
    if (D % H != 0 || ((D / H) % 2) != 0) return nullptr;
    int avail = 0;
    if (!hip_ok(hipGetDeviceCount(&avail)) || avail <= 0) return nullptr;
    if (n_gpus > avail) n_gpus = avail;

    auto* ctx = new RocmTrainerCtx();
    ctx->n_gpus = n_gpus; ctx->L = L; ctx->D = D; ctx->H = H; ctx->HD = D / H;
    ctx->F = F; ctx->V = V; ctx->max_T = max_T; ctx->max_micro_bs = max_micro_bs;
    ctx->norm_eps = norm_eps; ctx->use_ema_alloc = use_ema ? 1 : 0;

    auto add_t = [&](size_t sz, float wd_flag) {
        ctx->t_offsets.push_back(ctx->total_params);
        ctx->t_sizes.push_back(sz);
        ctx->h_wd_mask.insert(ctx->h_wd_mask.end(), sz, wd_flag);
        ctx->total_params += sz;
    };
    add_t(static_cast<size_t>(V) * D, 0.0f);
    add_t(static_cast<size_t>(D), 0.0f);
    for (int l = 0; l < L; ++l) {
        add_t(static_cast<size_t>(D), 0.0f);
        add_t(static_cast<size_t>(D) * D, 1.0f);
        add_t(static_cast<size_t>(D) * D, 1.0f);
        add_t(static_cast<size_t>(D) * D, 1.0f);
        add_t(static_cast<size_t>(D) * D, 1.0f);
        add_t(static_cast<size_t>(D), 0.0f);
        add_t(static_cast<size_t>(F) * D, 1.0f);
        add_t(static_cast<size_t>(F) * D, 1.0f);
        add_t(static_cast<size_t>(D) * F, 1.0f);
    }

    const size_t BT = static_cast<size_t>(max_micro_bs) * max_T;
    const size_t rope_sz = static_cast<size_t>(max_T) * static_cast<size_t>(ctx->HD >> 1);
    ctx->gpus.resize(n_gpus);
    ctx->h_sync_buf.resize(ctx->total_params);

    for (int g = 0; g < n_gpus; ++g) {
        auto& gs = ctx->gpus[g];
        gs.dev_id = g;
        if (!hip_ok(hipSetDevice(g))) goto fail;
        if (rocblas_create_handle(&gs.handle) != rocblas_status_success) goto fail;
        if (g > 0) {
            int can_peer = 0;
            if (hip_ok(hipDeviceCanAccessPeer(&can_peer, g, 0)) && can_peer) {
                hipError_t pe = hipDeviceEnablePeerAccess(0, 0);
                if (pe == hipSuccess || pe == hipErrorPeerAccessAlreadyEnabled) {
                    if (pe == hipErrorPeerAccessAlreadyEnabled) (void)hipGetLastError();
                    gs.p2p_to_0 = 1;
                } else { (void)hipGetLastError(); }
            }
        }
        if (!alloc_dev(&gs.d_W, ctx->total_params) || !alloc_dev(&gs.d_G, ctx->total_params)) goto fail;
        if (g == 0) {
            if (!alloc_dev(&gs.d_M, ctx->total_params) || !alloc_dev(&gs.d_V, ctx->total_params) ||
                !alloc_dev(&gs.d_WD_mask, ctx->total_params)) goto fail;
            if (ctx->use_ema_alloc && !alloc_dev(&gs.d_EMA, ctx->total_params)) goto fail;
            if (n_gpus > 1 && !alloc_dev(&gs.d_G_peer, ctx->total_params)) goto fail;
            hipMemset(gs.d_M, 0, ctx->total_params * sizeof(float));
            hipMemset(gs.d_V, 0, ctx->total_params * sizeof(float));
            hipMemcpy(gs.d_WD_mask, ctx->h_wd_mask.data(), ctx->total_params * sizeof(float), hipMemcpyHostToDevice);
        }
        if (!alloc_dev(&gs.d_rope_cos, rope_sz) || !alloc_dev(&gs.d_rope_sin, rope_sz)) goto fail;
        hipMemcpy(gs.d_rope_cos, rope_cos, rope_sz * sizeof(float), hipMemcpyHostToDevice);
        hipMemcpy(gs.d_rope_sin, rope_sin, rope_sz * sizeof(float), hipMemcpyHostToDevice);
        if (!alloc_dev(&gs.d_tokens, BT) || !alloc_dev(&gs.d_lens, max_micro_bs) || !alloc_dev(&gs.d_plens, max_micro_bs) ||
            !alloc_dev(&gs.d_loss_mask, BT) || !alloc_dev(&gs.d_pos_w, BT) || !alloc_dev(&gs.d_seq_total_w, max_micro_bs) ||
            !alloc_dev(&gs.d_loss, 1)) goto fail;
        if (!alloc_dev(&gs.d_x, BT * D) || !alloc_dev(&gs.d_emb_drop, BT * D) || !alloc_dev(&gs.d_attn_proj, BT * D) ||
            !alloc_dev(&gs.d_ffn_out, BT * D) || !alloc_dev(&gs.d_x_before_final, BT * D) || !alloc_dev(&gs.d_x_final, BT * D) ||
            !alloc_dev(&gs.d_inv_rms_final, BT) || !alloc_dev(&gs.d_logits, BT * V) || !alloc_dev(&gs.d_d_logits, BT * V) ||
            !alloc_dev(&gs.d_dx_final, BT * D) || !alloc_dev(&gs.d_dx, BT * D) || !alloc_dev(&gs.d_d_x_mid, BT * D) ||
            !alloc_dev(&gs.d_d_ffn_act, BT * F) || !alloc_dev(&gs.d_d_gate, BT * F) || !alloc_dev(&gs.d_d_up, BT * F) ||
            !alloc_dev(&gs.d_d_x_norm2, BT * D) || !alloc_dev(&gs.d_d_ctx, BT * D) || !alloc_dev(&gs.d_dq, BT * D) ||
            !alloc_dev(&gs.d_dk, BT * D) || !alloc_dev(&gs.d_dv, BT * D) || !alloc_dev(&gs.d_d_x_norm1, BT * D) ||
            !alloc_dev(&gs.d_rms_dw_partials, 32ULL * D)) goto fail;
        hipMemset(gs.d_rms_dw_partials, 0, 32ULL * D * sizeof(float));
        gs.acts.resize(L);
        for (int l = 0; l < L; ++l) {
            auto& ac = gs.acts[l];
            if (!alloc_dev(&ac.x_in, BT * D) || !alloc_dev(&ac.x_norm1, BT * D) || !alloc_dev(&ac.inv_rms1, BT) ||
                !alloc_dev(&ac.q, BT * D) || !alloc_dev(&ac.k, BT * D) || !alloc_dev(&ac.v, BT * D) ||
                !alloc_dev(&ac.attn_ctx, BT * D) || !alloc_dev(&ac.drop_att, BT * D) || !alloc_dev(&ac.x_mid, BT * D) ||
                !alloc_dev(&ac.x_norm2, BT * D) || !alloc_dev(&ac.inv_rms2, BT) || !alloc_dev(&ac.gate, BT * F) ||
                !alloc_dev(&ac.up, BT * F) || !alloc_dev(&ac.silu_gate, BT * F) || !alloc_dev(&ac.ffn_act, BT * F) ||
                !alloc_dev(&ac.drop_ffn, BT * D)) goto fail;
        }
    }
    return ctx;
fail:
    for (auto& gs : ctx->gpus) destroy_gpu(gs);
    delete ctx;
    return nullptr;
}

int lx_gpu_is_amp(void*) { return 0; }

void lx_gpu_destroy(void* handle) {
    if (!handle) return;
    auto* ctx = static_cast<RocmTrainerCtx*>(handle);
    for (auto& gs : ctx->gpus) destroy_gpu(gs);
    delete ctx;
}

int lx_gpu_upload_tensor(void* handle, int idx, const float* src, size_t n) {
    auto* ctx = static_cast<RocmTrainerCtx*>(handle);
    if (!ctx || idx < 0 || static_cast<size_t>(idx) >= ctx->t_sizes.size() || n != ctx->t_sizes[idx]) return 0;
    size_t off = ctx->t_offsets[idx];
    for (int g = 0; g < ctx->n_gpus; ++g) {
        if (!hip_ok(hipSetDevice(g))) return 0;
        if (!hip_ok(hipMemcpy(ctx->gpus[g].d_W + off, src, n * sizeof(float), hipMemcpyHostToDevice))) return 0;
        if (g == 0 && ctx->gpus[0].d_EMA) {
            if (!hip_ok(hipMemcpy(ctx->gpus[0].d_EMA + off, src, n * sizeof(float), hipMemcpyHostToDevice))) return 0;
        }
    }
    return 1;
}

int lx_gpu_download_tensor(void* handle, int idx, float* dst, size_t n, int from_ema) {
    auto* ctx = static_cast<RocmTrainerCtx*>(handle);
    if (!ctx || idx < 0 || static_cast<size_t>(idx) >= ctx->t_sizes.size() || n != ctx->t_sizes[idx]) return 0;
    if (!hip_ok(hipSetDevice(0))) return 0;
    const float* src = (from_ema && ctx->gpus[0].d_EMA) ? ctx->gpus[0].d_EMA : ctx->gpus[0].d_W;
    return hip_ok(hipMemcpy(dst, src + ctx->t_offsets[idx], n * sizeof(float), hipMemcpyDeviceToHost)) ? 1 : 0;
}

int lx_gpu_train_step(
    void* handle, int cur_bs, int T_stride,
    const int* tokens_flat, const int* lens, const int* plens, const uint8_t* loss_mask_flat,
    float label_smoothing, float dropout, uint64_t drop_seed,
    float clip_limit, float beta1, float beta2, float inv_bc1, float inv_bc2,
    float lr, float wd, float eps, int use_ema, float ema_decay,
    double* out_loss, float* out_grad_norm
) {
    auto* ctx = static_cast<RocmTrainerCtx*>(handle);
    if (!ctx || cur_bs <= 0 || T_stride < 2) return 0;
    const int G = ctx->n_gpus;
    const int active_g = std::min(G, cur_bs);
    std::vector<double> gpu_losses(active_g, 0.0);
    std::vector<int> gpu_ok(active_g, 1);

    auto run_gpu = [&](int g) {
        auto& gs = ctx->gpus[g];
        if (!hip_ok(hipSetDevice(g))) { gpu_ok[g] = 0; return; }
        if (!hip_ok(hipMemset(gs.d_G, 0, ctx->total_params * sizeof(float)))) { gpu_ok[g] = 0; return; }
        int beg = (cur_bs * g) / active_g;
        int end = (cur_bs * (g + 1)) / active_g;
        for (int pos = beg; pos < end;) {
            int mb = std::min(ctx->max_micro_bs, end - pos);
            int max_len = 2;
            for (int i = 0; i < mb; ++i) max_len = std::max(max_len, std::min(ctx->max_T, lens[pos + i]));
            max_len = std::min(max_len, T_stride);
            std::vector<int> p_tok(static_cast<size_t>(mb) * max_len, 0);
            std::vector<uint8_t> p_mask;
            if (loss_mask_flat) p_mask.assign(static_cast<size_t>(mb) * max_len, 0);
            for (int i = 0; i < mb; ++i) {
                int lb = std::min(max_len, lens[pos + i]);
                std::memcpy(p_tok.data() + i * max_len, tokens_flat + (pos + i) * T_stride, lb * sizeof(int));
                if (loss_mask_flat) std::memcpy(p_mask.data() + i * max_len, loss_mask_flat + (pos + i) * T_stride, lb * sizeof(uint8_t));
            }
            if (!run_micro_batch(*ctx, gs, mb, max_len, p_tok.data(), lens + pos, plens + pos,
                                 loss_mask_flat ? p_mask.data() : nullptr, loss_mask_flat ? 1 : 0,
                                 label_smoothing, dropout, drop_seed ^ ((uint64_t)(pos + 1) * 0x9E3779B97F4A7C15ULL),
                                 1, 0, gpu_losses[g])) {
                gpu_ok[g] = 0;
                return;
            }
            pos += mb;
        }
    };

    if (active_g == 1) run_gpu(0);
    else {
        std::vector<std::thread> ths;
        for (int g = 0; g < active_g; ++g) ths.emplace_back(run_gpu, g);
        for (auto& t : ths) t.join();
    }
    double total_loss = 0.0;
    for (int g = 0; g < active_g; ++g) { if (!gpu_ok[g]) return 0; total_loss += gpu_losses[g]; }

    if (!hip_ok(hipSetDevice(0))) return 0;
    auto& g0 = ctx->gpus[0];
    const size_t N = ctx->total_params;
    const size_t blocks = (N + 255) / 256;
    for (int g = 1; g < active_g; ++g) {
        if (ctx->gpus[g].p2p_to_0) {
            if (!hip_ok(hipMemcpyPeer(g0.d_G_peer, 0, ctx->gpus[g].d_G, g, N * sizeof(float)))) return 0;
        } else {
            hipSetDevice(g);
            if (!hip_ok(hipMemcpy(ctx->h_sync_buf.data(), ctx->gpus[g].d_G, N * sizeof(float), hipMemcpyDeviceToHost))) return 0;
            hipSetDevice(0);
            if (!hip_ok(hipMemcpy(g0.d_G_peer, ctx->h_sync_buf.data(), N * sizeof(float), hipMemcpyHostToDevice))) return 0;
        }
        vec_add_inplace_kernel<<<blocks, 256>>>(g0.d_G, g0.d_G_peer, N);
    }
    vec_scale_inplace_kernel<<<blocks, 256>>>(g0.d_G, 1.0f / static_cast<float>(cur_bs), N);
    float grad_norm = 0.0f;
    if (rocblas_snrm2(g0.handle, static_cast<int>(N), g0.d_G, 1, &grad_norm) != rocblas_status_success) return 0;
    if (!std::isfinite(total_loss) || !std::isfinite(grad_norm)) {
        if (out_loss) *out_loss = total_loss;
        if (out_grad_norm) *out_grad_norm = grad_norm;
        return 2;
    }
    float clip_scale = (grad_norm > clip_limit) ? (clip_limit / grad_norm) : 1.0f;
    adamw_ema_kernel<<<blocks, 256>>>(g0.d_W, g0.d_G, g0.d_M, g0.d_V, g0.d_EMA, g0.d_WD_mask, N,
                                      clip_scale, beta1, beta2, inv_bc1, inv_bc2, lr, wd, eps,
                                      (use_ema && g0.d_EMA) ? 1 : 0, ema_decay);
    if (!hip_ok(hipDeviceSynchronize())) return 0;
    if (G > 1) {
        if (!hip_ok(hipMemcpy(ctx->h_sync_buf.data(), g0.d_W, N * sizeof(float), hipMemcpyDeviceToHost))) return 0;
        for (int g = 1; g < G; ++g) {
            if (ctx->gpus[g].p2p_to_0) hipMemcpyPeer(ctx->gpus[g].d_W, g, g0.d_W, 0, N * sizeof(float));
            else { hipSetDevice(g); hipMemcpy(ctx->gpus[g].d_W, ctx->h_sync_buf.data(), N * sizeof(float), hipMemcpyHostToDevice); }
        }
        hipSetDevice(0);
    }
    if (out_loss) *out_loss = total_loss;
    if (out_grad_norm) *out_grad_norm = grad_norm;
    return 1;
}

int lx_gpu_eval_loss(
    void* handle, int n_seqs, int T_stride,
    const int* tokens_flat, const int* lens, const int* plens, const uint8_t* loss_mask_flat,
    float label_smoothing, int use_ema_weights, double* out_loss
) {
    auto* ctx = static_cast<RocmTrainerCtx*>(handle);
    if (!ctx || n_seqs <= 0 || T_stride < 2) return 0;
    if (!hip_ok(hipSetDevice(0))) return 0;
    double loss_sum = 0.0;
    for (int pos = 0; pos < n_seqs;) {
        int mb = std::min(ctx->max_micro_bs, n_seqs - pos);
        int max_len = 2;
        for (int i = 0; i < mb; ++i) max_len = std::max(max_len, std::min(ctx->max_T, lens[pos + i]));
        max_len = std::min(max_len, T_stride);
        std::vector<int> p_tok(static_cast<size_t>(mb) * max_len, 0);
        std::vector<uint8_t> p_mask;
        if (loss_mask_flat) p_mask.assign(static_cast<size_t>(mb) * max_len, 0);
        for (int i = 0; i < mb; ++i) {
            int lb = std::min(max_len, lens[pos + i]);
            std::memcpy(p_tok.data() + i * max_len, tokens_flat + (pos + i) * T_stride, lb * sizeof(int));
            if (loss_mask_flat) std::memcpy(p_mask.data() + i * max_len, loss_mask_flat + (pos + i) * T_stride, lb * sizeof(uint8_t));
        }
        if (!run_micro_batch(*ctx, ctx->gpus[0], mb, max_len, p_tok.data(), lens + pos, plens + pos,
                             loss_mask_flat ? p_mask.data() : nullptr, loss_mask_flat ? 1 : 0,
                             label_smoothing, 0.0f, 0ULL, 0, use_ema_weights, loss_sum)) return 0;
        pos += mb;
    }
    if (out_loss) *out_loss = loss_sum;
    return 1;
}

} // extern "C"
