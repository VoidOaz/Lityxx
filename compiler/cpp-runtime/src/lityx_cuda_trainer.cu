// Lityx Neural AI (LAI1) — Resident Multi-GPU CUDA + cuBLAS Trainer
// Compiled optionally into liblityx_cuda.so when nvcc is available (e.g. Kaggle 2x T4, Colab, Linux GPU servers).
// Loaded dynamically at runtime via dlopen so lx-fast remains 100% zero-SDK & portable on CPU/Windows machines.

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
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

// ============================================================================
// CUDA Kernels — 100% exact FP32 match to LityxNeuralEngine CPU math
// ============================================================================

__global__ void emb_fwd_kernel(
    const float* __restrict__ tok_emb,
    const int* __restrict__ tokens,
    float* __restrict__ x_out,
    float* __restrict__ drop_mask,
    int BT, int D, int V,
    int use_drop, uint64_t seed, uint64_t drop_thresh, float inv_keep
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = BT * D;
    if (idx >= total) return;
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
    const float* __restrict__ dx,
    const float* __restrict__ drop_mask,
    const int* __restrict__ tokens,
    float* __restrict__ d_tok_emb,
    int BT, int D, int V, int use_drop
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = BT * D;
    if (idx >= total) return;
    int bt = idx / D;
    int d = idx - bt * D;
    int tid = tokens[bt];
    if (tid < 0 || tid >= V) tid = 0;
    float g = dx[idx];
    if (use_drop) g *= drop_mask[idx];
    atomicAdd(&d_tok_emb[static_cast<size_t>(tid) * D + d], g);
}

__global__ void rmsnorm_fwd_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    float* __restrict__ inv_out,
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
    const float* __restrict__ x,
    const float* __restrict__ dy,
    const float* __restrict__ w,
    const float* __restrict__ inv_rms,
    float* __restrict__ dw,
    float* __restrict__ dx,
    int BT, int D, int accum_dx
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
        float dyv = dyr[d];
        float xv = xr[d];
        atomicAdd(&dw[d], dyv * xv * inv);
        dot += (dyv * w[d]) * xv;
    }
    smem[threadIdx.x] = dot;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
        __syncthreads();
    }
    float coeff = smem[0] * inv * inv / static_cast<float>(D);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float val = inv * (dyr[d] * w[d] - xr[d] * coeff);
        if (accum_dx) dxr[d] += val;
        else dxr[d] = val;
    }
}

__global__ void rope_fwd_kernel(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    int B, int T, int H, int HD
) {
    int half = HD >> 1;
    int total = B * T * H * half;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int i = idx % half;
    int tmp = idx / half;
    int h = tmp % H;
    tmp /= H;
    int t = tmp % T;
    int b = tmp / T;

    float c = cos_tab[t * half + i];
    float s = sin_tab[t * half + i];
    int D = H * HD;
    size_t off = (static_cast<size_t>(b * T + t) * D) + h * HD + (i << 1);

    float q0 = q[off];
    float q1 = q[off + 1];
    q[off] = q0 * c - q1 * s;
    q[off + 1] = q0 * s + q1 * c;

    float k0 = k[off];
    float k1 = k[off + 1];
    k[off] = k0 * c - k1 * s;
    k[off + 1] = k0 * s + k1 * c;
}

__global__ void rope_bwd_kernel(
    float* __restrict__ dq,
    float* __restrict__ dk,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    int B, int T, int H, int HD
) {
    int half = HD >> 1;
    int total = B * T * H * half;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int i = idx % half;
    int tmp = idx / half;
    int h = tmp % H;
    tmp /= H;
    int t = tmp % T;
    int b = tmp / T;

    float c = cos_tab[t * half + i];
    float s = sin_tab[t * half + i];
    int D = H * HD;
    size_t off = (static_cast<size_t>(b * T + t) * D) + h * HD + (i << 1);

    float dq0 = dq[off];
    float dq1 = dq[off + 1];
    dq[off] = dq0 * c + dq1 * s;
    dq[off + 1] = -dq0 * s + dq1 * c;

    float dk0 = dk[off];
    float dk1 = dk[off + 1];
    dk[off] = dk0 * c + dk1 * s;
    dk[off + 1] = -dk0 * s + dk1 * c;
}

// One block per (b, h, t). Dynamic shared memory: T * sizeof(float)
__global__ void attn_fwd_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ out,
    int B, int T, int H, int HD, float scale
) {
    extern __shared__ float smem[];
    float* scores = smem; // length T
    int blk = blockIdx.x;
    int t = blk % T;
    int tmp = blk / T;
    int h = tmp % H;
    int b = tmp / H;
    if (b >= B) return;

    int D = H * HD;
    size_t b_base = static_cast<size_t>(b * T) * D + h * HD;
    const float* qh = q + b_base + static_cast<size_t>(t) * D;
    float* outh = out + b_base + static_cast<size_t>(t) * D;

    int nkeys = t + 1;
    // 1. Causal QK dot products
    float local_max = -1.0e30f;
    for (int s = threadIdx.x; s < nkeys; s += blockDim.x) {
        const float* kh = k + b_base + static_cast<size_t>(s) * D;
        float dot = 0.0f;
        for (int d = 0; d < HD; ++d) dot += qh[d] * kh[d];
        float sc = dot * scale;
        scores[s] = sc;
        if (sc > local_max) local_max = sc;
    }

    // 2. Block max reduction via last-T-aligned scratch after scores (or warp+smem)
    __shared__ float red[256];
    red[threadIdx.x] = local_max;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            float o = red[threadIdx.x + stride];
            if (o > red[threadIdx.x]) red[threadIdx.x] = o;
        }
        __syncthreads();
    }
    float max_sc = red[0];
    __syncthreads(); // Ensure all warps read max_sc before red[] is reused for local_sum

    // 3. Softmax exp & sum
    float local_sum = 0.0f;
    for (int s = threadIdx.x; s < nkeys; s += blockDim.x) {
        float e = expf(scores[s] - max_sc);
        scores[s] = e;
        local_sum += e;
    }
    red[threadIdx.x] = local_sum;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) red[threadIdx.x] += red[threadIdx.x + stride];
        __syncthreads();
    }
    float inv_sum = 1.0f / (red[0] + 1.0e-12f);
    for (int s = threadIdx.x; s < nkeys; s += blockDim.x) {
        scores[s] *= inv_sum;
    }
    __syncthreads();

    // 4. Weighted sum of V
    for (int d = threadIdx.x; d < HD; d += blockDim.x) {
        float acc = 0.0f;
        for (int s = 0; s < nkeys; ++s) {
            acc += scores[s] * v[b_base + static_cast<size_t>(s) * D + d];
        }
        outh[d] = acc;
    }
}

// One block per (b, h, t). Dynamic shared memory: 2 * T * sizeof(float)
__global__ void attn_bwd_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ d_out,
    float* __restrict__ dq,
    float* __restrict__ dk,
    float* __restrict__ dv,
    int B, int T, int H, int HD, float scale
) {
    extern __shared__ float smem[];
    float* pr = smem;          // length T
    float* dp = smem + T;      // length T
    int blk = blockIdx.x;
    int t = blk % T;
    int tmp = blk / T;
    int h = tmp % H;
    int b = tmp / H;
    if (b >= B) return;

    int D = H * HD;
    size_t b_base = static_cast<size_t>(b * T) * D + h * HD;
    const float* qh = q + b_base + static_cast<size_t>(t) * D;
    const float* douth = d_out + b_base + static_cast<size_t>(t) * D;
    float* dqh = dq + b_base + static_cast<size_t>(t) * D;
    int nkeys = t + 1;

    __shared__ float red[256];

    float local_max = -1.0e30f;
    for (int s = threadIdx.x; s < nkeys; s += blockDim.x) {
        const float* kh = k + b_base + static_cast<size_t>(s) * D;
        const float* vh = v + b_base + static_cast<size_t>(s) * D;
        float dot_qk = 0.0f;
        float dot_dv = 0.0f;
        for (int d = 0; d < HD; ++d) {
            dot_qk += qh[d] * kh[d];
            dot_dv += douth[d] * vh[d];
        }
        float sc = dot_qk * scale;
        pr[s] = sc;
        dp[s] = dot_dv;
        if (sc > local_max) local_max = sc;
    }
    red[threadIdx.x] = local_max;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            float o = red[threadIdx.x + stride];
            if (o > red[threadIdx.x]) red[threadIdx.x] = o;
        }
        __syncthreads();
    }
    float max_sc = red[0];
    __syncthreads(); // Ensure all warps read max_sc before red[] is reused for local_sum

    float local_sum = 0.0f;
    for (int s = threadIdx.x; s < nkeys; s += blockDim.x) {
        float e = expf(pr[s] - max_sc);
        pr[s] = e;
        local_sum += e;
    }
    red[threadIdx.x] = local_sum;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) red[threadIdx.x] += red[threadIdx.x + stride];
        __syncthreads();
    }
    float inv_sum = 1.0f / (red[0] + 1.0e-12f);
    __syncthreads(); // Ensure all warps read inv_sum before red[] is reused for local_rdot

    float local_rdot = 0.0f;
    for (int s = threadIdx.x; s < nkeys; s += blockDim.x) {
        float p = pr[s] * inv_sum;
        pr[s] = p;
        local_rdot += p * dp[s];
    }
    red[threadIdx.x] = local_rdot;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) red[threadIdx.x] += red[threadIdx.x + stride];
        __syncthreads();
    }
    float row_dot = red[0];

    for (int s = threadIdx.x; s < nkeys; s += blockDim.x) {
        dp[s] = pr[s] * (dp[s] - row_dot) * scale; // dscore
    }
    __syncthreads();

    for (int d = threadIdx.x; d < HD; d += blockDim.x) {
        float q_d = qh[d];
        float do_d = douth[d];
        float dq_acc = 0.0f;
        for (int s = 0; s < nkeys; ++s) {
            size_t soff = b_base + static_cast<size_t>(s) * D + d;
            float ds = dp[s];
            dq_acc += ds * k[soff];
            atomicAdd(&dk[soff], ds * q_d);
            atomicAdd(&dv[soff], pr[s] * do_d);
        }
        dqh[d] = dq_acc;
    }
}

__global__ void swiglu_fwd_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ silu_gate,
    float* __restrict__ ffn_act,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = gate[i];
    float gc = fmaxf(-30.0f, fminf(30.0f, g));
    float sig = 1.0f / (1.0f + expf(-gc));
    float sg = g * sig;
    silu_gate[i] = sg;
    ffn_act[i] = sg * up[i];
}

__global__ void swiglu_bwd_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    const float* __restrict__ silu_gate,
    const float* __restrict__ d_ffn_act,
    float* __restrict__ d_gate,
    float* __restrict__ d_up,
    int n
) {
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

__global__ void residual_add_drop_kernel(
    const float* __restrict__ x_in,
    const float* __restrict__ proj,
    float* __restrict__ x_out,
    float* __restrict__ drop_mask,
    int n, int use_drop, uint64_t seed, uint64_t drop_thresh, float inv_keep
) {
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

__global__ void mul_mask_copy_kernel(
    const float* src,
    const float* mask,
    float* dst_unmasked,
    float* dst_masked,
    int n, int use_drop
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = src[i];
    dst_unmasked[i] = v;
    dst_masked[i] = use_drop ? (v * mask[i]) : v;
}

__global__ void compute_pos_weights_kernel(
    const int* __restrict__ tokens,
    const int* __restrict__ lens,
    const int* __restrict__ plens,
    const uint8_t* __restrict__ loss_mask,
    int has_mask,
    float* __restrict__ pos_w,
    float* __restrict__ seq_total_w,
    int B, int T
) {
    int b = blockIdx.x;
    if (b >= B) return;
    int len_b = lens[b];
    if (len_b > T) len_b = T;
    int plen_b = plens[b];
    float total = 0.0f;
    for (int t = 0; t < T; ++t) {
        float pw = 0.0f;
        if (t + 1 < len_b) {
            int target = tokens[b * T + t + 1];
            if (target == static_cast<int>(LX_TOK_PAD)) {
                pw = 0.0f;
            } else if (has_mask) {
                pw = (loss_mask[b * T + t + 1] != 0) ? 1.0f : 0.0f;
            } else if (t + 1 < plen_b) {
                pw = 0.0f;
            } else {
                pw = 1.0f;
            }
        }
        pos_w[b * T + t] = pw;
        total += pw;
    }
    seq_total_w[b] = total;
}

// One block per (b, t)
__global__ void cross_entropy_zloss_kernel(
    const float* __restrict__ logits,
    float* __restrict__ d_logits,
    const int* __restrict__ tokens,
    const float* __restrict__ pos_w,
    const float* __restrict__ seq_total_w,
    double* __restrict__ out_loss,
    int B, int T, int V,
    float label_smoothing,
    int write_grad
) {
    int bt = blockIdx.x;
    if (bt >= B * T) return;
    int b = bt / T;
    int t = bt - b * T;
    float* dlr = write_grad ? (d_logits + static_cast<size_t>(bt) * V) : nullptr;

    float tw = seq_total_w[b];
    float pw = pos_w[bt];
    if (t >= T - 1 || tw <= 0.0f || pw <= 0.0f) {
        if (write_grad) {
            for (int v = threadIdx.x; v < V; v += blockDim.x) dlr[v] = 0.0f;
        }
        return;
    }

    const float* lr = logits + static_cast<size_t>(bt) * V;
    int target = tokens[b * T + t + 1];
    if (target < 0 || target >= V) target = 0;

    __shared__ float smem_max[256];
    __shared__ float smem_sum[256];
    __shared__ float smem_sh[256];

    float lm = -1.0e30f;
    for (int v = threadIdx.x; v < V; v += blockDim.x) {
        float val = lr[v];
        if (val > lm) lm = val;
    }
    smem_max[threadIdx.x] = lm;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            float o = smem_max[threadIdx.x + s];
            if (o > smem_max[threadIdx.x]) smem_max[threadIdx.x] = o;
        }
        __syncthreads();
    }
    float max_l = smem_max[0];

    float le = 0.0f;
    float lsh = 0.0f;
    for (int v = threadIdx.x; v < V; v += blockDim.x) {
        float sh = lr[v] - max_l;
        float e = expf(sh);
        if (write_grad) dlr[v] = e;
        le += e;
        lsh += sh;
    }
    smem_sum[threadIdx.x] = le;
    smem_sh[threadIdx.x] = lsh;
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
    float inv_s = 1.0f / (sum_e + 1.0e-12f);
    float log_z = logf(sum_e + 1.0e-12f);

    if (threadIdx.x == 0) {
        float tgt_sh = lr[target] - max_l;
        float mean_sh = sum_sh / static_cast<float>(V);
        double nll = static_cast<double>(log_z) -
                     (1.0 - static_cast<double>(label_smoothing)) * static_cast<double>(tgt_sh) -
                     static_cast<double>(label_smoothing) * static_cast<double>(mean_sh);
        if (nll < 0.0) nll = 0.0;
        atomicAdd(out_loss, static_cast<double>(w) * nll);
    }

    if (write_grad) {
        float log_z_full = max_l + log_z;
        float z_clamp = fmaxf(-15.0f, fminf(15.0f, log_z_full));
        float z_grad_factor = 1.0f + 2.0f * LX_Z_LOSS_COEFF * z_clamp;
        float ls_other = label_smoothing / static_cast<float>(V);
        float ls_target = 1.0f - label_smoothing + ls_other;
        float base_neg = w * ls_other;
        float w_inv_s = w * inv_s * z_grad_factor;
        for (int v = threadIdx.x; v < V; v += blockDim.x) {
            dlr[v] = dlr[v] * w_inv_s - base_neg;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            dlr[target] -= w * (ls_target - ls_other);
        }
    }
}

__global__ void vec_add_inplace_kernel(float* __restrict__ dst, const float* __restrict__ src, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

__global__ void vec_scale_inplace_kernel(float* __restrict__ dst, float scale, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] *= scale;
}

__global__ void adamw_ema_kernel(
    float* __restrict__ w,
    const float* __restrict__ g,
    float* __restrict__ m,
    float* __restrict__ v,
    float* __restrict__ ema,
    const float* __restrict__ wd_mask,
    size_t n,
    float clip_scale,
    float beta1, float beta2,
    float inv_bc1, float inv_bc2,
    float lr, float wd, float eps,
    int use_ema, float ema_decay
) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float one_b1 = 1.0f - beta1;
    float one_b2 = 1.0f - beta2;
    float gk_raw = g[i];
    if (!isfinite(gk_raw)) return;
    float gk = gk_raw * clip_scale;
    float mk = beta1 * m[i] + one_b1 * gk;
    float vk = beta2 * v[i] + one_b2 * gk * gk;
    if (!isfinite(mk) || !isfinite(vk)) return;
    float mhat = mk * inv_bc1;
    float vhat = vk * inv_bc2;
    float wd_f = 1.0f - lr * (wd * wd_mask[i]);
    float wk = w[i] * wd_f - lr * (mhat / (sqrtf(vhat) + eps));
    if (!isfinite(wk)) return;
    m[i] = mk;
    v[i] = vk;
    w[i] = wk;
    if (use_ema) {
        float ek = ema_decay * ema[i] + (1.0f - ema_decay) * wk;
        if (isfinite(ek)) ema[i] = ek;
    }
}

// ============================================================================
// cuBLAS Row-Major Wrappers (matches LityxNeuralEngine::matmul_nn/nt/tn 1:1)
// ============================================================================

inline bool sgemm_rm(
    cublasHandle_t h, int op,
    const float* A, const float* B, float* C,
    int M, int N, int K, bool accumulate
) {
    const float alpha = 1.0f;
    const float beta = accumulate ? 1.0f : 0.0f;
    cublasOperation_t transa = (op == 1) ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t transb = (op == 2) ? CUBLAS_OP_T : CUBLAS_OP_N;
    int lda = (op == 1) ? K : N;
    int ldb = (op == 2) ? M : K;
    cublasStatus_t st = cublasSgemm(h, transa, transb, N, M, K, &alpha, B, lda, A, ldb, &beta, C, N);
    return st == CUBLAS_STATUS_SUCCESS;
}

struct GpuLayerActs {
    float* x_in = nullptr;
    float* x_norm1 = nullptr;
    float* inv_rms1 = nullptr;
    float* q = nullptr;
    float* k = nullptr;
    float* v = nullptr;
    float* attn_ctx = nullptr;
    float* drop_att = nullptr;
    float* x_mid = nullptr;
    float* x_norm2 = nullptr;
    float* inv_rms2 = nullptr;
    float* gate = nullptr;
    float* up = nullptr;
    float* silu_gate = nullptr;
    float* ffn_act = nullptr;
    float* drop_ffn = nullptr;
};

struct GpuState {
    int dev_id = 0;
    cublasHandle_t handle = nullptr;
    cudaStream_t stream = nullptr;

    float* d_W = nullptr;
    float* d_G = nullptr;
    float* d_M = nullptr;
    float* d_V = nullptr;
    float* d_EMA = nullptr;
    float* d_WD_mask = nullptr;
    float* d_G_peer = nullptr; // scratch on GPU 0 for gradient reduction

    float* d_rope_cos = nullptr;
    float* d_rope_sin = nullptr;

    // Input batch buffers
    int* d_tokens = nullptr;
    int* d_lens = nullptr;
    int* d_plens = nullptr;
    uint8_t* d_loss_mask = nullptr;
    float* d_pos_w = nullptr;
    float* d_seq_total_w = nullptr;
    double* d_loss = nullptr;

    // Shared scratch activation buffers
    float* d_x = nullptr;
    float* d_emb_drop = nullptr;
    float* d_attn_proj = nullptr;
    float* d_ffn_out = nullptr;
    float* d_x_before_final = nullptr;
    float* d_x_final = nullptr;
    float* d_inv_rms_final = nullptr;
    float* d_logits = nullptr;
    float* d_d_logits = nullptr;
    float* d_dx_final = nullptr;
    float* d_dx = nullptr;
    float* d_d_x_mid = nullptr;
    float* d_d_ffn_act = nullptr;
    float* d_d_gate = nullptr;
    float* d_d_up = nullptr;
    float* d_d_x_norm2 = nullptr;
    float* d_d_ctx = nullptr;
    float* d_dq = nullptr;
    float* d_dk = nullptr;
    float* d_dv = nullptr;
    float* d_d_x_norm1 = nullptr;

    std::vector<GpuLayerActs> acts;
};

struct CudaTrainerCtx {
    int n_gpus = 0;
    int L = 0, D = 0, H = 0, HD = 0, F = 0, V = 0;
    int max_T = 0, max_micro_bs = 0;
    float norm_eps = 1e-5f;
    int use_ema_alloc = 0;

    size_t total_params = 0;
    std::vector<size_t> t_offsets;
    std::vector<size_t> t_sizes;
    std::vector<float> h_wd_mask;

    std::vector<GpuState> gpus;
    std::vector<float> h_sync_buf; // host staging buffer for multi-GPU sync without P2P issues
};

inline bool cuda_ok(cudaError_t err) { return err == cudaSuccess; }

template <typename T>
inline bool alloc_dev(T** ptr, size_t count) {
    if (count == 0) { *ptr = nullptr; return true; }
    return cuda_ok(cudaMalloc(reinterpret_cast<void**>(ptr), count * sizeof(T)));
}

template <typename T>
inline void free_dev(T*& ptr) {
    if (ptr) { cudaFree(ptr); ptr = nullptr; }
}

void destroy_gpu_state(GpuState& gs) {
    cudaSetDevice(gs.dev_id);
    free_dev(gs.d_W);
    free_dev(gs.d_G);
    free_dev(gs.d_M);
    free_dev(gs.d_V);
    free_dev(gs.d_EMA);
    free_dev(gs.d_WD_mask);
    free_dev(gs.d_G_peer);
    free_dev(gs.d_rope_cos);
    free_dev(gs.d_rope_sin);
    free_dev(gs.d_tokens);
    free_dev(gs.d_lens);
    free_dev(gs.d_plens);
    free_dev(gs.d_loss_mask);
    free_dev(gs.d_pos_w);
    free_dev(gs.d_seq_total_w);
    free_dev(gs.d_loss);
    free_dev(gs.d_x);
    free_dev(gs.d_emb_drop);
    free_dev(gs.d_attn_proj);
    free_dev(gs.d_ffn_out);
    free_dev(gs.d_x_before_final);
    free_dev(gs.d_x_final);
    free_dev(gs.d_inv_rms_final);
    free_dev(gs.d_logits);
    free_dev(gs.d_d_logits);
    free_dev(gs.d_dx_final);
    free_dev(gs.d_dx);
    free_dev(gs.d_d_x_mid);
    free_dev(gs.d_d_ffn_act);
    free_dev(gs.d_d_gate);
    free_dev(gs.d_d_up);
    free_dev(gs.d_d_x_norm2);
    free_dev(gs.d_d_ctx);
    free_dev(gs.d_dq);
    free_dev(gs.d_dk);
    free_dev(gs.d_dv);
    free_dev(gs.d_d_x_norm1);
    for (auto& ac : gs.acts) {
        free_dev(ac.x_in);
        free_dev(ac.x_norm1);
        free_dev(ac.inv_rms1);
        free_dev(ac.q);
        free_dev(ac.k);
        free_dev(ac.v);
        free_dev(ac.attn_ctx);
        free_dev(ac.drop_att);
        free_dev(ac.x_mid);
        free_dev(ac.x_norm2);
        free_dev(ac.inv_rms2);
        free_dev(ac.gate);
        free_dev(ac.up);
        free_dev(ac.silu_gate);
        free_dev(ac.ffn_act);
        free_dev(ac.drop_ffn);
    }
    gs.acts.clear();
    if (gs.handle) { cublasDestroy(gs.handle); gs.handle = nullptr; }
    if (gs.stream) { cudaStreamDestroy(gs.stream); gs.stream = nullptr; }
}

bool run_micro_batch(
    CudaTrainerCtx& ctx,
    GpuState& gs,
    int B, int T,
    const int* h_tokens,
    const int* h_lens,
    const int* h_plens,
    const uint8_t* h_mask,
    int has_mask,
    float label_smoothing,
    float dropout_rate,
    uint64_t drop_seed,
    int do_backward,
    int use_ema_weights,
    double& out_loss_sum
) {
    if (B <= 0 || T < 2) return true;
    const int D = ctx.D, H = ctx.H, HD = ctx.HD, F = ctx.F, V = ctx.V, L = ctx.L;
    const int BT = B * T;
    const float scale = 1.0f / sqrtf(static_cast<float>(HD));
    const float* W_base = (use_ema_weights && gs.d_EMA) ? gs.d_EMA : gs.d_W;
    const bool use_drop = (do_backward && dropout_rate > 0.001f);
    const float keep_p = 1.0f - std::min(0.45f, dropout_rate);
    const float inv_keep = 1.0f / keep_p;
    const uint64_t drop_thresh = static_cast<uint64_t>(keep_p * static_cast<double>(0xFFFFFFFFU));

    if (!cuda_ok(cudaMemcpy(gs.d_tokens, h_tokens, static_cast<size_t>(BT) * sizeof(int), cudaMemcpyHostToDevice))) return false;
    if (!cuda_ok(cudaMemcpy(gs.d_lens, h_lens, static_cast<size_t>(B) * sizeof(int), cudaMemcpyHostToDevice))) return false;
    if (!cuda_ok(cudaMemcpy(gs.d_plens, h_plens, static_cast<size_t>(B) * sizeof(int), cudaMemcpyHostToDevice))) return false;
    if (has_mask && h_mask) {
        if (!cuda_ok(cudaMemcpy(gs.d_loss_mask, h_mask, static_cast<size_t>(BT) * sizeof(uint8_t), cudaMemcpyHostToDevice))) return false;
    }
    if (!cuda_ok(cudaMemset(gs.d_loss, 0, sizeof(double)))) return false;

    const float* tok_emb = W_base + ctx.t_offsets[0];
    const float* rms_final = W_base + ctx.t_offsets[1];
    float* d_tok_emb = gs.d_G + ctx.t_offsets[0];
    float* d_rms_final = gs.d_G + ctx.t_offsets[1];

    // 1. Embedding forward
    {
        int n = BT * D;
        int blk = 256;
        emb_fwd_kernel<<<(n + blk - 1) / blk, blk>>>(
            tok_emb, gs.d_tokens, gs.d_x, gs.d_emb_drop, BT, D, V,
            use_drop ? 1 : 0, drop_seed ^ 0x1111ULL, drop_thresh, inv_keep);
    }

    const int half = HD >> 1;
    const int rope_total = B * T * H * half;
    const int attn_blocks = B * H * T;
    const size_t fwd_smem = static_cast<size_t>(T) * sizeof(float);
    const size_t bwd_smem = static_cast<size_t>(2 * T) * sizeof(float);
    const size_t rms_smem = 256 * sizeof(float);

    // 2. Transformer layers forward
    for (int l = 0; l < L; ++l) {
        const size_t base = 2 + static_cast<size_t>(l) * 9;
        const float* rms_att = W_base + ctx.t_offsets[base + 0];
        const float* wq      = W_base + ctx.t_offsets[base + 1];
        const float* wk      = W_base + ctx.t_offsets[base + 2];
        const float* wv      = W_base + ctx.t_offsets[base + 3];
        const float* wo      = W_base + ctx.t_offsets[base + 4];
        const float* rms_ffn = W_base + ctx.t_offsets[base + 5];
        const float* w_gate  = W_base + ctx.t_offsets[base + 6];
        const float* w_up    = W_base + ctx.t_offsets[base + 7];
        const float* w_down  = W_base + ctx.t_offsets[base + 8];
        auto& ac = gs.acts[l];

        if (!cuda_ok(cudaMemcpy(ac.x_in, gs.d_x, static_cast<size_t>(BT) * D * sizeof(float), cudaMemcpyDeviceToDevice))) return false;
        rmsnorm_fwd_kernel<<<BT, 256, rms_smem>>>(ac.x_in, rms_att, ac.x_norm1, ac.inv_rms1, BT, D, ctx.norm_eps);

        if (!sgemm_rm(gs.handle, 1, ac.x_norm1, wq, ac.q, BT, D, D, false)) return false;
        if (!sgemm_rm(gs.handle, 1, ac.x_norm1, wk, ac.k, BT, D, D, false)) return false;
        if (!sgemm_rm(gs.handle, 1, ac.x_norm1, wv, ac.v, BT, D, D, false)) return false;

        rope_fwd_kernel<<<(rope_total + 255) / 256, 256>>>(ac.q, ac.k, gs.d_rope_cos, gs.d_rope_sin, B, T, H, HD);
        attn_fwd_kernel<<<attn_blocks, 128, fwd_smem>>>(ac.q, ac.k, ac.v, ac.attn_ctx, B, T, H, HD, scale);

        if (!sgemm_rm(gs.handle, 1, ac.attn_ctx, wo, gs.d_attn_proj, BT, D, D, false)) return false;
        int td = BT * D;
        residual_add_drop_kernel<<<(td + 255) / 256, 256>>>(
            ac.x_in, gs.d_attn_proj, ac.x_mid, ac.drop_att, td,
            use_drop ? 1 : 0, drop_seed ^ (static_cast<uint64_t>(l + 1) * 0x22223333ULL), drop_thresh, inv_keep);

        rmsnorm_fwd_kernel<<<BT, 256, rms_smem>>>(ac.x_mid, rms_ffn, ac.x_norm2, ac.inv_rms2, BT, D, ctx.norm_eps);
        if (!sgemm_rm(gs.handle, 1, ac.x_norm2, w_gate, ac.gate, BT, F, D, false)) return false;
        if (!sgemm_rm(gs.handle, 1, ac.x_norm2, w_up, ac.up, BT, F, D, false)) return false;
        int tf = BT * F;
        swiglu_fwd_kernel<<<(tf + 255) / 256, 256>>>(ac.gate, ac.up, ac.silu_gate, ac.ffn_act, tf);
        if (!sgemm_rm(gs.handle, 1, ac.ffn_act, w_down, gs.d_ffn_out, BT, D, F, false)) return false;

        residual_add_drop_kernel<<<(td + 255) / 256, 256>>>(
            ac.x_mid, gs.d_ffn_out, gs.d_x, ac.drop_ffn, td,
            use_drop ? 1 : 0, drop_seed ^ (static_cast<uint64_t>(l + 1) * 0x44445555ULL), drop_thresh, inv_keep);
    }

    // 3. Final RMSNorm & LM Head
    if (!cuda_ok(cudaMemcpy(gs.d_x_before_final, gs.d_x, static_cast<size_t>(BT) * D * sizeof(float), cudaMemcpyDeviceToDevice))) return false;
    rmsnorm_fwd_kernel<<<BT, 256, rms_smem>>>(gs.d_x_before_final, rms_final, gs.d_x_final, gs.d_inv_rms_final, BT, D, ctx.norm_eps);
    if (!sgemm_rm(gs.handle, 1, gs.d_x_final, tok_emb, gs.d_logits, BT, V, D, false)) return false;

    // 4. Loss + Softmax + Z-Loss
    compute_pos_weights_kernel<<<B, 1>>>(gs.d_tokens, gs.d_lens, gs.d_plens, gs.d_loss_mask, has_mask, gs.d_pos_w, gs.d_seq_total_w, B, T);
    cross_entropy_zloss_kernel<<<BT, 256>>>(
        gs.d_logits, gs.d_d_logits, gs.d_tokens, gs.d_pos_w, gs.d_seq_total_w,
        gs.d_loss, B, T, V, label_smoothing, do_backward ? 1 : 0);

    double mb_loss = 0.0;
    if (!cuda_ok(cudaMemcpy(&mb_loss, gs.d_loss, sizeof(double), cudaMemcpyDeviceToHost))) return false;
    out_loss_sum += mb_loss;

    if (!do_backward) return true;

    // 5. LM Head Backward
    if (!sgemm_rm(gs.handle, 0, gs.d_d_logits, tok_emb, gs.d_dx_final, BT, D, V, false)) return false;
    if (!sgemm_rm(gs.handle, 2, gs.d_d_logits, gs.d_x_final, d_tok_emb, V, D, BT, true)) return false;

    // 6. Final RMSNorm Backward
    rmsnorm_bwd_kernel<<<BT, 256, rms_smem>>>(
        gs.d_x_before_final, gs.d_dx_final, rms_final, gs.d_inv_rms_final, d_rms_final, gs.d_dx, BT, D, 0);

    // 7. Reverse Transformer Layers Backward
    for (int l = L - 1; l >= 0; --l) {
        const size_t base = 2 + static_cast<size_t>(l) * 9;
        const float* rms_att = W_base + ctx.t_offsets[base + 0];
        const float* wq      = W_base + ctx.t_offsets[base + 1];
        const float* wk      = W_base + ctx.t_offsets[base + 2];
        const float* wv      = W_base + ctx.t_offsets[base + 3];
        const float* wo      = W_base + ctx.t_offsets[base + 4];
        const float* rms_ffn = W_base + ctx.t_offsets[base + 5];
        const float* w_gate  = W_base + ctx.t_offsets[base + 6];
        const float* w_up    = W_base + ctx.t_offsets[base + 7];
        const float* w_down  = W_base + ctx.t_offsets[base + 8];

        float* d_rms_att = gs.d_G + ctx.t_offsets[base + 0];
        float* d_wq      = gs.d_G + ctx.t_offsets[base + 1];
        float* d_wk      = gs.d_G + ctx.t_offsets[base + 2];
        float* d_wv      = gs.d_G + ctx.t_offsets[base + 3];
        float* d_wo      = gs.d_G + ctx.t_offsets[base + 4];
        float* d_rms_ffn = gs.d_G + ctx.t_offsets[base + 5];
        float* d_w_gate  = gs.d_G + ctx.t_offsets[base + 6];
        float* d_w_up    = gs.d_G + ctx.t_offsets[base + 7];
        float* d_w_down  = gs.d_G + ctx.t_offsets[base + 8];
        auto& ac = gs.acts[l];

        int td = BT * D;
        int tf = BT * F;
        mul_mask_copy_kernel<<<(td + 255) / 256, 256>>>(gs.d_dx, ac.drop_ffn, gs.d_d_x_mid, gs.d_dx, td, use_drop ? 1 : 0);

        if (!sgemm_rm(gs.handle, 0, gs.d_dx, w_down, gs.d_d_ffn_act, BT, F, D, false)) return false;
        if (!sgemm_rm(gs.handle, 2, gs.d_dx, ac.ffn_act, d_w_down, D, F, BT, true)) return false;

        swiglu_bwd_kernel<<<(tf + 255) / 256, 256>>>(ac.gate, ac.up, ac.silu_gate, gs.d_d_ffn_act, gs.d_d_gate, gs.d_d_up, tf);

        if (!sgemm_rm(gs.handle, 2, gs.d_d_gate, ac.x_norm2, d_w_gate, F, D, BT, true)) return false;
        if (!sgemm_rm(gs.handle, 2, gs.d_d_up, ac.x_norm2, d_w_up, F, D, BT, true)) return false;
        if (!sgemm_rm(gs.handle, 0, gs.d_d_gate, w_gate, gs.d_d_x_norm2, BT, D, F, false)) return false;
        if (!sgemm_rm(gs.handle, 0, gs.d_d_up, w_up, gs.d_d_x_norm2, BT, D, F, true)) return false;

        rmsnorm_bwd_kernel<<<BT, 256, rms_smem>>>(
            ac.x_mid, gs.d_d_x_norm2, rms_ffn, ac.inv_rms2, d_rms_ffn, gs.d_d_x_mid, BT, D, 1);

        mul_mask_copy_kernel<<<(td + 255) / 256, 256>>>(gs.d_d_x_mid, ac.drop_att, gs.d_dx, gs.d_d_x_mid, td, use_drop ? 1 : 0);

        if (!sgemm_rm(gs.handle, 0, gs.d_d_x_mid, wo, gs.d_d_ctx, BT, D, D, false)) return false;
        if (!sgemm_rm(gs.handle, 2, gs.d_d_x_mid, ac.attn_ctx, d_wo, D, D, BT, true)) return false;

        if (!cuda_ok(cudaMemset(gs.d_dk, 0, static_cast<size_t>(td) * sizeof(float)))) return false;
        if (!cuda_ok(cudaMemset(gs.d_dv, 0, static_cast<size_t>(td) * sizeof(float)))) return false;
        attn_bwd_kernel<<<attn_blocks, 128, bwd_smem>>>(ac.q, ac.k, ac.v, gs.d_d_ctx, gs.d_dq, gs.d_dk, gs.d_dv, B, T, H, HD, scale);
        rope_bwd_kernel<<<(rope_total + 255) / 256, 256>>>(gs.d_dq, gs.d_dk, gs.d_rope_cos, gs.d_rope_sin, B, T, H, HD);

        if (!sgemm_rm(gs.handle, 2, gs.d_dq, ac.x_norm1, d_wq, D, D, BT, true)) return false;
        if (!sgemm_rm(gs.handle, 2, gs.d_dk, ac.x_norm1, d_wk, D, D, BT, true)) return false;
        if (!sgemm_rm(gs.handle, 2, gs.d_dv, ac.x_norm1, d_wv, D, D, BT, true)) return false;

        if (!sgemm_rm(gs.handle, 0, gs.d_dq, wq, gs.d_d_x_norm1, BT, D, D, false)) return false;
        if (!sgemm_rm(gs.handle, 0, gs.d_dk, wk, gs.d_d_x_norm1, BT, D, D, true)) return false;
        if (!sgemm_rm(gs.handle, 0, gs.d_dv, wv, gs.d_d_x_norm1, BT, D, D, true)) return false;

        rmsnorm_bwd_kernel<<<BT, 256, rms_smem>>>(
            ac.x_in, gs.d_d_x_norm1, rms_att, ac.inv_rms1, d_rms_att, gs.d_dx, BT, D, 1);
    }

    // 8. Embedding backward
    {
        int n = BT * D;
        emb_bwd_kernel<<<(n + 255) / 256, 256>>>(gs.d_dx, gs.d_emb_drop, gs.d_tokens, d_tok_emb, BT, D, V, use_drop ? 1 : 0);
    }
    return cuda_ok(cudaDeviceSynchronize());
}

} // namespace

// ============================================================================
// C ABI exported by liblityx_cuda.so
// ============================================================================

extern "C" {

void* lx_cuda_create(
    int n_gpus, int L, int D, int H, int F, int V, int max_T, int max_micro_bs,
    float norm_eps, int use_ema,
    const float* rope_cos, const float* rope_sin
) {
    if (n_gpus <= 0 || L <= 0 || D <= 0 || H <= 0 || F <= 0 || V <= 0 || max_T < 2 || max_micro_bs <= 0) return nullptr;
    if (D % H != 0 || ((D / H) % 2) != 0) return nullptr;
    int avail = 0;
    if (!cuda_ok(cudaGetDeviceCount(&avail)) || avail <= 0) return nullptr;
    if (n_gpus > avail) n_gpus = avail;

    auto* ctx = new CudaTrainerCtx();
    ctx->n_gpus = n_gpus;
    ctx->L = L;
    ctx->D = D;
    ctx->H = H;
    ctx->HD = D / H;
    ctx->F = F;
    ctx->V = V;
    ctx->max_T = max_T;
    ctx->max_micro_bs = max_micro_bs;
    ctx->norm_eps = norm_eps;
    ctx->use_ema_alloc = use_ema ? 1 : 0;

    auto add_t = [&](size_t sz, float wd_flag) {
        ctx->t_offsets.push_back(ctx->total_params);
        ctx->t_sizes.push_back(sz);
        ctx->h_wd_mask.insert(ctx->h_wd_mask.end(), sz, wd_flag);
        ctx->total_params += sz;
    };
    add_t(static_cast<size_t>(V) * D, 0.0f); // tok_emb
    add_t(static_cast<size_t>(D), 0.0f);     // rms_final
    for (int l = 0; l < L; ++l) {
        add_t(static_cast<size_t>(D), 0.0f);     // rms_att
        add_t(static_cast<size_t>(D) * D, 1.0f); // wq
        add_t(static_cast<size_t>(D) * D, 1.0f); // wk
        add_t(static_cast<size_t>(D) * D, 1.0f); // wv
        add_t(static_cast<size_t>(D) * D, 1.0f); // wo
        add_t(static_cast<size_t>(D), 0.0f);     // rms_ffn
        add_t(static_cast<size_t>(F) * D, 1.0f); // w_gate
        add_t(static_cast<size_t>(F) * D, 1.0f); // w_up
        add_t(static_cast<size_t>(D) * F, 1.0f); // w_down
    }

    const size_t BT = static_cast<size_t>(max_micro_bs) * max_T;
    const size_t half = static_cast<size_t>(ctx->HD >> 1);
    const size_t rope_sz = static_cast<size_t>(max_T) * half;
    ctx->gpus.resize(n_gpus);
    ctx->h_sync_buf.resize(ctx->total_params);

    for (int g = 0; g < n_gpus; ++g) {
        auto& gs = ctx->gpus[g];
        gs.dev_id = g;
        if (!cuda_ok(cudaSetDevice(g))) { goto fail; }
        if (cublasCreate(&gs.handle) != CUBLAS_STATUS_SUCCESS) { goto fail; }
        // Keep exact FP32 math on T4 (sm_75) and Ampere+ for reproducible loss curves
        cublasSetMathMode(gs.handle, CUBLAS_DEFAULT_MATH);

        if (!alloc_dev(&gs.d_W, ctx->total_params)) goto fail;
        if (!alloc_dev(&gs.d_G, ctx->total_params)) goto fail;
        if (g == 0) {
            if (!alloc_dev(&gs.d_M, ctx->total_params)) goto fail;
            if (!alloc_dev(&gs.d_V, ctx->total_params)) goto fail;
            if (!alloc_dev(&gs.d_WD_mask, ctx->total_params)) goto fail;
            if (ctx->use_ema_alloc) {
                if (!alloc_dev(&gs.d_EMA, ctx->total_params)) goto fail;
            }
            if (n_gpus > 1) {
                if (!alloc_dev(&gs.d_G_peer, ctx->total_params)) goto fail;
            }
            if (!cuda_ok(cudaMemset(gs.d_M, 0, ctx->total_params * sizeof(float)))) goto fail;
            if (!cuda_ok(cudaMemset(gs.d_V, 0, ctx->total_params * sizeof(float)))) goto fail;
            if (!cuda_ok(cudaMemcpy(gs.d_WD_mask, ctx->h_wd_mask.data(), ctx->total_params * sizeof(float), cudaMemcpyHostToDevice))) goto fail;
        }

        if (!alloc_dev(&gs.d_rope_cos, rope_sz)) goto fail;
        if (!alloc_dev(&gs.d_rope_sin, rope_sz)) goto fail;
        if (!cuda_ok(cudaMemcpy(gs.d_rope_cos, rope_cos, rope_sz * sizeof(float), cudaMemcpyHostToDevice))) goto fail;
        if (!cuda_ok(cudaMemcpy(gs.d_rope_sin, rope_sin, rope_sz * sizeof(float), cudaMemcpyHostToDevice))) goto fail;

        if (!alloc_dev(&gs.d_tokens, BT)) goto fail;
        if (!alloc_dev(&gs.d_lens, static_cast<size_t>(max_micro_bs))) goto fail;
        if (!alloc_dev(&gs.d_plens, static_cast<size_t>(max_micro_bs))) goto fail;
        if (!alloc_dev(&gs.d_loss_mask, BT)) goto fail;
        if (!alloc_dev(&gs.d_pos_w, BT)) goto fail;
        if (!alloc_dev(&gs.d_seq_total_w, static_cast<size_t>(max_micro_bs))) goto fail;
        if (!alloc_dev(&gs.d_loss, 1)) goto fail;

        if (!alloc_dev(&gs.d_x, BT * D)) goto fail;
        if (!alloc_dev(&gs.d_emb_drop, BT * D)) goto fail;
        if (!alloc_dev(&gs.d_attn_proj, BT * D)) goto fail;
        if (!alloc_dev(&gs.d_ffn_out, BT * D)) goto fail;
        if (!alloc_dev(&gs.d_x_before_final, BT * D)) goto fail;
        if (!alloc_dev(&gs.d_x_final, BT * D)) goto fail;
        if (!alloc_dev(&gs.d_inv_rms_final, BT)) goto fail;
        if (!alloc_dev(&gs.d_logits, BT * V)) goto fail;
        if (!alloc_dev(&gs.d_d_logits, BT * V)) goto fail;
        if (!alloc_dev(&gs.d_dx_final, BT * D)) goto fail;
        if (!alloc_dev(&gs.d_dx, BT * D)) goto fail;
        if (!alloc_dev(&gs.d_d_x_mid, BT * D)) goto fail;
        if (!alloc_dev(&gs.d_d_ffn_act, BT * F)) goto fail;
        if (!alloc_dev(&gs.d_d_gate, BT * F)) goto fail;
        if (!alloc_dev(&gs.d_d_up, BT * F)) goto fail;
        if (!alloc_dev(&gs.d_d_x_norm2, BT * D)) goto fail;
        if (!alloc_dev(&gs.d_d_ctx, BT * D)) goto fail;
        if (!alloc_dev(&gs.d_dq, BT * D)) goto fail;
        if (!alloc_dev(&gs.d_dk, BT * D)) goto fail;
        if (!alloc_dev(&gs.d_dv, BT * D)) goto fail;
        if (!alloc_dev(&gs.d_d_x_norm1, BT * D)) goto fail;

        gs.acts.resize(L);
        for (int l = 0; l < L; ++l) {
            auto& ac = gs.acts[l];
            if (!alloc_dev(&ac.x_in, BT * D)) goto fail;
            if (!alloc_dev(&ac.x_norm1, BT * D)) goto fail;
            if (!alloc_dev(&ac.inv_rms1, BT)) goto fail;
            if (!alloc_dev(&ac.q, BT * D)) goto fail;
            if (!alloc_dev(&ac.k, BT * D)) goto fail;
            if (!alloc_dev(&ac.v, BT * D)) goto fail;
            if (!alloc_dev(&ac.attn_ctx, BT * D)) goto fail;
            if (!alloc_dev(&ac.drop_att, BT * D)) goto fail;
            if (!alloc_dev(&ac.x_mid, BT * D)) goto fail;
            if (!alloc_dev(&ac.x_norm2, BT * D)) goto fail;
            if (!alloc_dev(&ac.inv_rms2, BT)) goto fail;
            if (!alloc_dev(&ac.gate, BT * F)) goto fail;
            if (!alloc_dev(&ac.up, BT * F)) goto fail;
            if (!alloc_dev(&ac.silu_gate, BT * F)) goto fail;
            if (!alloc_dev(&ac.ffn_act, BT * F)) goto fail;
            if (!alloc_dev(&ac.drop_ffn, BT * F)) goto fail;
        }
    }
    return ctx;

fail:
    for (auto& gs : ctx->gpus) destroy_gpu_state(gs);
    delete ctx;
    return nullptr;
}

void lx_cuda_destroy(void* handle) {
    if (!handle) return;
    auto* ctx = static_cast<CudaTrainerCtx*>(handle);
    for (auto& gs : ctx->gpus) destroy_gpu_state(gs);
    delete ctx;
}

int lx_cuda_upload_tensor(void* handle, int idx, const float* src, size_t n) {
    auto* ctx = static_cast<CudaTrainerCtx*>(handle);
    if (!ctx || idx < 0 || static_cast<size_t>(idx) >= ctx->t_sizes.size() || n != ctx->t_sizes[idx]) return 0;
    size_t off = ctx->t_offsets[idx];
    for (int g = 0; g < ctx->n_gpus; ++g) {
        if (!cuda_ok(cudaSetDevice(g))) return 0;
        if (!cuda_ok(cudaMemcpy(ctx->gpus[g].d_W + off, src, n * sizeof(float), cudaMemcpyHostToDevice))) return 0;
        if (g == 0 && ctx->use_ema_alloc && ctx->gpus[0].d_EMA) {
            if (!cuda_ok(cudaMemcpy(ctx->gpus[0].d_EMA + off, src, n * sizeof(float), cudaMemcpyHostToDevice))) return 0;
        }
    }
    return 1;
}

int lx_cuda_download_tensor(void* handle, int idx, float* dst, size_t n, int from_ema) {
    auto* ctx = static_cast<CudaTrainerCtx*>(handle);
    if (!ctx || idx < 0 || static_cast<size_t>(idx) >= ctx->t_sizes.size() || n != ctx->t_sizes[idx]) return 0;
    if (!cuda_ok(cudaSetDevice(0))) return 0;
    const float* src = (from_ema && ctx->gpus[0].d_EMA) ? ctx->gpus[0].d_EMA : ctx->gpus[0].d_W;
    return cuda_ok(cudaMemcpy(dst, src + ctx->t_offsets[idx], n * sizeof(float), cudaMemcpyDeviceToHost)) ? 1 : 0;
}

// Parallel multi-GPU step: tokens_flat is [cur_bs][T_stride], loss_mask_flat is nullptr or [cur_bs][T_stride]
int lx_cuda_train_step(
    void* handle,
    int cur_bs, int T_stride,
    const int* tokens_flat, const int* lens, const int* plens, const uint8_t* loss_mask_flat,
    float label_smoothing, float dropout, uint64_t drop_seed,
    float clip_limit, float beta1, float beta2, float inv_bc1, float inv_bc2,
    float lr, float wd, float eps, int use_ema, float ema_decay,
    double* out_loss, float* out_grad_norm
) {
    auto* ctx = static_cast<CudaTrainerCtx*>(handle);
    if (!ctx || cur_bs <= 0 || T_stride < 2) return 0;
    const int G = ctx->n_gpus;
    const int active_g = std::min(G, cur_bs);

    std::vector<double> gpu_losses(active_g, 0.0);
    std::vector<int> gpu_ok(active_g, 1);

    auto run_gpu = [&](int g) {
        auto& gs = ctx->gpus[g];
        if (!cuda_ok(cudaSetDevice(g))) { gpu_ok[g] = 0; return; }
        if (!cuda_ok(cudaMemset(gs.d_G, 0, ctx->total_params * sizeof(float)))) { gpu_ok[g] = 0; return; }

        int beg = (cur_bs * g) / active_g;
        int end = (cur_bs * (g + 1)) / active_g;
        int pos = beg;
        while (pos < end) {
            int mb = std::min(ctx->max_micro_bs, end - pos);
            int max_len = 2;
            for (int i = 0; i < mb; ++i) {
                int lb = lens[pos + i];
                if (lb > ctx->max_T) lb = ctx->max_T;
                if (lb > max_len) max_len = lb;
            }
            if (max_len > T_stride) max_len = T_stride;

            // Pack contiguous [mb][max_len] on stack/vector (tiny integer arrays, ~4-16 KB)
            std::vector<int> p_tok(static_cast<size_t>(mb) * max_len, 0);
            std::vector<uint8_t> p_mask;
            if (loss_mask_flat) p_mask.assign(static_cast<size_t>(mb) * max_len, 0);
            for (int i = 0; i < mb; ++i) {
                int src_row = pos + i;
                int lb = std::min(max_len, lens[src_row]);
                std::memcpy(p_tok.data() + static_cast<size_t>(i) * max_len,
                            tokens_flat + static_cast<size_t>(src_row) * T_stride,
                            static_cast<size_t>(lb) * sizeof(int));
                if (loss_mask_flat) {
                    std::memcpy(p_mask.data() + static_cast<size_t>(i) * max_len,
                                loss_mask_flat + static_cast<size_t>(src_row) * T_stride,
                                static_cast<size_t>(lb) * sizeof(uint8_t));
                }
            }
            if (!run_micro_batch(
                    *ctx, gs, mb, max_len,
                    p_tok.data(), lens + pos, plens + pos,
                    loss_mask_flat ? p_mask.data() : nullptr,
                    loss_mask_flat ? 1 : 0,
                    label_smoothing, dropout,
                    drop_seed ^ (static_cast<uint64_t>(pos + 1) * 0x9E3779B97F4A7C15ULL),
                    1, 0, gpu_losses[g])) {
                gpu_ok[g] = 0;
                return;
            }
            pos += mb;
        }
    };

    if (active_g == 1) {
        run_gpu(0);
    } else {
        std::vector<std::thread> threads;
        threads.reserve(active_g);
        for (int g = 0; g < active_g; ++g) threads.emplace_back(run_gpu, g);
        for (auto& th : threads) th.join();
    }

    double total_loss = 0.0;
    for (int g = 0; g < active_g; ++g) {
        if (!gpu_ok[g]) return 0;
        total_loss += gpu_losses[g];
    }

    // Reduce gradients onto GPU 0
    if (!cuda_ok(cudaSetDevice(0))) return 0;
    auto& g0 = ctx->gpus[0];
    const size_t N = ctx->total_params;
    const size_t blocks = (N + 255) / 256;
    for (int g = 1; g < active_g; ++g) {
        if (!cuda_ok(cudaSetDevice(g))) return 0;
        if (!cuda_ok(cudaMemcpy(ctx->h_sync_buf.data(), ctx->gpus[g].d_G, N * sizeof(float), cudaMemcpyDeviceToHost))) return 0;
        if (!cuda_ok(cudaSetDevice(0))) return 0;
        if (!cuda_ok(cudaMemcpy(g0.d_G_peer, ctx->h_sync_buf.data(), N * sizeof(float), cudaMemcpyHostToDevice))) return 0;
        vec_add_inplace_kernel<<<blocks, 256>>>(g0.d_G, g0.d_G_peer, N);
    }

    vec_scale_inplace_kernel<<<blocks, 256>>>(g0.d_G, 1.0f / static_cast<float>(cur_bs), N);

    float grad_norm = 0.0f;
    if (cublasSnrm2(g0.handle, static_cast<int>(N), g0.d_G, 1, &grad_norm) != CUBLAS_STATUS_SUCCESS) return 0;
    if (!std::isfinite(total_loss) || !std::isfinite(grad_norm)) {
        std::fprintf(stderr, "[CUDA Guard] Skipped non-finite step (loss=%g, grad_norm=%g) to protect weights/EMA.\n",
                     total_loss, static_cast<double>(grad_norm));
        std::fflush(stderr);
        if (out_loss) *out_loss = total_loss;
        if (out_grad_norm) *out_grad_norm = grad_norm;
        return 2;
    }
    float clip_scale = (grad_norm > clip_limit) ? (clip_limit / grad_norm) : 1.0f;

    adamw_ema_kernel<<<blocks, 256>>>(
        g0.d_W, g0.d_G, g0.d_M, g0.d_V, g0.d_EMA, g0.d_WD_mask, N,
        clip_scale, beta1, beta2, inv_bc1, inv_bc2,
        lr, wd, eps, (use_ema && g0.d_EMA) ? 1 : 0, ema_decay);
    if (!cuda_ok(cudaDeviceSynchronize())) return 0;

    // Broadcast updated weights from GPU 0 to GPUs 1..G-1
    if (G > 1) {
        if (!cuda_ok(cudaMemcpy(ctx->h_sync_buf.data(), g0.d_W, N * sizeof(float), cudaMemcpyDeviceToHost))) return 0;
        for (int g = 1; g < G; ++g) {
            if (!cuda_ok(cudaSetDevice(g))) return 0;
            if (!cuda_ok(cudaMemcpy(ctx->gpus[g].d_W, ctx->h_sync_buf.data(), N * sizeof(float), cudaMemcpyHostToDevice))) return 0;
        }
        cudaSetDevice(0);
    }

    if (out_loss) *out_loss = total_loss;
    if (out_grad_norm) *out_grad_norm = grad_norm;
    return 1;
}

int lx_cuda_eval_loss(
    void* handle,
    int n_seqs, int T_stride,
    const int* tokens_flat, const int* lens, const int* plens, const uint8_t* loss_mask_flat,
    float label_smoothing, int use_ema_weights, double* out_loss
) {
    auto* ctx = static_cast<CudaTrainerCtx*>(handle);
    if (!ctx || n_seqs <= 0 || T_stride < 2) return 0;
    if (!cuda_ok(cudaSetDevice(0))) return 0;
    auto& g0 = ctx->gpus[0];
    double loss_sum = 0.0;
    int pos = 0;
    while (pos < n_seqs) {
        int mb = std::min(ctx->max_micro_bs, n_seqs - pos);
        int max_len = 2;
        for (int i = 0; i < mb; ++i) {
            int lb = std::min(ctx->max_T, lens[pos + i]);
            if (lb > max_len) max_len = lb;
        }
        if (max_len > T_stride) max_len = T_stride;
        std::vector<int> p_tok(static_cast<size_t>(mb) * max_len, 0);
        std::vector<uint8_t> p_mask;
        if (loss_mask_flat) p_mask.assign(static_cast<size_t>(mb) * max_len, 0);
        for (int i = 0; i < mb; ++i) {
            int src_row = pos + i;
            int lb = std::min(max_len, lens[src_row]);
            std::memcpy(p_tok.data() + static_cast<size_t>(i) * max_len,
                        tokens_flat + static_cast<size_t>(src_row) * T_stride,
                        static_cast<size_t>(lb) * sizeof(int));
            if (loss_mask_flat) {
                std::memcpy(p_mask.data() + static_cast<size_t>(i) * max_len,
                            loss_mask_flat + static_cast<size_t>(src_row) * T_stride,
                            static_cast<size_t>(lb) * sizeof(uint8_t));
            }
        }
        if (!run_micro_batch(
                *ctx, g0, mb, max_len,
                p_tok.data(), lens + pos, plens + pos,
                loss_mask_flat ? p_mask.data() : nullptr,
                loss_mask_flat ? 1 : 0,
                label_smoothing, 0.0f, 0ULL, 0, use_ema_weights, loss_sum)) {
            return 0;
        }
        pos += mb;
    }
    if (out_loss) *out_loss = loss_sum;
    return 1;
}

} // extern "C"
