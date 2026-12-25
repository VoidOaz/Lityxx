// Lityx Neural AI (LAI1) — Resident Apple Silicon Metal + MPSMatrixMultiplication Trainer
// Compiled optionally on macOS into liblityx_metal.dylib:
//   clang++ -std=c++17 -O3 -fobjc-arc -shared -fPIC \
//     -framework Metal -framework MetalPerformanceShaders -framework Foundation \
//     lityx_metal_trainer.mm -o liblityx_metal.dylib
// Uses MTLResourceStorageModeShared (unified memory zero-copy between CPU & M-series GPU).

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include "lityx_gpu_trainer_abi.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

static const char* kLityxMetalSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

inline uint64_t lx_xs(thread uint64_t& st) {
    uint64_t x = st;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    st = x;
    return x * 2685821657736338717ULL;
}

inline float lx_drop(uint64_t seed, uint64_t idx, uint64_t thresh, float inv_keep) {
    uint64_t st = seed ^ (idx * 0x9E3779B97F4A7C15ULL + 0xBF58476D1CE4E5B9ULL);
    return ((lx_xs(st) & 0xFFFFFFFFULL) < thresh) ? inv_keep : 0.0f;
}

kernel void emb_fwd(
    device const float* tok_emb [[buffer(0)]],
    device const int* tokens [[buffer(1)]],
    device float* x_out [[buffer(2)]],
    device float* drop_mask [[buffer(3)]],
    constant int4& dims [[buffer(4)]], // BT, D, V, use_drop
    constant uint64_t* drop_p [[buffer(5)]], // seed, thresh
    constant float& inv_keep [[buffer(6)]],
    uint idx [[thread_position_in_grid]]) {
    int total = dims.x * dims.y;
    if ((int)idx >= total) return;
    int bt = (int)idx / dims.y;
    int d = (int)idx - bt * dims.y;
    int tid = tokens[bt];
    if (tid < 0 || tid >= dims.z) tid = 0;
    float v = tok_emb[(uint)tid * (uint)dims.y + (uint)d];
    if (dims.w) {
        float m = lx_drop(drop_p[0], (uint64_t)idx, drop_p[1], inv_keep);
        drop_mask[idx] = m;
        v *= m;
    }
    x_out[idx] = v;
}

kernel void rmsnorm_fwd(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* out [[buffer(2)]],
    device float* inv_out [[buffer(3)]],
    constant int& D [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    uint bt [[thread_position_in_grid]]) {
    uint base = bt * (uint)D;
    float sq = 0.0f;
    for (int d = 0; d < D; ++d) { float v = x[base + d]; sq += v * v; }
    float inv = rsqrt(sq / (float)D + eps);
    inv_out[bt] = inv;
    for (int d = 0; d < D; ++d) out[base + d] = x[base + d] * inv * w[d];
}

kernel void rope_fwd(
    device float* q [[buffer(0)]],
    device float* k [[buffer(1)]],
    device const float* rc [[buffer(2)]],
    device const float* rs [[buffer(3)]],
    constant int4& bthh [[buffer(4)]], // B, T, H, HD
    uint idx [[thread_position_in_grid]]) {
    int half = bthh.w >> 1;
    if ((int)idx >= bthh.x * bthh.y * bthh.z * half) return;
    int i = (int)idx % half; int tmp = (int)idx / half;
    int h = tmp % bthh.z; tmp /= bthh.z;
    int t = tmp % bthh.y; int b = tmp / bthh.y;
    float c = rc[t * half + i], s = rs[t * half + i];
    uint off = ((uint)(b * bthh.y + t) * (uint)bthh.z + (uint)h) * (uint)bthh.w + (uint)(i << 1);
    float q0 = q[off], q1 = q[off + 1]; q[off] = q0 * c - q1 * s; q[off + 1] = q0 * s + q1 * c;
    float k0 = k[off], k1 = k[off + 1]; k[off] = k0 * c - k1 * s; k[off + 1] = k0 * s + k1 * c;
}

kernel void rope_bwd(
    device float* dq [[buffer(0)]],
    device float* dk [[buffer(1)]],
    device const float* rc [[buffer(2)]],
    device const float* rs [[buffer(3)]],
    constant int4& bthh [[buffer(4)]],
    uint idx [[thread_position_in_grid]]) {
    int half = bthh.w >> 1;
    if ((int)idx >= bthh.x * bthh.y * bthh.z * half) return;
    int i = (int)idx % half; int tmp = (int)idx / half;
    int h = tmp % bthh.z; tmp /= bthh.z;
    int t = tmp % bthh.y; int b = tmp / bthh.y;
    float c = rc[t * half + i], s = rs[t * half + i];
    uint off = ((uint)(b * bthh.y + t) * (uint)bthh.z + (uint)h) * (uint)bthh.w + (uint)(i << 1);
    float gq0 = dq[off], gq1 = dq[off + 1]; dq[off] = gq0 * c + gq1 * s; dq[off + 1] = -gq0 * s + gq1 * c;
    float gk0 = dk[off], gk1 = dk[off + 1]; dk[off] = gk0 * c + gk1 * s; dk[off + 1] = -gk0 * s + gk1 * c;
}

kernel void attn_fwd(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device float* ctx [[buffer(3)]],
    constant int4& bthh [[buffer(4)]],
    constant float& scale [[buffer(5)]],
    uint bid [[thread_position_in_grid]]) {
    int T = bthh.y, H = bthh.z, HD = bthh.w, D = H * HD;
    if ((int)bid >= bthh.x * H * T) return;
    int t = (int)bid % T; int tmp = (int)bid / T;
    int h = tmp % H; int b = tmp / H;
    uint qoff = (uint)(b * T + t) * (uint)D + (uint)(h * HD);
    float mx = -1e30f;
    for (int s = 0; s <= t; ++s) {
        uint koff = (uint)(b * T + s) * (uint)D + (uint)(h * HD);
        float dot = 0.0f; for (int d = 0; d < HD; ++d) dot += q[qoff + d] * k[koff + d];
        dot *= scale; if (dot > mx) mx = dot;
    }
    for (int d = 0; d < HD; ++d) ctx[qoff + d] = 0.0f;
    float sum = 0.0f;
    for (int s = 0; s <= t; ++s) {
        uint off = (uint)(b * T + s) * (uint)D + (uint)(h * HD);
        float dot = 0.0f; for (int d = 0; d < HD; ++d) dot += q[qoff + d] * k[off + d];
        float e = exp(dot * scale - mx); sum += e;
        for (int d = 0; d < HD; ++d) ctx[qoff + d] += e * v[off + d];
    }
    float inv = 1.0f / (sum + 1e-12f);
    for (int d = 0; d < HD; ++d) ctx[qoff + d] *= inv;
}

kernel void swiglu_fwd(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device float* silu_gate [[buffer(2)]],
    device float* ffn_act [[buffer(3)]],
    constant int& n [[buffer(4)]],
    uint i [[thread_position_in_grid]]) {
    if ((int)i >= n) return;
    float g = gate[i], gc = clamp(g, -30.0f, 30.0f);
    float sg = g / (1.0f + exp(-gc));
    silu_gate[i] = sg;
    ffn_act[i] = sg * up[i];
}

kernel void swiglu_bwd(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device const float* silu_gate [[buffer(2)]],
    device const float* d_ffn_act [[buffer(3)]],
    device float* d_gate [[buffer(4)]],
    device float* d_up [[buffer(5)]],
    constant int& n [[buffer(6)]],
    uint i [[thread_position_in_grid]]) {
    if ((int)i >= n) return;
    float gc = clamp(gate[i], -30.0f, 30.0f);
    float sig = 1.0f / (1.0f + exp(-gc));
    float df = d_ffn_act[i];
    d_up[i] = df * silu_gate[i];
    d_gate[i] = (df * up[i]) * (sig * (1.0f + gc * (1.0f - sig)));
}

kernel void res_add_drop(
    device const float* xin [[buffer(0)]],
    device const float* proj [[buffer(1)]],
    device float* xout [[buffer(2)]],
    device float* dmask [[buffer(3)]],
    constant int2& nu [[buffer(4)]], // n, use_drop
    constant uint64_t* dp [[buffer(5)]],
    constant float& inv_keep [[buffer(6)]],
    uint i [[thread_position_in_grid]]) {
    if ((int)i >= nu.x) return;
    if (nu.y) { float m = lx_drop(dp[0], (uint64_t)i, dp[1], inv_keep); dmask[i] = m; xout[i] = xin[i] + proj[i] * m; }
    else xout[i] = xin[i] + proj[i];
}

kernel void mask_mul(
    device const float* dx [[buffer(0)]],
    device const float* m [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant int2& nu [[buffer(3)]],
    uint i [[thread_position_in_grid]]) {
    if ((int)i >= nu.x) return;
    out[i] = nu.y ? (dx[i] * m[i]) : dx[i];
}

kernel void adamw_ema(
    device float* W [[buffer(0)]],
    device const float* G [[buffer(1)]],
    device float* M [[buffer(2)]],
    device float* V [[buffer(3)]],
    device float* EMA [[buffer(4)]],
    device const float* WDm [[buffer(5)]],
    constant float* p [[buffer(6)]], // clip_scale, b1, b2, inv_bc1, inv_bc2, lr, wd, eps, ema_decay
    constant int2& nu [[buffer(7)]], // n, use_ema
    uint i [[thread_position_in_grid]]) {
    if ((int)i >= nu.x) return;
    float g = G[i] * p[0];
    float m = p[1] * M[i] + (1.0f - p[1]) * g;
    float v = p[2] * V[i] + (1.0f - p[2]) * (g * g);
    M[i] = m; V[i] = v;
    float w = W[i];
    if (WDm[i] > 0.5f && p[6] > 0.0f) w -= p[5] * p[6] * w;
    w -= p[5] * (m * p[3]) / (sqrt(v * p[4]) + p[7]);
    W[i] = w;
    if (nu.y) EMA[i] = p[8] * EMA[i] + (1.0f - p[8]) * w;
}
)MSL";

struct MetalLayerActs {
    id<MTLBuffer> x_in = nil, x_norm1 = nil, inv_rms1 = nil;
    id<MTLBuffer> q = nil, k = nil, v = nil, attn_ctx = nil, drop_att = nil;
    id<MTLBuffer> x_mid = nil, x_norm2 = nil, inv_rms2 = nil;
    id<MTLBuffer> gate = nil, up = nil, silu_gate = nil, ffn_act = nil, drop_ffn = nil;
};

struct MetalTrainerCtx {
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> lib = nil;
    id<MTLComputePipelineState> p_emb_fwd = nil, p_rms_fwd = nil, p_rope_fwd = nil, p_rope_bwd = nil;
    id<MTLComputePipelineState> p_attn_fwd = nil, p_swiglu_fwd = nil, p_swiglu_bwd = nil;
    id<MTLComputePipelineState> p_res_add = nil, p_mask_mul = nil, p_adamw = nil;

    int L = 0, D = 0, H = 0, HD = 0, F = 0, V = 0, max_T = 0, max_micro_bs = 1;
    int use_ema_alloc = 0;
    float norm_eps = 1e-5f;
    size_t total_params = 0;
    std::vector<size_t> t_offsets, t_sizes;
    std::vector<float> h_wd_mask;

    // Unified-memory shared buffers (zero-copy between CPU and Apple Silicon GPU)
    id<MTLBuffer> b_W = nil, b_G = nil, b_M = nil, b_V = nil, b_EMA = nil, b_WD = nil;
    id<MTLBuffer> b_rope_cos = nil, b_rope_sin = nil;
    id<MTLBuffer> b_tokens = nil, b_x = nil, b_emb_drop = nil, b_attn_proj = nil, b_ffn_out = nil;
    id<MTLBuffer> b_x_before_final = nil, b_x_final = nil, b_inv_rms_final = nil;
    id<MTLBuffer> b_logits = nil, b_d_logits = nil, b_dx_final = nil, b_dx = nil;
    id<MTLBuffer> b_d_x_mid = nil, b_d_ffn_act = nil, b_d_gate = nil, b_d_up = nil;
    id<MTLBuffer> b_d_x_norm2 = nil, b_d_ctx = nil, b_dq = nil, b_dk = nil, b_dv = nil, b_d_x_norm1 = nil;
    std::vector<MetalLayerActs> acts;

    id<MTLBuffer> alloc_shared(size_t bytes) {
        return [dev newBufferWithLength:(bytes > 0 ? bytes : 16) options:MTLResourceStorageModeShared];
    }

    id<MTLComputePipelineState> make_pso(const char* fn_name) {
        NSError* err = nil;
        id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:fn_name]];
        if (!fn) return nil;
        return [dev newComputePipelineStateWithFunction:fn error:&err];
    }
};

void encode_mps_gemm(id<MTLDevice> dev, id<MTLCommandBuffer> cb,
                     id<MTLBuffer> A, size_t offA, id<MTLBuffer> B, size_t offB,
                     id<MTLBuffer> C, size_t offC,
                     int M, int N, int K, bool transA, bool transB, bool accumulate) {
    NSUInteger aRows = transA ? K : M, aCols = transA ? M : K;
    NSUInteger bRows = transB ? N : K, bCols = transB ? K : N;
    MPSMatrixDescriptor* dA = [MPSMatrixDescriptor matrixDescriptorWithRows:aRows columns:aCols rowBytes:aCols * sizeof(float) dataType:MPSDataTypeFloat32];
    MPSMatrixDescriptor* dB = [MPSMatrixDescriptor matrixDescriptorWithRows:bRows columns:bCols rowBytes:bCols * sizeof(float) dataType:MPSDataTypeFloat32];
    MPSMatrixDescriptor* dC = [MPSMatrixDescriptor matrixDescriptorWithRows:M columns:N rowBytes:N * sizeof(float) dataType:MPSDataTypeFloat32];
    MPSMatrix* mA = [[MPSMatrix alloc] initWithBuffer:A offset:offA * sizeof(float) descriptor:dA];
    MPSMatrix* mB = [[MPSMatrix alloc] initWithBuffer:B offset:offB * sizeof(float) descriptor:dB];
    MPSMatrix* mC = [[MPSMatrix alloc] initWithBuffer:C offset:offC * sizeof(float) descriptor:dC];
    MPSMatrixMultiplication* mm = [[MPSMatrixMultiplication alloc]
        initWithDevice:dev transposeLeft:transA transposeRight:transB
        resultRows:M resultColumns:N interiorColumns:K alpha:1.0 beta:(accumulate ? 1.0 : 0.0)];
    [mm encodeToCommandBuffer:cb leftMatrix:mA rightMatrix:mB resultMatrix:mC];
}

void dispatch_1d(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso, size_t count) {
    [enc setComputePipelineState:pso];
    NSUInteger tg = std::min<NSUInteger>(pso.maxTotalThreadsPerThreadgroup, 256);
    if (tg == 0) tg = 1;
    [enc dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
}

bool run_micro_batch(
    MetalTrainerCtx& ctx, int B, int T,
    const int* h_tokens, const int* h_lens, const int* h_plens, const uint8_t* h_mask, int has_mask,
    float label_smoothing, float dropout_rate, uint64_t drop_seed,
    int do_backward, int use_ema_weights, double& out_loss_sum
) {
    if (B <= 0 || T < 2) return true;
    @autoreleasepool {
        const int D = ctx.D, H = ctx.H, HD = ctx.HD, F = ctx.F, V = ctx.V, L = ctx.L, BT = B * T;
        const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
        id<MTLBuffer> Wbuf = (use_ema_weights && ctx.b_EMA) ? ctx.b_EMA : ctx.b_W;
        const bool use_drop = (do_backward && dropout_rate > 0.001f);
        const float keep_p = 1.0f - std::min(0.45f, dropout_rate);
        const float inv_keep = 1.0f / keep_p;
        const uint64_t drop_thresh = static_cast<uint64_t>(keep_p * static_cast<double>(0xFFFFFFFFU));
        std::memcpy(ctx.b_tokens.contents, h_tokens, static_cast<size_t>(BT) * sizeof(int));

        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        // Embedding forward
        {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            int dims[4] = {BT, D, V, use_drop ? 1 : 0};
            uint64_t dp[2] = {drop_seed ^ 0x1111ULL, drop_thresh};
            [enc setBuffer:Wbuf offset:ctx.t_offsets[0] * sizeof(float) atIndex:0];
            [enc setBuffer:ctx.b_tokens offset:0 atIndex:1];
            [enc setBuffer:ctx.b_x offset:0 atIndex:2];
            [enc setBuffer:ctx.b_emb_drop offset:0 atIndex:3];
            [enc setBytes:dims length:sizeof(dims) atIndex:4];
            [enc setBytes:dp length:sizeof(dp) atIndex:5];
            [enc setBytes:&inv_keep length:sizeof(float) atIndex:6];
            dispatch_1d(enc, ctx.p_emb_fwd, static_cast<size_t>(BT * D));
            [enc endEncoding];
        }

        int bthh[4] = {B, T, H, HD};
        for (int l = 0; l < L; ++l) {
            const size_t base = 2 + static_cast<size_t>(l) * 9;
            auto& ac = ctx.acts[l];
            {
                id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
                [bl copyFromBuffer:ctx.b_x sourceOffset:0 toBuffer:ac.x_in destinationOffset:0 size:static_cast<size_t>(BT * D) * sizeof(float)];
                [bl endEncoding];
            }
            {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setBuffer:ac.x_in offset:0 atIndex:0];
                [enc setBuffer:Wbuf offset:ctx.t_offsets[base + 0] * sizeof(float) atIndex:1];
                [enc setBuffer:ac.x_norm1 offset:0 atIndex:2];
                [enc setBuffer:ac.inv_rms1 offset:0 atIndex:3];
                [enc setBytes:&D length:sizeof(int) atIndex:4];
                [enc setBytes:&ctx.norm_eps length:sizeof(float) atIndex:5];
                dispatch_1d(enc, ctx.p_rms_fwd, static_cast<size_t>(BT));
                [enc endEncoding];
            }
            encode_mps_gemm(ctx.dev, cb, ac.x_norm1, 0, Wbuf, ctx.t_offsets[base + 1], ac.q, 0, BT, D, D, false, true, false);
            encode_mps_gemm(ctx.dev, cb, ac.x_norm1, 0, Wbuf, ctx.t_offsets[base + 2], ac.k, 0, BT, D, D, false, true, false);
            encode_mps_gemm(ctx.dev, cb, ac.x_norm1, 0, Wbuf, ctx.t_offsets[base + 3], ac.v, 0, BT, D, D, false, true, false);
            {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setBuffer:ac.q offset:0 atIndex:0];
                [enc setBuffer:ac.k offset:0 atIndex:1];
                [enc setBuffer:ctx.b_rope_cos offset:0 atIndex:2];
                [enc setBuffer:ctx.b_rope_sin offset:0 atIndex:3];
                [enc setBytes:bthh length:sizeof(bthh) atIndex:4];
                dispatch_1d(enc, ctx.p_rope_fwd, static_cast<size_t>(B * T * H * (HD >> 1)));

                [enc setBuffer:ac.q offset:0 atIndex:0];
                [enc setBuffer:ac.k offset:0 atIndex:1];
                [enc setBuffer:ac.v offset:0 atIndex:2];
                [enc setBuffer:ac.attn_ctx offset:0 atIndex:3];
                [enc setBytes:bthh length:sizeof(bthh) atIndex:4];
                [enc setBytes:&scale length:sizeof(float) atIndex:5];
                dispatch_1d(enc, ctx.p_attn_fwd, static_cast<size_t>(B * H * T));
                [enc endEncoding];
            }
            encode_mps_gemm(ctx.dev, cb, ac.attn_ctx, 0, Wbuf, ctx.t_offsets[base + 4], ctx.b_attn_proj, 0, BT, D, D, false, true, false);
            {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                int nu[2] = {BT * D, use_drop ? 1 : 0};
                uint64_t dp[2] = {drop_seed ^ (static_cast<uint64_t>(l + 1) * 0x22223333ULL), drop_thresh};
                [enc setBuffer:ac.x_in offset:0 atIndex:0];
                [enc setBuffer:ctx.b_attn_proj offset:0 atIndex:1];
                [enc setBuffer:ac.x_mid offset:0 atIndex:2];
                [enc setBuffer:ac.drop_att offset:0 atIndex:3];
                [enc setBytes:nu length:sizeof(nu) atIndex:4];
                [enc setBytes:dp length:sizeof(dp) atIndex:5];
                [enc setBytes:&inv_keep length:sizeof(float) atIndex:6];
                dispatch_1d(enc, ctx.p_res_add, static_cast<size_t>(BT * D));

                [enc setBuffer:ac.x_mid offset:0 atIndex:0];
                [enc setBuffer:Wbuf offset:ctx.t_offsets[base + 5] * sizeof(float) atIndex:1];
                [enc setBuffer:ac.x_norm2 offset:0 atIndex:2];
                [enc setBuffer:ac.inv_rms2 offset:0 atIndex:3];
                [enc setBytes:&D length:sizeof(int) atIndex:4];
                [enc setBytes:&ctx.norm_eps length:sizeof(float) atIndex:5];
                dispatch_1d(enc, ctx.p_rms_fwd, static_cast<size_t>(BT));
                [enc endEncoding];
            }
            encode_mps_gemm(ctx.dev, cb, ac.x_norm2, 0, Wbuf, ctx.t_offsets[base + 6], ac.gate, 0, BT, F, D, false, true, false);
            encode_mps_gemm(ctx.dev, cb, ac.x_norm2, 0, Wbuf, ctx.t_offsets[base + 7], ac.up, 0, BT, F, D, false, true, false);
            {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                int ntf = BT * F;
                [enc setBuffer:ac.gate offset:0 atIndex:0];
                [enc setBuffer:ac.up offset:0 atIndex:1];
                [enc setBuffer:ac.silu_gate offset:0 atIndex:2];
                [enc setBuffer:ac.ffn_act offset:0 atIndex:3];
                [enc setBytes:&ntf length:sizeof(int) atIndex:4];
                dispatch_1d(enc, ctx.p_swiglu_fwd, static_cast<size_t>(ntf));
                [enc endEncoding];
            }
            encode_mps_gemm(ctx.dev, cb, ac.ffn_act, 0, Wbuf, ctx.t_offsets[base + 8], ctx.b_ffn_out, 0, BT, D, F, false, true, false);
            {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                int nu[2] = {BT * D, use_drop ? 1 : 0};
                uint64_t dp[2] = {drop_seed ^ (static_cast<uint64_t>(l + 1) * 0x44445555ULL), drop_thresh};
                [enc setBuffer:ac.x_mid offset:0 atIndex:0];
                [enc setBuffer:ctx.b_ffn_out offset:0 atIndex:1];
                [enc setBuffer:ctx.b_x offset:0 atIndex:2];
                [enc setBuffer:ac.drop_ffn offset:0 atIndex:3];
                [enc setBytes:nu length:sizeof(nu) atIndex:4];
                [enc setBytes:dp length:sizeof(dp) atIndex:5];
                [enc setBytes:&inv_keep length:sizeof(float) atIndex:6];
                dispatch_1d(enc, ctx.p_res_add, static_cast<size_t>(BT * D));
                [enc endEncoding];
            }
        }

        // Final RMSNorm + LM Head
        {
            id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
            [bl copyFromBuffer:ctx.b_x sourceOffset:0 toBuffer:ctx.b_x_before_final destinationOffset:0 size:static_cast<size_t>(BT * D) * sizeof(float)];
            [bl endEncoding];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setBuffer:ctx.b_x_before_final offset:0 atIndex:0];
            [enc setBuffer:Wbuf offset:ctx.t_offsets[1] * sizeof(float) atIndex:1];
            [enc setBuffer:ctx.b_x_final offset:0 atIndex:2];
            [enc setBuffer:ctx.b_inv_rms_final offset:0 atIndex:3];
            [enc setBytes:&D length:sizeof(int) atIndex:4];
            [enc setBytes:&ctx.norm_eps length:sizeof(float) atIndex:5];
            dispatch_1d(enc, ctx.p_rms_fwd, static_cast<size_t>(BT));
            [enc endEncoding];
        }
        encode_mps_gemm(ctx.dev, cb, ctx.b_x_final, 0, Wbuf, ctx.t_offsets[0], ctx.b_logits, 0, BT, V, D, false, true, false);
        [cb commit];
        [cb waitUntilCompleted];

        // Unified memory zero-copy CE + Z-loss (reads b_logits directly without PCIe transfer!)
        const float* logits = static_cast<const float*>(ctx.b_logits.contents);
        float* d_logits = static_cast<float*>(ctx.b_d_logits.contents);
        const float ls_other = label_smoothing / static_cast<float>(V);
        const float ls_tgt = 1.0f - label_smoothing + ls_other;
        constexpr float Z_COEFF = 1.0e-4f;
        for (int b = 0; b < B; ++b) {
            int len = std::min(h_lens[b], T), plen = std::max(0, h_plens[b]);
            float tw = 0.0f;
            for (int t = 0; t + 1 < len; ++t) {
                if (h_tokens[b * T + t + 1] == 0) continue;
                tw += (has_mask && h_mask) ? (h_mask[b * T + t + 1] ? 1.0f : 0.0f) : ((t + 1 >= plen) ? 1.0f : 0.0f);
            }
            if (tw <= 0.0f) tw = 1.0f;
            for (int t = 0; t < T; ++t) {
                int bt = b * T + t;
                float* dlr = d_logits + static_cast<size_t>(bt) * V;
                float pw = 0.0f;
                if (t + 1 < len && h_tokens[b * T + t + 1] != 0) {
                    pw = (has_mask && h_mask) ? (h_mask[b * T + t + 1] ? 1.0f : 0.0f) : ((t + 1 >= plen) ? 1.0f : 0.0f);
                }
                if (pw <= 0.0f) {
                    if (do_backward) std::memset(dlr, 0, static_cast<size_t>(V) * sizeof(float));
                    continue;
                }
                const float* lr = logits + static_cast<size_t>(bt) * V;
                int tgt = std::clamp(h_tokens[bt + 1], 0, V - 1);
                float mx = lr[0]; for (int v = 1; v < V; ++v) if (lr[v] > mx) mx = lr[v];
                float se = 0.0f, ssh = 0.0f;
                for (int v = 0; v < V; ++v) {
                    float sh = lr[v] - mx; float e = std::exp(sh); se += e; ssh += sh;
                    if (do_backward) dlr[v] = e;
                }
                float w = pw / tw;
                float log_z = std::log(se + 1e-12f);
                float zc = std::max(-15.0f, std::min(15.0f, mx + log_z));
                double nll = std::max(0.0, static_cast<double>(log_z) - (1.0 - label_smoothing) * (lr[tgt] - mx) - label_smoothing * (ssh / V));
                out_loss_sum += static_cast<double>(w) * (nll + static_cast<double>(Z_COEFF) * zc * zc);
                if (do_backward) {
                    float w_inv = (w / (se + 1e-12f)) * (1.0f + 2.0f * Z_COEFF * zc);
                    for (int v = 0; v < V; ++v) dlr[v] = dlr[v] * w_inv - w * ls_other;
                    dlr[tgt] -= w * (ls_tgt - ls_other);
                }
            }
        }
        if (!do_backward) return true;

        // Backward GEMMs on MPS + RMSNorm/Attention/RoPE on unified memory
        const float* Wf = static_cast<const float*>(Wbuf.contents);
        float* Gf = static_cast<float*>(ctx.b_G.contents);
        id<MTLCommandBuffer> cb2 = [ctx.queue commandBuffer];
        encode_mps_gemm(ctx.dev, cb2, ctx.b_d_logits, 0, Wbuf, ctx.t_offsets[0], ctx.b_dx_final, 0, BT, D, V, false, false, false);
        encode_mps_gemm(ctx.dev, cb2, ctx.b_d_logits, 0, ctx.b_x_final, 0, ctx.b_G, ctx.t_offsets[0], V, D, BT, true, false, true);
        [cb2 commit];
        [cb2 waitUntilCompleted];

        auto rms_bwd_um = [&](const float* x, const float* dy, const float* w, const float* inv_rms, float* dw, float* dx) {
            for (int bt = 0; bt < BT; ++bt) {
                const float* xr = x + static_cast<size_t>(bt) * D;
                const float* dyr = dy + static_cast<size_t>(bt) * D;
                float* dxr = dx + static_cast<size_t>(bt) * D;
                float inv = inv_rms[bt], dot = 0.0f;
                for (int d = 0; d < D; ++d) dot += dyr[d] * w[d] * xr[d];
                float coeff = (dot * inv * inv) / static_cast<float>(D);
                for (int d = 0; d < D; ++d) {
                    dxr[d] += (dyr[d] * w[d] - xr[d] * coeff) * inv;
                    dw[d] += dyr[d] * xr[d] * inv;
                }
            }
        };

        std::memset(ctx.b_dx.contents, 0, static_cast<size_t>(BT * D) * sizeof(float));
        rms_bwd_um(static_cast<const float*>(ctx.b_x_before_final.contents),
                   static_cast<const float*>(ctx.b_dx_final.contents),
                   Wf + ctx.t_offsets[1],
                   static_cast<const float*>(ctx.b_inv_rms_final.contents),
                   Gf + ctx.t_offsets[1],
                   static_cast<float*>(ctx.b_dx.contents));

        for (int l = L - 1; l >= 0; --l) {
            const size_t base = 2 + static_cast<size_t>(l) * 9;
            auto& ac = ctx.acts[l];
            id<MTLCommandBuffer> cbl = [ctx.queue commandBuffer];
            {
                id<MTLComputeCommandEncoder> enc = [cbl computeCommandEncoder];
                int nu[2] = {BT * D, use_drop ? 1 : 0};
                [enc setBuffer:ctx.b_dx offset:0 atIndex:0];
                [enc setBuffer:ac.drop_ffn offset:0 atIndex:1];
                [enc setBuffer:ctx.b_ffn_out offset:0 atIndex:2];
                [enc setBytes:nu length:sizeof(nu) atIndex:3];
                dispatch_1d(enc, ctx.p_mask_mul, static_cast<size_t>(BT * D));
                [enc endEncoding];
            }
            encode_mps_gemm(ctx.dev, cbl, ctx.b_ffn_out, 0, Wbuf, ctx.t_offsets[base + 8], ctx.b_d_ffn_act, 0, BT, F, D, false, false, false);
            encode_mps_gemm(ctx.dev, cbl, ctx.b_ffn_out, 0, ac.ffn_act, 0, ctx.b_G, ctx.t_offsets[base + 8], D, F, BT, true, false, true);
            {
                id<MTLComputeCommandEncoder> enc = [cbl computeCommandEncoder];
                int ntf = BT * F;
                [enc setBuffer:ac.gate offset:0 atIndex:0];
                [enc setBuffer:ac.up offset:0 atIndex:1];
                [enc setBuffer:ac.silu_gate offset:0 atIndex:2];
                [enc setBuffer:ctx.b_d_ffn_act offset:0 atIndex:3];
                [enc setBuffer:ctx.b_d_gate offset:0 atIndex:4];
                [enc setBuffer:ctx.b_d_up offset:0 atIndex:5];
                [enc setBytes:&ntf length:sizeof(int) atIndex:6];
                dispatch_1d(enc, ctx.p_swiglu_bwd, static_cast<size_t>(ntf));
                [enc endEncoding];
            }
            encode_mps_gemm(ctx.dev, cbl, ctx.b_d_gate, 0, Wbuf, ctx.t_offsets[base + 6], ctx.b_d_x_norm2, 0, BT, D, F, false, false, false);
            encode_mps_gemm(ctx.dev, cbl, ctx.b_d_gate, 0, ac.x_norm2, 0, ctx.b_G, ctx.t_offsets[base + 6], F, D, BT, true, false, true);
            encode_mps_gemm(ctx.dev, cbl, ctx.b_d_up, 0, Wbuf, ctx.t_offsets[base + 7], ctx.b_d_x_norm2, 0, BT, D, F, false, false, true);
            encode_mps_gemm(ctx.dev, cbl, ctx.b_d_up, 0, ac.x_norm2, 0, ctx.b_G, ctx.t_offsets[base + 7], F, D, BT, true, false, true);
            [cbl commit];
            [cbl waitUntilCompleted];

            std::memcpy(ctx.b_d_x_mid.contents, ctx.b_dx.contents, static_cast<size_t>(BT * D) * sizeof(float));
            rms_bwd_um(static_cast<const float*>(ac.x_mid.contents),
                       static_cast<const float*>(ctx.b_d_x_norm2.contents),
                       Wf + ctx.t_offsets[base + 5],
                       static_cast<const float*>(ac.inv_rms2.contents),
                       Gf + ctx.t_offsets[base + 5],
                       static_cast<float*>(ctx.b_d_x_mid.contents));

            id<MTLCommandBuffer> cba = [ctx.queue commandBuffer];
            {
                id<MTLComputeCommandEncoder> enc = [cba computeCommandEncoder];
                int nu[2] = {BT * D, use_drop ? 1 : 0};
                [enc setBuffer:ctx.b_d_x_mid offset:0 atIndex:0];
                [enc setBuffer:ac.drop_att offset:0 atIndex:1];
                [enc setBuffer:ctx.b_attn_proj offset:0 atIndex:2];
                [enc setBytes:nu length:sizeof(nu) atIndex:3];
                dispatch_1d(enc, ctx.p_mask_mul, static_cast<size_t>(BT * D));
                [enc endEncoding];
            }
            encode_mps_gemm(ctx.dev, cba, ctx.b_attn_proj, 0, Wbuf, ctx.t_offsets[base + 4], ctx.b_d_ctx, 0, BT, D, D, false, false, false);
            encode_mps_gemm(ctx.dev, cba, ctx.b_attn_proj, 0, ac.attn_ctx, 0, ctx.b_G, ctx.t_offsets[base + 4], D, D, BT, true, false, true);
            [cba commit];
            [cba waitUntilCompleted];

            // Attention backward on unified memory + RoPE backward on Metal
            std::memset(ctx.b_dq.contents, 0, static_cast<size_t>(BT * D) * sizeof(float));
            std::memset(ctx.b_dk.contents, 0, static_cast<size_t>(BT * D) * sizeof(float));
            std::memset(ctx.b_dv.contents, 0, static_cast<size_t>(BT * D) * sizeof(float));
            const float* aq = static_cast<const float*>(ac.q.contents);
            const float* ak = static_cast<const float*>(ac.k.contents);
            const float* av = static_cast<const float*>(ac.v.contents);
            const float* dctx = static_cast<const float*>(ctx.b_d_ctx.contents);
            float* dq = static_cast<float*>(ctx.b_dq.contents);
            float* dk = static_cast<float*>(ctx.b_dk.contents);
            float* dv = static_cast<float*>(ctx.b_dv.contents);
            std::vector<float> probs(T), dpv(T);
            for (int b = 0; b < B; ++b) {
                for (int h = 0; h < H; ++h) {
                    for (int t = 0; t < T; ++t) {
                        const float* qt = aq + static_cast<size_t>(b * T + t) * D + h * HD;
                        const float* dct = dctx + static_cast<size_t>(b * T + t) * D + h * HD;
                        float* dqt = dq + static_cast<size_t>(b * T + t) * D + h * HD;
                        float mx = -1e30f;
                        for (int s = 0; s <= t; ++s) {
                            const float* ks = ak + static_cast<size_t>(b * T + s) * D + h * HD;
                            float dot = 0.0f; for (int d = 0; d < HD; ++d) dot += qt[d] * ks[d];
                            probs[s] = dot * scale; if (probs[s] > mx) mx = probs[s];
                        }
                        float sum = 0.0f, mean_dp = 0.0f;
                        for (int s = 0; s <= t; ++s) { probs[s] = std::exp(probs[s] - mx); sum += probs[s]; }
                        float inv = 1.0f / (sum + 1e-12f);
                        for (int s = 0; s <= t; ++s) {
                            probs[s] *= inv;
                            const float* vs = av + static_cast<size_t>(b * T + s) * D + h * HD;
                            float dp = 0.0f; for (int d = 0; d < HD; ++d) dp += dct[d] * vs[d];
                            dpv[s] = dp; mean_dp += probs[s] * dp;
                        }
                        for (int s = 0; s <= t; ++s) {
                            const float* ks = ak + static_cast<size_t>(b * T + s) * D + h * HD;
                            float* dks = dk + static_cast<size_t>(b * T + s) * D + h * HD;
                            float* dvs = dv + static_cast<size_t>(b * T + s) * D + h * HD;
                            float ds = probs[s] * (dpv[s] - mean_dp) * scale;
                            for (int d = 0; d < HD; ++d) { dqt[d] += ds * ks[d]; dks[d] += ds * qt[d]; dvs[d] += probs[s] * dct[d]; }
                        }
                    }
                }
            }
            id<MTLCommandBuffer> cbr = [ctx.queue commandBuffer];
            {
                id<MTLComputeCommandEncoder> enc = [cbr computeCommandEncoder];
                [enc setBuffer:ctx.b_dq offset:0 atIndex:0];
                [enc setBuffer:ctx.b_dk offset:0 atIndex:1];
                [enc setBuffer:ctx.b_rope_cos offset:0 atIndex:2];
                [enc setBuffer:ctx.b_rope_sin offset:0 atIndex:3];
                [enc setBytes:bthh length:sizeof(bthh) atIndex:4];
                dispatch_1d(enc, ctx.p_rope_bwd, static_cast<size_t>(B * T * H * (HD >> 1)));
                [enc endEncoding];
            }
            encode_mps_gemm(ctx.dev, cbr, ctx.b_dq, 0, Wbuf, ctx.t_offsets[base + 1], ctx.b_d_x_norm1, 0, BT, D, D, false, false, false);
            encode_mps_gemm(ctx.dev, cbr, ctx.b_dq, 0, ac.x_norm1, 0, ctx.b_G, ctx.t_offsets[base + 1], D, D, BT, true, false, true);
            encode_mps_gemm(ctx.dev, cbr, ctx.b_dk, 0, Wbuf, ctx.t_offsets[base + 2], ctx.b_d_x_norm1, 0, BT, D, D, false, false, true);
            encode_mps_gemm(ctx.dev, cbr, ctx.b_dk, 0, ac.x_norm1, 0, ctx.b_G, ctx.t_offsets[base + 2], D, D, BT, true, false, true);
            encode_mps_gemm(ctx.dev, cbr, ctx.b_dv, 0, Wbuf, ctx.t_offsets[base + 3], ctx.b_d_x_norm1, 0, BT, D, D, false, false, true);
            encode_mps_gemm(ctx.dev, cbr, ctx.b_dv, 0, ac.x_norm1, 0, ctx.b_G, ctx.t_offsets[base + 3], D, D, BT, true, false, true);
            [cbr commit];
            [cbr waitUntilCompleted];

            std::memcpy(ctx.b_dx.contents, ctx.b_d_x_mid.contents, static_cast<size_t>(BT * D) * sizeof(float));
            rms_bwd_um(static_cast<const float*>(ac.x_in.contents),
                       static_cast<const float*>(ctx.b_d_x_norm1.contents),
                       Wf + ctx.t_offsets[base + 0],
                       static_cast<const float*>(ac.inv_rms1.contents),
                       Gf + ctx.t_offsets[base + 0],
                       static_cast<float*>(ctx.b_dx.contents));
        }

        // Embedding backward on unified memory
        const float* dx_end = static_cast<const float*>(ctx.b_dx.contents);
        const float* emb_m = static_cast<const float*>(ctx.b_emb_drop.contents);
        float* d_tok_emb = Gf + ctx.t_offsets[0];
        for (int bt = 0; bt < BT; ++bt) {
            int tid = std::clamp(h_tokens[bt], 0, V - 1);
            for (int d = 0; d < D; ++d) {
                int i = bt * D + d;
                d_tok_emb[static_cast<size_t>(tid) * D + d] += use_drop ? dx_end[i] * emb_m[i] : dx_end[i];
            }
        }
        return true;
    }
}

} // namespace

extern "C" {

int lx_gpu_device_count(void) {
    @autoreleasepool {
        id<MTLDevice> d = MTLCreateSystemDefaultDevice();
        return d ? 1 : 0;
    }
}

int lx_gpu_device_name_vram(char* name_out, size_t name_cap, uint64_t* vram_mb_out) {
    @autoreleasepool {
        id<MTLDevice> d = MTLCreateSystemDefaultDevice();
        if (!d) return 0;
        if (name_out && name_cap > 0) std::snprintf(name_out, name_cap, "%s", [d.name UTF8String]);
        if (vram_mb_out) *vram_mb_out = static_cast<uint64_t>(d.recommendedMaxWorkingSetSize / (1024ULL * 1024ULL));
        return 1;
    }
}

void* lx_gpu_create(int /*n_gpus*/, int L, int D, int H, int F, int V, int max_T, int max_micro_bs,
                    float norm_eps, int use_ema, const float* rope_cos, const float* rope_sin) {
    @autoreleasepool {
        if (L <= 0 || D <= 0 || H <= 0 || F <= 0 || V <= 0 || max_T < 2 || max_micro_bs <= 0) return nullptr;
        if (D % H != 0 || ((D / H) % 2) != 0) return nullptr;
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return nullptr;
        NSError* err = nil;
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kLityxMetalSource] options:opts error:&err];
        if (!lib) return nullptr;
        auto* ctx = new MetalTrainerCtx();
        ctx->dev = dev;
        ctx->queue = [dev newCommandQueue];
        ctx->lib = lib;
        ctx->p_emb_fwd = ctx->make_pso("emb_fwd");
        ctx->p_rms_fwd = ctx->make_pso("rmsnorm_fwd");
        ctx->p_rope_fwd = ctx->make_pso("rope_fwd");
        ctx->p_rope_bwd = ctx->make_pso("rope_bwd");
        ctx->p_attn_fwd = ctx->make_pso("attn_fwd");
        ctx->p_swiglu_fwd = ctx->make_pso("swiglu_fwd");
        ctx->p_swiglu_bwd = ctx->make_pso("swiglu_bwd");
        ctx->p_res_add = ctx->make_pso("res_add_drop");
        ctx->p_mask_mul = ctx->make_pso("mask_mul");
        ctx->p_adamw = ctx->make_pso("adamw_ema");
        if (!ctx->queue || !ctx->p_emb_fwd || !ctx->p_rms_fwd || !ctx->p_rope_fwd || !ctx->p_rope_bwd ||
            !ctx->p_attn_fwd || !ctx->p_swiglu_fwd || !ctx->p_swiglu_bwd || !ctx->p_res_add || !ctx->p_mask_mul || !ctx->p_adamw) {
            delete ctx; return nullptr;
        }
        ctx->L = L; ctx->D = D; ctx->H = H; ctx->HD = D / H; ctx->F = F; ctx->V = V;
        ctx->max_T = max_T; ctx->max_micro_bs = max_micro_bs; ctx->norm_eps = norm_eps;
        ctx->use_ema_alloc = use_ema ? 1 : 0;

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

        const size_t pb = ctx->total_params * sizeof(float);
        ctx->b_W = ctx->alloc_shared(pb); ctx->b_G = ctx->alloc_shared(pb);
        ctx->b_M = ctx->alloc_shared(pb); ctx->b_V = ctx->alloc_shared(pb);
        ctx->b_WD = ctx->alloc_shared(pb);
        if (ctx->use_ema_alloc) ctx->b_EMA = ctx->alloc_shared(pb);
        std::memset(ctx->b_M.contents, 0, pb);
        std::memset(ctx->b_V.contents, 0, pb);
        std::memcpy(ctx->b_WD.contents, ctx->h_wd_mask.data(), pb);

        const size_t BT = static_cast<size_t>(max_micro_bs) * max_T;
        const size_t rope_b = static_cast<size_t>(max_T) * (ctx->HD >> 1) * sizeof(float);
        ctx->b_rope_cos = ctx->alloc_shared(rope_b); ctx->b_rope_sin = ctx->alloc_shared(rope_b);
        std::memcpy(ctx->b_rope_cos.contents, rope_cos, rope_b);
        std::memcpy(ctx->b_rope_sin.contents, rope_sin, rope_b);

        ctx->b_tokens = ctx->alloc_shared(BT * sizeof(int));
        ctx->b_x = ctx->alloc_shared(BT * D * sizeof(float));
        ctx->b_emb_drop = ctx->alloc_shared(BT * D * sizeof(float));
        ctx->b_attn_proj = ctx->alloc_shared(BT * D * sizeof(float));
        ctx->b_ffn_out = ctx->alloc_shared(BT * D * sizeof(float));
        ctx->b_x_before_final = ctx->alloc_shared(BT * D * sizeof(float));
        ctx->b_x_final = ctx->alloc_shared(BT * D * sizeof(float));
        ctx->b_inv_rms_final = ctx->alloc_shared(BT * sizeof(float));
        ctx->b_logits = ctx->alloc_shared(BT * V * sizeof(float));
        ctx->b_d_logits = ctx->alloc_shared(BT * V * sizeof(float));
        ctx->b_dx_final = ctx->alloc_shared(BT * D * sizeof(float));
        ctx->b_dx = ctx->alloc_shared(BT * D * sizeof(float));
        ctx->b_d_x_mid = ctx->alloc_shared(BT * D * sizeof(float));
        ctx->b_d_ffn_act = ctx->alloc_shared(BT * F * sizeof(float));
        ctx->b_d_gate = ctx->alloc_shared(BT * F * sizeof(float));
        ctx->b_d_up = ctx->alloc_shared(BT * F * sizeof(float));
        ctx->b_d_x_norm2 = ctx->alloc_shared(BT * D * sizeof(float));
        ctx->b_d_ctx = ctx->alloc_shared(BT * D * sizeof(float));
        ctx->b_dq = ctx->alloc_shared(BT * D * sizeof(float));
        ctx->b_dk = ctx->alloc_shared(BT * D * sizeof(float));
        ctx->b_dv = ctx->alloc_shared(BT * D * sizeof(float));
        ctx->b_d_x_norm1 = ctx->alloc_shared(BT * D * sizeof(float));
        ctx->acts.resize(L);
        for (int l = 0; l < L; ++l) {
            auto& ac = ctx->acts[l];
            ac.x_in = ctx->alloc_shared(BT * D * sizeof(float));
            ac.x_norm1 = ctx->alloc_shared(BT * D * sizeof(float));
            ac.inv_rms1 = ctx->alloc_shared(BT * sizeof(float));
            ac.q = ctx->alloc_shared(BT * D * sizeof(float));
            ac.k = ctx->alloc_shared(BT * D * sizeof(float));
            ac.v = ctx->alloc_shared(BT * D * sizeof(float));
            ac.attn_ctx = ctx->alloc_shared(BT * D * sizeof(float));
            ac.drop_att = ctx->alloc_shared(BT * D * sizeof(float));
            ac.x_mid = ctx->alloc_shared(BT * D * sizeof(float));
            ac.x_norm2 = ctx->alloc_shared(BT * D * sizeof(float));
            ac.inv_rms2 = ctx->alloc_shared(BT * sizeof(float));
            ac.gate = ctx->alloc_shared(BT * F * sizeof(float));
            ac.up = ctx->alloc_shared(BT * F * sizeof(float));
            ac.silu_gate = ctx->alloc_shared(BT * F * sizeof(float));
            ac.ffn_act = ctx->alloc_shared(BT * F * sizeof(float));
            ac.drop_ffn = ctx->alloc_shared(BT * D * sizeof(float));
        }
        return ctx;
    }
}

int lx_gpu_is_amp(void*) { return 0; }
void lx_gpu_destroy(void* handle) { @autoreleasepool { delete static_cast<MetalTrainerCtx*>(handle); } }

int lx_gpu_upload_tensor(void* handle, int idx, const float* src, size_t n) {
    auto* ctx = static_cast<MetalTrainerCtx*>(handle);
    if (!ctx || idx < 0 || static_cast<size_t>(idx) >= ctx->t_sizes.size() || n != ctx->t_sizes[idx]) return 0;
    size_t off = ctx->t_offsets[idx];
    std::memcpy(static_cast<float*>(ctx->b_W.contents) + off, src, n * sizeof(float));
    if (ctx->b_EMA) std::memcpy(static_cast<float*>(ctx->b_EMA.contents) + off, src, n * sizeof(float));
    return 1;
}

int lx_gpu_download_tensor(void* handle, int idx, float* dst, size_t n, int from_ema) {
    auto* ctx = static_cast<MetalTrainerCtx*>(handle);
    if (!ctx || idx < 0 || static_cast<size_t>(idx) >= ctx->t_sizes.size() || n != ctx->t_sizes[idx]) return 0;
    id<MTLBuffer> src = (from_ema && ctx->b_EMA) ? ctx->b_EMA : ctx->b_W;
    std::memcpy(dst, static_cast<const float*>(src.contents) + ctx->t_offsets[idx], n * sizeof(float));
    return 1;
}

int lx_gpu_train_step(
    void* handle, int cur_bs, int T_stride,
    const int* tokens_flat, const int* lens, const int* plens, const uint8_t* loss_mask_flat,
    float label_smoothing, float dropout, uint64_t drop_seed,
    float clip_limit, float beta1, float beta2, float inv_bc1, float inv_bc2,
    float lr, float wd, float eps, int use_ema, float ema_decay,
    double* out_loss, float* out_grad_norm
) {
    auto* ctx = static_cast<MetalTrainerCtx*>(handle);
    if (!ctx || cur_bs <= 0 || T_stride < 2) return 0;
    const size_t N = ctx->total_params;
    std::memset(ctx->b_G.contents, 0, N * sizeof(float));
    double total_loss = 0.0;
    for (int pos = 0; pos < cur_bs;) {
        int mb = std::min(ctx->max_micro_bs, cur_bs - pos);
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
        if (!run_micro_batch(*ctx, mb, max_len, p_tok.data(), lens + pos, plens + pos,
                             loss_mask_flat ? p_mask.data() : nullptr, loss_mask_flat ? 1 : 0,
                             label_smoothing, dropout, drop_seed ^ ((uint64_t)(pos + 1) * 0x9E3779B97F4A7C15ULL),
                             1, 0, total_loss)) return 0;
        pos += mb;
    }
    float* G = static_cast<float*>(ctx->b_G.contents);
    float inv_bs = 1.0f / static_cast<float>(cur_bs);
    double gsq = 0.0;
    for (size_t i = 0; i < N; ++i) { G[i] *= inv_bs; gsq += static_cast<double>(G[i]) * G[i]; }
    float grad_norm = static_cast<float>(std::sqrt(gsq));
    if (!std::isfinite(total_loss) || !std::isfinite(grad_norm)) {
        if (out_loss) *out_loss = total_loss;
        if (out_grad_norm) *out_grad_norm = grad_norm;
        return 2;
    }
    @autoreleasepool {
        float clip_scale = (grad_norm > clip_limit) ? (clip_limit / grad_norm) : 1.0f;
        float params[9] = {clip_scale, beta1, beta2, inv_bc1, inv_bc2, lr, wd, eps, ema_decay};
        int nu[2] = {static_cast<int>(N), (use_ema && ctx->b_EMA) ? 1 : 0};
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setBuffer:ctx->b_W offset:0 atIndex:0];
        [enc setBuffer:ctx->b_G offset:0 atIndex:1];
        [enc setBuffer:ctx->b_M offset:0 atIndex:2];
        [enc setBuffer:ctx->b_V offset:0 atIndex:3];
        [enc setBuffer:(ctx->b_EMA ? ctx->b_EMA : ctx->b_W) offset:0 atIndex:4];
        [enc setBuffer:ctx->b_WD offset:0 atIndex:5];
        [enc setBytes:params length:sizeof(params) atIndex:6];
        [enc setBytes:nu length:sizeof(nu) atIndex:7];
        dispatch_1d(enc, ctx->p_adamw, N);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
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
    auto* ctx = static_cast<MetalTrainerCtx*>(handle);
    if (!ctx || n_seqs <= 0 || T_stride < 2) return 0;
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
        if (!run_micro_batch(*ctx, mb, max_len, p_tok.data(), lens + pos, plens + pos,
                             loss_mask_flat ? p_mask.data() : nullptr, loss_mask_flat ? 1 : 0,
                             label_smoothing, 0.0f, 0ULL, 0, use_ema_weights, loss_sum)) return 0;
        pos += mb;
    }
    if (out_loss) *out_loss = loss_sum;
    return 1;
}

} // extern "C"
