// Lityx Neural AI (LAI1) — Resident Intel GPU / oneAPI SYCL + oneMKL Trainer
// Compiled optionally into liblityx_sycl.so with icpx -fsycl -qmkl (Intel Arc, Iris Xe, Data Center Max).
// Loaded dynamically at runtime via dlopen using the unified lx_gpu_* C ABI.

#include "lityx_gpu_trainer_abi.h"

#include <sycl/sycl.hpp>
#include <oneapi/mkl.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

constexpr uint32_t LX_TOK_PAD = 0U;
constexpr float LX_Z_LOSS_COEFF = 1.0e-4f;

inline uint64_t lx_xorshift64(uint64_t& st) {
    uint64_t x = st;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    st = x;
    return x * 2685821657736338717ULL;
}

inline float lx_drop_mask(uint64_t seed, uint64_t idx, uint64_t thresh, float inv_keep) {
    uint64_t st = seed ^ (idx * 0x9E3779B97F4A7C15ULL + 0xBF58476D1CE4E5B9ULL);
    return ((lx_xorshift64(st) & 0xFFFFFFFFULL) < thresh) ? inv_keep : 0.0f;
}

inline std::vector<sycl::device> list_gpu_devices() {
    std::vector<sycl::device> out;
    for (const auto& p : sycl::platform::get_platforms()) {
        for (const auto& d : p.get_devices(sycl::info::device_type::gpu)) {
            out.push_back(d);
        }
    }
    return out;
}

struct SyclLayerActs {
    float *x_in = nullptr, *x_norm1 = nullptr, *inv_rms1 = nullptr;
    float *q = nullptr, *k = nullptr, *v = nullptr, *attn_ctx = nullptr, *drop_att = nullptr;
    float *x_mid = nullptr, *x_norm2 = nullptr, *inv_rms2 = nullptr;
    float *gate = nullptr, *up = nullptr, *silu_gate = nullptr, *ffn_act = nullptr, *drop_ffn = nullptr;
};

struct SyclTrainerCtx {
    sycl::queue q;
    int L = 0, D = 0, H = 0, HD = 0, F = 0, V = 0, max_T = 0, max_micro_bs = 1;
    int use_ema_alloc = 0;
    float norm_eps = 1e-5f;
    size_t total_params = 0;
    std::vector<size_t> t_offsets, t_sizes;
    std::vector<float> h_wd_mask;

    float *d_W = nullptr, *d_G = nullptr, *d_M = nullptr, *d_V = nullptr;
    float *d_EMA = nullptr, *d_WD_mask = nullptr;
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
    float *d_d_x_norm1 = nullptr;
    std::vector<SyclLayerActs> acts;

    explicit SyclTrainerCtx(const sycl::device& dev) : q(dev, sycl::property::queue::in_order{}) {}

    template <typename T>
    bool alloc(T*& ptr, size_t n) {
        ptr = (n > 0) ? sycl::malloc_device<T>(n, q) : nullptr;
        return (n == 0) || (ptr != nullptr);
    }
    template <typename T>
    void release(T*& ptr) {
        if (ptr) { sycl::free(ptr, q); ptr = nullptr; }
    }
    ~SyclTrainerCtx() {
        release(d_W); release(d_G); release(d_M); release(d_V); release(d_EMA); release(d_WD_mask);
        release(d_rope_cos); release(d_rope_sin);
        release(d_tokens); release(d_lens); release(d_plens); release(d_loss_mask);
        release(d_pos_w); release(d_seq_total_w); release(d_loss);
        release(d_x); release(d_emb_drop); release(d_attn_proj); release(d_ffn_out);
        release(d_x_before_final); release(d_x_final); release(d_inv_rms_final);
        release(d_logits); release(d_d_logits); release(d_dx_final); release(d_dx);
        release(d_d_x_mid); release(d_d_ffn_act); release(d_d_gate); release(d_d_up);
        release(d_d_x_norm2); release(d_d_ctx); release(d_dq); release(d_dk); release(d_dv); release(d_d_x_norm1);
        for (auto& ac : acts) {
            release(ac.x_in); release(ac.x_norm1); release(ac.inv_rms1);
            release(ac.q); release(ac.k); release(ac.v); release(ac.attn_ctx); release(ac.drop_att);
            release(ac.x_mid); release(ac.x_norm2); release(ac.inv_rms2);
            release(ac.gate); release(ac.up); release(ac.silu_gate); release(ac.ffn_act); release(ac.drop_ffn);
        }
    }
};

void gemm_rm(sycl::queue& q, int op, const float* A, const float* B, float* C,
             int M, int N, int K, bool accumulate) {
    using oneapi::mkl::transpose;
    transpose ta = (op == 1) ? transpose::trans : transpose::nontrans;
    transpose tb = (op == 2) ? transpose::trans : transpose::nontrans;
    int64_t lda = (op == 1) ? K : N;
    int64_t ldb = (op == 2) ? M : K;
    float alpha = 1.0f;
    float beta = accumulate ? 1.0f : 0.0f;
    // Row-major C[M,N] = A * B^T (op=1) | A * B (op=0) | A^T * B (op=2)
    if (op == 0) {
        oneapi::mkl::blas::row_major::gemm(q, transpose::nontrans, transpose::nontrans, M, N, K, alpha, A, K, B, N, beta, C, N);
    } else if (op == 1) {
        oneapi::mkl::blas::row_major::gemm(q, transpose::nontrans, transpose::trans, M, N, K, alpha, A, K, B, K, beta, C, N);
    } else {
        oneapi::mkl::blas::row_major::gemm(q, transpose::trans, transpose::nontrans, M, N, K, alpha, A, M, B, N, beta, C, N);
    }
    (void)ta; (void)tb; (void)lda; (void)ldb;
}

bool run_micro_batch(
    SyclTrainerCtx& ctx, int B, int T,
    const int* h_tokens, const int* h_lens, const int* h_plens, const uint8_t* h_mask, int has_mask,
    float label_smoothing, float dropout_rate, uint64_t drop_seed,
    int do_backward, int use_ema_weights, double& out_loss_sum
) {
    if (B <= 0 || T < 2) return true;
    auto& q = ctx.q;
    const int D = ctx.D, H = ctx.H, HD = ctx.HD, F = ctx.F, V = ctx.V, L = ctx.L, BT = B * T;
    const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
    const float* W_base = (use_ema_weights && ctx.d_EMA) ? ctx.d_EMA : ctx.d_W;
    const bool use_drop = (do_backward && dropout_rate > 0.001f);
    const float keep_p = 1.0f - std::min(0.45f, dropout_rate);
    const float inv_keep = 1.0f / keep_p;
    const uint64_t drop_thresh = static_cast<uint64_t>(keep_p * static_cast<double>(0xFFFFFFFFU));
    const float norm_eps = ctx.norm_eps;

    q.memcpy(ctx.d_tokens, h_tokens, static_cast<size_t>(BT) * sizeof(int));
    q.memcpy(ctx.d_lens, h_lens, static_cast<size_t>(B) * sizeof(int));
    q.memcpy(ctx.d_plens, h_plens, static_cast<size_t>(B) * sizeof(int));
    if (has_mask && h_mask) q.memcpy(ctx.d_loss_mask, h_mask, static_cast<size_t>(BT) * sizeof(uint8_t));
    q.memset(ctx.d_loss, 0, sizeof(double));

    const float* tok_emb = W_base + ctx.t_offsets[0];
    const float* rms_final = W_base + ctx.t_offsets[1];
    float* d_tok_emb = ctx.d_G + ctx.t_offsets[0];
    float* d_rms_final = ctx.d_G + ctx.t_offsets[1];

    // Embedding forward
    {
        int* d_tok = ctx.d_tokens;
        float* dx = ctx.d_x;
        float* dmask = ctx.d_emb_drop;
        uint64_t s0 = drop_seed ^ 0x1111ULL;
        q.parallel_for(sycl::range<1>(static_cast<size_t>(BT * D)), [=](sycl::id<1> idx) {
            int i = static_cast<int>(idx[0]);
            int bt = i / D;
            int d = i - bt * D;
            int tid = d_tok[bt];
            if (tid < 0 || tid >= V) tid = 0;
            float val = tok_emb[static_cast<size_t>(tid) * D + d];
            if (use_drop) {
                float m = lx_drop_mask(s0, static_cast<uint64_t>(i), drop_thresh, inv_keep);
                dmask[i] = m;
                val *= m;
            }
            dx[i] = val;
        });
    }

    auto rms_fwd = [&](const float* x, const float* w, float* out, float* inv_out) {
        q.parallel_for(sycl::range<1>(static_cast<size_t>(BT)), [=](sycl::id<1> id) {
            int bt = static_cast<int>(id[0]);
            const float* xr = x + static_cast<size_t>(bt) * D;
            float* nr = out + static_cast<size_t>(bt) * D;
            float sq = 0.0f;
            for (int d = 0; d < D; ++d) sq += xr[d] * xr[d];
            float inv = sycl::rsqrt(sq / static_cast<float>(D) + norm_eps);
            inv_out[bt] = inv;
            for (int d = 0; d < D; ++d) nr[d] = xr[d] * inv * w[d];
        });
    };

    auto rms_bwd = [&](const float* x, const float* dy, const float* w, const float* inv_rms, float* dw, float* dx) {
        q.parallel_for(sycl::range<1>(static_cast<size_t>(BT)), [=](sycl::id<1> id) {
            int bt = static_cast<int>(id[0]);
            const float* xr = x + static_cast<size_t>(bt) * D;
            const float* dyr = dy + static_cast<size_t>(bt) * D;
            float* dxr = dx + static_cast<size_t>(bt) * D;
            float inv = inv_rms[bt];
            float dot = 0.0f;
            for (int d = 0; d < D; ++d) dot += dyr[d] * w[d] * xr[d];
            float coeff = (dot * inv * inv) / static_cast<float>(D);
            for (int d = 0; d < D; ++d) {
                dxr[d] += (dyr[d] * w[d] - xr[d] * coeff) * inv;
                sycl::atomic_ref<float, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                 sycl::access::address_space::global_space>(dw[d]).fetch_add(dyr[d] * xr[d] * inv);
            }
        });
    };

    const int half = HD >> 1;
    const float* rc = ctx.d_rope_cos;
    const float* rs = ctx.d_rope_sin;

    for (int l = 0; l < L; ++l) {
        const size_t base = 2 + static_cast<size_t>(l) * 9;
        auto& ac = ctx.acts[l];
        q.memcpy(ac.x_in, ctx.d_x, static_cast<size_t>(BT * D) * sizeof(float));
        rms_fwd(ac.x_in, W_base + ctx.t_offsets[base + 0], ac.x_norm1, ac.inv_rms1);
        gemm_rm(q, 1, ac.x_norm1, W_base + ctx.t_offsets[base + 1], ac.q, BT, D, D, false);
        gemm_rm(q, 1, ac.x_norm1, W_base + ctx.t_offsets[base + 2], ac.k, BT, D, D, false);
        gemm_rm(q, 1, ac.x_norm1, W_base + ctx.t_offsets[base + 3], ac.v, BT, D, D, false);

        // RoPE forward
        float *aq = ac.q, *ak = ac.k, *av = ac.v, *actx = ac.attn_ctx;
        q.parallel_for(sycl::range<1>(static_cast<size_t>(B * T * H * half)), [=](sycl::id<1> idx) {
            int k = static_cast<int>(idx[0]);
            int i = k % half; int tmp = k / half;
            int h = tmp % H; tmp /= H;
            int t = tmp % T; int b = tmp / T;
            float c = rc[t * half + i], s = rs[t * half + i];
            size_t off = (static_cast<size_t>(b * T + t) * H + h) * HD + (i << 1);
            float q0 = aq[off], q1 = aq[off + 1]; aq[off] = q0 * c - q1 * s; aq[off + 1] = q0 * s + q1 * c;
            float k0 = ak[off], k1 = ak[off + 1]; ak[off] = k0 * c - k1 * s; ak[off + 1] = k0 * s + k1 * c;
        });

        // Causal attention forward
        q.parallel_for(sycl::range<1>(static_cast<size_t>(B * H * T)), [=](sycl::id<1> id) {
            int bid = static_cast<int>(id[0]);
            int t = bid % T; int tmp = bid / T;
            int h = tmp % H; int b = tmp / H;
            const float* qt = aq + static_cast<size_t>(b * T + t) * D + h * HD;
            float* ct = actx + static_cast<size_t>(b * T + t) * D + h * HD;
            float mx = -1e30f;
            for (int s = 0; s <= t; ++s) {
                const float* ks = ak + static_cast<size_t>(b * T + s) * D + h * HD;
                float dot = 0.0f;
                for (int d = 0; d < HD; ++d) dot += qt[d] * ks[d];
                dot *= scale;
                if (dot > mx) mx = dot;
            }
            float sum = 0.0f;
            for (int d = 0; d < HD; ++d) ct[d] = 0.0f;
            for (int s = 0; s <= t; ++s) {
                const float* ks = ak + static_cast<size_t>(b * T + s) * D + h * HD;
                const float* vs = av + static_cast<size_t>(b * T + s) * D + h * HD;
                float dot = 0.0f;
                for (int d = 0; d < HD; ++d) dot += qt[d] * ks[d];
                float e = sycl::exp(dot * scale - mx);
                sum += e;
                for (int d = 0; d < HD; ++d) ct[d] += e * vs[d];
            }
            float inv = 1.0f / (sum + 1e-12f);
            for (int d = 0; d < HD; ++d) ct[d] *= inv;
        });

        gemm_rm(q, 1, ac.attn_ctx, W_base + ctx.t_offsets[base + 4], ctx.d_attn_proj, BT, D, D, false);
        {
            const float *xin = ac.x_in, *pr = ctx.d_attn_proj;
            float *xm = ac.x_mid, *dm = ac.drop_att;
            uint64_t sd = drop_seed ^ (static_cast<uint64_t>(l + 1) * 0x22223333ULL);
            q.parallel_for(sycl::range<1>(static_cast<size_t>(BT * D)), [=](sycl::id<1> idx) {
                int i = static_cast<int>(idx[0]);
                if (use_drop) { float m = lx_drop_mask(sd, i, drop_thresh, inv_keep); dm[i] = m; xm[i] = xin[i] + pr[i] * m; }
                else xm[i] = xin[i] + pr[i];
            });
        }
        rms_fwd(ac.x_mid, W_base + ctx.t_offsets[base + 5], ac.x_norm2, ac.inv_rms2);
        gemm_rm(q, 1, ac.x_norm2, W_base + ctx.t_offsets[base + 6], ac.gate, BT, F, D, false);
        gemm_rm(q, 1, ac.x_norm2, W_base + ctx.t_offsets[base + 7], ac.up, BT, F, D, false);
        {
            const float *ag = ac.gate, *au = ac.up;
            float *asg = ac.silu_gate, *afa = ac.ffn_act;
            q.parallel_for(sycl::range<1>(static_cast<size_t>(BT * F)), [=](sycl::id<1> idx) {
                int i = static_cast<int>(idx[0]);
                float g = ag[i], gc = sycl::fmax(-30.0f, sycl::fmin(30.0f, g));
                float sg = g / (1.0f + sycl::exp(-gc));
                asg[i] = sg; afa[i] = sg * au[i];
            });
        }
        gemm_rm(q, 1, ac.ffn_act, W_base + ctx.t_offsets[base + 8], ctx.d_ffn_out, BT, D, F, false);
        {
            const float *xm = ac.x_mid, *pr = ctx.d_ffn_out;
            float *dx = ctx.d_x, *dm = ac.drop_ffn;
            uint64_t sd = drop_seed ^ (static_cast<uint64_t>(l + 1) * 0x44445555ULL);
            q.parallel_for(sycl::range<1>(static_cast<size_t>(BT * D)), [=](sycl::id<1> idx) {
                int i = static_cast<int>(idx[0]);
                if (use_drop) { float m = lx_drop_mask(sd, i, drop_thresh, inv_keep); dm[i] = m; dx[i] = xm[i] + pr[i] * m; }
                else dx[i] = xm[i] + pr[i];
            });
        }
    }

    q.memcpy(ctx.d_x_before_final, ctx.d_x, static_cast<size_t>(BT * D) * sizeof(float));
    rms_fwd(ctx.d_x_before_final, rms_final, ctx.d_x_final, ctx.d_inv_rms_final);
    gemm_rm(q, 1, ctx.d_x_final, tok_emb, ctx.d_logits, BT, V, D, false);

    // Position weights
    {
        const int *d_tok = ctx.d_tokens, *d_len = ctx.d_lens, *d_plen = ctx.d_plens;
        const uint8_t* d_mask = ctx.d_loss_mask;
        float *pw = ctx.d_pos_w, *tw = ctx.d_seq_total_w;
        q.parallel_for(sycl::range<1>(static_cast<size_t>(B)), [=](sycl::id<1> id) {
            int b = static_cast<int>(id[0]);
            int len = sycl::min(d_len[b], T), plen = sycl::max(d_plen[b], 0);
            float tot = 0.0f;
            for (int t = 0; t < T; ++t) {
                float w = 0.0f;
                if (t + 1 < len && d_tok[b * T + t + 1] != static_cast<int>(LX_TOK_PAD)) {
                    w = (has_mask && d_mask) ? (d_mask[b * T + t + 1] ? 1.0f : 0.0f) : ((t + 1 >= plen) ? 1.0f : 0.0f);
                }
                pw[b * T + t] = w; tot += w;
            }
            tw[b] = tot > 0.0f ? tot : 1.0f;
        });
    }

    // CE + Z-loss
    {
        const float *lg = ctx.d_logits, *pw = ctx.d_pos_w, *tw = ctx.d_seq_total_w;
        const int* d_tok = ctx.d_tokens;
        float* dl = ctx.d_d_logits;
        double* ol = ctx.d_loss;
        q.parallel_for(sycl::range<1>(static_cast<size_t>(BT)), [=](sycl::id<1> id) {
            int bt = static_cast<int>(id[0]);
            int b = bt / T, t = bt - b * T;
            float wpos = pw[bt];
            float* dlr = dl + static_cast<size_t>(bt) * V;
            if (wpos <= 0.0f || t + 1 >= T) {
                if (do_backward) for (int v = 0; v < V; ++v) dlr[v] = 0.0f;
                return;
            }
            const float* lr = lg + static_cast<size_t>(bt) * V;
            int tgt = d_tok[bt + 1]; if (tgt < 0 || tgt >= V) tgt = 0;
            float mx = lr[0]; for (int v = 1; v < V; ++v) if (lr[v] > mx) mx = lr[v];
            float se = 0.0f, ssh = 0.0f;
            for (int v = 0; v < V; ++v) {
                float sh = lr[v] - mx; float e = sycl::exp(sh);
                se += e; ssh += sh; if (do_backward) dlr[v] = e;
            }
            float w = wpos / tw[b];
            float log_z = sycl::log(se + 1e-12f);
            float z_clamp = sycl::fmax(-15.0f, sycl::fmin(15.0f, mx + log_z));
            double nll = static_cast<double>(log_z) -
                         (1.0 - label_smoothing) * static_cast<double>(lr[tgt] - mx) -
                         label_smoothing * static_cast<double>(ssh / static_cast<float>(V));
            if (nll < 0.0) nll = 0.0;
            double z_loss = static_cast<double>(LX_Z_LOSS_COEFF) * static_cast<double>(z_clamp) * static_cast<double>(z_clamp);
            sycl::atomic_ref<double, sycl::memory_order::relaxed, sycl::memory_scope::device,
                             sycl::access::address_space::global_space>(*ol).fetch_add(static_cast<double>(w) * (nll + z_loss));
            if (do_backward) {
                float z_gf = 1.0f + 2.0f * LX_Z_LOSS_COEFF * z_clamp;
                float ls_other = label_smoothing / static_cast<float>(V);
                float ls_tgt = 1.0f - label_smoothing + ls_other;
                float w_inv = (w / (se + 1e-12f)) * z_gf;
                for (int v = 0; v < V; ++v) dlr[v] = dlr[v] * w_inv - w * ls_other;
                dlr[tgt] -= w * (ls_tgt - ls_other);
            }
        });
    }

    double mb_loss = 0.0;
    q.memcpy(&mb_loss, ctx.d_loss, sizeof(double)).wait();
    out_loss_sum += mb_loss;
    if (!do_backward) return true;

    gemm_rm(q, 0, ctx.d_d_logits, tok_emb, ctx.d_dx_final, BT, D, V, false);
    gemm_rm(q, 2, ctx.d_d_logits, ctx.d_x_final, d_tok_emb, V, D, BT, true);
    q.memset(ctx.d_dx, 0, static_cast<size_t>(BT * D) * sizeof(float));
    rms_bwd(ctx.d_x_before_final, ctx.d_dx_final, rms_final, ctx.d_inv_rms_final, d_rms_final, ctx.d_dx);

    for (int l = L - 1; l >= 0; --l) {
        const size_t base = 2 + static_cast<size_t>(l) * 9;
        auto& ac = ctx.acts[l];
        {
            const float *dx = ctx.d_dx, *dm = ac.drop_ffn; float* out = ctx.d_ffn_out;
            q.parallel_for(sycl::range<1>(static_cast<size_t>(BT * D)), [=](sycl::id<1> i) { out[i] = use_drop ? dx[i] * dm[i] : dx[i]; });
        }
        gemm_rm(q, 0, ctx.d_ffn_out, W_base + ctx.t_offsets[base + 8], ctx.d_d_ffn_act, BT, F, D, false);
        gemm_rm(q, 2, ctx.d_ffn_out, ac.ffn_act, ctx.d_G + ctx.t_offsets[base + 8], D, F, BT, true);
        {
            const float *ag = ac.gate, *au = ac.up, *asg = ac.silu_gate, *df = ctx.d_d_ffn_act;
            float *dg = ctx.d_d_gate, *du = ctx.d_d_up;
            q.parallel_for(sycl::range<1>(static_cast<size_t>(BT * F)), [=](sycl::id<1> i) {
                float gc = sycl::fmax(-30.0f, sycl::fmin(30.0f, ag[i]));
                float sig = 1.0f / (1.0f + sycl::exp(-gc));
                du[i] = df[i] * asg[i];
                dg[i] = (df[i] * au[i]) * (sig * (1.0f + gc * (1.0f - sig)));
            });
        }
        gemm_rm(q, 0, ctx.d_d_gate, W_base + ctx.t_offsets[base + 6], ctx.d_d_x_norm2, BT, D, F, false);
        gemm_rm(q, 2, ctx.d_d_gate, ac.x_norm2, ctx.d_G + ctx.t_offsets[base + 6], F, D, BT, true);
        gemm_rm(q, 0, ctx.d_d_up, W_base + ctx.t_offsets[base + 7], ctx.d_d_x_norm2, BT, D, F, true);
        gemm_rm(q, 2, ctx.d_d_up, ac.x_norm2, ctx.d_G + ctx.t_offsets[base + 7], F, D, BT, true);
        q.memcpy(ctx.d_d_x_mid, ctx.d_dx, static_cast<size_t>(BT * D) * sizeof(float));
        rms_bwd(ac.x_mid, ctx.d_d_x_norm2, W_base + ctx.t_offsets[base + 5], ac.inv_rms2, ctx.d_G + ctx.t_offsets[base + 5], ctx.d_d_x_mid);
        {
            const float *dx = ctx.d_d_x_mid, *dm = ac.drop_att; float* out = ctx.d_attn_proj;
            q.parallel_for(sycl::range<1>(static_cast<size_t>(BT * D)), [=](sycl::id<1> i) { out[i] = use_drop ? dx[i] * dm[i] : dx[i]; });
        }
        gemm_rm(q, 0, ctx.d_attn_proj, W_base + ctx.t_offsets[base + 4], ctx.d_d_ctx, BT, D, D, false);
        gemm_rm(q, 2, ctx.d_attn_proj, ac.attn_ctx, ctx.d_G + ctx.t_offsets[base + 4], D, D, BT, true);
        q.memset(ctx.d_dq, 0, static_cast<size_t>(BT * D) * sizeof(float));
        q.memset(ctx.d_dk, 0, static_cast<size_t>(BT * D) * sizeof(float));
        q.memset(ctx.d_dv, 0, static_cast<size_t>(BT * D) * sizeof(float));

        const float *aq = ac.q, *ak = ac.k, *av = ac.v, *dctx = ctx.d_d_ctx;
        float *dq = ctx.d_dq, *dk = ctx.d_dk, *dv = ctx.d_dv;
        q.parallel_for(sycl::range<1>(static_cast<size_t>(B * H * T)), [=](sycl::id<1> id) {
            int bid = static_cast<int>(id[0]);
            int t = bid % T; int tmp = bid / T;
            int h = tmp % H; int b = tmp / H;
            const float* qt = aq + static_cast<size_t>(b * T + t) * D + h * HD;
            const float* dct = dctx + static_cast<size_t>(b * T + t) * D + h * HD;
            float* dqt = dq + static_cast<size_t>(b * T + t) * D + h * HD;
            float mx = -1e30f;
            for (int s = 0; s <= t; ++s) {
                const float* ks = ak + static_cast<size_t>(b * T + s) * D + h * HD;
                float dot = 0.0f; for (int d = 0; d < HD; ++d) dot += qt[d] * ks[d];
                dot *= scale; if (dot > mx) mx = dot;
            }
            float sum = 0.0f, mean_dp = 0.0f;
            for (int s = 0; s <= t; ++s) {
                const float* ks = ak + static_cast<size_t>(b * T + s) * D + h * HD;
                const float* vs = av + static_cast<size_t>(b * T + s) * D + h * HD;
                float dot = 0.0f, dp = 0.0f;
                for (int d = 0; d < HD; ++d) { dot += qt[d] * ks[d]; dp += dct[d] * vs[d]; }
                float e = sycl::exp(dot * scale - mx);
                sum += e; mean_dp += e * dp;
            }
            float inv = 1.0f / (sum + 1e-12f);
            mean_dp *= inv;
            for (int s = 0; s <= t; ++s) {
                const float* ks = ak + static_cast<size_t>(b * T + s) * D + h * HD;
                const float* vs = av + static_cast<size_t>(b * T + s) * D + h * HD;
                float* dks = dk + static_cast<size_t>(b * T + s) * D + h * HD;
                float* dvs = dv + static_cast<size_t>(b * T + s) * D + h * HD;
                float dot = 0.0f, dp = 0.0f;
                for (int d = 0; d < HD; ++d) { dot += qt[d] * ks[d]; dp += dct[d] * vs[d]; }
                float p = sycl::exp(dot * scale - mx) * inv;
                float ds = p * (dp - mean_dp) * scale;
                for (int d = 0; d < HD; ++d) {
                    dqt[d] += ds * ks[d];
                    sycl::atomic_ref<float, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                     sycl::access::address_space::global_space>(dks[d]).fetch_add(ds * qt[d]);
                    sycl::atomic_ref<float, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                     sycl::access::address_space::global_space>(dvs[d]).fetch_add(p * dct[d]);
                }
            }
        });

        q.parallel_for(sycl::range<1>(static_cast<size_t>(B * T * H * half)), [=](sycl::id<1> idx) {
            int k = static_cast<int>(idx[0]);
            int i = k % half; int tmp = k / half;
            int h = tmp % H; tmp /= H;
            int t = tmp % T; int b = tmp / T;
            float c = rc[t * half + i], s = rs[t * half + i];
            size_t off = (static_cast<size_t>(b * T + t) * H + h) * HD + (i << 1);
            float gq0 = dq[off], gq1 = dq[off + 1]; dq[off] = gq0 * c + gq1 * s; dq[off + 1] = -gq0 * s + gq1 * c;
            float gk0 = dk[off], gk1 = dk[off + 1]; dk[off] = gk0 * c + gk1 * s; dk[off + 1] = -gk0 * s + gk1 * c;
        });

        gemm_rm(q, 0, ctx.d_dq, W_base + ctx.t_offsets[base + 1], ctx.d_d_x_norm1, BT, D, D, false);
        gemm_rm(q, 2, ctx.d_dq, ac.x_norm1, ctx.d_G + ctx.t_offsets[base + 1], D, D, BT, true);
        gemm_rm(q, 0, ctx.d_dk, W_base + ctx.t_offsets[base + 2], ctx.d_d_x_norm1, BT, D, D, true);
        gemm_rm(q, 2, ctx.d_dk, ac.x_norm1, ctx.d_G + ctx.t_offsets[base + 2], D, D, BT, true);
        gemm_rm(q, 0, ctx.d_dv, W_base + ctx.t_offsets[base + 3], ctx.d_d_x_norm1, BT, D, D, true);
        gemm_rm(q, 2, ctx.d_dv, ac.x_norm1, ctx.d_G + ctx.t_offsets[base + 3], D, D, BT, true);
        q.memcpy(ctx.d_dx, ctx.d_d_x_mid, static_cast<size_t>(BT * D) * sizeof(float));
        rms_bwd(ac.x_in, ctx.d_d_x_norm1, W_base + ctx.t_offsets[base + 0], ac.inv_rms1, ctx.d_G + ctx.t_offsets[base + 0], ctx.d_dx);
    }

    {
        const float *dx = ctx.d_dx, *dm = ctx.d_emb_drop;
        const int* d_tok = ctx.d_tokens;
        q.parallel_for(sycl::range<1>(static_cast<size_t>(BT * D)), [=](sycl::id<1> idx) {
            int i = static_cast<int>(idx[0]);
            int bt = i / D, d = i - bt * D;
            int tid = d_tok[bt]; if (tid < 0 || tid >= V) tid = 0;
            float g = use_drop ? dx[i] * dm[i] : dx[i];
            sycl::atomic_ref<float, sycl::memory_order::relaxed, sycl::memory_scope::device,
                             sycl::access::address_space::global_space>(d_tok_emb[static_cast<size_t>(tid) * D + d]).fetch_add(g);
        });
    }
    q.wait();
    return true;
}

} // namespace

extern "C" {

int lx_gpu_device_count(void) {
    try { return static_cast<int>(list_gpu_devices().size()); } catch (...) { return 0; }
}

int lx_gpu_device_name_vram(char* name_out, size_t name_cap, uint64_t* vram_mb_out) {
    try {
        auto devs = list_gpu_devices();
        if (devs.empty()) return 0;
        if (name_out && name_cap > 0) {
            std::string nm = devs[0].get_info<sycl::info::device::name>();
            std::snprintf(name_out, name_cap, "%s", nm.c_str());
        }
        if (vram_mb_out) {
            *vram_mb_out = static_cast<uint64_t>(devs[0].get_info<sycl::info::device::global_mem_size>() / (1024ULL * 1024ULL));
        }
        return 1;
    } catch (...) { return 0; }
}

void* lx_gpu_create(int /*n_gpus*/, int L, int D, int H, int F, int V, int max_T, int max_micro_bs,
                    float norm_eps, int use_ema, const float* rope_cos, const float* rope_sin) {
    try {
        if (L <= 0 || D <= 0 || H <= 0 || F <= 0 || V <= 0 || max_T < 2 || max_micro_bs <= 0) return nullptr;
        if (D % H != 0 || ((D / H) % 2) != 0) return nullptr;
        auto devs = list_gpu_devices();
        if (devs.empty()) return nullptr;
        auto* ctx = new SyclTrainerCtx(devs[0]);
        ctx->L = L; ctx->D = D; ctx->H = H; ctx->HD = D / H;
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
        if (!ctx->alloc(ctx->d_W, ctx->total_params) || !ctx->alloc(ctx->d_G, ctx->total_params) ||
            !ctx->alloc(ctx->d_M, ctx->total_params) || !ctx->alloc(ctx->d_V, ctx->total_params) ||
            !ctx->alloc(ctx->d_WD_mask, ctx->total_params) ||
            (ctx->use_ema_alloc && !ctx->alloc(ctx->d_EMA, ctx->total_params))) { delete ctx; return nullptr; }
        ctx->q.memset(ctx->d_M, 0, ctx->total_params * sizeof(float));
        ctx->q.memset(ctx->d_V, 0, ctx->total_params * sizeof(float));
        ctx->q.memcpy(ctx->d_WD_mask, ctx->h_wd_mask.data(), ctx->total_params * sizeof(float));

        if (!ctx->alloc(ctx->d_rope_cos, rope_sz) || !ctx->alloc(ctx->d_rope_sin, rope_sz) ||
            !ctx->alloc(ctx->d_tokens, BT) || !ctx->alloc(ctx->d_lens, max_micro_bs) || !ctx->alloc(ctx->d_plens, max_micro_bs) ||
            !ctx->alloc(ctx->d_loss_mask, BT) || !ctx->alloc(ctx->d_pos_w, BT) || !ctx->alloc(ctx->d_seq_total_w, max_micro_bs) ||
            !ctx->alloc(ctx->d_loss, 1)) { delete ctx; return nullptr; }
        ctx->q.memcpy(ctx->d_rope_cos, rope_cos, rope_sz * sizeof(float));
        ctx->q.memcpy(ctx->d_rope_sin, rope_sin, rope_sz * sizeof(float));

        if (!ctx->alloc(ctx->d_x, BT * D) || !ctx->alloc(ctx->d_emb_drop, BT * D) || !ctx->alloc(ctx->d_attn_proj, BT * D) ||
            !ctx->alloc(ctx->d_ffn_out, BT * D) || !ctx->alloc(ctx->d_x_before_final, BT * D) || !ctx->alloc(ctx->d_x_final, BT * D) ||
            !ctx->alloc(ctx->d_inv_rms_final, BT) || !ctx->alloc(ctx->d_logits, BT * V) || !ctx->alloc(ctx->d_d_logits, BT * V) ||
            !ctx->alloc(ctx->d_dx_final, BT * D) || !ctx->alloc(ctx->d_dx, BT * D) || !ctx->alloc(ctx->d_d_x_mid, BT * D) ||
            !ctx->alloc(ctx->d_d_ffn_act, BT * F) || !ctx->alloc(ctx->d_d_gate, BT * F) || !ctx->alloc(ctx->d_d_up, BT * F) ||
            !ctx->alloc(ctx->d_d_x_norm2, BT * D) || !ctx->alloc(ctx->d_d_ctx, BT * D) || !ctx->alloc(ctx->d_dq, BT * D) ||
            !ctx->alloc(ctx->d_dk, BT * D) || !ctx->alloc(ctx->d_dv, BT * D) || !ctx->alloc(ctx->d_d_x_norm1, BT * D)) {
            delete ctx; return nullptr;
        }
        ctx->acts.resize(L);
        for (int l = 0; l < L; ++l) {
            auto& ac = ctx->acts[l];
            if (!ctx->alloc(ac.x_in, BT * D) || !ctx->alloc(ac.x_norm1, BT * D) || !ctx->alloc(ac.inv_rms1, BT) ||
                !ctx->alloc(ac.q, BT * D) || !ctx->alloc(ac.k, BT * D) || !ctx->alloc(ac.v, BT * D) ||
                !ctx->alloc(ac.attn_ctx, BT * D) || !ctx->alloc(ac.drop_att, BT * D) || !ctx->alloc(ac.x_mid, BT * D) ||
                !ctx->alloc(ac.x_norm2, BT * D) || !ctx->alloc(ac.inv_rms2, BT) || !ctx->alloc(ac.gate, BT * F) ||
                !ctx->alloc(ac.up, BT * F) || !ctx->alloc(ac.silu_gate, BT * F) || !ctx->alloc(ac.ffn_act, BT * F) ||
                !ctx->alloc(ac.drop_ffn, BT * D)) { delete ctx; return nullptr; }
        }
        ctx->q.wait();
        return ctx;
    } catch (...) { return nullptr; }
}

int lx_gpu_is_amp(void*) { return 0; }
void lx_gpu_destroy(void* handle) { delete static_cast<SyclTrainerCtx*>(handle); }

int lx_gpu_upload_tensor(void* handle, int idx, const float* src, size_t n) {
    auto* ctx = static_cast<SyclTrainerCtx*>(handle);
    if (!ctx || idx < 0 || static_cast<size_t>(idx) >= ctx->t_sizes.size() || n != ctx->t_sizes[idx]) return 0;
    try {
        size_t off = ctx->t_offsets[idx];
        ctx->q.memcpy(ctx->d_W + off, src, n * sizeof(float));
        if (ctx->d_EMA) ctx->q.memcpy(ctx->d_EMA + off, src, n * sizeof(float));
        ctx->q.wait();
        return 1;
    } catch (...) { return 0; }
}

int lx_gpu_download_tensor(void* handle, int idx, float* dst, size_t n, int from_ema) {
    auto* ctx = static_cast<SyclTrainerCtx*>(handle);
    if (!ctx || idx < 0 || static_cast<size_t>(idx) >= ctx->t_sizes.size() || n != ctx->t_sizes[idx]) return 0;
    try {
        const float* src = (from_ema && ctx->d_EMA) ? ctx->d_EMA : ctx->d_W;
        ctx->q.memcpy(dst, src + ctx->t_offsets[idx], n * sizeof(float)).wait();
        return 1;
    } catch (...) { return 0; }
}

int lx_gpu_train_step(
    void* handle, int cur_bs, int T_stride,
    const int* tokens_flat, const int* lens, const int* plens, const uint8_t* loss_mask_flat,
    float label_smoothing, float dropout, uint64_t drop_seed,
    float clip_limit, float beta1, float beta2, float inv_bc1, float inv_bc2,
    float lr, float wd, float eps, int use_ema, float ema_decay,
    double* out_loss, float* out_grad_norm
) {
    auto* ctx = static_cast<SyclTrainerCtx*>(handle);
    if (!ctx || cur_bs <= 0 || T_stride < 2) return 0;
    try {
        ctx->q.memset(ctx->d_G, 0, ctx->total_params * sizeof(float));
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
        const size_t N = ctx->total_params;
        float inv_bs = 1.0f / static_cast<float>(cur_bs);
        float* dG = ctx->d_G;
        ctx->q.parallel_for(sycl::range<1>(N), [=](sycl::id<1> i) { dG[i] *= inv_bs; });
        float* d_norm = sycl::malloc_device<float>(1, ctx->q);
        oneapi::mkl::blas::row_major::nrm2(ctx->q, static_cast<int64_t>(N), ctx->d_G, 1, d_norm);
        float grad_norm = 0.0f;
        ctx->q.memcpy(&grad_norm, d_norm, sizeof(float)).wait();
        sycl::free(d_norm, ctx->q);
        if (!std::isfinite(total_loss) || !std::isfinite(grad_norm)) {
            if (out_loss) *out_loss = total_loss;
            if (out_grad_norm) *out_grad_norm = grad_norm;
            return 2;
        }
        float clip_scale = (grad_norm > clip_limit) ? (clip_limit / grad_norm) : 1.0f;
        float *W = ctx->d_W, *M = ctx->d_M, *Vbuf = ctx->d_V, *EMA = ctx->d_EMA;
        const float* WDm = ctx->d_WD_mask;
        int do_ema = (use_ema && EMA) ? 1 : 0;
        ctx->q.parallel_for(sycl::range<1>(N), [=](sycl::id<1> i) {
            float g = dG[i] * clip_scale;
            float m = beta1 * M[i] + (1.0f - beta1) * g;
            float v = beta2 * Vbuf[i] + (1.0f - beta2) * (g * g);
            M[i] = m; Vbuf[i] = v;
            float w = W[i];
            if (WDm[i] > 0.5f && wd > 0.0f) w -= lr * wd * w;
            w -= lr * (m * inv_bc1) / (sycl::sqrt(v * inv_bc2) + eps);
            W[i] = w;
            if (do_ema) EMA[i] = ema_decay * EMA[i] + (1.0f - ema_decay) * w;
        }).wait();
        if (out_loss) *out_loss = total_loss;
        if (out_grad_norm) *out_grad_norm = grad_norm;
        return 1;
    } catch (...) { return 0; }
}

int lx_gpu_eval_loss(
    void* handle, int n_seqs, int T_stride,
    const int* tokens_flat, const int* lens, const int* plens, const uint8_t* loss_mask_flat,
    float label_smoothing, int use_ema_weights, double* out_loss
) {
    auto* ctx = static_cast<SyclTrainerCtx*>(handle);
    if (!ctx || n_seqs <= 0 || T_stride < 2) return 0;
    try {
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
    } catch (...) { return 0; }
}

} // extern "C"
