#ifndef LITYX_GPU_TRAINER_ABI_H
#define LITYX_GPU_TRAINER_ABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Unified C ABI for Lityx LAI1 Resident GPU Trainers:
//   - NVIDIA CUDA / cuBLAS   -> liblityx_cuda.so    (lx_cuda_* + lx_gpu_*)
//   - AMD ROCm / HIP / rocBLAS -> liblityx_rocm.so  (lx_rocm_* + lx_gpu_*)
//   - Apple Silicon Metal/MPS -> liblityx_metal.dylib (lx_metal_* + lx_gpu_*)
//   - Intel oneAPI / SYCL/oneMKL -> liblityx_sycl.so (lx_sycl_* + lx_gpu_*)
//
// Return codes for train_step:
//   1 = step succeeded
//   2 = step skipped safely (non-finite grad or AMP overflow backoff)
//   0 = fatal device error

int lx_gpu_device_count(void);
int lx_gpu_device_name_vram(char* name_out, size_t name_cap, uint64_t* vram_mb_out);

void* lx_gpu_create(
    int n_gpus, int L, int D, int H, int F, int V, int max_T, int max_micro_bs,
    float norm_eps, int use_ema,
    const float* rope_cos, const float* rope_sin
);

void lx_gpu_destroy(void* handle);

int lx_gpu_upload_tensor(void* handle, int idx, const float* src, size_t n);
int lx_gpu_download_tensor(void* handle, int idx, float* dst, size_t n, int from_ema);

int lx_gpu_train_step(
    void* handle,
    int cur_bs, int T_stride,
    const int* tokens_flat, const int* lens, const int* plens, const uint8_t* loss_mask_flat,
    float label_smoothing, float dropout, uint64_t drop_seed,
    float clip_limit, float beta1, float beta2, float inv_bc1, float inv_bc2,
    float lr, float wd, float eps, int use_ema, float ema_decay,
    double* out_loss, float* out_grad_norm
);

int lx_gpu_eval_loss(
    void* handle,
    int n_seqs, int T_stride,
    const int* tokens_flat, const int* lens, const int* plens, const uint8_t* loss_mask_flat,
    float label_smoothing, int use_ema_weights, double* out_loss
);

int lx_gpu_is_amp(void* handle);

#ifdef __cplusplus
} // extern "C"
#endif

#endif // LITYX_GPU_TRAINER_ABI_H
