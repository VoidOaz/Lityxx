#ifndef LITYX_LAI_HPP
#define LITYX_LAI_HPP

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace lityx_lai {

struct DeviceInfo {
  std::string api;       // "CUDA/cuBLAS", "ROCm/HIP", "OpenCL", "Vulkan", "Metal", "CPU"
  std::string name;      // Hardware device name
  uint64_t memory_bytes = 0; // Total device memory (if known)
  int compute_units = 1;     // Threads / SM / CU count
  bool is_gpu = false;
};

struct TrainSample {
  std::string prompt;
  std::string response;
};

struct ChatMessage {
  std::string role;    // "user" | "assistant" | "system"
  std::string content;
};

struct AutoConfig {
  int vocab_size = 0;
  int d_model = 128;
  int hidden_dim = 320;
  int n_layers = 3;
  int n_heads = 4;
  int think_steps = 3;
  int ctx_window = 192;
  int max_prompt_len = 96;
  int max_resp_len = 128;
  int epochs = 60;
  int batch_size = 8;
  int num_threads = 1;
  float learning_rate = 0.003f;
  float weight_decay = 0.03f;
  float dropout = 0.10f;
  float label_smoothing = 0.05f;
  float input_word_dropout = 0.08f;
  float grad_clip = 1.0f;
};

struct TrainOptions {
  std::string model_name = "lityx-model";
  std::string preset = "auto";      // auto|nano|micro|small|medium|large|xl
  std::string precision = "f32";    // f32|f16|q8
  std::string system_prompt;
  int64_t epochs = 0;               // 0 = AutoML
  std::vector<std::string> std_packs;
  std::vector<std::string> deep_packs;
  bool verbose = true;
};

struct FineTuneOptions {
  int64_t epochs = 0;               // 0 = auto conservative schedule
  float learning_rate = 0.0f;       // <= 0 = auto (~10-20x lower than scratch)
  int freeze_layers = 0;            // bottom transformer layers to freeze
  bool freeze_emb = false;          // freeze token embeddings & tied LM head
  std::string replay_data_path;     // optional replay dataset mixed into TRAIN only
  float replay_ratio = 0.25f;       // fraction of new train rows to sample from replay
  std::string system_prompt;        // empty = preserve base model system prompt
  std::string precision;            // empty = preserve base model precision (f32|f16|q8)
  float anchor_wd = 0.02f;          // L2-SP anchor regularization toward base weights (CPU)
  float wise_ft_alpha = -1.0f;      // < 0 = auto WiSE-FT sweep; [0..1] = explicit merge ratio
  bool verbose = true;
};

struct ThinkResult {
  bool ok = true;
  std::string error;
  std::string answer;
  std::string thinking_summary;
  std::vector<std::string> thinking_steps;
  float confidence = 0.0f;
  float avg_entropy = 0.0f;
  int tokens_generated = 0;
  int64_t latency_ms = 0;
};

struct TrainResult {
  bool ok = false;
  std::string error;
  std::string model_path;
  std::string backend_summary;
  std::string format = "LAI1";
  std::string precision = "f32";
  std::string preset = "auto";
  uint64_t file_size_bytes = 0;
  uint64_t param_count = 0;
  int dataset_samples = 0;
  int train_samples = 0;
  int val_samples = 0;
  int vocab_size = 0;
  int epochs_run = 0;
  int best_epoch = 0;
  bool has_heldout_val = false;
  bool early_stopped = false;
  float train_loss = 0.0f;
  float val_loss = 0.0f;
  float val_perplexity = 0.0f;
  int64_t duration_ms = 0;
  bool is_fine_tune = false;
  std::string base_model_path;
  float base_val_loss = 0.0f;
  float wise_ft_alpha = 1.0f;
  int replay_rows = 0;
  AutoConfig config;
};

// Enumerate all available CUDA/cuBLAS, ROCm/HIP, OpenCL, Vulkan, Metal, and CPU devices.
std::vector<DeviceInfo> detect_devices();
std::string devices_report_json();

// Detailed hardware report including CPU SIMD (AVX2/FMA/NEON), BLAS, RAM, SSD, and GPU cluster.
std::string hardware_report_json();

// Built-in curated knowledge packs (aimath, ailang, aiscience, aicode, ailogic, aiturkce, ...).
std::string list_packs_json();

// Format-agnostic .json / .jsonl dataset ingestion.
bool load_dataset_any_json(const std::string& path,
                           std::vector<TrainSample>& out_samples,
                           std::string& out_error);

// Train a neural LAI1 Transformer model automatically from a .json / .jsonl file.
TrainResult train_and_save(const std::string& data_path,
                           const std::string& out_lai_path,
                           bool verbose = true);

// Advanced training entry point with presets, precision (f32/f16/q8), epochs, system prompt & knowledge packs.
TrainResult train_with_options(const std::string& data_path,
                               const std::string& out_lai_path,
                               const TrainOptions& opts);

// Zero-config Fine-Tuning on top of an existing .lai checkpoint.
TrainResult fine_tune_and_save(const std::string& base_lai_path,
                               const std::string& data_path,
                               const std::string& out_lai_path,
                               bool verbose = true);

// Advanced Fine-Tuning with anti-forgetting controls (LR, freeze, replay, L2-SP anchor, WiSE-FT).
TrainResult fine_tune_with_options(const std::string& base_lai_path,
                                   const std::string& data_path,
                                   const std::string& out_lai_path,
                                   const FineTuneOptions& opts);

// Serialize TrainResult to compact JSON.
std::string train_result_json(const TrainResult& r);

// Inspect metadata and verify integrity of a .lai file.
std::string inspect_model_json(const std::string& lai_path);

// Run multi-perspective Transformer thinking + autoregressive generation against a .lai file.
ThinkResult ask_model(const std::string& lai_path,
                      const std::string& prompt,
                      int think_steps = 0,
                      float temperature = -1.0f,
                      int max_tokens = 128);

// Multi-turn conversation planning against a .lai file.
ThinkResult ask_chat(const std::string& lai_path,
                     const std::vector<ChatMessage>& history,
                     int think_steps = 0,
                     float temperature = -1.0f,
                     int max_tokens = 128);

// Start the lightweight black HTML+CSS local chat test server (`lx run test model.lai`).
int run_test_server(const std::string& lai_path, int preferred_port = 18420,
                    bool open_browser = true);

// Start the interactive terminal chat REPL (`lx runai model.lai` / `lx chat model.lai`).
// If single_prompt is non-empty, loads model once, answers it, and exits (great for Kaggle checks).
int run_interactive_chat(const std::string& lai_path, const std::string& single_prompt = "");

} // namespace lityx_lai

#ifdef __cplusplus
extern "C" {
#endif

#ifndef LITYX_STR_SLICE_DEFINED
#define LITYX_STR_SLICE_DEFINED
struct LityxStrSlice {
  const uint8_t* ptr;
  size_t len;
};
#endif

// Preferred explicit-ownership C ABI (caller frees with lx_lai_free_slice; zero ring-buffer aliasing).
LityxStrSlice lx_lai_devices_slice(void);
LityxStrSlice lx_lai_hw_slice(void);
LityxStrSlice lx_lai_packs_slice(void);
LityxStrSlice lx_lai_train_slice(const char* data_path, const char* out_path);
LityxStrSlice lx_lai_train_pro_slice(const char* data_path,
                                     const char* out_path,
                                     const char* preset,
                                     const char* precision,
                                     const char* std_packs_csv,
                                     const char* deep_packs_csv,
                                     int32_t epochs,
                                     const char* system_prompt);
LityxStrSlice lx_lai_finetune_slice(const char* base_lai_path,
                                    const char* data_path,
                                    const char* out_path);
LityxStrSlice lx_lai_finetune_pro_slice(const char* base_lai_path,
                                        const char* data_path,
                                        const char* out_path,
                                        int32_t epochs,
                                        double learning_rate,
                                        int32_t freeze_layers,
                                        int32_t freeze_emb,
                                        const char* replay_data_path,
                                        const char* system_prompt,
                                        const char* precision,
                                        double anchor_wd,
                                        double wise_ft_alpha);
LityxStrSlice lx_lai_inspect_slice(const char* lai_path);
LityxStrSlice lx_lai_ask_slice(const char* lai_path, const char* prompt, int32_t think_steps);
void lx_lai_free_slice(LityxStrSlice slice);
void lx_lai_free_cstr(char* ptr);

// Legacy C linkage wrappers (kept for ABI compatibility; prefer *_slice + lx_lai_free_slice).
const char* lx_lai_devices_cstr(void);
const char* lx_lai_train_cstr(const char* data_path, const char* out_path);
const char* lx_lai_finetune_cstr(const char* base_lai_path, const char* data_path, const char* out_path);
const char* lx_lai_finetune_pro_cstr(const char* base_lai_path,
                                     const char* data_path,
                                     const char* out_path,
                                     int32_t epochs,
                                     double learning_rate,
                                     int32_t freeze_layers,
                                     int32_t freeze_emb,
                                     const char* replay_data_path,
                                     const char* system_prompt,
                                     const char* precision,
                                     double anchor_wd,
                                     double wise_ft_alpha);
const char* lx_lai_inspect_cstr(const char* lai_path);
const char* lx_lai_ask_cstr(const char* lai_path, const char* prompt, int32_t think_steps);
int32_t lx_lai_test_ui(const char* lai_path);

// Extended legacy C ABI helpers (LAI1)
const char* lx_lai_hw_cstr(void);
const char* lx_lai_packs_cstr(void);
const char* lx_lai_train_pro_cstr(const char* data_path,
                                  const char* out_path,
                                  const char* preset,
                                  const char* precision,
                                  const char* std_packs_csv,
                                  const char* deep_packs_csv,
                                  int32_t epochs,
                                  const char* system_prompt);
int32_t lx_lai_runai(const char* lai_path);
int32_t lx_lai_runai_once(const char* lai_path, const char* prompt);

#ifdef __cplusplus
}
#endif

#endif // LITYX_LAI_HPP
