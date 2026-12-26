#ifndef LITYX_AI_HPP
#define LITYX_AI_HPP

#include <cstddef>
#include <cstdint>

#ifndef LITYX_STR_SLICE_DEFINED
#define LITYX_STR_SLICE_DEFINED
extern "C" {
struct LityxStrSlice {
    const uint8_t* ptr;
    size_t len;
};
}
#endif

extern "C" {

// Native C ABI for std.ai (Lityx Neural Transformer Engine & .lai Model Runtime)
uint64_t lityx_rt_ai_create(const uint8_t* name_ptr, size_t name_len);
uint64_t lityx_rt_ai_create_sized(
    const uint8_t* name_ptr,
    size_t name_len,
    const uint8_t* preset_ptr,
    size_t preset_len
);
void lityx_rt_ai_set_epochs(uint64_t id, int64_t epochs);
void lityx_rt_ai_set_precision(uint64_t id, const uint8_t* prec_ptr, size_t prec_len);
void lityx_rt_ai_set_system(uint64_t id, const uint8_t* sys_ptr, size_t sys_len);
bool lityx_rt_ai_train(
    uint64_t id,
    const uint8_t* dataset_ptr,
    size_t dataset_len,
    const uint8_t* out_lai_ptr,
    size_t out_lai_len
);
bool lityx_rt_ai_train_file(
    const uint8_t* dataset_ptr,
    size_t dataset_len,
    const uint8_t* out_lai_ptr,
    size_t out_lai_len
);
uint64_t lityx_rt_ai_load(const uint8_t* lai_ptr, size_t lai_len);
LityxStrSlice lityx_rt_ai_ask(uint64_t id, const uint8_t* prompt_ptr, size_t prompt_len);
LityxStrSlice lityx_rt_ai_ask_opts(
    uint64_t id,
    const uint8_t* prompt_ptr,
    size_t prompt_len,
    int64_t max_tokens,
    double temperature
);
LityxStrSlice lityx_rt_ai_info(uint64_t id);
void lityx_rt_ai_destroy(uint64_t id);
int32_t lityx_rt_ai_runai_repl(const uint8_t* lai_ptr, size_t lai_len);

// Knowledge pack & built-in trainer C ABI
bool lityx_rt_ai_enable_pack(uint64_t id, const uint8_t* pack_ptr, size_t pack_len, bool deep);
void lityx_rt_ai_trainer_reset();
bool lityx_rt_ai_trainer_enable(const uint8_t* pack_ptr, size_t pack_len, bool deep);
void lityx_rt_ai_trainer_set_name(const uint8_t* name_ptr, size_t name_len);
void lityx_rt_ai_trainer_set_preset(const uint8_t* preset_ptr, size_t preset_len);
void lityx_rt_ai_trainer_set_epochs(int64_t epochs);
void lityx_rt_ai_trainer_set_precision(const uint8_t* prec_ptr, size_t prec_len);
void lityx_rt_ai_trainer_set_system(const uint8_t* sys_ptr, size_t sys_len);
bool lityx_rt_ai_trainer_train(
    const uint8_t* dataset_ptr,
    size_t dataset_len,
    const uint8_t* out_lai_ptr,
    size_t out_lai_len
);
LityxStrSlice lityx_rt_ai_trainer_ask(const uint8_t* prompt_ptr, size_t prompt_len);
LityxStrSlice lityx_rt_ai_trainer_info();
void lityx_rt_ai_free_str(LityxStrSlice s);

} // extern "C"

#ifdef __cplusplus
#include <atomic>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace lityx::ai {

enum class ModelPrecision : uint8_t {
    F32 = 0,
    F16 = 1,
    Q8_0 = 2,
};

struct GpuDeviceSummary {
    int global_index = 0;
    int backend_index = 0;
    std::string backend; // "CUDA/cuBLAS", "ROCm/HIP", "Metal/MPS", "SYCL/oneMKL", "OpenCL"
    std::string name;
    std::string vendor;
    uint32_t compute_units = 0;
    uint64_t vram_total_mb = 0;
    uint64_t vram_free_mb = 0;
    double perf_score = 1.0;
};

struct HardwareProfile {
    uint32_t cpu_physical_cores = 1;
    uint32_t cpu_threads = 1;
    double cpu_ghz = 0.0;
    std::string cpu_brand = "Generic CPU";
    uint64_t ram_total_mb = 0;
    uint64_t ram_free_mb = 0;
    bool avx2_supported = false;
    bool fma_supported = false;
    bool neon_supported = false;
    bool gpu_detected = false;
    bool cuda_lib_detected = false;
    bool hip_lib_detected = false;
    bool metal_lib_detected = false;
    bool sycl_lib_detected = false;
    bool opencl_lib_detected = false;
    uint32_t gpu_count = 0;
    uint64_t total_gpu_vram_mb = 0;
    std::vector<GpuDeviceSummary> gpus;
    std::string gpu_backend = "None";
    std::string gpu_name = "None";
    uint64_t gpu_vram_mb = 0;
    std::string storage_type = "Disk";
    double storage_free_gb = 0.0;
    std::string blas_backend = "Scalar";
};

struct ChatTurn {
    std::string role;    // "user" | "assistant" | "system"
    std::string content;
};

struct TrainingExample {
    std::string prompt;
    std::string response;
    std::vector<ChatTurn> turns;
    std::string system_prompt;
};

struct KnowledgePackSpec {
    std::string name;
    bool deep = false;
};

struct DecodeConfig {
    float temperature = 0.20f;
    uint32_t top_k = 12;
    float top_p = 0.85f;
    float repeat_penalty = 1.14f;
    float min_p = 0.10f;
};

struct TransformerConfig {
    uint32_t vocab_size = 512;
    uint32_t d_model = 128;
    uint32_t n_layers = 3;
    uint32_t n_heads = 4;
    uint32_t d_ff = 320;
    uint32_t max_seq_len = 192;
    float rope_theta = 10000.0f;
    float norm_eps = 1e-5f;
};

struct TrainMetrics {
    uint64_t epochs_trained = 0;
    uint64_t steps_trained = 0;
    uint64_t dataset_rows = 0;
    uint64_t train_samples = 0;
    uint64_t val_samples = 0;
    uint64_t best_epoch = 0;
    uint64_t total_params = 0;
    double final_loss = 0.0;
    double elapsed_sec = 0.0;
    double fit_loss = 0.0;
    double gen_loss = 0.0;
    bool has_heldout_val = false;
    bool early_stopped = false;
    bool is_fine_tune = false;
    double base_val_loss = 0.0;
    float wise_ft_alpha = 1.0f;
    uint64_t replay_rows = 0;
};

struct FineTuneOptions {
    int64_t epochs = 0;            // 0 = auto conservative schedule
    float learning_rate = 0.0f;    // <= 0 = auto (~10-20x lower than scratch)
    uint32_t freeze_layers = 0;    // freeze bottom N transformer layers (0 = none)
    bool freeze_emb = false;       // freeze token embeddings & tied LM head
    std::string replay_data_path;  // optional old dataset mixed into TRAIN split only
    float replay_ratio = 0.25f;    // fraction of new train rows to draw from replay (0..1)
    std::string system_prompt;     // optional override; empty keeps base model's system prompt
    float anchor_wd = 0.02f;       // L2-SP anchor regularization toward base weights (CPU path)
    float wise_ft_alpha = -1.0f;   // < 0 = auto WiSE-FT sweep on held-out val; [0..1] = explicit merge
    bool has_precision_override = false;
    ModelPrecision precision_override = ModelPrecision::F32;
};

struct AutoHyperParams {
    TransformerConfig cfg;
    uint32_t target_vocab = 768;
    uint32_t epochs = 60;
    uint32_t batch_size = 8;
    float peak_lr = 3.0e-3f;
    float dropout = 0.10f;
    float prompt_drop = 0.08f;
    float weight_decay = 0.03f;
    float label_smoothing = 0.05f;
    float warmup_ratio = 0.10f;
    float min_lr_ratio = 0.08f;
    float grad_clip = 1.0f;
    float init_scale = 1.0f;
    double analytic_score = 0.0;
    double probe_val_loss = 0.0;
    double probe_gap = 0.0;
    std::string tag;
};

struct DatasetStats {
    size_t rows = 0;
    size_t est_total_chars = 0;
    size_t est_tokens = 0;
    double avg_seq_chars = 0.0;
    double p95_seq_chars = 0.0;
    double max_seq_chars = 0.0;
    double lexical_diversity = 0.5;
    double char_entropy = 4.0;
    double non_ascii_ratio = 0.0;
    double multiturn_ratio = 0.0;
    size_t unique_words = 0;
};

class ThreadPool {
public:
    explicit ThreadPool(uint32_t num_threads);
    ~ThreadPool();

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    uint32_t thread_count() const { return static_cast<uint32_t>(workers_.size()) + 1; }
    void parallel_for(size_t total, const std::function<void(size_t, size_t)>& fn);
    void parallel_for_indexed(size_t total, const std::function<void(size_t, size_t, size_t)>& fn);
    void run_per_thread(const std::function<void(size_t, size_t)>& fn);

    // Zero-type-erasure fast paths for small/hot parallel dispatch
    template <typename Fn>
    void parallel_for_t(size_t total, Fn&& fn) {
        if (total == 0) return;
        if (workers_.empty() || total <= 1) {
            fn(0, total);
            return;
        }
        parallel_for(total, std::function<void(size_t, size_t)>(std::forward<Fn>(fn)));
    }
    template <typename Fn>
    void parallel_for_indexed_t(size_t total, Fn&& fn) {
        if (total == 0) return;
        if (workers_.empty() || total <= 1) {
            fn(0, 0, total);
            return;
        }
        parallel_for_indexed(total, std::function<void(size_t, size_t, size_t)>(std::forward<Fn>(fn)));
    }

private:
    std::vector<std::thread> workers_;
    std::mutex submit_mu_;
    std::mutex mu_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    const std::function<void(size_t, size_t, size_t)>* active_fn_ = nullptr;
    const std::function<void(size_t, size_t)>* active_thread_fn_ = nullptr;
    size_t total_items_ = 0;
    std::atomic<size_t> next_idx_{0};
    size_t active_workers_ = 0;
    uint64_t generation_ = 0;
    std::exception_ptr worker_exc_;
    bool per_thread_mode_ = false;
    bool stop_ = false;
};

class BpeTokenizer {
public:
    static constexpr uint32_t TOK_PAD = 0;
    static constexpr uint32_t TOK_BOS = 1;
    static constexpr uint32_t TOK_EOS = 2;
    static constexpr uint32_t TOK_USER = 3;
    static constexpr uint32_t TOK_BOT = 4;
    static constexpr uint32_t TOK_SEP = 5;
    static constexpr uint32_t NUM_SPECIAL = 6;
    static constexpr uint32_t BYTE_OFFSET = 6;
    static constexpr uint32_t BASE_VOCAB = 262; // 6 specials + 256 raw bytes

    struct MergePair {
        uint32_t left = 0;
        uint32_t right = 0;
        uint32_t merged_id = 0;
    };

    BpeTokenizer();

    void train(const std::vector<std::string>& corpus, uint32_t max_vocab_size);
    std::vector<uint32_t> encode(const std::string& text) const;
    std::vector<uint32_t> encode_cached(const std::string& text, void* chunk_cache_ptr) const;
    std::vector<uint32_t> encode_chat_sample(
        const std::string& prompt,
        const std::string& response,
        size_t& prompt_len_out,
        void* chunk_cache_ptr = nullptr,
        const std::string& system_prompt = ""
    ) const;
    std::vector<uint32_t> encode_multiturn_sample(
        const std::vector<ChatTurn>& turns,
        std::vector<uint8_t>& loss_mask_out,
        size_t& prompt_len_out,
        void* chunk_cache_ptr = nullptr,
        const std::string& fallback_system_prompt = ""
    ) const;
    std::vector<uint32_t> encode_chat_prompt(
        const std::string& prompt,
        const std::string& system_prompt = ""
    ) const;
    std::vector<uint32_t> encode_conversation_prompt(
        const std::vector<ChatTurn>& history,
        uint32_t max_ctx_tokens,
        const std::string& system_prompt = ""
    ) const;
    std::string decode(const std::vector<uint32_t>& ids) const;
    std::string decode_token(uint32_t id) const;

    uint32_t vocab_size() const { return static_cast<uint32_t>(id_to_bytes_.size()); }
    const std::vector<MergePair>& merges() const { return merges_; }
    const std::vector<std::string>& vocab_bytes() const { return id_to_bytes_; }

    // RFC 3629 UTF-8 DFA token metadata for valid multi-byte decoding (Turkish & Unicode safe)
    bool token_allowed_at_boundary(uint32_t id) const;
    bool token_valid_with_pending(uint32_t id, int utf8_state, int& next_state) const;
    bool is_raw_nonascii_byte(uint32_t id) const {
        return id >= (BYTE_OFFSET + 0x80U) && id < BASE_VOCAB;
    }
    bool should_skip_repeat_penalty(uint32_t id) const {
        return id >= tok_skip_repeat_pen_.size() || tok_skip_repeat_pen_[id] != 0;
    }
    bool is_word_start(uint32_t id) const {
        return id < tok_is_word_start_.size() && tok_is_word_start_[id] != 0;
    }

    bool load_raw(std::vector<std::string> id_to_bytes, std::vector<MergePair> merges);

private:
    std::vector<std::string> id_to_bytes_;
    std::vector<MergePair> merges_;
    void rebuild_merge_lookup();
    std::vector<std::pair<uint64_t, uint32_t>> merge_lookup_;
    std::vector<uint8_t> tok_boundary_ok_;      // 1 if token is valid starting at UTF-8 boundary
    std::vector<int8_t> tok_next_pending_;      // resulting RFC 3629 UTF-8 DFA state (0..7) or -1 if invalid
    std::vector<uint8_t> tok_skip_repeat_pen_;  // precomputed repeat-penalty skip flag (avoids per-token decode)
    std::vector<uint8_t> tok_is_word_start_;    // 1 if piece starts with ' ' or '\n'
    int64_t find_merge(uint32_t a, uint32_t b) const;
};

struct LayerWeights {
    std::vector<float> rms_att; // [d_model]
    std::vector<float> wq;      // [d_model, d_model]
    std::vector<float> wk;      // [d_model, d_model]
    std::vector<float> wv;      // [d_model, d_model]
    std::vector<float> wo;      // [d_model, d_model]
    std::vector<float> rms_ffn; // [d_model]
    std::vector<float> w_gate;  // [d_ff, d_model]
    std::vector<float> w_up;    // [d_ff, d_model]
    std::vector<float> w_down;  // [d_model, d_ff]
};

struct LayerGrads {
    std::vector<float> rms_att;
    std::vector<float> wq;
    std::vector<float> wk;
    std::vector<float> wv;
    std::vector<float> wo;
    std::vector<float> rms_ffn;
    std::vector<float> w_gate;
    std::vector<float> w_up;
    std::vector<float> w_down;
};

// Activations without O(H * T * T) attn_probs matrix (recomputed on the fly per row in backward)
struct LayerActivations {
    std::vector<float> x_in;       // [T, D]
    std::vector<float> x_norm1;    // [T, D]
    std::vector<float> inv_rms1;   // [T]
    std::vector<float> q;          // [T, D]
    std::vector<float> k;          // [T, D]
    std::vector<float> v;          // [T, D]
    std::vector<float> attn_ctx;   // [T, D]
    std::vector<float> x_mid;      // [T, D]
    std::vector<float> x_norm2;    // [T, D]
    std::vector<float> inv_rms2;   // [T]
    std::vector<float> gate;       // [T, F]
    std::vector<float> up;         // [T, F]
    std::vector<float> silu_gate;  // [T, F]
    std::vector<float> ffn_act;    // [T, F]
    std::vector<float> drop_att;   // [T, D]
    std::vector<float> drop_ffn;   // [T, D]
};

// Reusable per-worker workspace to eliminate heap allocations inside training loops
struct SeqWorkspace {
    std::vector<float> x;
    std::vector<LayerActivations> acts;
    std::vector<float> attn_row_probs; // [T] recomputed per (h, t) row
    std::vector<float> attn_proj;
    std::vector<float> ffn_out;
    std::vector<float> x_before_final;
    std::vector<float> x_final;
    std::vector<float> inv_rms_final;
    std::vector<float> logits;
    std::vector<float> pos_weights;
    std::vector<float> d_logits;
    std::vector<float> dx_final;
    std::vector<float> dx;
    std::vector<float> d_ffn_act;
    std::vector<float> d_gate;
    std::vector<float> d_up;
    std::vector<float> d_x_norm2;
    std::vector<float> d_x_mid;
    std::vector<float> d_ctx;
    std::vector<float> d_q;
    std::vector<float> d_k;
    std::vector<float> d_v;
    std::vector<float> d_x_norm1;
    std::vector<float> d_probs;
    std::vector<float> emb_drop_mask;

    void ensure(size_t T, size_t D, size_t H, size_t F, size_t V, size_t L);
};

struct KVCache {
    uint32_t max_len = 0;
    uint32_t d_model = 0;
    std::vector<std::vector<float>> k; // [n_layers][max_len * d_model]
    std::vector<std::vector<float>> v; // [n_layers][max_len * d_model]
    uint32_t cur_len = 0;

    // Reusable zero-allocation inference scratch buffers
    std::vector<float> x;
    std::vector<float> xb;
    std::vector<float> q;
    std::vector<float> k_buf;
    std::vector<float> v_buf;
    std::vector<float> ctx;
    std::vector<float> attn_out;
    std::vector<float> gate;
    std::vector<float> up;
    std::vector<float> ffn_in;
    std::vector<float> ffn_out;
    std::vector<float> scores;
    // Reusable sampling scratch buffers (thread-safe per KV cache)
    std::vector<std::pair<float, uint32_t>> sample_cand_buf;
    std::vector<uint32_t> sample_seen_buf;
    std::vector<std::pair<uint32_t, float>> sample_saved_logits_buf;
};

class LityxNeuralEngine {
public:
    LityxNeuralEngine(std::string name, std::string preset);
    ~LityxNeuralEngine();

    void set_epochs(int64_t epochs) { requested_epochs_ = epochs; }
    int64_t epochs() const { return requested_epochs_; }
    void set_precision(ModelPrecision prec) { precision_ = prec; }
    void set_preset(const std::string& preset);
    void set_system_prompt(const std::string& sys) { system_prompt_ = sys; }
    bool enable_knowledge_pack(const std::string& pack_name, bool deep = false);
    void clear_knowledge_packs() { enabled_packs_.clear(); }
    const std::vector<KnowledgePackSpec>& enabled_packs() const { return enabled_packs_; }

    static HardwareProfile probe_hardware(const std::string& storage_probe_path = ".");
    static std::vector<TrainingExample> load_dataset(const std::string& path, std::string& err_out);
    static bool validate_hyperparams(const TransformerConfig& c, std::string* err_out = nullptr);

    bool train_on_dataset(const std::string& dataset_path, const std::string& out_lai_path);
    bool fine_tune_on_dataset(const std::string& base_lai_path,
                              const std::string& dataset_path,
                              const std::string& out_lai_path,
                              const FineTuneOptions& opts = FineTuneOptions{});
    bool save_lai(const std::string& out_lai_path) const;
    bool save_lai_with_precision(const std::string& out_lai_path, ModelPrecision save_prec) const;
    bool load_lai(const std::string& lai_path, std::string* err_out = nullptr);

    std::string generate(
        const std::string& prompt,
        uint32_t max_new_tokens = 128,
        float temperature = 0.14f,
        uint32_t top_k = 12,
        float top_p = 0.85f,
        float repeat_penalty = 1.07f,
        const std::function<void(const std::string&)>& on_piece = nullptr
    );

    std::string generate_planned(
        const std::string& prompt,
        uint32_t max_new_tokens = 128,
        float temperature = 0.14f,
        uint32_t top_k = 12,
        float top_p = 0.85f,
        float repeat_penalty = 1.07f,
        const std::function<void(const std::string&)>& on_think = nullptr,
        const std::function<void()>& on_stream_start = nullptr,
        const std::function<void(const std::string&)>& on_piece = nullptr,
        uint32_t max_rollouts = 0
    );

    std::string generate_chat_planned(
        const std::vector<ChatTurn>& history,
        uint32_t max_new_tokens = 128,
        float temperature = 0.14f,
        uint32_t top_k = 12,
        float top_p = 0.85f,
        float repeat_penalty = 1.07f,
        const std::function<void(const std::string&)>& on_think = nullptr,
        const std::function<void()>& on_stream_start = nullptr,
        const std::function<void(const std::string&)>& on_piece = nullptr,
        uint32_t max_rollouts = 0
    );

    std::string describe() const;
    const std::string& name() const { return name_; }
    const std::string& preset() const { return preset_; }
    const std::string& system_prompt() const { return system_prompt_; }
    ModelPrecision precision() const { return precision_; }
    const DecodeConfig& default_decode() const { return default_decode_; }
    uint32_t file_format_version() const { return format_version_; }
    const TransformerConfig& config() const { return cfg_; }
    const TrainMetrics& metrics() const { return metrics_; }
    uint32_t last_generated_tokens() const { return last_generated_tokens_; }
    float last_confidence() const { return last_confidence_; }
    bool is_ready() const { return weights_initialized_; }

private:
    LityxNeuralEngine(std::string name, std::string preset, bool init_pool);
    bool train_impl(const std::string& dataset_path,
                    const std::string& out_lai_path,
                    const FineTuneOptions* ft_opts,
                    const std::string& base_lai_path = "");
    std::string name_;
    std::string preset_;
    std::string system_prompt_;
    ModelPrecision precision_ = ModelPrecision::F32;
    DecodeConfig default_decode_;
    uint32_t format_version_ = 1;
    uint64_t created_unix_sec_ = 0;
    int64_t requested_epochs_ = 0; // 0 = auto
    std::vector<KnowledgePackSpec> enabled_packs_;

    TransformerConfig cfg_;
    TrainMetrics metrics_;
    HardwareProfile hw_;
    BpeTokenizer tokenizer_;
    std::unique_ptr<ThreadPool> pool_;

    // Weights & device synchronization state
    std::vector<float> tok_emb_;   // [V, D] (tied with LM head!)
    std::vector<LayerWeights> layers_;
    std::vector<float> rms_final_; // [D]
    bool weights_initialized_ = false;
    uint64_t engine_uid_ = 0;
    std::atomic<uint64_t> weights_version_{1};

    // Precomputed RoPE cos/sin tables [max_seq_len, head_dim / 2]
    std::vector<float> rope_cos_;
    std::vector<float> rope_sin_;

    void allocate_weights();
    void init_weights_xavier(uint64_t seed, float init_scale = 1.0f);
    void bump_weights_version() { weights_version_.fetch_add(1, std::memory_order_relaxed); }
    void build_rope_tables();
    uint64_t compute_param_count() const;
    static uint64_t compute_param_count_for(const TransformerConfig& c);

    std::vector<AutoHyperParams> build_search_candidates(const DatasetStats& stats) const;

    AutoHyperParams select_optimal_hyperparams(
        const std::vector<TrainingExample>& dataset,
        const std::string& dataset_path,
        const std::string& ssd_cache_dir,
        size_t& out_candidates_evaluated,
        size_t& out_round1_probed,
        size_t& out_finalists_probed,
        BpeTokenizer* out_reused_tok = nullptr
    );

    void matmul_nn(const float* A, const float* B, float* C, size_t M, size_t N, size_t K, bool accumulate = false, bool use_pool = true, bool use_blas = true, bool cache_b = false);
    void matmul_nt(const float* A, const float* B, float* C, size_t M, size_t N, size_t K, bool accumulate = false, bool use_pool = true, bool use_blas = true, bool cache_b = false);
    void matmul_tn(const float* A, const float* B, float* C, size_t M, size_t N, size_t K, bool accumulate = false, bool use_pool = true, bool use_blas = true, bool cache_b = false);

    double forward_backward_seq(
        const std::vector<uint32_t>& tokens,
        size_t prompt_len,
        SeqWorkspace& ws,
        std::vector<float>& d_tok_emb,
        std::vector<LayerGrads>& d_layers,
        std::vector<float>& d_rms_final,
        float label_smoothing,
        float dropout_rate,
        uint64_t drop_seed,
        bool use_pool = true,
        const std::vector<uint8_t>* loss_mask = nullptr
    );

    double eval_loss_seq(
        const std::vector<uint32_t>& tokens,
        size_t prompt_len,
        SeqWorkspace& ws,
        float label_smoothing,
        bool use_pool = false,
        const std::vector<uint8_t>* loss_mask = nullptr
    );

    void forward_step_kv(uint32_t token_id, uint32_t pos, KVCache& cache, std::vector<float>& logits_out);
    void forward_prefill_kv(const std::vector<uint32_t>& prompt_ids, KVCache& cache, std::vector<float>& logits_out);
    void init_kv_cache(KVCache& cache, uint32_t max_len_override = 0) const;
    void clone_kv_prefix(const KVCache& src, uint32_t prefix_len, KVCache& dst) const;
    uint32_t sample_next_token_utf8(
        std::vector<float>& logits,
        const std::vector<uint32_t>& generated,
        int utf8_state,
        float temperature,
        uint32_t top_k,
        float top_p,
        float min_p,
        float repeat_penalty,
        uint64_t& rng_state,
        double* out_token_logp = nullptr,
        std::vector<std::pair<float, uint32_t>>* cand_buf = nullptr,
        std::vector<uint32_t>* seen_buf = nullptr,
        std::vector<std::pair<uint32_t, float>>* saved_logits_buf = nullptr
    ) const;
    uint32_t last_generated_tokens_ = 0;
    float last_confidence_ = 0.0f;

    std::string run_rollout_from_prefix(
        const KVCache& prefix_cache,
        const std::vector<float>& prefix_logits,
        uint32_t prefix_pos,
        KVCache& scratch_cache,
        uint32_t max_new_tokens,
        float temperature,
        uint32_t top_k,
        float top_p,
        float repeat_penalty,
        uint64_t seed_val,
        double& out_avg_logp,
        bool& out_clean_eos,
        const std::function<void(const std::string&)>& piece_cb = nullptr,
        uint32_t* out_token_count = nullptr
    );
    struct PlannedCandidate {
        std::vector<uint32_t> prompt_ids;
        bool is_multiturn = false;
    };
    std::string run_planned_generation(
        const std::vector<PlannedCandidate>& cand_prompts,
        const std::string& focus_text,
        const std::string& context_text,
        uint32_t max_new_tokens,
        float temperature,
        uint32_t top_k,
        float top_p,
        float repeat_penalty,
        const std::function<void(const std::string&)>& on_think,
        const std::function<void()>& on_stream_start,
        const std::function<void(const std::string&)>& on_piece,
        uint32_t max_rollouts = 0
    );
};

int run_interactive_chat(const std::string& lai_path, const std::string& single_prompt = "");
int run_worker_loop(const std::string& lai_path);

} // namespace lityx::ai
#endif

#endif // LITYX_AI_HPP
