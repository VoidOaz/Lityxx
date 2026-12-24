#include "lityx_ai.hpp"
#include "lityx_knowledge_packs.hpp"

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#endif

namespace {

void configure_utf8_console() {
#if defined(_WIN32)
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
#endif
}

void print_usage() {
    std::cerr << "Lityx Native AI Engine v2.5 (Multi-GPU + AutoML)\n"
              << "Usage:\n"
              << "  lityx-ai train [--dataset <file.json|jsonl>] [--enable <pack1,pack2>] [--deep <pack1,pack2>] [--out <model.lai>] [--name <name>] [--size <auto|nano|micro|small|medium|large|xl>] [--epochs <N>] [--precision <f32|f16|q8>] [--system <text>]\n"
              << "  lityx-ai ask --model <model.lai> --prompt <text> [--max-tokens <N>] [--temp <f>]\n"
              << "  lityx-ai info --model <model.lai>\n"
              << "  lityx-ai hw\n"
              << "  lityx-ai packs\n"
              << "  lityx-ai runai <model.lai>\n"
              << "  lityx-ai worker --model <model.lai>\n";
}

void add_pack_list(lityx::ai::LityxNeuralEngine& engine, const std::string& csv, bool deep) {
    std::stringstream ss(csv);
    std::string item;
    while (std::getline(ss, item, ',')) {
        size_t b = 0;
        while (b < item.size() && std::isspace(static_cast<unsigned char>(item[b]))) ++b;
        size_t e = item.size();
        while (e > b && std::isspace(static_cast<unsigned char>(item[e - 1]))) --e;
        std::string tok = item.substr(b, e - b);
        if (tok.empty()) continue;
        if (!engine.enable_knowledge_pack(tok, deep)) {
            std::cerr << "[Lityx AI] Warning: Unknown knowledge pack '" << tok << "'.\n";
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    configure_utf8_console();

    if (argc < 2) {
        print_usage();
        return 1;
    }

    std::string cmd = argv[1];
    if (cmd == "hw" || cmd == "hardware") {
        auto hw = lityx::ai::LityxNeuralEngine::probe_hardware(".");
        std::cout << "Lityx Hardware & Multi-GPU Cluster Probe:\n"
                  << "  CPU         : " << hw.cpu_brand
                  << " (" << hw.cpu_physical_cores << " cores / " << hw.cpu_threads << " threads"
                  << ", " << hw.cpu_ghz << " GHz)\n"
                  << "  CPU Math    : " << hw.blas_backend
                  << " [AVX2=" << (hw.avx2_supported ? "yes" : "no")
                  << ", FMA=" << (hw.fma_supported ? "yes" : "no")
                  << ", NEON=" << (hw.neon_supported ? "yes" : "no") << "]\n"
                  << "  RAM         : " << hw.ram_free_mb << " MB free / " << hw.ram_total_mb << " MB total\n"
                  << "  Storage     : " << hw.storage_type << " (" << hw.storage_free_gb << " GB free)\n"
                  << "  GPU Drivers : CUDA=" << (hw.cuda_lib_detected ? "yes" : "no")
                  << ", ROCm/HIP=" << (hw.hip_lib_detected ? "yes" : "no")
                  << ", OpenCL=" << (hw.opencl_lib_detected ? "yes" : "no") << "\n"
                  << "  GPU Cluster : " << hw.gpu_count << " device(s)"
                  << ", Total VRAM=" << hw.total_gpu_vram_mb << " MB"
                  << ", Backend=" << hw.gpu_backend << "\n";
        for (const auto& g : hw.gpus) {
            std::cout << "    [GPU " << g.global_index << "] " << g.name
                      << " | backend=" << g.backend
                      << " | vendor=" << g.vendor
                      << " | CUs=" << g.compute_units
                      << " | VRAM=" << g.vram_free_mb << "/" << g.vram_total_mb << " MB"
                      << " | score=" << g.perf_score << "\n";
        }
        return 0;
    }

    if (cmd == "packs") {
        std::cout << "Lityx Built-in AI Knowledge Packs:\n";
        for (const auto& m : lityx::ai::list_knowledge_packs()) {
            std::cout << "  - std:" << m.name
                      << " (std=" << m.std_count << ", deep=" << (m.std_count + m.deep_count) << " pairs): "
                      << m.description << "\n";
        }
        std::cout << "  - std:aiall : Enables all built-in knowledge packs together\n";
        return 0;
    }

    if (cmd == "runai") {
        if (argc < 3) {
            std::cerr << "error: missing <model.lai>\nUsage: lityx-ai runai <model.lai>\n";
            return 1;
        }
        return lityx::ai::run_interactive_chat(argv[2]);
    }

    if (cmd == "worker") {
        std::string model_path;
        for (int i = 2; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg == "--model" && i + 1 < argc) model_path = argv[++i];
            else if (model_path.empty()) model_path = arg;
        }
        if (model_path.empty()) {
            std::cerr << "error: --model is required\n";
            return 1;
        }
        return lityx::ai::run_worker_loop(model_path);
    }

    if (cmd == "train") {
        std::string dataset;
        std::string out;
        std::string name = "lityx-model";
        std::string preset = "auto";
        std::string precision = "f32";
        std::string system_prompt;
        int64_t epochs = 0;
        std::vector<std::string> std_packs;
        std::vector<std::string> deep_packs;

        for (int i = 2; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg == "--dataset" && i + 1 < argc) dataset = argv[++i];
            else if (arg == "--out" && i + 1 < argc) out = argv[++i];
            else if (arg == "--name" && i + 1 < argc) name = argv[++i];
            else if (arg == "--size" && i + 1 < argc) preset = argv[++i];
            else if (arg == "--precision" && i + 1 < argc) precision = argv[++i];
            else if (arg == "--system" && i + 1 < argc) system_prompt = argv[++i];
            else if (arg == "--epochs" && i + 1 < argc) epochs = std::strtoll(argv[++i], nullptr, 10);
            else if (arg == "--enable" && i + 1 < argc) std_packs.push_back(argv[++i]);
            else if (arg == "--deep" && i + 1 < argc) deep_packs.push_back(argv[++i]);
        }

        if (dataset.empty() && std_packs.empty() && deep_packs.empty()) {
            std::cerr << "error: --dataset or --enable/--deep knowledge pack is required\n";
            return 1;
        }

        if (out.empty()) {
            if (!dataset.empty()) {
                std::filesystem::path dp(dataset);
                out = (dp.parent_path() / (dp.stem().string() + ".lai")).string();
                if (out.empty()) out = "model.lai";
            } else {
                out = "model.lai";
            }
        }

        lityx::ai::LityxNeuralEngine engine(name, preset);
        for (const auto& p : std_packs) add_pack_list(engine, p, false);
        for (const auto& p : deep_packs) add_pack_list(engine, p, true);
        if (epochs > 0) engine.set_epochs(epochs);
        if (!system_prompt.empty()) engine.set_system_prompt(system_prompt);
        std::string prec_low = precision;
        for (char& ch : prec_low) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        lityx::ai::ModelPrecision mprec = lityx::ai::ModelPrecision::F32;
        if (prec_low == "q8" || prec_low == "q8_0" || prec_low == "int8") {
            mprec = lityx::ai::ModelPrecision::Q8_0;
        } else if (prec_low == "f16") {
            mprec = lityx::ai::ModelPrecision::F16;
        } else if (prec_low != "f32" && !prec_low.empty()) {
            std::cerr << "[Lityx AI] Warning: Unknown precision '" << precision << "', defaulting to f32.\n";
        }
        engine.set_precision(mprec);
        return engine.train_on_dataset(dataset, out) ? 0 : 1;
    }

    if (cmd == "ask") {
        std::string model_path;
        std::string prompt;
        uint32_t max_tokens = 128;
        float temp = 0.20f;
        for (int i = 2; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg == "--model" && i + 1 < argc) model_path = argv[++i];
            else if (arg == "--prompt" && i + 1 < argc) prompt = argv[++i];
            else if (arg == "--max-tokens" && i + 1 < argc) max_tokens = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
            else if (arg == "--temp" && i + 1 < argc) temp = std::strtof(argv[++i], nullptr);
        }
        if (model_path.empty()) {
            std::cerr << "error: --model is required\n";
            return 1;
        }
        lityx::ai::LityxNeuralEngine engine("loaded", "auto");
        std::string load_err;
        if (!engine.load_lai(model_path, &load_err)) {
            std::cerr << "error: failed to load .lai model '" << model_path << "': " << load_err << "\n";
            return 1;
        }
        std::cout << engine.generate(prompt, max_tokens, temp, 16, 0.90f, 1.12f) << "\n";
        return 0;
    }

    if (cmd == "info") {
        std::string model_path;
        for (int i = 2; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg == "--model" && i + 1 < argc) model_path = argv[++i];
            else if (model_path.empty()) model_path = arg;
        }
        if (model_path.empty()) {
            std::cerr << "error: --model is required\n";
            return 1;
        }
        lityx::ai::LityxNeuralEngine engine("loaded", "auto");
        std::string load_err;
        if (!engine.load_lai(model_path, &load_err)) {
            std::cerr << "error: failed to load .lai model '" << model_path << "': " << load_err << "\n";
            return 1;
        }
        std::cout << engine.describe() << "\n";
        return 0;
    }

    print_usage();
    return 1;
}
