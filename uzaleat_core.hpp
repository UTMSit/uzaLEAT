#ifndef UZALEAT_CORE_HPP
#define UZALEAT_CORE_HPP

#include <string>
#include <vector>
#include <memory>
#include <queue>
#include <mutex>
#include <random>
#include <fstream>
#include <atomic>
#include <unordered_map>
#include <functional>
#include <cstdint>
#include "gutr_vm.hpp"
#include <dlfcn.h>

#ifdef UZALEAT_USE_VULKAN
#include "vulkan_backend.hpp"
#endif

namespace uzaleat {

struct ModelMetrics {
    uint64_t step = 0;
    float loss = 0.0f;
    float ppl = 0.0f;
    uint64_t fl_updates = 0;
    uint64_t gpu_calls = 0;
    uint64_t cpu_fallbacks = 0;
    char custom_info[256] = {0};
};

struct CoreConfig {
    std::string plugin_path;
    std::string model_so_path;
    std::string data_path;
    std::string tokenizer_path;
    std::string model_path;
    bool train_mode = false;
    bool chat_mode = false;
    bool diag_mode = false;
    int diag_every = 0;
    int diag_limit = 0;
    // Machine-readable chat protocol: no ANSI colors, no "> " prompt,
    // newline-delimited generations and a "<<READY>>" sentinel line.
    bool plain_mode = false;
    bool serve_mode = false;   // --serve: OpenAI-compatible HTTP API (see serve_bridge.cpp)
    int serve_port = 8080;

    size_t hidden_size = 768;
    size_t num_layers = 12;
    size_t context_size = 1024;
    size_t vocab_size = 50257;

    int epochs = 3;
    float learning_rate = 0.0001f;
    int batch_size = 8;
    int num_threads = 4;
    int shuffle_buffer = 10000;
    int sample_every = 50;
    int max_tokens_sample = 50;
    float temperature = 0.8f;
    float top_p = 0.9f;

    int tt_rank = 64;
    int proj_rank = 64;
    int update_interval = 10000;
    int num_experts = 6;
    int window_size = 4096;

    // Clean Wander / FLETTOHM v3.2 geometry. These flags are not hybrid
    // TT/MoE parameters and are passed to the plugin via model_set_config.
    size_t f3_key_dim = 1048576;
    size_t f3_dim = 384;
    int f3_window = 64;
    int f3_hashes = 2;
    int f3_route = 32;
    int f3_eos = 12257;
    float f3_eta = 0.35f;
    float f3_decay = 0.9999f;

    bool use_gpu = false;
    // --irtl: learn online while using the model (chat/serve observe path for
    // any plugin exporting model_observe), save periodically and on exit.
    bool irtl_mode = false;
    bool serve_opencode = false;  // --serve-opencode: OpenCode-ready serve defaults
    bool max_tokens_set = false;
    int irtl_save_every = 10;  // turns/requests between saves; 0 = exit only
    bool lr_set = false;
    bool observe_scale_set = false;
	bool silent_mode = false;
	float holdout_percentage = 0.0f;
	bool autosave = false;
	float observe_scale = 0.05f;
	std::string autosave_path;

	std::vector<std::pair<std::string, double>> set_params;
};

struct ModelSO {
    void* handle = nullptr;
    void (*init)(int,int,int,int,int,int,int,int);
    float (*train_step)(const int*,const int*,const int*,int,float,ModelMetrics*);
    void (*observe)(const int*,const int*,const int*,int,float, ModelMetrics*);
    int (*generate)(const int*,int,int*,int,float,float);
    int (*probe_logits)(const int*,int,float*,int);
    int (*probe_logits_prompt)(const int*,int,int,float*,int);
    void (*save)(const char*);
    void (*load)(const char*);
    size_t (*get_tokenizer_size)();
    void (*get_tokenizer_data)(char*, size_t);
    void (*load_holdout)(const char*);
    // Optional clean-architecture geometry hook. Host calls it before init.
    void (*set_config)(const char*, double);
};

class StreamingDataset {
public:
    StreamingDataset(const std::string& path, int shuffle_buffer);
    bool next(std::pair<std::string, std::string>& example);
    void reset();
    void set_keys(const std::string& in, const std::string& out) {
        current_input_key_ = in;
        current_output_key_ = out;
    }

    std::string current_input_key_;
    std::string current_output_key_;
private:
    std::vector<std::string> files_;
    size_t current_file_idx_ = 0;
    std::ifstream current_file_;
    bool in_array_ = false;
    int shuffle_buffer_;
    std::queue<std::pair<std::string, std::string>> shuffle_pool_;
    std::mt19937 rng_;
    std::mutex mutex_;

    bool is_parquet_ = false;
    std::vector<std::pair<std::string, std::string>> parquet_rows_;
    size_t parquet_row_idx_ = 0;

    std::string extract_next_json_object();
    size_t parse_offset_ = 0;

    bool open_next_file();
    bool detect_keys_for_current_file();
    std::pair<std::string, std::string> detect_keys_from_sample(const std::vector<std::string>& sample);
    std::string extract_value(const std::string& json, const std::string& key);
    bool fill_buffer();
    std::string line_buffer_;
};

class Tokenizer {
public:
    Tokenizer();
    void train(const std::vector<std::string>& texts, int num_merges);
    std::vector<int> encode(const std::string& text);
    std::string decode(const std::vector<int>& tokens);
    void save(const std::string& path) const;
    void load(const std::string& path);
    int vocab_size() const { return static_cast<int>(encoder_.size()); }

private:
    static constexpr size_t CACHE_LIMIT = 4096;

    std::unordered_map<std::string, int> encoder_;
    std::unordered_map<int, std::string> decoder_;
    std::vector<std::pair<std::string, std::string>> merges_;
    std::unordered_map<std::string, std::vector<std::string>> cache_;
    std::unordered_map<uint64_t, int> merge_target_;

    void rebuild_merge_target();
    std::vector<std::string> bpe(const std::string& token);
    std::vector<std::string> get_pairs(const std::vector<std::string>& word) const;
};

class UzaLEATCore {
public:
    UzaLEATCore(const CoreConfig& config);
    ~UzaLEATCore();
    int run();

private:
    CoreConfig config_;
    Tokenizer tokenizer_;
    GUTRProgram program_;
    ModelSO model_so_;

#ifdef UZALEAT_USE_VULKAN
    std::unique_ptr<uzagpt::VulkanBackend> vulkan_;
#endif

    static std::atomic<bool> interrupted_;
    static void signal_handler(int);
    bool failed_ = false;

    bool load_model_so(const std::string& path);
    bool load_plugin();
    bool prepare_tokenizer();
    void apply_so_config();
    void train();
    void chat();
    void diagnose();
    int serve();
};

}

#endif
