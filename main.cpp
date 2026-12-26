#include <iostream>
#include <csignal>
#include <getopt.h>
#include "uzaleat_core.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

void print_usage(const char* prog) {
    std::cout << "Usage: " << prog << " [options]\n"
              << "Options:\n"
              << "  --plugin FILE           .gutr plugin file\n"
              << "  --model-so FILE         .so model file (alternative to --plugin)\n"
              << "  --train                 Training mode\n"
              << "  --chat                  Chat mode\n"
              << "  --diag                  Forward-only diagnostic (NLL/PPL/top-k; no learning)\n"
              << "  --diag-every N          Forward NLL/top-k on a few targets every N steps\n"
              << "  --diag-limit N          Max records for --diag (default 0=all)\n"
              << "  --serve                 OpenAI-compatible HTTP API on --port (default 8080)\n"
              << "  --plain                 Machine-readable chat (no ANSI/prompt; <<READY>> sentinel)\n"
              << "  --data PATH             Training data path\n"
              << "  --tokenizer FILE        Tokenizer file\n"
              << "  --model FILE            Model file (output/input GGUF)\n"
              << "  --hidden N              Hidden size (default 768)\n"
              << "  --layers N              Number of layers (default 12)\n"
              << "  --context N             Context size (minimum 150000; below this is raised)\n"
              << "  --epochs N              Epochs (default 3)\n"
              << "  --lr F                  Learning rate (default 0.0001)\n"
              << "  --batch N               Batch size (default 8)\n"
              << "  --threads N             CPU threads (default 4)\n"
              << "  --gpu                   Enable Vulkan GPU acceleration\n"
              << "  --sample-every N        Sample during training every N steps (default 50)\n"
              << "  --temperature F         Sampling temperature (default 0.8)\n"
              << "  --top-p F               Top-p sampling (default 0.9)\n"
              << "  --max-tokens N          Max tokens to generate (default 50)\n"
              << "  --shuffle-buffer N      Shuffle buffer size (default 10000)\n"
              << "  --tt-rank N             TT rank (default 64)\n"
              << "  --proj-rank N           Random projection rank (default 64)\n"
              << "  --update-interval N     Tokens between recurrent state updates (default 10000)\n"
              << "  --num-experts N         Number of MoE experts (default 6)\n"
              << "  --window-size N         Local window size (default 4096)\n"
              << "  --f3-key-dim N          FLETTOHM v3.4 memory rows (default 1048576)\n"
              << "  --f3-dim N              FLETTOHM v3.4 value dimension (default 384)\n"
              << "  --f3-window N           FLETTOHM v3.4 context window (default 64)\n"
              << "  --f3-hashes N           Fixed hashes per token (default 2)\n"
              << "  --f3-route N            Routed key width (default 32)\n"
              << "  --f3-eos N              Content EOS id (default 12257)\n"
              << "  --f3-eta F              Hebbian store strength (default 0.35)\n"
              << "  --f3-decay F            Row decay after store (default 0.9999)\n"

               << "  --silent                Minimal output (epoch, loss, samples only)\n"
              << "  --autosave              Save model after each chat turn\n"
              << "  --autosave-path PATH    Autosave target (default: --model or autosave.uleat)\n"
              << "  --observe-scale F       Online learning rate scale in chat (default 0.05)\n"
              << "  --irtl                  Real-time learning while using the model (chat/serve):\n"
              << "                            observe after each turn/request, save every\n"
              << "                            --irtl-save-every turns and on exit\n"
              << "  --irtl-save-every N     Turns/requests between --irtl saves (default 10)\n"
              << "  --serve-opencode        Serve for OpenCode (implies --serve): model id from\n"
              << "                            --model filename, output capped at --max-tokens\n"
              << "                            (default 512), prints paste-ready provider config\n"
              << "  --help                  Show this help\n";
    exit(0);
}

int main(int argc, char* argv[]) {

    std::set_terminate([](){
            std::cerr << "\n\033[31m[uzaLEAT FATAL] Unhandled exception (likely Vulkan OOM). Check VRAM!\033[0m\n";
            std::exit(1);
        });

    uzaleat::CoreConfig config;

    static struct option long_opts[] = {
        {"plugin",         required_argument, 0, 0},
        {"model-so",       required_argument, 0, 0},
        {"train",          no_argument,       0, 0},
        {"chat",           no_argument,       0, 0},
        {"diag",           no_argument,       0, 0},
        {"serve",          no_argument,       0, 0},
        {"port",           required_argument, 0, 0},
        {"diag-every",     required_argument, 0, 0},
        {"diag-limit",     required_argument, 0, 0},
        {"plain",          no_argument,       0, 0},
        {"data",           required_argument, 0, 0},
        {"tokenizer",      required_argument, 0, 0},
        {"model",          required_argument, 0, 0},
        {"hidden",         required_argument, 0, 0},
        {"layers",         required_argument, 0, 0},
        {"context",        required_argument, 0, 0},
        {"epochs",         required_argument, 0, 0},
        {"lr",             required_argument, 0, 0},
        {"batch",          required_argument, 0, 0},
        {"threads",        required_argument, 0, 0},
        {"gpu",            no_argument,       0, 0},
        {"sample-every",   required_argument, 0, 0},
        {"temperature",    required_argument, 0, 0},
        {"top-p",          required_argument, 0, 0},
        {"max-tokens",     required_argument, 0, 0},
        {"shuffle-buffer", required_argument, 0, 0},
        {"tt-rank",        required_argument, 0, 0},
        {"proj-rank",      required_argument, 0, 0},
        {"update-interval",required_argument, 0, 0},
        {"num-experts",    required_argument, 0, 0},
        {"window-size",    required_argument, 0, 0},
        {"f3-key-dim",     required_argument, 0, 0},
        {"f3-dim",         required_argument, 0, 0},
        {"f3-window",      required_argument, 0, 0},
        {"f3-hashes",      required_argument, 0, 0},
        {"f3-route",       required_argument, 0, 0},
        {"f3-eos",         required_argument, 0, 0},
        {"f3-eta",         required_argument, 0, 0},
        {"f3-decay",       required_argument, 0, 0},
        {"holdout-p",      required_argument, 0, 0},
        {"autosave",       no_argument,       0, 0},
        {"autosave-path",  required_argument, 0, 0},
        {"observe-scale",  required_argument, 0, 0},
        {"irtl",           no_argument,       0, 0},
        {"irtl-save-every",required_argument, 0, 0},
        {"serve-opencode", no_argument,       0, 0},
        {"silent",         no_argument,       0, 0},
        {"help",           no_argument,       0, 'h'},
        {0,0,0,0}
    };

    int c, option_index = 0;
    while ((c = getopt_long(argc, argv, "h", long_opts, &option_index)) != -1) {
        if (c == 'h') print_usage(argv[0]);
        if (c != 0) continue;

        const std::string opt = long_opts[option_index].name;
        if (opt == "plugin")         config.plugin_path = optarg;
        else if (opt == "model-so")  config.model_so_path = optarg;
        else if (opt == "train")     config.train_mode = true;
        else if (opt == "chat")      config.chat_mode = true;
        else if (opt == "diag")      config.diag_mode = true;
        else if (opt == "serve")     config.serve_mode = true;
        else if (opt == "port")      config.serve_port = std::stoi(optarg);
        else if (opt == "diag-every")config.diag_every = std::stoi(optarg);
        else if (opt == "diag-limit")config.diag_limit = std::stoi(optarg);
        else if (opt == "plain")     config.plain_mode = true;
        else if (opt == "data")      config.data_path = optarg;
        else if (opt == "tokenizer") config.tokenizer_path = optarg;
        else if (opt == "model")     config.model_path = optarg;
        else if (opt == "hidden")    config.hidden_size = std::stoul(optarg);
        else if (opt == "layers")    config.num_layers = std::stoul(optarg);
        else if (opt == "context")   config.context_size = std::stoul(optarg);
        else if (opt == "epochs")    config.epochs = std::stoi(optarg);
        else if (opt == "lr")        { config.learning_rate = std::stof(optarg); config.lr_set = true; }
        else if (opt == "batch")     config.batch_size = std::stoi(optarg);
        else if (opt == "threads")   config.num_threads = std::stoi(optarg);
        else if (opt == "gpu")       config.use_gpu = true;
        else if (opt == "sample-every")   config.sample_every = std::stoi(optarg);
        else if (opt == "temperature")    config.temperature = std::stof(optarg);
        else if (opt == "top-p")          config.top_p = std::stof(optarg);
        else if (opt == "max-tokens")     { config.max_tokens_sample = std::stoi(optarg); config.max_tokens_set = true; }
        else if (opt == "shuffle-buffer") config.shuffle_buffer = std::stoi(optarg);
        else if (opt == "tt-rank")        config.tt_rank = std::stoi(optarg);
        else if (opt == "proj-rank")      config.proj_rank = std::stoi(optarg);
        else if (opt == "update-interval")config.update_interval = std::stoi(optarg);
        else if (opt == "num-experts")    config.num_experts = std::stoi(optarg);
        else if (opt == "window-size")    config.window_size = std::stoi(optarg);
        else if (opt == "f3-key-dim")     config.f3_key_dim = std::stoul(optarg);
        else if (opt == "f3-dim")         config.f3_dim = std::stoul(optarg);
        else if (opt == "f3-window")      config.f3_window = std::stoi(optarg);
        else if (opt == "f3-hashes")      config.f3_hashes = std::stoi(optarg);
        else if (opt == "f3-route")       config.f3_route = std::stoi(optarg);
        else if (opt == "f3-eos")         config.f3_eos = std::stoi(optarg);
        else if (opt == "f3-eta")         config.f3_eta = std::stof(optarg);
        else if (opt == "f3-decay")       config.f3_decay = std::stof(optarg);
        else if (opt == "holdout-p")      config.holdout_percentage = std::stof(optarg);
        else if (opt == "autosave")       config.autosave = true;
        else if (opt == "autosave-path")  config.autosave_path = optarg;
        else if (opt == "observe-scale")  { config.observe_scale = std::stof(optarg); config.observe_scale_set = true; }
        else if (opt == "irtl")           config.irtl_mode = true;
        else if (opt == "irtl-save-every")config.irtl_save_every = std::stoi(optarg);
        else if (opt == "serve-opencode")   { config.serve_mode = true; config.serve_opencode = true; }
        else if (opt == "silent")         config.silent_mode = true;
    }

    // Long-context is a hard floor for every mode. Checkpoint metadata cannot
    // lower it later; the model plugin enforces the same floor after model_load.
    const size_t min_context = 150000;
    if (config.context_size < min_context) {
        std::cerr << "[uzaLEAT] --context " << config.context_size
                  << " is below the long-context floor; using " << min_context << "\n";
        config.context_size = min_context;
    }

    if (!config.train_mode && !config.chat_mode && !config.diag_mode && !config.serve_mode) {
        std::cerr << "Error: specify --train, --chat, --diag or --serve\n";
        print_usage(argv[0]);
    }
    if (config.diag_every < 0 || config.diag_limit < 0) {
        std::cerr << "Error: --diag-every and --diag-limit must be >= 0\n";
        return 2;
    }
    if (config.plugin_path.empty() && config.model_so_path.empty()) {
        std::cerr << "Error: need --plugin or --model-so\n";
        print_usage(argv[0]);
    }

#ifdef _OPENMP
    omp_set_num_threads(config.num_threads);
#endif

    uzaleat::UzaLEATCore core(config);
    return core.run();
}
