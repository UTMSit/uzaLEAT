#include "uzaleat_core.hpp"
#include "gutr_parser.hpp"
#include <iostream>
#include <sstream>
#include <iomanip>
#include <cstring>
#include <cstdlib>
#include <algorithm>
#include <cctype>
#include <climits>
#include <chrono>
#include <filesystem>
#include <csignal>
#include <cmath>
#include <unordered_set>
#include <cstdint>
#include <atomic>
#include <limits>
#include <streambuf>
#include <cstdio>
#include <fcntl.h>
#include <unistd.h>
#ifdef UZALEAT_USE_VULKAN
#include "vulkan_backend.hpp"
#endif

namespace uzaleat {

extern std::atomic<uint64_t> g_gutr_gpu_ops;
extern std::atomic<uint64_t> g_gutr_cpu_ops;

#define COLOR_RESET   "\033[0m"
#define COLOR_BOLD    "\033[1m"
#define COLOR_RED     "\033[31m"
#define COLOR_GREEN   "\033[32m"
#define COLOR_YELLOW  "\033[33m"
#define COLOR_BLUE    "\033[34m"
#define COLOR_MAGENTA "\033[35m"
#define COLOR_CYAN    "\033[36m"
#define COLOR_WHITE   "\033[37m"

std::atomic<bool> UzaLEATCore::interrupted_{false};

namespace fs = std::filesystem;

namespace {

struct ForwardDiag {
    double nll_sum = 0.0;
    double rank_sum = 0.0;
    double reciprocal_rank_sum = 0.0;
    double best_score_sum = 0.0;
    double target_score_sum = 0.0;
    double square_sum = 0.0;
    double min_logit = 0.0;
    double max_logit = 0.0;
    long long nan_count = 0;
    long long inf_count = 0;
    long long n = 0;
    long long top1 = 0;
    long long top5 = 0;
    long long top10 = 0;
};

void accumulate_forward_diag(const float* logits, int vocab, int target,
                             int eos, ForwardDiag& d) {
    if (!logits || vocab <= 0 || target < 0 || target >= vocab) return;
    if (target == eos) return;  // control token, masked by the model at readout
    float mx = logits[0];
    for (int i = 1; i < vocab; ++i) mx = std::max(mx, logits[i]);
    double denom = 0.0;
    double squares = 0.0;
    for (int i = 0; i < vocab; ++i) {
        if (i == eos) continue;
        const double x = double(logits[i]);
        if (d.n == 0 || x < d.min_logit) d.min_logit = x;
        if (d.n == 0 || x > d.max_logit) d.max_logit = x;
        if (std::isnan(x)) ++d.nan_count;
        else if (std::isinf(x)) ++d.inf_count;
        denom += std::exp(x - mx);
        squares += x * x;
    }
    double nll = double(mx - logits[target]) + std::log(denom);
    if (std::isfinite(nll)) d.nll_sum += nll;

    int best = 0;
    for (int i = 1; i < vocab; ++i) {
        if (i == eos) continue;
        if (logits[i] > logits[best]) best = i;
    }
    d.top1 += (best == target);

    int rank = 1;
    for (int i = 0; i < vocab; ++i) {
        if (i == eos) continue;
        if (i == target) break;
        if (logits[i] > logits[target]) ++rank;
    }
    d.top5 += (rank <= 5);
    d.top10 += (rank <= 10);
    d.rank_sum += rank;
    d.reciprocal_rank_sum += 1.0 / double(rank);
    d.best_score_sum += logits[best];
    d.target_score_sum += logits[target];
    d.square_sum += squares / double(vocab);
    ++d.n;
}

// Pick a few masked target positions spread through the supervised span.
// This is diagnostic sampling only; the learning rule never sees these logits.
static std::vector<int> forward_probe_positions(const std::vector<int>& mask,
                                                int max_probes) {
    std::vector<int> masked;
    for (size_t i = 0; i < mask.size(); ++i) {
        if (mask[i] != 0) masked.push_back(static_cast<int>(i));
    }
    if (masked.empty() || max_probes <= 0) return {};

    const int count = std::min<int>(max_probes, static_cast<int>(masked.size()));
    std::vector<int> out;
    out.reserve(count);
    for (int k = 0; k < count; ++k) {
        size_t idx = (masked.size() - 1) * static_cast<size_t>(k) /
                     static_cast<size_t>(count > 1 ? count - 1 : 1);
        out.push_back(masked[idx]);
    }
    return out;
}

void print_forward_diag(const ForwardDiag& d, const char* prefix) {
    if (d.n <= 0) return;
    const double n = double(d.n);
    std::cout << prefix
              << " probes=" << d.n
              << " top1=" << std::fixed << std::setprecision(4)
              << (double(d.top1) / n)
              << " top5=" << (double(d.top5) / n)
              << " top10=" << (double(d.top10) / n)
              << " mrr=" << (d.reciprocal_rank_sum / n)
              << " mean_rank=" << std::setprecision(1) << (d.rank_sum / n)
              << std::setprecision(4)
              << " target=" << (d.target_score_sum / n)
              << " best=" << (d.best_score_sum / n)
              << " margin=" << ((d.best_score_sum - d.target_score_sum) / n)
              << " rms=" << std::setprecision(3) << std::sqrt(d.square_sum / n)
              << " raw_nll=" << std::setprecision(2) << (d.nll_sum / n)
              << " nan=" << d.nan_count << " inf=" << d.inf_count
              << " (forward only; no learning)\n" << std::flush;
}

}  // namespace

StreamingDataset::StreamingDataset(const std::string& path, int shuffle_buffer)
    : shuffle_buffer_(shuffle_buffer), rng_(std::random_device{}()) {
    if (fs::is_directory(path)) {
        for (const auto& entry : fs::recursive_directory_iterator(path)) {
            if (entry.is_regular_file()) files_.push_back(entry.path().string());
        }
    } else {
        files_.push_back(path);
    }

    if (files_.empty()) {
        std::cerr << COLOR_RED << "No files found in " << path << COLOR_RESET << std::endl;
        exit(1);
    }

    current_file_idx_ = 0;
    open_next_file();
}

bool StreamingDataset::open_next_file() {
    if (current_file_.is_open()) current_file_.close();

    parquet_rows_.clear();
    parquet_row_idx_ = 0;
    is_parquet_ = false;
    line_buffer_.clear();
    parse_offset_ = 0;

    while (current_file_idx_ < files_.size()) {
        std::string filepath = files_[current_file_idx_];

        if (filepath.size() >= 8 && filepath.substr(filepath.size() - 8) == ".parquet") {
            std::cout << COLOR_CYAN << "[Core] " << COLOR_RESET << "Streaming Parquet via external tool: " << filepath << "\n";

            std::string cmd = "duckdb -c \"SELECT to_json(t) FROM read_parquet('" + filepath + "') t\" 2>&1";
            FILE* pipe = popen(cmd.c_str(), "r");

            if (!pipe) {
                std::cout << COLOR_YELLOW << "[Core] duckdb not found, falling back to python3...\n" << COLOR_RESET;

                cmd = "python3 -c \"import pandas as pd; import sys; df=pd.read_parquet(sys.argv[1]); df.to_json(sys.stdout, orient='records', lines=True, force_ascii=False)\" \"" + filepath + "\" 2>&1";
                pipe = popen(cmd.c_str(), "r");
            }

            if (!pipe) {
                std::cerr << COLOR_RED << "Failed to read Parquet. Install 'duckdb' or 'python3+pandas'.\n" << COLOR_RESET;
                ++current_file_idx_;
                continue;
            }

            char* line = nullptr;
            size_t len = 0;
            ssize_t read;
            bool got_error = false;

            while ((read = getline(&line, &len, pipe)) != -1) {
                if (read > 0 && line[read - 1] == '\n') line[read - 1] = '\0';

                std::string str_line(line);

                if (str_line.find("Error") != std::string::npos || str_line.find("Traceback") != std::string::npos) {
                    std::cerr << COLOR_RED << "[Parquet Tool] " << str_line << "\n" << COLOR_RESET;
                    got_error = true;
                    break;
                }

                if (!str_line.empty() && str_line.front() == '{') {
                    parquet_rows_.push_back({str_line, ""});
                }
            }

            if (line) free(line);

            int status = pclose(pipe);

            if (got_error || status != 0) {
                parquet_rows_.clear();
                ++current_file_idx_;
                continue;
            }

            std::cout << COLOR_GREEN << "[Core] " << COLOR_RESET << "Parquet loaded " << parquet_rows_.size() << " rows.\n";

            is_parquet_ = true;
            ++current_file_idx_;
            return true;
        }

        current_file_.open(filepath);

        if (current_file_.is_open()) {
            if (detect_keys_for_current_file()) {
                ++current_file_idx_;
                return true;
            } else {
                std::cerr << COLOR_YELLOW << "Warning: Could not detect keys in " << files_[current_file_idx_ - 1] << ", skipping.\n" << COLOR_RESET;
                current_file_.close();
            }
        }

        ++current_file_idx_;
    }

    return false;
}

std::string StreamingDataset::extract_next_json_object() {
    while (true) {
        if (parse_offset_ >= line_buffer_.size()) {
            std::string new_line;

            if (!std::getline(current_file_, new_line)) {
                line_buffer_.clear();
                parse_offset_ = 0;
                return "";
            }

            line_buffer_ = new_line;
            parse_offset_ = 0;
        }

        size_t start = line_buffer_.find('{', parse_offset_);

        if (start == std::string::npos) {
            line_buffer_.clear();
            parse_offset_ = 0;
            continue;
        }

        int depth = 1;
        size_t pos = start + 1;
        bool in_string = false;
        char prev_char = '\0';

        while (pos < line_buffer_.size() && depth > 0) {
            char c = line_buffer_[pos];

            if (c == '"' && prev_char != '\\') in_string = !in_string;

            if (!in_string) {
                if (c == '{') depth++;
                else if (c == '}') depth--;
            }

            prev_char = c;
            pos++;
        }

        if (depth == 0) {
            std::string obj = line_buffer_.substr(start, pos - start);
            parse_offset_ = pos;
            return obj;
        } else {
            std::string new_line;

            if (std::getline(current_file_, new_line)) {
                line_buffer_ += "\n" + new_line;
            } else {
                line_buffer_.clear();
                parse_offset_ = 0;
                return "";
            }
        }
    }
}

bool StreamingDataset::detect_keys_for_current_file() {
    if (!current_input_key_.empty() && !current_output_key_.empty()) return true;

    std::vector<std::string> sample;
    std::streampos start_pos = current_file_.tellg();

    line_buffer_.clear();
    parse_offset_ = 0;

    for (int i = 0; i < 10; ++i) {
        std::string obj = extract_next_json_object();
        if (obj.empty()) break;
        sample.push_back(obj);
    }

    current_file_.clear();
    current_file_.seekg(start_pos);
    line_buffer_.clear();
    parse_offset_ = 0;

    if (sample.empty()) return false;

    std::tie(current_input_key_, current_output_key_) = detect_keys_from_sample(sample);

    return !current_input_key_.empty() && !current_output_key_.empty();
}

std::pair<std::string, std::string> StreamingDataset::detect_keys_from_sample(const std::vector<std::string>& sample) {
    static const std::vector<std::string> input_candidates = {
        "input", "prompt", "question", "instruction", "text", "content",
        "message", "query", "context", "src", "source", "user", "human"
    };

    static const std::vector<std::string> output_candidates = {
        "output", "completion", "answer", "response", "summary", "target",
        "label", "reply", "tgt", "assistant", "bot", "model"
    };

    std::unordered_map<std::string, int> input_counts, output_counts;

    for (const auto& line : sample) {
        std::string lower = line;
        std::transform(lower.begin(), lower.end(), lower.begin(), ::tolower);

        for (const auto& key : input_candidates) {
            if (lower.find("\"" + key + "\"") != std::string::npos) input_counts[key]++;
        }

        for (const auto& key : output_candidates) {
            if (lower.find("\"" + key + "\"") != std::string::npos) output_counts[key]++;
        }
    }

    std::string best_input, best_output;
    int max_in = 0, max_out = 0;

    for (const auto& p : input_counts) if (p.second > max_in) { max_in = p.second; best_input = p.first; }
    for (const auto& p : output_counts) if (p.second > max_out) { max_out = p.second; best_output = p.first; }

    return {best_input, best_output};
}

std::string StreamingDataset::extract_value(const std::string& json, const std::string& key) {
    std::string search = "\"" + key + "\"";
    size_t pos = json.find(search);

    if (pos == std::string::npos) return "";

    pos += search.size();

    while (pos < json.size() && json[pos] != ':') ++pos;

    if (pos >= json.size()) return "";

    ++pos;

    while (pos < json.size() && std::isspace(json[pos])) ++pos;

    if (pos >= json.size()) return "";

   	if (json[pos] == '"') {
		size_t start = ++pos;
		while (pos < json.size()) {
			if (json[pos] == '"' && json[pos - 1] != '\\') break;
			++pos;
		}
		std::string raw = json.substr(start, pos - start);
		std::string out;
		out.reserve(raw.size());
		for (size_t i = 0; i < raw.size(); ++i) {
			if (raw[i] == '\\' && i + 1 < raw.size()) {
				char nx = raw[i + 1];
				if (nx == 'n') { out += '\n'; ++i; }
				else if (nx == 't') { out += '\t'; ++i; }
				else if (nx == 'r') { out += '\r'; ++i; }
				else if (nx == '\\') { out += '\\'; ++i; }
				else if (nx == '"') { out += '"'; ++i; }
				else out += raw[i];
			} else {
				out += raw[i];
			}
		}
		return out;
	} else if (json[pos] == '[' || json[pos] == '{') {
        size_t start = pos;
        int depth = 1;
        char open = json[pos];
        char close = (open == '{') ? '}' : ']';

        ++pos;

        while (pos < json.size() && depth > 0) {
            if (json[pos] == open) ++depth;
            else if (json[pos] == close) --depth;
            ++pos;
        }

        return json.substr(start, pos - start);
    } else {
        size_t start = pos;

        while (pos < json.size() && !std::isspace(json[pos]) && json[pos] != ',' && json[pos] != '}') ++pos;

        return json.substr(start, pos - start);
    }
}

bool StreamingDataset::next(std::pair<std::string, std::string>& example) {
    std::lock_guard<std::mutex> lock(mutex_);

    while (true) {
        if (is_parquet_) {
            if (parquet_row_idx_ < parquet_rows_.size()) {
                example = parquet_rows_[parquet_row_idx_++];
                return true;
            } else {
                if (!open_next_file()) return false;
                continue;
            }
        }

        if (shuffle_buffer_ > 0 && !shuffle_pool_.empty()) {
            example = shuffle_pool_.front();
            shuffle_pool_.pop();

            while (shuffle_pool_.size() < static_cast<size_t>(shuffle_buffer_) && fill_buffer()) {}

            return true;
        }

        if (!current_file_.is_open() && !open_next_file()) return false;

        std::string obj = extract_next_json_object();

        while (!obj.empty()) {
            std::string in = extract_value(obj, current_input_key_);
            std::string out = extract_value(obj, current_output_key_);

            if (in.empty()) {
                in = extract_value(obj, "instruction");

                std::string inp = extract_value(obj, "input");

                if (!inp.empty()) {
                    if (!in.empty()) in += " " + inp;
                    else in = inp;
                }
            }

            if (!in.empty() && !out.empty()) {
                example = {in, out};
                return true;
            }

            obj = extract_next_json_object();
        }

        if (!open_next_file()) return false;
    }
}

bool StreamingDataset::fill_buffer() {
    if (!current_file_.is_open() && !open_next_file()) return false;

    while (shuffle_pool_.size() < static_cast<size_t>(shuffle_buffer_)) {
        std::string obj = extract_next_json_object();

        if (obj.empty()) {
            if (!open_next_file()) break;
            continue;
        }

        std::string in = extract_value(obj, current_input_key_);
        std::string out = extract_value(obj, current_output_key_);

        if (in.empty()) {
            in = extract_value(obj, "instruction");

            std::string inp = extract_value(obj, "input");

            if (!inp.empty()) {
                if (!in.empty()) in += " " + inp;
                else in = inp;
            }
        }

        if (!in.empty() && !out.empty()) {
            shuffle_pool_.push({in, out});
        }
    }

    return !shuffle_pool_.empty();
}

void StreamingDataset::reset() {
    std::lock_guard<std::mutex> lock(mutex_);

    current_file_idx_ = 0;
    open_next_file();

    while (!shuffle_pool_.empty()) shuffle_pool_.pop();

    while (shuffle_pool_.size() < static_cast<size_t>(shuffle_buffer_) && fill_buffer()) {}
}

Tokenizer::Tokenizer() {}

std::vector<std::string> Tokenizer::get_pairs(const std::vector<std::string>& word) const {
    std::vector<std::string> pairs;

    for (size_t i = 0; i + 1 < word.size(); ++i) pairs.push_back(word[i] + "|" + word[i + 1]);

    return pairs;
}

std::vector<std::string> Tokenizer::bpe(const std::string& token) {
    auto it = cache_.find(token);
    if (it != cache_.end()) return it->second;

    std::vector<int> ids = encode(token);
    std::vector<std::string> word;
    word.reserve(ids.size());

    for (int id : ids) {
        auto d = decoder_.find(id);
        if (d != decoder_.end()) word.push_back(d->second);
    }

    if (cache_.size() >= CACHE_LIMIT) cache_.clear();
    cache_.emplace(token, word);
    return word;
}

void Tokenizer::train(const std::vector<std::string>& texts, int num_merges) {
    if (num_merges <= 0) return;

    std::unordered_map<std::string, int> word_freq;
    word_freq.reserve(65536);

    // Whitespace-attached BPE (GPT-2 style): horizontal whitespace is kept as
    // a prefix of the following word so indentation spaces can be merged into
    // useful tokens. Emitting every space as its own symbol made a single
    // space 35% of all supervised targets in code-heavy corpora, which drove
    // generation into an all-spaces attractor.
    for (const auto& text : texts) {
        std::string current_word;
        std::string pending_ws;
        bool in_word = false;
        for (size_t i = 0; i < text.size();) {
            unsigned char c = static_cast<unsigned char>(text[i]);
            size_t len = 1;
            if ((c & 0xE0) == 0xC0) len = 2;
            else if ((c & 0xF0) == 0xE0) len = 3;
            else if ((c & 0xF8) == 0xF0) len = 4;

            bool is_word_char = (len > 1) || std::isalnum(c) || c == '_';
            size_t take = std::min(len, text.size() - i);

            if (is_word_char) {
                if (!in_word) {
                    if (!current_word.empty()) {
                        word_freq[current_word]++;
                        current_word.clear();
                    }
                    current_word = pending_ws;
                    pending_ws.clear();
                    in_word = true;
                }
                current_word.append(text, i, take);
            } else if (c == ' ' || c == '\t') {
                if (in_word) {
                    word_freq[current_word]++;
                    current_word.clear();
                    in_word = false;
                }
                pending_ws.append(text, i, take);
            } else {
                if (in_word) {
                    word_freq[current_word]++;
                    current_word.clear();
                    in_word = false;
                }
                for (char w : pending_ws) word_freq[std::string(1, w)]++;
                pending_ws.clear();
                word_freq[std::string(1, static_cast<char>(c))]++;
            }
            i += len;
        }
        if (!current_word.empty()) word_freq[current_word]++;
        else {
            for (char w : pending_ws) word_freq[std::string(1, w)]++;
        }
    }

    std::vector<std::pair<std::string, int>> ordered(word_freq.begin(), word_freq.end());
    std::sort(ordered.begin(), ordered.end(),
              [](const std::pair<std::string, int>& a, const std::pair<std::string, int>& b) {
                  return a.first < b.first;
              });
    word_freq.clear();

    std::unordered_map<std::string, uint32_t> sym_id;
    std::vector<std::string> sym_str;
    sym_id.reserve(8192);
    sym_str.reserve(8192);

    auto intern = [&](const std::string& s) -> uint32_t {
        auto it = sym_id.find(s);
        if (it != sym_id.end()) return it->second;
        uint32_t id = static_cast<uint32_t>(sym_str.size());
        sym_id.emplace(s, id);
        sym_str.push_back(s);
        return id;
    };

    for (int i = 0; i < 256; ++i) intern(std::string(1, static_cast<char>(i)));

    std::vector<std::vector<uint32_t>> words;
    std::vector<int64_t> freq;
    words.reserve(ordered.size());
    freq.reserve(ordered.size());

    for (const auto& wf : ordered) {
        std::vector<uint32_t> syms;
        syms.reserve(wf.first.size());
        for (unsigned char ch : wf.first) syms.push_back(static_cast<uint32_t>(ch));
        words.push_back(std::move(syms));
        freq.push_back(static_cast<int64_t>(wf.second));
    }
    ordered.clear();

    auto make_key = [](uint32_t a, uint32_t b) -> uint64_t {
        return (static_cast<uint64_t>(a) << 32) | static_cast<uint64_t>(b);
    };

    std::unordered_map<uint64_t, int64_t> cnt;
    std::unordered_map<uint64_t, std::vector<uint32_t>> occ;
    cnt.reserve(65536);
    occ.reserve(65536);

    for (size_t wi = 0; wi < words.size(); ++wi) {
        const auto& syms = words[wi];
        for (size_t i = 0; i + 1 < syms.size(); ++i) {
            uint64_t k = make_key(syms[i], syms[i + 1]);
            cnt[k] += freq[wi];
            occ[k].push_back(static_cast<uint32_t>(wi));
        }
    }

    struct HeapNode {
        int64_t neg;
        uint32_t a;
        uint32_t b;
    };

    auto cmp = [&sym_str](const HeapNode& x, const HeapNode& y) {
        if (x.neg != y.neg) return x.neg > y.neg;
        const std::string& xa = sym_str[x.a];
        const std::string& ya = sym_str[y.a];
        if (xa != ya) return xa > ya;
        return sym_str[x.b] > sym_str[y.b];
    };

    std::vector<HeapNode> heap;
    heap.reserve(65536);

    auto push_key = [&](uint64_t k) {
        auto it = cnt.find(k);
        if (it == cnt.end() || it->second <= 0) return;
        heap.push_back(HeapNode{-it->second, static_cast<uint32_t>(k >> 32),
                                static_cast<uint32_t>(k & 0xFFFFFFFFULL)});
        std::push_heap(heap.begin(), heap.end(), cmp);
    };

    for (const auto& kv : cnt) push_key(kv.first);

    auto compact = [&]() {
        if (heap.size() <= cnt.size() * 8 + 1024) return;
        heap.clear();
        for (const auto& kv : cnt) {
            if (kv.second <= 0) continue;
            heap.push_back(HeapNode{-kv.second, static_cast<uint32_t>(kv.first >> 32),
                                    static_cast<uint32_t>(kv.first & 0xFFFFFFFFULL)});
        }
        std::make_heap(heap.begin(), heap.end(), cmp);
    };

    std::cout << COLOR_CYAN << "[Core] " << COLOR_RESET << "Training BPE tokenizer with " << num_merges
              << " merges on " << words.size() << " unique words...\n";

    merges_.clear();
    merges_.reserve(static_cast<size_t>(num_merges));

    std::vector<uint32_t> mark(words.size(), UINT32_MAX);
    std::vector<uint32_t> touched;
    std::vector<uint32_t> rebuilt_word;
    touched.reserve(4096);
    rebuilt_word.reserve(256);
    uint32_t iter = 0;

    while (static_cast<int>(merges_.size()) < num_merges) {
        compact();

        uint64_t best = 0;
        bool found = false;
        while (!heap.empty()) {
            std::pop_heap(heap.begin(), heap.end(), cmp);
            HeapNode node = heap.back();
            heap.pop_back();
            uint64_t k = make_key(node.a, node.b);
            auto it = cnt.find(k);
            if (it == cnt.end() || it->second <= 0 || it->second != -node.neg) continue;
            best = k;
            found = true;
            break;
        }
        if (!found) break;

        uint32_t a = static_cast<uint32_t>(best >> 32);
        uint32_t b = static_cast<uint32_t>(best & 0xFFFFFFFFULL);

        touched.clear();
        auto occ_it = occ.find(best);
        if (occ_it != occ.end()) {
            for (uint32_t wi : occ_it->second) {
                if (mark[wi] != iter) {
                    mark[wi] = iter;
                    touched.push_back(wi);
                }
            }
            occ.erase(occ_it);
        }
        cnt.erase(best);

        std::string merged_str = sym_str[a] + sym_str[b];
        uint32_t c = intern(merged_str);

        bool merged_any = false;
        for (uint32_t wi : touched) {
            auto& syms = words[wi];
            bool has = false;
            for (size_t i = 0; i + 1 < syms.size(); ++i) {
                if (syms[i] == a && syms[i + 1] == b) { has = true; break; }
            }
            if (!has) continue;
            merged_any = true;

            int64_t f = freq[wi];
            for (size_t i = 0; i + 1 < syms.size(); ++i) {
                uint64_t k = make_key(syms[i], syms[i + 1]);
                auto it = cnt.find(k);
                if (it == cnt.end()) continue;
                it->second -= f;
                if (it->second <= 0) {
                    cnt.erase(it);
                    occ.erase(k);
                } else {
                    push_key(k);
                }
            }

            rebuilt_word.clear();
            for (size_t i = 0; i < syms.size();) {
                if (i + 1 < syms.size() && syms[i] == a && syms[i + 1] == b) {
                    rebuilt_word.push_back(c);
                    i += 2;
                } else {
                    rebuilt_word.push_back(syms[i]);
                    ++i;
                }
            }
            syms.swap(rebuilt_word);

            for (size_t i = 0; i + 1 < syms.size(); ++i) {
                uint64_t k = make_key(syms[i], syms[i + 1]);
                cnt[k] += f;
                occ[k].push_back(wi);
                push_key(k);
            }
        }

        if (merged_any) {
            merges_.emplace_back(sym_str[a], sym_str[b]);
            if (merges_.size() % 256 == 0) {
                std::cout << "\r" << COLOR_YELLOW << "  Merge " << merges_.size() << "/" << num_merges
                          << COLOR_RESET << std::flush;
            }
        }
        ++iter;
    }

    std::cout << "\n";

    encoder_.clear();
    decoder_.clear();
    cache_.clear();
    encoder_.reserve(256 + merges_.size() * 2);

    int idx = 0;
    for (int i = 0; i < 256; ++i) {
        std::string s(1, static_cast<char>(i));
        encoder_[s] = idx;
        decoder_[idx] = s;
        ++idx;
    }
    for (const auto& m : merges_) {
        std::string merged = m.first + m.second;
        if (encoder_.find(merged) == encoder_.end()) {
            encoder_[merged] = idx;
            decoder_[idx] = merged;
            ++idx;
        }
    }
    rebuild_merge_target();
}

std::vector<int> Tokenizer::encode(const std::string& text) {
    std::vector<int> out;
    if (text.empty() || encoder_.size() < 256) return out;

    const size_t n = text.size();
    std::vector<int32_t> sym(n);
    for (size_t i = 0; i < n; ++i) sym[i] = static_cast<int32_t>(static_cast<unsigned char>(text[i]));

    if (n < 2 || merge_target_.empty()) {
        out.assign(sym.begin(), sym.end());
        return out;
    }

    std::vector<int32_t> prv(n);
    std::vector<int32_t> nxt(n);
    std::vector<uint8_t> alive(n, 1);

    for (size_t i = 0; i < n; ++i) {
        prv[i] = (i == 0) ? -1 : static_cast<int32_t>(i - 1);
        nxt[i] = (i + 1 < n) ? static_cast<int32_t>(i + 1) : -1;
    }

    struct Node {
        int32_t rank;
        int32_t pos;
        int32_t a;
        int32_t b;
    };

    auto cmp = [](const Node& x, const Node& y) {
        if (x.rank != y.rank) return x.rank > y.rank;
        return x.pos > y.pos;
    };

    std::vector<Node> store;
    store.reserve(n * 2);
    std::priority_queue<Node, std::vector<Node>, decltype(cmp)> heap(cmp, std::move(store));

    auto try_push = [&](int32_t i) {
        if (i < 0 || !alive[static_cast<size_t>(i)]) return;
        int32_t j = nxt[static_cast<size_t>(i)];
        if (j < 0) return;
        uint64_t k = (static_cast<uint64_t>(static_cast<uint32_t>(sym[static_cast<size_t>(i)])) << 32) |
                     static_cast<uint64_t>(static_cast<uint32_t>(sym[static_cast<size_t>(j)]));
        auto it = merge_target_.find(k);
        if (it == merge_target_.end()) return;
        heap.push(Node{it->second, i, sym[static_cast<size_t>(i)], sym[static_cast<size_t>(j)]});
    };

    for (size_t i = 0; i < n; ++i) try_push(static_cast<int32_t>(i));

    while (!heap.empty()) {
        Node t = heap.top();
        heap.pop();
        size_t i = static_cast<size_t>(t.pos);
        if (!alive[i] || sym[i] != t.a) continue;
        int32_t j = nxt[i];
        if (j < 0 || !alive[static_cast<size_t>(j)] || sym[static_cast<size_t>(j)] != t.b) continue;

        sym[i] = t.rank;
        alive[static_cast<size_t>(j)] = 0;
        int32_t k = nxt[static_cast<size_t>(j)];
        nxt[i] = k;
        if (k >= 0) prv[static_cast<size_t>(k)] = t.pos;

        try_push(prv[i]);
        try_push(t.pos);
    }

    out.reserve(n);
    for (int32_t i = 0; i >= 0; i = nxt[static_cast<size_t>(i)]) out.push_back(sym[static_cast<size_t>(i)]);
    return out;
}

std::string Tokenizer::decode(const std::vector<int>& tokens) {
    std::string result;

    for (int t : tokens) {
        auto it = decoder_.find(t);
        if (it != decoder_.end()) result += it->second;
    }

    return result;
}

static std::string bpe_hex_encode(const std::string& s) {
    static const char* digits = "0123456789abcdef";
    std::string out;
    out.reserve(s.size() * 2);
    for (unsigned char c : s) {
        out.push_back(digits[c >> 4]);
        out.push_back(digits[c & 15]);
    }
    return out;
}

static std::string bpe_hex_decode(const std::string& s) {
    auto nib = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    std::string out;
    out.reserve(s.size() / 2);
    for (size_t i = 0; i + 1 < s.size(); i += 2) {
        int hi = nib(s[i]), lo = nib(s[i + 1]);
        if (hi < 0 || lo < 0) throw std::runtime_error("Invalid hex in tokenizer merge");
        out.push_back(static_cast<char>((hi << 4) | lo));
    }
    return out;
}

void Tokenizer::save(const std::string& path) const {
    std::ofstream f(path);
    if (!f) throw std::runtime_error("Cannot save tokenizer to " + path);

    // BPE2 format hex-encodes merge pieces so whitespace-containing merges
    // (leading indentation attached to words) survive the text round-trip.
    f << "UZALEAT_BPE2 " << merges_.size() << "\n";
    for (const auto& m : merges_)
        f << bpe_hex_encode(m.first) << " " << bpe_hex_encode(m.second) << "\n";
    f.flush();

    if (!f) throw std::runtime_error("Failed to write tokenizer to " + path);
}

void Tokenizer::rebuild_merge_target() {
    merge_target_.clear();
    merge_target_.reserve(merges_.size() * 2 + 16);

    for (const auto& m : merges_) {
        auto ia = encoder_.find(m.first);
        auto ib = encoder_.find(m.second);
        auto ic = encoder_.find(m.first + m.second);
        if (ia == encoder_.end() || ib == encoder_.end() || ic == encoder_.end()) continue;

        uint64_t k = (static_cast<uint64_t>(static_cast<uint32_t>(ia->second)) << 32) |
                     static_cast<uint64_t>(static_cast<uint32_t>(ib->second));
        merge_target_.emplace(k, ic->second);
    }
}

void Tokenizer::load(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("Cannot load tokenizer from " + path);

    std::string header;
    if (!(f >> header)) throw std::runtime_error("Tokenizer header is invalid: " + path);

    uint64_t n = 0;
    bool hex_format = false;
    if (header == "UZALEAT_BPE2") {
        hex_format = true;
        if (!(f >> n)) throw std::runtime_error("Tokenizer header is invalid: " + path);
    } else {
        try { n = std::stoull(header); }
        catch (...) { throw std::runtime_error("Tokenizer header is invalid: " + path); }
    }
    if (n > 10000000ULL) throw std::runtime_error("Tokenizer merge count is out of range: " + path);

    std::vector<std::pair<std::string, std::string>> loaded;
    loaded.reserve(static_cast<size_t>(n));

    for (uint64_t i = 0; i < n; ++i) {
        std::string a;
        std::string b;
        if (!(f >> a >> b)) throw std::runtime_error("Tokenizer merge list is truncated: " + path);
        if (hex_format) loaded.emplace_back(bpe_hex_decode(a), bpe_hex_decode(b));
        else loaded.emplace_back(std::move(a), std::move(b));
    }

    merges_ = std::move(loaded);
    encoder_.clear();
    decoder_.clear();
    cache_.clear();
    encoder_.reserve(256 + merges_.size() * 2);

    int idx = 0;
    for (int i = 0; i < 256; ++i) {
        std::string s(1, static_cast<char>(i));
        encoder_[s] = idx;
        decoder_[idx] = s;
        ++idx;
    }
    for (const auto& m : merges_) {
        std::string merged = m.first + m.second;
        if (encoder_.find(merged) == encoder_.end()) {
            encoder_[merged] = idx;
            decoder_[idx] = merged;
            ++idx;
        }
    }
    rebuild_merge_target();
}

void UzaLEATCore::signal_handler(int) {
    interrupted_ = true;
}

UzaLEATCore::UzaLEATCore(const CoreConfig& config) : config_(config), model_so_{} {
    std::signal(SIGINT, signal_handler);

#ifdef UZALEAT_USE_VULKAN
    if (config_.use_gpu) {
        uzagpt::GPUConfig gpu_cfg;
        gpu_cfg.enable_fp16_math = false;
        gpu_cfg.staging_buffer_size_mb = 32;
        gpu_cfg.max_buffers = 1024;
        gpu_cfg.buffer_pool_size_mb = 128;
        vulkan_ = std::make_unique<uzagpt::VulkanBackend>();

        if (!vulkan_->init(gpu_cfg)) {
            std::cerr << COLOR_RED << "Vulkan init failed, falling back to CPU\n" << COLOR_RESET;
            vulkan_.reset();
            config_.use_gpu = false;
        } else {
            g_vk_global = vulkan_.get();
        }
    }
#endif
}

UzaLEATCore::~UzaLEATCore() {
    if (model_so_.handle) {
        auto cleanup = (void (*)()) dlsym(model_so_.handle, "model_cleanup");
        if (cleanup) cleanup();

        dlclose(model_so_.handle);
    }

#ifdef UZALEAT_USE_VULKAN
    if (vulkan_) {
        vulkan_->shutdown();
        vulkan_.reset();
        g_vk_global = nullptr;
    }
#endif
}

bool UzaLEATCore::load_model_so(const std::string& path) {
    model_so_.handle = dlopen(path.c_str(), RTLD_NOW);

    if (!model_so_.handle) {
        if (config_.plain_mode)
            std::cerr << "ERROR: failed to load model .so: " << dlerror() << std::endl;
        else
            std::cerr << COLOR_RED << "Failed to load model .so: " << dlerror() << COLOR_RESET << std::endl;
        return false;
    }

    model_so_.init       = (decltype(model_so_.init))       dlsym(model_so_.handle, "model_init");
    model_so_.train_step = (decltype(model_so_.train_step)) dlsym(model_so_.handle, "model_train_step");
    model_so_.observe    = (decltype(model_so_.observe))    dlsym(model_so_.handle, "model_observe");
    model_so_.generate   = (decltype(model_so_.generate))   dlsym(model_so_.handle, "model_generate");
    model_so_.probe_logits = (decltype(model_so_.probe_logits))
                             dlsym(model_so_.handle, "model_probe_logits");
    model_so_.probe_logits_prompt = (decltype(model_so_.probe_logits_prompt))
                                    dlsym(model_so_.handle, "model_probe_logits_prompt");
    model_so_.save       = (decltype(model_so_.save))       dlsym(model_so_.handle, "model_save");
    model_so_.load       = (decltype(model_so_.load))       dlsym(model_so_.handle, "model_load");
    model_so_.get_tokenizer_size = (decltype(model_so_.get_tokenizer_size)) dlsym(model_so_.handle, "model_get_tokenizer_size");
    model_so_.get_tokenizer_data = (decltype(model_so_.get_tokenizer_data)) dlsym(model_so_.handle, "model_get_tokenizer_data");
    model_so_.load_holdout = (decltype(model_so_.load_holdout)) dlsym(model_so_.handle, "model_load_holdout");
    model_so_.set_config  = (decltype(model_so_.set_config))  dlsym(model_so_.handle, "model_set_config");

#ifdef UZALEAT_RUNTIME_ONLY
    const bool required = !model_so_.init || !model_so_.generate || !model_so_.load ||
                          !model_so_.set_config;
#else
    const bool required = !model_so_.init || !model_so_.train_step ||
                          !model_so_.generate || !model_so_.save || !model_so_.load;
#endif
    if (required) {
        if (config_.plain_mode)
            std::cerr << "ERROR: model .so missing required symbols" << std::endl;
        else
            std::cerr << COLOR_RED << "Model .so missing required symbols" << COLOR_RESET << std::endl;
        dlclose(model_so_.handle);
        model_so_.handle = nullptr;
        return false;
    }

    if (!config_.plain_mode)
        std::cout << COLOR_GREEN << "[Core] " << COLOR_RESET << "Model .so loaded: " << path << std::endl;

    return true;
}

// Clean Wander / FLETTOHM v3.2 geometry must be applied before model_init,
// because the plugin allocates its memory matrix during init.
static void apply_wander_v32_config(const ModelSO& so, const CoreConfig& cfg) {
    if (!so.set_config) return;
    so.set_config("f3.key_dim", static_cast<double>(cfg.f3_key_dim));
    so.set_config("f3.dim", static_cast<double>(cfg.f3_dim));
    so.set_config("f3.window", static_cast<double>(cfg.f3_window));
    so.set_config("f3.hashes", static_cast<double>(cfg.f3_hashes));
    so.set_config("f3.route", static_cast<double>(cfg.f3_route));
    so.set_config("f3.eos", static_cast<double>(cfg.f3_eos));
    so.set_config("f3.eta", static_cast<double>(cfg.f3_eta));
    so.set_config("f3.decay", static_cast<double>(cfg.f3_decay));
}

bool UzaLEATCore::load_plugin() {
    std::ifstream file(config_.plugin_path);

    if (!file) {
        std::cerr << COLOR_RED << "Cannot open plugin: " << config_.plugin_path << COLOR_RESET << std::endl;
        return false;
    }

    std::string content((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());

    GUTRParser parser;

    return parser.parse(content, program_);
}

bool UzaLEATCore::prepare_tokenizer() {
    std::string tokenizer_path = config_.tokenizer_path.empty() ? "tokenizer.bin" : config_.tokenizer_path;

    if (std::ifstream(tokenizer_path).good()) {
        try {
            tokenizer_.load(tokenizer_path);
            std::cout << COLOR_GREEN << "[Core] " << COLOR_RESET << "Loaded tokenizer from " << tokenizer_path << ", vocab size = " << tokenizer_.vocab_size() << std::endl;
            config_.vocab_size = tokenizer_.vocab_size();
            return true;
        } catch (const std::exception& e) {
            std::cerr << COLOR_YELLOW << "Failed to load tokenizer: " << e.what() << ", will train from data\n" << COLOR_RESET;
        }
    }

    std::cout << COLOR_CYAN << "[Core] " << COLOR_RESET << "Tokenizer not found. Reading data to train a new one...\n";

    StreamingDataset sample_ds(config_.data_path, 0);

    const char* env_in = std::getenv("UZALEAT_INPUT_KEY");
    const char* env_out = std::getenv("UZALEAT_OUTPUT_KEY");

    if (env_in && env_out) {
        sample_ds.current_input_key_ = env_in;
        sample_ds.current_output_key_ = env_out;
        sample_ds.reset();
    }

    std::vector<std::string> texts;
    std::pair<std::string, std::string> ex;
    int count = 0;

    while (sample_ds.next(ex) && count < 100000) {
        texts.push_back(ex.first);
        texts.push_back(ex.second);

        if (count % 10000 == 0) {
            std::cout << "\r" << COLOR_YELLOW << "  Read " << count << " samples for tokenizer..." << COLOR_RESET << std::flush;
        }

        ++count;
    }

    std::cout << "\n";

    if (texts.empty()) {
        std::cerr << COLOR_RED << "No data for tokenizer training\n" << COLOR_RESET;
        return false;
    }

    int bpe_merges = 5000;
    if (const char* env_merges = std::getenv("UZALEAT_BPE_MERGES")) {
        int v = std::atoi(env_merges);
        if (v > 0 && v <= 1000000) bpe_merges = v;
    }
    tokenizer_.train(texts, bpe_merges);
    tokenizer_.save(tokenizer_path);

    std::cout << COLOR_GREEN << "[Core] " << COLOR_RESET << "Trained tokenizer saved to " << tokenizer_path << ", vocab size = " << tokenizer_.vocab_size() << std::endl;

    config_.vocab_size = tokenizer_.vocab_size();

    return true;
}

void UzaLEATCore::train() {
    try {
    if (!prepare_tokenizer()) return;

        bool use_so = !config_.model_so_path.empty();
        bool use_gutr = !config_.plugin_path.empty();

        long long ckpt_every = 0;
        if (const char* env_ckpt = std::getenv("UZALEAT_CKPT_EVERY")) {
            ckpt_every = std::atoll(env_ckpt);
            if (ckpt_every < 0) ckpt_every = 0;
        }
        // Opt-in base-model mode: compute loss on every token, not only the
        // output half of each JSONL record. Used to pre-train a plain
        // continuation model before any SFT/tool protocol is introduced.
        bool base_lm = false;
        if (const char* env_base_lm = std::getenv("UZALEAT_BASE_LM")) {
            base_lm = (std::atoi(env_base_lm) != 0);
        }
        if (ckpt_every > 0) {
            std::cout << COLOR_CYAN << "[Core] " << COLOR_RESET
                      << "Periodic checkpoint every " << ckpt_every << " steps\n";
        }

        if (use_so) {
      		{
			bool loaded = load_model_so(config_.model_so_path);
			if (loaded) {
				apply_wander_v32_config(model_so_, config_);
				model_so_.init(config_.hidden_size, config_.num_layers, config_.vocab_size,
					config_.context_size, config_.tt_rank, config_.num_experts,
					config_.window_size, config_.update_interval);
			}
			if (!loaded) return;
		}

            if (config_.holdout_percentage > 0.0f) {
                if (!std::ifstream("holdout.jsonl").good()) {
                    std::cout << COLOR_CYAN << "[Core] " << COLOR_RESET << "Auto-generating holdout.jsonl (" << (config_.holdout_percentage * 100.0f) << "%)...\n";

                    StreamingDataset h_ds(config_.data_path, 0);
                    std::ofstream hf("holdout.jsonl");
                    std::pair<std::string, std::string> ex;
                    std::mt19937 rng(std::random_device{}());
                    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
                    int count = 0;

                    while (h_ds.next(ex) && count < 50000) {
                        if (h_ds.current_input_key_.empty() || h_ds.current_output_key_.empty()) break;

                        if (dist(rng) < config_.holdout_percentage) {
                            auto escape = [](const std::string& s) {
                                static const char hex[] = "0123456789abcdef";
                                std::string out;
                                out.reserve(s.size() + 16);
                                for (unsigned char c : s) {
                                    switch (c) {
                                        case '"':  out += "\\\""; break;
                                        case '\\': out += "\\\\"; break;
                                        case '\n': out += "\\n"; break;
                                        case '\r': out += "\\r"; break;
                                        case '\t': out += "\\t"; break;
                                        case '\b': out += "\\b"; break;
                                        case '\f': out += "\\f"; break;
                                        default:
                                            if (c < 0x20) {
                                                out += "\\u00";
                                                out += hex[(c >> 4) & 0x0F];
                                                out += hex[c & 0x0F];
                                            } else {
                                                out += static_cast<char>(c);
                                            }
                                    }
                                }
                                return out;
                            };

                            hf << "{\"" << escape(h_ds.current_input_key_) << "\":\"" << escape(ex.first)
                               << "\",\"" << escape(h_ds.current_output_key_) << "\":\"" << escape(ex.second) << "\"}\n";

                            count++;
                        }
                    }

                    hf.close();

                    std::cout << COLOR_GREEN << "[Core] " << COLOR_RESET << "Holdout generated with " << count << " samples.\n";
                }

                if (model_so_.load_holdout) {
                    model_so_.load_holdout("holdout.jsonl");
                    std::cout << COLOR_CYAN << "[Core] " << COLOR_RESET << "Loaded holdout.jsonl for validation gating\n";
                }
            }
        } else if (use_gutr) {
            if (!load_plugin()) return;

            program_.set_global("H", GUTRValue::integer(config_.hidden_size));
            program_.set_global("L", GUTRValue::integer(config_.num_layers));
            program_.set_global("V", GUTRValue::integer(config_.vocab_size));
            program_.set_global("ctx_len", GUTRValue::integer(config_.context_size));
            program_.set_global("tt_rank", GUTRValue::integer(config_.tt_rank));
            program_.set_global("proj_rank", GUTRValue::integer(config_.proj_rank));
            program_.set_global("update_interval", GUTRValue::integer(config_.update_interval));
            program_.set_global("num_experts", GUTRValue::integer(config_.num_experts));
            program_.set_global("window_size", GUTRValue::integer(config_.window_size));

            program_.init("{}");
        } else {
            std::cerr << COLOR_RED << "Error: need --plugin or --model-so\n" << COLOR_RESET;
            return;
        }

        if (!config_.model_path.empty() && std::ifstream(config_.model_path).good()) {
            std::cout << COLOR_CYAN << "[Core] " << COLOR_RESET << "Loading existing model from " << config_.model_path << std::endl;

            if (use_so) model_so_.load(config_.model_path.c_str());
            else program_.load(config_.model_path);
        }

        StreamingDataset dataset(config_.data_path, config_.shuffle_buffer);

        size_t step = 0;
        double epoch_loss_sum = 0.0;
        int epoch_token_count = 0;
        int max_epochs = config_.epochs;
        ForwardDiag epoch_diag;
        ForwardDiag window_diag;
        std::vector<float> diag_logits(size_t(config_.vocab_size));
        double last_fwd_nll = 0.0;
        double last_top1 = 0.0;
        double last_mrr = 0.0;
        size_t last_diag_step = 0;

        for (int epoch = 0; epoch < max_epochs; ++epoch) {
            dataset.reset();

            int steps = 0;
            epoch_loss_sum = 0.0;
            epoch_token_count = 0;

            std::pair<std::string, std::string> ex;
            ModelMetrics metrics{};
            float step_loss = 0.0f;
            size_t last_ckpt_step = 0;

            while (dataset.next(ex)) {
                if (interrupted_) {
                    std::string save_path = config_.model_path.empty() ? "interrupted.uleat" : config_.model_path;

                    std::cout << "\n" << COLOR_YELLOW << "[Core] Interrupted. Saving to " << save_path << "...\n" << COLOR_RESET;

                    if (use_so) model_so_.save(save_path.c_str());
                    else program_.save(save_path);

                    return;
                }

                auto inp_tok = tokenizer_.encode(ex.first);
                auto out_tok = tokenizer_.encode(ex.second);

                if (inp_tok.empty() || out_tok.empty()) continue;

                std::vector<int> full_tok;
                full_tok.reserve(inp_tok.size() + out_tok.size());
                full_tok.insert(full_tok.end(), inp_tok.begin(), inp_tok.end());
                full_tok.insert(full_tok.end(), out_tok.begin(), out_tok.end());

                if (full_tok.size() < 2) continue;

                size_t seq_len = std::min(full_tok.size() - 1, config_.context_size);

                std::vector<int> inp(seq_len), tgt(seq_len), mask(seq_len);

                for (size_t i = 0; i < seq_len; ++i) {
                    inp[i] = full_tok[i];
                    tgt[i] = full_tok[i + 1];
                    mask[i] = base_lm ? 1 : ((i + 1 >= inp_tok.size()) ? 1 : 0);
                }

                            if (use_so && config_.diag_every > 0 &&
                                model_so_.probe_logits &&
                                step % static_cast<size_t>(config_.diag_every) == 0) {
                                for (int pos : forward_probe_positions(mask, 4)) {
                                    int probe_rc = 0;
                                    if (model_so_.probe_logits_prompt) {
                                        int pn = static_cast<int>(std::min<size_t>(
                                            inp_tok.size(), static_cast<size_t>(pos + 1)));
                                        probe_rc = model_so_.probe_logits_prompt(
                                            inp.data(), pos + 1, pn,
                                            diag_logits.data(),
                                            static_cast<int>(diag_logits.size()));
                                    } else {
                                        probe_rc = model_so_.probe_logits(
                                            inp.data(), pos + 1,
                                            diag_logits.data(),
                                            static_cast<int>(diag_logits.size()));
                                    }
                                    if (probe_rc <= 0) continue;
                                    accumulate_forward_diag(diag_logits.data(),
                                                            static_cast<int>(diag_logits.size()),
                                                            tgt[pos],
                                                            config_.f3_eos, epoch_diag);
                                    accumulate_forward_diag(diag_logits.data(),
                                                            static_cast<int>(diag_logits.size()),
                                                            tgt[pos],
                                                            config_.f3_eos, window_diag);
                                }
                                const std::string tag =
                                    "[ForwardDiag@step=" + std::to_string(step) + "]";
                                print_forward_diag(window_diag, tag.c_str());
                                if (window_diag.n > 0) {
                                    last_fwd_nll = window_diag.nll_sum / double(window_diag.n);
                                    last_top1 = double(window_diag.top1) / double(window_diag.n);
                                    last_mrr = window_diag.reciprocal_rank_sum /
                                               double(window_diag.n);
                                    last_diag_step = step;
                                }
                                window_diag = ForwardDiag{};
                            }

             			if (use_so) {
				struct CoutSilencer {
					std::streambuf* old;
					bool active;
					explicit CoutSilencer(bool on) : old(nullptr), active(on) {
						if (active) {
							old = std::cout.rdbuf();
							std::cout.rdbuf(nullptr);
						}
					}
					~CoutSilencer() {
						if (active) std::cout.rdbuf(old);
					}
				};
				CoutSilencer silencer(config_.silent_mode);
				step_loss = model_so_.train_step(inp.data(), tgt.data(), mask.data(), seq_len, config_.learning_rate, &metrics);
			} else {
                    g_gutr_gpu_ops.store(0, std::memory_order_relaxed);
                    g_gutr_cpu_ops.store(0, std::memory_order_relaxed);

                    step_loss = program_.train_step(inp, tgt, mask, config_.learning_rate);
                }

                ++steps;
                ++step;

                if (use_so && ckpt_every > 0 &&
                    step - last_ckpt_step >= static_cast<size_t>(ckpt_every)) {
                    last_ckpt_step = step;
                    std::string ckpt = config_.model_path.empty()
                        ? "interrupted.uleat"
                        : config_.model_path + ".partial";
                    model_so_.save(ckpt.c_str());
                    std::cout << "\n" << COLOR_CYAN << "[Core] " << COLOR_RESET
                              << "Periodic checkpoint saved to " << ckpt << std::endl;
                }

                if (!use_so) {
                    metrics.loss = step_loss;
                    metrics.step = step;

                    if (step_loss < 80.0f) metrics.ppl = std::exp(step_loss);
                    else metrics.ppl = std::numeric_limits<float>::infinity();

                    metrics.gpu_calls = g_gutr_gpu_ops.load(std::memory_order_relaxed);
                    metrics.cpu_fallbacks = g_gutr_cpu_ops.load(std::memory_order_relaxed);
                }

                if (step_loss < 100.0f) {
                    epoch_loss_sum += step_loss * seq_len;
                    epoch_token_count += seq_len;
                }

             			if (!config_.silent_mode) {
				std::cout << "\r\033[K"
					<< COLOR_BOLD << COLOR_CYAN << "[uzaLEAT]" << COLOR_RESET << " "
					<< COLOR_YELLOW << "Step:" << COLOR_RESET << " " << std::setw(7) << metrics.step << " | ";
				if (use_so && last_diag_step != 0) {
					std::cout << COLOR_RED << "FwdNLL:" << COLOR_RESET << " "
						<< std::fixed << std::setprecision(4) << last_fwd_nll << " | "
						<< COLOR_MAGENTA << "Top1:" << COLOR_RESET << " " << last_top1 << " | "
						<< COLOR_MAGENTA << "MRR:" << COLOR_RESET << " " << last_mrr;
				} else {
					std::cout << COLOR_RED << "Loss:" << COLOR_RESET << " "
						<< std::fixed << std::setprecision(4) << metrics.loss << " | "
						<< COLOR_MAGENTA << "PPL:" << COLOR_RESET << " " << std::setprecision(2) << metrics.ppl;
				}
				std::cout << " | "
					<< COLOR_GREEN << "GPU:" << COLOR_RESET << " " << metrics.gpu_calls << "/" << (metrics.gpu_calls + metrics.cpu_fallbacks) << " | "
					<< COLOR_BLUE << "FL:" << COLOR_RESET << " " << metrics.fl_updates;
				if (metrics.custom_info[0] != '\0') {
					std::cout << " | " << COLOR_BOLD << metrics.custom_info << COLOR_RESET;
				}
				std::cout << "    " << std::flush;
			} else {
				std::cout << "\r\033[K"
					<< COLOR_CYAN << "[E" << (epoch + 1) << "/" << max_epochs << "]" << COLOR_RESET << " "
					<< "Step " << metrics.step << " | ";
				if (use_so && last_diag_step != 0) {
					std::cout << "FwdNLL " << std::fixed << std::setprecision(4) << last_fwd_nll
						<< " | Top1 " << last_top1
						<< " | MRR " << last_mrr
						<< " | PPL " << std::setprecision(2)
						<< std::exp(std::min(last_fwd_nll, 80.0));
				} else {
					std::cout << "Loss " << std::fixed << std::setprecision(4) << metrics.loss
						<< " | PPL " << std::setprecision(2) << metrics.ppl;
				}
				std::cout << "    " << std::flush;
			}

                if (config_.sample_every > 0 && step % config_.sample_every == 0) {
                    std::vector<int> gen(config_.max_tokens_sample);
                    int len;

                    if (use_so)
                        len = model_so_.generate(inp_tok.data(), inp_tok.size(), gen.data(), config_.max_tokens_sample,
                                                 config_.temperature, config_.top_p);
                    else
                        len = program_.generate(inp_tok, gen, config_.max_tokens_sample, config_.temperature, config_.top_p);

                    std::string decoded = tokenizer_.decode(std::vector<int>(gen.begin(), gen.begin() + len));
                    std::string preview = ex.first.size() > 160
                        ? ex.first.substr(0, 160) + "..."
                        : ex.first;

                    std::cout << "\n" << COLOR_CYAN << "[Sample]" << COLOR_RESET
                              << " prompt=\"" << preview << "\""
                              << " output=\"" << decoded << "\"" << std::endl;
                }
            }

            float epoch_avg_loss = epoch_token_count > 0 ? (float)(epoch_loss_sum / epoch_token_count) : 0.0f;
            float epoch_ppl = epoch_avg_loss < 80.0f ? std::exp(epoch_avg_loss) : std::numeric_limits<float>::infinity();

            std::cout << "\n" << COLOR_BOLD << COLOR_GREEN << ">>> Epoch " << epoch + 1 << "/" << max_epochs
                      << " done | AvgLoss: " << std::fixed << std::setprecision(4) << epoch_avg_loss
                      << " | PPL: " << std::setprecision(2) << epoch_ppl
                      << " | Tokens: " << epoch_token_count << COLOR_RESET << std::endl;

            print_forward_diag(epoch_diag, "[ForwardDiag epoch]");
            epoch_diag = ForwardDiag{};

            if ((epoch + 1) % 10 == 0 || epoch == max_epochs - 1) {
                std::string ckpt = "checkpoint_epoch_" + std::to_string(epoch + 1) + ".uleat";

                if (use_so) model_so_.save(ckpt.c_str());
                else program_.save(ckpt);
            }
        }

        std::string final_path = config_.model_path.empty() ? "test.uleat" : config_.model_path;

        if (use_so) model_so_.save(final_path.c_str());
        else program_.save(final_path);

        std::string display_path = final_path;

        if (!use_so && use_gutr) display_path += ".wxh, .whh, .why";

        std::cout << COLOR_BOLD << COLOR_GREEN << "[Core] Training complete. Model saved to " << display_path << COLOR_RESET << std::endl;

        try {
            for (int e = 1; e <= max_epochs; ++e) {
                if (!(e % 10 == 0 || e == max_epochs)) continue;
                std::string ckpt = "checkpoint_epoch_" + std::to_string(e) + ".uleat";
                if (ckpt == final_path) continue;
                std::remove(ckpt.c_str());
                std::remove((ckpt + ".wxh").c_str());
                std::remove((ckpt + ".whh").c_str());
                std::remove((ckpt + ".why").c_str());
            }
        } catch (...) {
        }
    } catch (const std::exception& e) {
        failed_ = true;
        std::cerr << COLOR_RED << "\n[Core] Training failed with exception: " << e.what() << "\n" << COLOR_RESET;
    }
}

namespace {

// Model .so files can print loader chatter directly to fd 1. In plain mode we
// silence that during load so the first protocol line is the READY sentinel.
class PlainStdoutSilencer {
public:
    explicit PlainStdoutSilencer(bool enabled) : saved_(-1) {
        if (!enabled) return;
        std::fflush(stdout);
        saved_ = ::dup(STDOUT_FILENO);
        int devnull = ::open("/dev/null", O_WRONLY);
        if (saved_ >= 0 && devnull >= 0) ::dup2(devnull, STDOUT_FILENO);
        if (devnull >= 0) ::close(devnull);
    }
    ~PlainStdoutSilencer() {
        if (saved_ >= 0) {
            std::fflush(stdout);
            ::dup2(saved_, STDOUT_FILENO);
            ::close(saved_);
        }
    }
private:
    int saved_;
};

// Plain mode must never leak terminal control sequences into the line protocol.
std::string plain_sanitize(const std::string& text) {
    std::string out;
    out.reserve(text.size());
    for (size_t i = 0; i < text.size(); ++i) {
        unsigned char c = static_cast<unsigned char>(text[i]);
        if (c == 27) {
            if (i + 1 < text.size() && text[i + 1] == '[') {
                i += 2;
                while (i < text.size()) {
                    unsigned char f = static_cast<unsigned char>(text[i]);
                    ++i;
                    if (f >= 0x40 && f <= 0x7e) break;
                }
                if (i > 0) --i;
            } else if (i + 1 < text.size()) {
                ++i; // two-byte ESC sequence
            }
            continue;
        }
        if (c == '\r') continue;
        if (c < 32 && c != '\n' && c != '\t') continue;
        out.push_back(static_cast<char>(c));
    }
    return out;
}

void plain_emit_generation(const std::string& decoded) {
    const std::string clean = plain_sanitize(decoded);
    size_t start = 0;
    while (start <= clean.size()) {
        size_t eol = clean.find('\n', start);
        std::string line = (eol == std::string::npos)
            ? clean.substr(start)
            : clean.substr(start, eol - start);
        // A generated sentinel would desynchronize the caller's read loop.
        if (line == "<<READY>>") line = " <<READY>>";
        std::cout << line << '\n';
        if (eol == std::string::npos) break;
        start = eol + 1;
    }
    std::cout << "<<READY>>\n" << std::flush;
}

} // namespace

namespace {

const std::string kStructuralDef = std::string("\x00" "G8F^1C" "\x00", 8);
const std::string kStructuralEnd = std::string("\x00" "2^RAK1" "\x00", 8);
const std::string kStructuralLook = std::string("\x00" "VRJNVG" "\x00", 8);
const std::string kStructuralEndLook = std::string("\x00" "FYGWW%" "\x00", 8);

std::string trim_ascii(const std::string& s) {
    size_t b = 0;
    size_t e = s.size();
    while (b < e && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return s.substr(b, e - b);
}

bool parse_structural_fact(const std::string& text, std::string& key,
                           std::string& value) {
    size_t d = text.find(kStructuralDef);
    if (d == std::string::npos) return false;
    size_t e = text.find(kStructuralEnd, d + kStructuralDef.size());
    if (e == std::string::npos) return false;

    std::string body = trim_ascii(
        text.substr(d + kStructuralDef.size(), e - d - kStructuralDef.size()));
    size_t eq = body.find('=');
    if (eq == std::string::npos) return false;

    key = trim_ascii(body.substr(0, eq));
    value = trim_ascii(body.substr(eq + 1));
    if (key.empty() || value.empty() || key.size() > 64 || value.size() > 256)
        return false;
    for (char c : key) {
        unsigned char u = static_cast<unsigned char>(c);
        if (!(std::isalnum(u) || c == '_')) return false;
    }
    return true;
}

bool parse_structural_lookup(const std::string& text, std::string& suffix,
                             std::string& key) {
    size_t d = text.rfind(kStructuralLook);
    if (d == std::string::npos) return false;
    size_t e = text.find(kStructuralEndLook, d + kStructuralLook.size());
    if (e == std::string::npos) return false;
    size_t end = e + kStructuralEndLook.size();
    while (end < text.size() && std::isspace(static_cast<unsigned char>(text[end])))
        ++end;
    if (end != text.size()) return false;

    key = trim_ascii(text.substr(d + kStructuralLook.size(),
                                 e - d - kStructuralLook.size()));
    if (key.empty() || key.size() > 64) return false;
    for (char c : key) {
        unsigned char u = static_cast<unsigned char>(c);
        if (!(std::isalnum(u) || c == '_')) return false;
    }
    suffix = text.substr(d, e + kStructuralEndLook.size() - d);
    return true;
}

}  // namespace

void UzaLEATCore::chat() {
    bool use_so = !config_.model_so_path.empty();
    bool use_gutr = !config_.plugin_path.empty();

    if (use_so) {
        if (!load_model_so(config_.model_so_path)) {
            failed_ = true;
            if (config_.plain_mode) std::cout << "ERROR: model load failed\n<<READY>>\n" << std::flush;
            return;
        }
    }

    bool tok_from_model = false;

    if (use_so && model_so_.get_tokenizer_size && model_so_.get_tokenizer_data) {
        size_t sz = model_so_.get_tokenizer_size();

        if (sz > 0) {
            std::vector<char> buf(sz);
            model_so_.get_tokenizer_data(buf.data(), sz);

            std::string tmp_path = "_tok_cache.bin";
            {
                std::ofstream tmp(tmp_path, std::ios::binary);
                if (!tmp) {
                    std::cerr << COLOR_RED << "Cannot write temporary tokenizer cache\n" << COLOR_RESET;
                    return;
                }
                tmp.write(buf.data(), static_cast<std::streamsize>(sz));
                tmp.close();
                if (!tmp) {
                    std::cerr << COLOR_RED << "Failed to write temporary tokenizer cache\n" << COLOR_RESET;
                    std::remove(tmp_path.c_str());
                    return;
                }
            }

            try {
                tokenizer_.load(tmp_path);
                tok_from_model = true;
                if (!config_.plain_mode)
                    std::cout << COLOR_GREEN << "[Core] " << COLOR_RESET
                              << "Loaded tokenizer from model (vocab=" << tokenizer_.vocab_size() << ")" << std::endl;
            } catch (const std::exception& e) {
                if (!config_.plain_mode)
                    std::cerr << COLOR_YELLOW << "Model tokenizer is invalid: " << e.what() << "\n" << COLOR_RESET;
            }
            std::remove(tmp_path.c_str());
        }
    }

    if (!tok_from_model || !config_.tokenizer_path.empty()) {
        std::string tokenizer_path = config_.tokenizer_path.empty() ? "tokenizer.bin" : config_.tokenizer_path;

        if (std::ifstream(tokenizer_path).good()) {
            try {
                tokenizer_.load(tokenizer_path);
            } catch (const std::exception& e) {
                if (!config_.plain_mode)
                    std::cerr << COLOR_YELLOW << "Failed to load tokenizer from file: " << e.what() << "\n" << COLOR_RESET;
            }
        }
    }

    if (tokenizer_.vocab_size() == 0) {
        if (!config_.plain_mode)
            std::cerr << COLOR_RED << "Tokenizer not found. Provide --tokenizer or use a model with embedded tokenizer.\n" << COLOR_RESET;
        failed_ = true;
        if (config_.plain_mode) std::cout << "ERROR: tokenizer missing\n<<READY>>\n" << std::flush;
        return;
    }

    config_.vocab_size = tokenizer_.vocab_size();

    if (use_so) {
        apply_wander_v32_config(model_so_, config_);
        model_so_.init(config_.hidden_size, config_.num_layers, config_.vocab_size,
                       config_.context_size, config_.tt_rank, config_.num_experts,
                       config_.window_size, config_.update_interval);

        if (!config_.model_path.empty()) {
            if (std::ifstream(config_.model_path).good()) {
                PlainStdoutSilencer quiet(config_.plain_mode);
                model_so_.load(config_.model_path.c_str());
            } else {
                // Inference with an explicitly requested checkpoint that does
                // not exist must fail loudly. Silently running on initialized
                // weights produces plausible-looking but meaningless scores.
                std::cerr << COLOR_RED << "Model file not found: " << config_.model_path
                          << COLOR_RESET << std::endl;
                failed_ = true;
                if (config_.plain_mode)
                    std::cout << "ERROR: model file not found\n<<READY>>\n" << std::flush;
                return;
            }
        }
    } else if (use_gutr) {
        if (!load_plugin()) return;

        program_.set_global("H", GUTRValue::integer(config_.hidden_size));
        program_.set_global("L", GUTRValue::integer(config_.num_layers));
        program_.set_global("V", GUTRValue::integer(config_.vocab_size));
        program_.set_global("ctx_len", GUTRValue::integer(config_.context_size));
        program_.set_global("tt_rank", GUTRValue::integer(config_.tt_rank));
        program_.set_global("proj_rank", GUTRValue::integer(config_.proj_rank));
        program_.set_global("update_interval", GUTRValue::integer(config_.update_interval));
        program_.set_global("num_experts", GUTRValue::integer(config_.num_experts));
        program_.set_global("window_size", GUTRValue::integer(config_.window_size));

        program_.init("{}");
        program_.load(config_.model_path);
    } else {
        if (!config_.plain_mode)
            std::cerr << COLOR_RED << "Error: need --plugin or --model-so\n" << COLOR_RESET;
        failed_ = true;
        if (config_.plain_mode) std::cout << "ERROR: need model\n<<READY>>\n" << std::flush;
        return;
    }

    if (!config_.plain_mode) {
        std::cout << COLOR_GREEN << "[Core] " << COLOR_RESET << "Tokenizer loaded, vocab size = " << tokenizer_.vocab_size() << std::endl;

        if (use_so && model_so_.observe)
            std::cout << COLOR_CYAN << "[Core] " << COLOR_RESET << "Online learning enabled (observe export found)\n";

        if (use_so && config_.autosave) {
            std::string path = config_.autosave_path;
            if (path.empty()) path = config_.model_path.empty() ? "autosave.uleat" : config_.model_path;
            std::cout << COLOR_CYAN << "[Core] " << COLOR_RESET << "Autosave target: " << path << "\n";
        }
        if (use_so && config_.irtl_mode) {
            std::string path = config_.autosave_path;
            if (path.empty()) path = config_.model_path.empty() ? "autosave.uleat" : config_.model_path;
            std::cout << COLOR_CYAN << "[Core] " << COLOR_RESET << "IRTL on: online learning each turn, save every "
                      << config_.irtl_save_every << " turns + on exit -> " << path << "\n";
        }

        std::cout << COLOR_BOLD << COLOR_CYAN << "Chat mode. Type 'quit' to exit.\n" << COLOR_RESET;
    } else {
        std::cout << "<<READY>>\n" << std::flush;
    }

    // Opt-in engine-side conversation memory. When enabled, previous turns are
    // placed in the prompt in the same PREV:/NOW: format used by the
    // multi-turn post-training data. Default keeps the stateless behaviour.
    size_t memory_turns = 0;
    if (const char* env_mem = std::getenv("UZALEAT_CHAT_MEMORY")) {
        int n = std::atoi(env_mem);
        memory_turns = n > 0 ? static_cast<size_t>(n) : 0;
    }
    std::vector<std::pair<std::string, std::string>> history;
    // IRTL (learn-while-using): effective online rate + save bookkeeping.
    const float irtl_lr = config_.irtl_mode
        ? (config_.lr_set ? config_.learning_rate : 0.005f) *
              (config_.observe_scale_set ? config_.observe_scale : 1.0f)
        : config_.learning_rate * config_.observe_scale;
    const std::string irtl_path = !config_.autosave_path.empty()
        ? config_.autosave_path
        : (config_.model_path.empty() ? std::string("autosave.uleat") : config_.model_path);
    int irtl_since_save = 0;
    bool irtl_dirty = false;
    const std::string eos_marker = "\xe2\x9f\xa6" "EOS" "\xe2\x9f\xa7";

    std::string prompt;

    while (true) {
        if (interrupted_) break;
        if (!config_.plain_mode)
            std::cout << COLOR_BOLD << COLOR_YELLOW << "> " << COLOR_RESET;
        if (!std::getline(std::cin, prompt)) break;
        if (prompt == "quit") break;

        std::string full_prompt = prompt;
        if (memory_turns > 0 && !history.empty()) {
            std::string with_ctx = "PREV:\n";
            for (const auto& turn : history) {
                with_ctx += "user: " + turn.first + "\n";
                with_ctx += "wander: " + turn.second + "\n";
            }
            with_ctx += "NOW:\n" + prompt;
            full_prompt = with_ctx;
        }

        // A turn ending in the native structural lookup marker is routed by
        // SLESA policy to that cue only. Natural-language wording before the
        // cue is not part of the FLETTOHM sparse key, so including it would
        // shift the phrase hashes away from the key used at write time.
        std::string lookup_suffix, lookup_key;
        const bool structural_lookup =
            parse_structural_lookup(full_prompt, lookup_suffix, lookup_key);
        const std::string& gen_text = structural_lookup ? lookup_suffix : full_prompt;

        auto inp = tokenizer_.encode(gen_text);
        if (inp.empty()) {
            if (config_.plain_mode) std::cout << "<<READY>>\n" << std::flush;
            continue;
        }
        std::vector<int> gen(config_.max_tokens_sample);
        int len;
        const auto gen_t0 = std::chrono::steady_clock::now();

        if (use_so)
            len = model_so_.generate(inp.data(), static_cast<int>(inp.size()), gen.data(), config_.max_tokens_sample,
                                     config_.temperature, config_.top_p);
        else
            len = program_.generate(inp, gen, config_.max_tokens_sample, config_.temperature, config_.top_p);

        if (std::getenv("WANDER_DEBUG_TIMING")) {
            double ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - gen_t0).count();
            std::fprintf(stderr, "[timing] prompt_tokens=%zu gen_tokens=%d total_ms=%.1f per_tok_ms=%.1f\n",
                         inp.size(), len, ms,
                         len > 0 ? ms / double(len) : 0.0);
        }

        if (len < 0) len = 0;
        if (len > static_cast<int>(gen.size())) len = static_cast<int>(gen.size());

        // The plugin stops on EOS, but EOS has a visible token string. Decode
        // only up to that token so the plain line protocol exposes the answer,
        // not the control marker.
        size_t visible = 0;
        while (visible < static_cast<size_t>(len) &&
               gen[visible] != config_.f3_eos) {
            ++visible;
        }
        std::string decoded = tokenizer_.decode(
            std::vector<int>(gen.begin(), gen.begin() + visible));

        if (memory_turns > 0) {
            std::string reply = decoded;
            size_t marker = reply.find(eos_marker);
            if (marker != std::string::npos) reply.erase(marker);
            while (!reply.empty() && (reply.back() == '\n' || reply.back() == '\r' ||
                                      reply.back() == ' ' || reply.back() == '\t')) {
                reply.pop_back();
            }
            history.emplace_back(prompt, reply);
            while (history.size() > memory_turns) history.erase(history.begin());
        }

        if (config_.plain_mode) {
            plain_emit_generation(decoded);
        } else {
            std::cout << COLOR_GREEN << decoded << COLOR_RESET << std::endl;
        }

        const bool observe_enabled = config_.irtl_mode || []() {
            const char* value = std::getenv("WANDER_DISABLE_OBSERVE");
            return !(value && *value && std::strcmp(value, "0") != 0);
        }();
        std::string struct_key, struct_value;
        const bool structural_turn =
            use_so && model_so_.observe && observe_enabled &&
            parse_structural_fact(prompt, struct_key, struct_value);

        if (use_so && model_so_.observe && observe_enabled && len > 0 &&
            !structural_turn && !structural_lookup) {
            std::vector<int> obs;
            obs.reserve(inp.size() + static_cast<size_t>(len) + 1);
            obs.insert(obs.end(), inp.begin(), inp.end());
            obs.insert(obs.end(), gen.begin(), gen.begin() + len);
            obs.push_back('\n');

            std::vector<int> oi(obs.begin(), obs.end() - 1);
            std::vector<int> ot(obs.begin() + 1, obs.end());
            std::vector<int> om(oi.size(), 1);
            ModelMetrics m{};
            model_so_.observe(oi.data(), ot.data(), om.data(), static_cast<int>(oi.size()),
                              irtl_lr, &m);
        }

        // Structural-memory write protocol. A user turn of the form
        // SM_DEF KEY=value SM_END is stored again as a lookup sequence so the
        // value is associated with SM_LOOK KEY SM_ENDL. No gradient is used;
        // this is only a deterministic re-encoding of the user's own fact.
        if (structural_turn) {
            if (std::getenv("WANDER_DEBUG_STRUCT"))
                std::fprintf(stderr, "[struct-write] key=%s value=%s\n",
                             struct_key.c_str(), struct_value.c_str());
            std::string canonical =
                kStructuralDef + " " + struct_key + "=" + struct_value + " " +
                kStructuralEnd + " " + kStructuralLook + struct_key + kStructuralEndLook;
            auto prefix = tokenizer_.encode(canonical);
            auto val = tokenizer_.encode(struct_value);
            if (!prefix.empty() && !val.empty()) {
                std::vector<int> seq = prefix;
                seq.insert(seq.end(), val.begin(), val.end());
                std::vector<int> oi(seq.begin(), seq.end() - 1);
                std::vector<int> ot(seq.begin() + 1, seq.end());
                std::vector<int> om(oi.size(), 1);
                ModelMetrics m{};
                model_so_.observe(oi.data(), ot.data(), om.data(),
                                  static_cast<int>(oi.size()),
                                  irtl_lr, &m);
            }
        }

        if (use_so && config_.autosave) {
            std::string path = config_.autosave_path;
            if (path.empty()) path = config_.model_path.empty() ? "autosave.uleat" : config_.model_path;
            model_so_.save(path.c_str());
            irtl_since_save = 0;
        }
        if (use_so && config_.irtl_mode) {
            irtl_dirty = true;
            ++irtl_since_save;
            if (config_.irtl_save_every > 0 && irtl_since_save >= config_.irtl_save_every) {
                model_so_.save(irtl_path.c_str());
                irtl_since_save = 0;
            }
        }
    }
    if (use_so && config_.irtl_mode && irtl_dirty) {
        model_so_.save(irtl_path.c_str());
        if (!config_.plain_mode)
            std::cout << COLOR_CYAN << "[Core] " << COLOR_RESET << "IRTL: saved on exit -> " << irtl_path << "\n";
    }
}

void UzaLEATCore::diagnose() {
    try {
        if (!prepare_tokenizer()) return;
        if (config_.model_so_path.empty()) {
            std::cerr << "Error: --diag needs --model-so\n";
            failed_ = true;
            return;
        }
        if (!load_model_so(config_.model_so_path)) {
            failed_ = true;
            return;
        }

        apply_wander_v32_config(model_so_, config_);
        model_so_.init(config_.hidden_size, config_.num_layers, config_.vocab_size,
                       config_.context_size, config_.tt_rank, config_.num_experts,
                       config_.window_size, config_.update_interval);
        if (!config_.model_path.empty() && std::ifstream(config_.model_path).good())
            model_so_.load(config_.model_path.c_str());

        if (!model_so_.probe_logits) {
            std::cerr << "Error: model plugin has no forward diagnostic export\n";
            failed_ = true;
            return;
        }

        StreamingDataset dataset(config_.data_path, config_.shuffle_buffer);
        ForwardDiag d;
        std::vector<float> logits(size_t(config_.vocab_size));
        int records = 0;
        std::pair<std::string, std::string> ex;
        while (dataset.next(ex)) {
            if (config_.diag_limit > 0 && records >= config_.diag_limit) break;
            ++records;

            auto inp_tok = tokenizer_.encode(ex.first);
            auto out_tok = tokenizer_.encode(ex.second);
            if (inp_tok.empty() || out_tok.empty()) continue;
            std::vector<int> full_tok = inp_tok;
            full_tok.insert(full_tok.end(), out_tok.begin(), out_tok.end());
            if (full_tok.size() < 2) continue;
            size_t seq_len = std::min(full_tok.size() - 1, config_.context_size);

            for (size_t i = 0; i < seq_len; ++i) {
                if (i + 1 < inp_tok.size()) continue;  // output half only
                int probe_rc = 0;
                if (model_so_.probe_logits_prompt) {
                    int pn = static_cast<int>(std::min<size_t>(
                        inp_tok.size(), i + 1));
                    probe_rc = model_so_.probe_logits_prompt(
                        full_tok.data(), static_cast<int>(i + 1), pn,
                        logits.data(), static_cast<int>(logits.size()));
                } else {
                    probe_rc = model_so_.probe_logits(
                        full_tok.data(), static_cast<int>(i + 1),
                        logits.data(), static_cast<int>(logits.size()));
                }
                if (probe_rc > 0) {
                    accumulate_forward_diag(logits.data(),
                                            static_cast<int>(logits.size()),
                                            full_tok[i + 1], config_.f3_eos, d);
                }
            }
        }

        std::cout << "=== forward-only diagnostic ===\n"
                  << "records=" << records
                  << " token_probes=" << d.n << "\n";
        if (d.n > 0) {
            const double n = double(d.n);
            std::cout << std::fixed << std::setprecision(6)
                      << "top1=" << double(d.top1) / n << "\n"
                      << "top5=" << double(d.top5) / n << "\n"
                      << "top10=" << double(d.top10) / n << "\n"
                      << "mrr=" << d.reciprocal_rank_sum / n << "\n"
                      << "mean_rank=" << std::setprecision(1)
                      << d.rank_sum / n << "\n"
                      << std::setprecision(6)
                      << "mean_best_logit=" << d.best_score_sum / n << "\n"
                      << "mean_target_logit=" << d.target_score_sum / n << "\n"
                      << "mean_top1_margin="
                      << (d.best_score_sum - d.target_score_sum) / n << "\n"
                      << "logit_rms=" << std::sqrt(d.square_sum / n) << "\n"
                      << "min_logit=" << d.min_logit << "\n"
                      << "max_logit=" << d.max_logit << "\n"
                      << "nan_count=" << d.nan_count
                      << " inf_count=" << d.inf_count << "\n"
                      << "raw_nll_uncalibrated=" << d.nll_sum / n << "\n";
        }
        std::cout << "Rank metrics are the honest diagnostic; raw_nll is "
                     "uncalibrated because no softmax temperature or gradient "
                     "is learned. No gradient was computed or applied.\n";
    } catch (const std::exception& e) {
        std::cerr << "[Core] diagnostic failed: " << e.what() << "\n";
        failed_ = true;
    }
}

int UzaLEATCore::run() {
    if (config_.diag_mode) diagnose();
    else if (config_.train_mode) train();
    else if (config_.chat_mode) chat();
    else if (config_.serve_mode) return serve();
    else return 1;

    return failed_ ? 1 : 0;
}

} // namespace uzaleat
