#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <cstdint>
#include <string>
#include <vector>
#include <unordered_set>
#include <unordered_map>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <algorithm>

namespace {

bool ends_with(const std::string& s, const std::string& suf) {
    return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

std::string shq(const std::string& s) {
    std::string o = "'";
    for (char c : s) { if (c == '\'') o += "'\\''"; else o += c; }
    o += "'";
    return o;
}

struct Reader {
    FILE* pipe = nullptr;
    std::ifstream file;

    bool open(const std::string& path) {
        if (ends_with(path, ".gz")) {
            pipe = popen(("gzip -dc " + shq(path)).c_str(), "r");
            return pipe != nullptr;
        }
        if (ends_with(path, ".zst") || ends_with(path, ".zstd")) {
            pipe = popen(("zstd -dc -T0 " + shq(path)).c_str(), "r");
            return pipe != nullptr;
        }
        file.open(path, std::ios::binary);
        return file.is_open();
    }

    bool line(std::string& out) {
        out.clear();
        if (pipe) {
            char buf[65536];
            while (fgets(buf, sizeof(buf), pipe)) {
                out += buf;
                if (!out.empty() && out.back() == '\n') { out.pop_back(); return true; }
            }
            return !out.empty();
        }
        return static_cast<bool>(std::getline(file, out));
    }

    void close() {
        if (pipe) { pclose(pipe); pipe = nullptr; }
        if (file.is_open()) file.close();
    }
};

void append_utf8(std::string& o, uint32_t cp) {
    if (cp < 0x80) o += static_cast<char>(cp);
    else if (cp < 0x800) {
        o += static_cast<char>(0xC0 | (cp >> 6));
        o += static_cast<char>(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
        o += static_cast<char>(0xE0 | (cp >> 12));
        o += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        o += static_cast<char>(0x80 | (cp & 0x3F));
    } else {
        o += static_cast<char>(0xF0 | (cp >> 18));
        o += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
        o += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        o += static_cast<char>(0x80 | (cp & 0x3F));
    }
}

uint32_t hex4(const std::string& s, size_t p) {
    uint32_t v = 0;
    for (size_t i = 0; i < 4 && p + i < s.size(); ++i) {
        char c = s[p + i];
        uint32_t d;
        if (c >= '0' && c <= '9') d = static_cast<uint32_t>(c - '0');
        else if (c >= 'a' && c <= 'f') d = static_cast<uint32_t>(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') d = static_cast<uint32_t>(c - 'A' + 10);
        else return 0xFFFFFFFFu;
        v = (v << 4) | d;
    }
    return v;
}

bool json_string(const std::string& s, size_t start, std::string& out, size_t& end) {
    if (start >= s.size() || s[start] != '"') return false;
    out.clear();
    size_t i = start + 1;
    while (i < s.size()) {
        char c = s[i];
        if (c == '"') { end = i + 1; return true; }
        if (c == '\\') {
            if (i + 1 >= s.size()) return false;
            char e = s[++i];
            switch (e) {
                case 'n': out += '\n'; break;
                case 'r': out += '\r'; break;
                case 't': out += '\t'; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case '/': out += '/'; break;
                case '"': out += '"'; break;
                case '\\': out += '\\'; break;
                case 'u': {
                    uint32_t cp = hex4(s, i + 1);
                    if (cp == 0xFFFFFFFFu) return false;
                    i += 4;
                    if (cp >= 0xD800 && cp <= 0xDBFF && i + 6 < s.size() && s[i + 1] == '\\' && s[i + 2] == 'u') {
                        uint32_t lo = hex4(s, i + 3);
                        if (lo >= 0xDC00 && lo <= 0xDFFF) {
                            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                            i += 6;
                        }
                    }
                    append_utf8(out, cp);
                    break;
                }
                default: return false;
            }
            ++i;
        } else {
            out += c;
            ++i;
        }
    }
    return false;
}

std::vector<std::string> json_keys(const std::string& s) {
    std::vector<std::string> keys;
    int depth = 0;
    bool in_str = false;
    bool esc = false;
    size_t i = 0;
    while (i < s.size()) {
        char c = s[i];
        if (in_str) {
            if (esc) esc = false;
            else if (c == '\\') esc = true;
            else if (c == '"') in_str = false;
            ++i;
            continue;
        }
        if (c == '"') {
            size_t end = 0;
            std::string tok;
            if (!json_string(s, i, tok, end)) break;
            size_t q = end;
            while (q < s.size() && (s[q] == ' ' || s[q] == '\t' || s[q] == '\n' || s[q] == '\r')) ++q;
            if (depth == 1 && q < s.size() && s[q] == ':') keys.push_back(tok);
            i = end;
            continue;
        }
        if (c == '{' || c == '[') depth++;
        else if (c == '}' || c == ']') depth--;
        ++i;
    }
    return keys;
}

bool json_get(const std::string& s, const std::string& key, std::string& out) {
    std::string pat = "\"" + key + "\"";
    size_t p = 0;
    while (true) {
        p = s.find(pat, p);
        if (p == std::string::npos) return false;
        size_t q = p + pat.size();
        while (q < s.size() && (s[q] == ' ' || s[q] == '\t' || s[q] == '\n' || s[q] == '\r')) ++q;
        if (q < s.size() && s[q] == ':') {
            ++q;
            while (q < s.size() && (s[q] == ' ' || s[q] == '\t' || s[q] == '\n' || s[q] == '\r')) ++q;
            size_t end = 0;
            if (json_string(s, q, out, end)) return true;
            return false;
        }
        p = q;
    }
}

bool extract_object(std::string& acc, std::string& obj) {
    size_t start = acc.find('{');
    if (start == std::string::npos) { acc.clear(); return false; }
    int depth = 0;
    bool in_str = false;
    bool esc = false;
    for (size_t i = start; i < acc.size(); ++i) {
        char c = acc[i];
        if (in_str) {
            if (esc) esc = false;
            else if (c == '\\') esc = true;
            else if (c == '"') in_str = false;
            continue;
        }
        if (c == '"') in_str = true;
        else if (c == '{') depth++;
        else if (c == '}') {
            depth--;
            if (depth == 0) {
                obj = acc.substr(start, i - start + 1);
                acc.erase(0, i + 1);
                return true;
            }
        }
    }
    if (start > 0) acc.erase(0, start);
    return false;
}

struct Records {
    Reader r;
    bool array_mode = false;
    bool started = false;
    std::string acc;
    std::string pending;

    bool next(std::string& rec) {
        while (true) {
            if (!array_mode) {
                if (!pending.empty()) { rec = pending; pending.clear(); return true; }
                std::string line;
                if (!r.line(line)) return false;
                if (!started) {
                    size_t p = line.find_first_not_of(" \t\r\n");
                    if (p == std::string::npos) continue;
                    started = true;
                    if (line[p] == '[') { array_mode = true; acc = line.substr(p + 1); }
                    else { pending = line; continue; }
                } else {
                    if (line.find_first_not_of(" \t\r\n") == std::string::npos) continue;
                    rec = line;
                    return true;
                }
            }
            if (extract_object(acc, rec)) return true;
            std::string line;
            if (!r.line(line)) return false;
            acc += line;
            acc += '\n';
        }
    }
};

uint64_t fnv(const std::string& s) {
    uint64_t h = 1469598103934665603ULL;
    for (unsigned char c : s) { h ^= c; h *= 1099511628211ULL; }
    return h;
}

std::string normalize(const std::string& s) {
    std::string o;
    o.reserve(s.size());
    bool sp = false;
    for (char c : s) {
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') { sp = true; continue; }
        if (sp && !o.empty()) o += ' ';
        sp = false;
        o += c;
    }
    return o;
}

uint64_t simhash(const std::string& s) {
    int acc[64] = {0};
    std::vector<std::string> tok;
    std::string cur;
    for (char c : s) {
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
            if (!cur.empty()) { tok.push_back(cur); cur.clear(); }
        } else cur += c;
    }
    if (!cur.empty()) tok.push_back(cur);
    if (tok.size() < 5) return fnv(s);
    for (size_t i = 0; i + 5 <= tok.size(); ++i) {
        std::string g;
        for (size_t j = 0; j < 5; ++j) { g += tok[i + j]; g += ' '; }
        uint64_t h = fnv(g);
        for (int b = 0; b < 64; ++b) acc[b] += ((h >> b) & 1ULL) ? 1 : -1;
    }
    uint64_t out = 0;
    for (int b = 0; b < 64; ++b) if (acc[b] > 0) out |= (1ULL << b);
    return out;
}

int popcnt64(uint64_t v) {
    int n = 0;
    while (v) { v &= v - 1; ++n; }
    return n;
}

std::string json_escape(const std::string& s) {
    static const char hex[] = "0123456789abcdef";
    std::string o;
    o.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            case '\b': o += "\\b"; break;
            case '\f': o += "\\f"; break;
            default:
                if (c < 0x20) { o += "\\u00"; o += hex[(c >> 4) & 15]; o += hex[c & 15]; }
                else o += static_cast<char>(c);
        }
    }
    return o;
}

std::vector<std::string> split_csv(const std::string& s) {
    std::vector<std::string> o;
    std::string cur;
    for (char c : s) {
        if (c == ',') { if (!cur.empty()) o.push_back(cur); cur.clear(); }
        else cur += c;
    }
    if (!cur.empty()) o.push_back(cur);
    return o;
}

std::string first_field(const std::string& rec, const std::vector<std::string>& keys) {
    std::string v;
    for (const auto& k : keys) {
        if (json_get(rec, k, v) && !v.empty()) return v;
    }
    return {};
}

void usage() {
    std::cout <<
        "Usage: uleat_data --in PATH [--in PATH ...] --out FILE [options]\n"
        "Options:\n"
        "  --mode base|instruct   record layout (default base)\n"
        "  --text-fields CSV      text keys (default text,content,code,source)\n"
        "  --instr-fields CSV     instruction keys (default instruction,question,prompt,problem,query,task)\n"
        "  --extra-fields CSV     extra input keys (default input,context)\n"
        "  --resp-fields CSV      response keys (default output,response,answer,solution,completion)\n"
        "  --lang-field NAME      language key (default language)\n"
        "  --langs CSV            keep only these languages\n"
        "  --min-chars N          minimum text length (default 64)\n"
        "  --max-chars N          maximum text length (default 200000)\n"
        "  --max-nonascii F       maximum non-ASCII ratio (default 0.30)\n"
        "  --max-bytes N          stop after N output bytes (default 10000000000)\n"
        "  --no-near-dedup        disable SimHash near-duplicate filter\n"
        "  --dump-keys N          print top-level keys of N records and exit\n"
        "  --ext CSV              file extensions to scan (default .jsonl,.json,.txt,.gz,.zst,.zstd)\n";
}

}

int main(int argc, char** argv) {
    std::vector<std::string> inputs;
    std::string out_path;
    std::string mode = "base";
    std::vector<std::string> text_keys = {"text", "content", "code", "source"};
    std::vector<std::string> instr_keys = {"instruction", "question", "prompt", "problem", "query", "task"};
    std::vector<std::string> extra_keys = {"input", "context"};
    std::vector<std::string> resp_keys = {"output", "response", "answer", "solution", "completion"};
    std::string lang_field = "language";
    std::vector<std::string> langs;
    size_t min_chars = 64;
    size_t max_chars = 200000;
    double max_nonascii = 0.30;
    uint64_t max_bytes = 10000000000ULL;
    bool near_dedup = true;
    size_t dump_keys = 0;
    std::vector<std::string> exts = {".jsonl", ".json", ".txt", ".gz", ".zst", ".zstd"};

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? std::string(argv[++i]) : std::string(); };
        if (a == "--in") inputs.push_back(next());
        else if (a == "--out") out_path = next();
        else if (a == "--mode") mode = next();
        else if (a == "--text-fields") text_keys = split_csv(next());
        else if (a == "--instr-fields") instr_keys = split_csv(next());
        else if (a == "--extra-fields") extra_keys = split_csv(next());
        else if (a == "--resp-fields") resp_keys = split_csv(next());
        else if (a == "--lang-field") lang_field = next();
        else if (a == "--langs") langs = split_csv(next());
        else if (a == "--min-chars") min_chars = std::strtoull(next().c_str(), nullptr, 10);
        else if (a == "--max-chars") max_chars = std::strtoull(next().c_str(), nullptr, 10);
        else if (a == "--max-nonascii") max_nonascii = std::strtod(next().c_str(), nullptr);
        else if (a == "--max-bytes") max_bytes = std::strtoull(next().c_str(), nullptr, 10);
        else if (a == "--no-near-dedup") near_dedup = false;
        else if (a == "--dump-keys") dump_keys = std::strtoull(next().c_str(), nullptr, 10);
        else if (a == "--ext") exts = split_csv(next());
        else if (a == "--help") { usage(); return 0; }
    }

    if (inputs.empty() || (out_path.empty() && dump_keys == 0)) { usage(); return 1; }

    std::vector<std::string> files;
    bool bad_input = false;
    for (const auto& in : inputs) {
        std::error_code ec;
        if (!std::filesystem::exists(in, ec) || ec) {
            std::cerr << "Input path does not exist: " << in << "\n";
            bad_input = true;
            continue;
        }
        if (std::filesystem::is_directory(in, ec)) {
            size_t before = files.size();
            for (auto it = std::filesystem::recursive_directory_iterator(in, ec);
                 it != std::filesystem::recursive_directory_iterator(); it.increment(ec)) {
                if (ec) break;
                if (!it->is_regular_file(ec)) continue;
                std::string p = it->path().string();
                for (const auto& e : exts) if (ends_with(p, e)) { files.push_back(p); break; }
            }
            if (files.size() == before) {
                std::cerr << "No supported files in directory: " << in << "\n";
                bad_input = true;
            }
        } else {
            files.push_back(in);
        }
    }
    if (bad_input || files.empty()) {
        std::cerr << "Nothing to process\n";
        return 1;
    }
    std::sort(files.begin(), files.end());

    if (dump_keys > 0) {
        size_t printed = 0;
        for (const auto& path : files) {
            if (printed >= dump_keys) break;
            Records recs;
            if (!recs.r.open(path)) continue;
            std::string rec;
            while (printed < dump_keys && recs.next(rec)) {
                std::cout << path << " record " << printed << " keys:";
                for (const auto& k : json_keys(rec)) std::cout << " " << k;
                std::cout << "\n";
                printed++;
            }
            recs.r.close();
        }
        return 0;
    }

    std::filesystem::path op(out_path);
    if (op.has_parent_path()) {
        std::error_code pec;
        std::filesystem::create_directories(op.parent_path(), pec);
    }
    std::ofstream out(out_path, std::ios::binary);
    if (!out) {
        std::cerr << "Cannot open output file: " << out_path << " (" << std::strerror(errno) << ")\n";
        return 1;
    }

    std::unordered_set<uint64_t> exact;
    std::unordered_map<uint64_t, uint64_t> bands;
    exact.reserve(1 << 20);
    bands.reserve(1 << 20);

    uint64_t read_docs = 0, kept = 0, dup_exact = 0, dup_near = 0, filtered = 0, out_bytes = 0;

    for (const auto& path : files) {
        if (out_bytes >= max_bytes) break;
        Records recs;
        if (!recs.r.open(path)) { std::cerr << "Skip: " << path << "\n"; continue; }
        std::string rec;
        while (recs.next(rec)) {
            if (out_bytes >= max_bytes) break;
            read_docs++;

            if (!langs.empty()) {
                std::string lv;
                if (json_get(rec, lang_field, lv)) {
                    if (std::find(langs.begin(), langs.end(), lv) == langs.end()) { filtered++; continue; }
                }
            }

            std::string input, output;
            if (mode == "instruct") {
                input = first_field(rec, instr_keys);
                std::string extra = first_field(rec, extra_keys);
                if (!extra.empty()) { input += "\n\n"; input += extra; }
                output = first_field(rec, resp_keys);
            } else {
                std::string text = first_field(rec, text_keys);
                if (text.empty() && !rec.empty() && rec[0] != '{') text = rec;
                if (text.empty()) { filtered++; continue; }
                size_t nl = text.find('\n');
                if (nl == std::string::npos || nl < 8) nl = std::min<size_t>(32, text.size() / 4);
                if (nl == 0) { filtered++; continue; }
                input = text.substr(0, nl);
                output = text.substr(nl);
            }

            if (input.empty() || output.empty()) { filtered++; continue; }
            size_t total = input.size() + output.size();
            if (total < min_chars || total > max_chars) { filtered++; continue; }

            size_t nonascii = 0;
            for (unsigned char c : input) if (c > 127) nonascii++;
            for (unsigned char c : output) if (c > 127) nonascii++;
            if (static_cast<double>(nonascii) > max_nonascii * static_cast<double>(total)) { filtered++; continue; }

            std::string norm = normalize(input + "\n" + output);
            uint64_t h = fnv(norm);
            if (!exact.insert(h).second) { dup_exact++; continue; }

            if (near_dedup) {
                uint64_t sh = simhash(norm);
                bool near = false;
                for (int b = 0; b < 4 && !near; ++b) {
                    uint64_t key = (static_cast<uint64_t>(b) << 48) | ((sh >> (b * 16)) & 0xFFFFULL);
                    auto it = bands.find(key);
                    if (it != bands.end()) {
                        if (popcnt64(it->second ^ sh) <= 3) near = true;
                    } else {
                        bands.emplace(key, sh);
                    }
                }
                if (near) { dup_near++; continue; }
            }

            std::string line = "{\"input\":\"" + json_escape(input) + "\",\"output\":\"" + json_escape(output) + "\"}\n";
            out.write(line.data(), static_cast<std::streamsize>(line.size()));
            out_bytes += line.size();
            kept++;

            if (kept % 100000 == 0) {
                std::cerr << "kept " << kept << " docs, " << (out_bytes / (1024 * 1024)) << " MiB\n";
            }
        }
        recs.r.close();
        std::cerr << "done " << path << "\n";
    }

    out.close();
    std::cout << "read " << read_docs << "\nkept " << kept << "\nfiltered " << filtered
              << "\nexact duplicates " << dup_exact << "\nnear duplicates " << dup_near
              << "\noutput bytes " << out_bytes << "\n";
    return 0;
}
