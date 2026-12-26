// serve_bridge.cpp — OpenAI-compatible HTTP API over the loaded model plugin.
//
// Additive `--serve [--port N]` mode: wraps the same model .so / tokenizer
// machinery as --chat and exposes POST /v1/chat/completions and
// POST /v1/completions (plus GET /v1/models), so tools like the OpenCode CLI
// can use any uzaLEAT-launched model through a standard provider config:
//
//   provider.uzaLEAT: npm "@ai-sdk/openai-compatible",
//                     baseURL "http://127.0.0.1:<port>/v1", apiKey "local"
//
// Requests are handled sequentially: plugin session state is single-session
// (prefix KV/GDN state lives in the plugin), so concurrent clients would race.
// Generation itself is blocking; for stream=true the reply is emitted as SSE
// token deltas after generation completes (the client still renders it
// incrementally). No existing chat/train/diag behavior is changed.
#include "uzaleat_core.hpp"

#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cctype>
#include <fcntl.h>
#include <thread>
#include <mutex>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iostream>

namespace uzaleat {
namespace {

// ---------- minimal JSON helpers (client bodies are well-formed) ----------
std::string jsonEscape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    size_t i = 0;
    while (i < s.size()) {
        unsigned char c = (unsigned char)s[i];
        if (c >= 0x80) {
            int need = (c >= 0xF0) ? 3 : (c >= 0xE0) ? 2 : (c >= 0xC0) ? 1 : -1;
            bool ok = need >= 0 && i + (size_t)need < s.size();
            for (int k = 1; ok && k <= need; ++k) {
                unsigned char cc = (unsigned char)s[i + k];
                if ((cc & 0xC0) != 0x80) ok = false;
            }
            if (ok) { out.append(s, i, (size_t)need + 1); i += (size_t)need + 1; }
            else { out += "\\ufffd"; i += 1; }
            continue;
        }
        ++i;
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else out += (char)c;
        }
    }
    return out;
}

void appendUtf8(std::string& out, uint32_t cp) {
    if (cp < 0x80) out += (char)cp;
    else if (cp < 0x800) {
        out += (char)(0xC0 | (cp >> 6));
        out += (char)(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
        out += (char)(0xE0 | (cp >> 12));
        out += (char)(0x80 | ((cp >> 6) & 0x3F));
        out += (char)(0x80 | (cp & 0x3F));
    } else {
        out += (char)(0xF0 | (cp >> 18));
        out += (char)(0x80 | ((cp >> 12) & 0x3F));
        out += (char)(0x80 | ((cp >> 6) & 0x3F));
        out += (char)(0x80 | (cp & 0x3F));
    }
}

// Parse a JSON string at s[i]=='"'; advances i past the closing quote.
bool parseJsonString(const std::string& s, size_t& i, std::string& out) {
    if (i >= s.size() || s[i] != '"') return false;
    i++;
    out.clear();
    while (i < s.size()) {
        char c = s[i++];
        if (c == '"') return true;
        if (c == '\\' && i < s.size()) {
            char e = s[i++];
            switch (e) {
                case 'n': out += '\n'; break;
                case 't': out += '\t'; break;
                case 'r': out += '\r'; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'u': {
                    uint32_t cp = 0;
                    for (int k = 0; k < 4 && i < s.size(); k++) {
                        char h = s[i++];
                        cp <<= 4;
                        if (h >= '0' && h <= '9') cp |= (uint32_t)(h - '0');
                        else if (h >= 'a' && h <= 'f') cp |= (uint32_t)(h - 'a' + 10);
                        else if (h >= 'A' && h <= 'F') cp |= (uint32_t)(h - 'A' + 10);
                    }
                    if (cp >= 0xD800 && cp <= 0xDBFF && i + 1 < s.size() && s[i] == '\\' && s[i + 1] == 'u') {
                        i += 2;
                        uint32_t lo = 0;
                        for (int k = 0; k < 4 && i < s.size(); k++) {
                            char h = s[i++];
                            lo <<= 4;
                            if (h >= '0' && h <= '9') lo |= (uint32_t)(h - '0');
                            else if (h >= 'a' && h <= 'f') lo |= (uint32_t)(h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') lo |= (uint32_t)(h - 'A' + 10);
                        }
                        if (lo >= 0xDC00 && lo <= 0xDFFF) cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    }
                    appendUtf8(out, cp);
                    break;
                }
                default: out += e; break;
            }
        } else out += c;
    }
    return false;
}

bool extractStr(const std::string& obj, const std::string& key, std::string& out) {
    std::string needle = "\"" + key + "\"";
    size_t p = obj.find(needle);
    if (p == std::string::npos) return false;
    p = obj.find(':', p + needle.size());
    if (p == std::string::npos) return false;
    p++;
    while (p < obj.size() && (obj[p] == ' ' || obj[p] == '\t')) p++;
    return parseJsonString(obj, p, out);
}

std::vector<std::string> extractAllStr(const std::string& obj, const std::string& key) {
    std::vector<std::string> vals;
    std::string needle = "\"" + key + "\"";
    size_t from = 0;
    while (true) {
        size_t p = obj.find(needle, from);
        if (p == std::string::npos) break;
        p = obj.find(':', p + needle.size());
        if (p == std::string::npos) break;
        p++;
        while (p < obj.size() && (obj[p] == ' ' || obj[p] == '\t')) p++;
        std::string v;
        if (parseJsonString(obj, p, v)) vals.push_back(v);
        from = p;
    }
    return vals;
}

bool extractLong(const std::string& obj, const std::string& key, long& out) {
    std::string needle = "\"" + key + "\"";
    size_t p = obj.find(needle);
    if (p == std::string::npos) return false;
    p = obj.find(':', p + needle.size());
    if (p == std::string::npos) return false;
    out = std::strtol(obj.c_str() + p + 1, nullptr, 10);
    return true;
}

bool extractDouble(const std::string& obj, const std::string& key, double& out) {
    std::string needle = "\"" + key + "\"";
    size_t p = obj.find(needle);
    if (p == std::string::npos) return false;
    p = obj.find(':', p + needle.size());
    if (p == std::string::npos) return false;
    out = std::strtod(obj.c_str() + p + 1, nullptr);
    return true;
}

bool extractBool(const std::string& obj, const std::string& key, bool& out) {
    std::string needle = "\"" + key + "\"";
    size_t p = obj.find(needle);
    if (p == std::string::npos) return false;
    p = obj.find(':', p + needle.size());
    if (p == std::string::npos) return false;
    p++;
    while (p < obj.size() && (obj[p] == ' ' || obj[p] == '\t')) p++;
    if (obj.compare(p, 4, "true") == 0) { out = true; return true; }
    if (obj.compare(p, 5, "false") == 0) { out = false; return true; }
    return false;
}

// Split a JSON array text into top-level object substrings (string-aware).
std::vector<std::string> splitObjects(const std::string& s) {
    std::vector<std::string> objs;
    size_t i = 0;
    while (i < s.size()) {
        size_t open = s.find('{', i);
        if (open == std::string::npos) break;
        int depth = 0;
        bool inStr = false, esc = false;
        size_t j = open;
        for (; j < s.size(); j++) {
            char c = s[j];
            if (inStr) {
                if (esc) esc = false;
                else if (c == '\\') esc = true;
                else if (c == '"') inStr = false;
            } else if (c == '"') inStr = true;
            else if (c == '{') depth++;
            else if (c == '}' && --depth == 0) { j++; break; }
        }
        objs.push_back(s.substr(open, j - open));
        i = j;
    }
    return objs;
}

struct ChatMsg { std::string role; std::string content; };

std::vector<ChatMsg> parseMessages(const std::string& body) {
    std::vector<ChatMsg> msgs;
    size_t p = body.find("\"messages\"");
    if (p == std::string::npos) return msgs;
    p = body.find('[', p);
    if (p == std::string::npos) return msgs;
    for (auto& obj : splitObjects(body.substr(p))) {
        ChatMsg m;
        extractStr(obj, "role", m.role);
        if (!extractStr(obj, "content", m.content)) {
            // content-part arrays: [{"type":"text","text":"..."}]
            for (auto& t : extractAllStr(obj, "text")) m.content += t;
        }
        if (m.role.empty()) m.role = "user";
        msgs.push_back(std::move(m));
    }
    return msgs;
}

// ---------- HTTP ----------
bool sendAll(int fd, const std::string& s) {
    size_t sent = 0;
    while (sent < s.size()) {
        ssize_t n = ::send(fd, s.data() + sent, s.size() - sent, MSG_NOSIGNAL);
        if (n <= 0) return false;
        sent += (size_t)n;
    }
    return true;
}

std::string httpHead(int code, const std::string& ctype, size_t len) {
    const char* reason = code == 200 ? "OK" : code == 400 ? "Bad Request" : code == 404 ? "Not Found" : "Error";
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n",
                  code, reason, ctype.c_str(), len);
    return buf;
}

bool readRequest(int fd, std::string& method, std::string& path, std::string& body) {
    std::string data;
    char buf[16384];
    size_t needBody = std::string::npos;
    while (true) {
        if (needBody == std::string::npos) {
            size_t he = data.find("\r\n\r\n");
            if (he != std::string::npos) {
                std::string head = data.substr(0, he);
                long cl = 0;
                extractLong(head, "Content-Length", cl); // header, not JSON: key differs
                if (cl == 0) {
                    size_t p = head.find("Content-Length:");
                    if (p != std::string::npos) cl = std::strtol(head.c_str() + p + 15, nullptr, 10);
                }
                if (cl < 0 || cl > 64 * 1024 * 1024) return false;
                needBody = he + 4 + (size_t)cl;
            }
        }
        if (needBody != std::string::npos && data.size() >= needBody) break;
        if (data.size() > 64 * 1024 * 1024) return false;
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) return false;
        data.append(buf, (size_t)n);
    }
    size_t sp1 = data.find(' ');
    size_t sp2 = sp1 == std::string::npos ? sp1 : data.find(' ', sp1 + 1);
    if (sp1 == std::string::npos || sp2 == std::string::npos) return false;
    method = data.substr(0, sp1);
    path = data.substr(sp1 + 1, sp2 - sp1 - 1);
    size_t bodyStart = data.find("\r\n\r\n") + 4;
    body = data.substr(bodyStart, needBody - bodyStart);
    return true;
}

std::string roleLabel(const std::string& role) {
    if (role == "system") return "System";
    if (role == "assistant") return "Assistant";
    if (role == "tool") return "Tool";
    return "User";
}

// Raw JSON value for a key: string values are decoded, objects/arrays kept raw.
bool extractRawValue(const std::string& obj, const std::string& key, std::string& out, bool& wasString) {
    std::string needle = "\"" + key + "\"";
    size_t p = obj.find(needle);
    if (p == std::string::npos) return false;
    p = obj.find(':', p + needle.size());
    if (p == std::string::npos) return false;
    p++;
    while (p < obj.size() && (obj[p] == ' ' || obj[p] == '\t' || obj[p] == '\n' || obj[p] == '\r')) p++;
    if (p >= obj.size()) return false;
    if (obj[p] == '"') { wasString = true; return parseJsonString(obj, p, out); }
    wasString = false;
    if (obj[p] == '{' || obj[p] == '[') {
        int depth = 0;
        bool inStr = false, esc = false;
        size_t j = p;
        for (; j < obj.size(); j++) {
            char c = obj[j];
            if (inStr) {
                if (esc) esc = false;
                else if (c == '\\') esc = true;
                else if (c == '"') inStr = false;
            } else if (c == '"') inStr = true;
            else if (c == '{' || c == '[') depth++;
            else if ((c == '}' || c == ']') && --depth == 0) { j++; break; }
        }
        out = obj.substr(p, j - p);
        return true;
    }
    size_t j = p;
    while (j < obj.size() && obj[j] != ',' && obj[j] != '}' && obj[j] != ']') j++;
    out = obj.substr(p, j - p);
    return true;
}

struct ToolSpec { std::string name, desc, params; };

std::vector<ToolSpec> parseTools(const std::string& body) {
    std::vector<ToolSpec> tools;
    size_t p = body.find("\"tools\"");
    if (p == std::string::npos) return tools;
    p = body.find('[', p);
    if (p == std::string::npos) return tools;
    for (auto& obj : splitObjects(body.substr(p))) {
        ToolSpec t;
        extractStr(obj, "name", t.name);
        extractStr(obj, "description", t.desc);
        bool ws = false;
        extractRawValue(obj, "parameters", t.params, ws);
        if (!t.name.empty()) tools.push_back(std::move(t));
    }
    return tools;
}

// Find a tool-call JSON object in completion text: {"tool"|"name": "...", "arguments"|"input": ...}
bool findToolCall(const std::string& text, const std::vector<ToolSpec>& tools,
                  std::string& name, std::string& argsJson, std::string& prefix) {
    for (size_t open = text.find('{'); open != std::string::npos; open = text.find('{', open + 1)) {
        int depth = 0;
        bool inStr = false, esc = false;
        size_t j = open;
        for (; j < text.size(); j++) {
            char c = text[j];
            if (inStr) {
                if (esc) esc = false;
                else if (c == '\\') esc = true;
                else if (c == '"') inStr = false;
            } else if (c == '"') inStr = true;
            else if (c == '{') depth++;
            else if (c == '}' && --depth == 0) { j++; break; }
        }
        std::string cand = text.substr(open, j - open);
        std::string nm;
        if (!extractStr(cand, "tool", nm)) extractStr(cand, "name", nm);
        if (nm.empty()) continue;
        bool known = tools.empty();
        for (auto& t : tools) if (t.name == nm) known = true;
        if (!known) continue;
        std::string raw; bool wasStr = false;
        if (!extractRawValue(cand, "arguments", raw, wasStr) &&
            !extractRawValue(cand, "input", raw, wasStr) &&
            !extractRawValue(cand, "args", raw, wasStr)) continue;
        name = nm;
        argsJson = raw;
        prefix = text.substr(0, open);
        return true;
    }
    return false;
}

// Truncate completion text at transcript stop markers injected by the model.
std::string applyStops(const std::string& text) {
    std::string t = text;
    const char* stops[] = {"\nUser:", "\nSystem:", "\nHuman:"};
    for (const char* s : stops) {
        size_t p = t.find(s);
        if (p != std::string::npos) t = t.substr(0, p);
    }
    if (!t.empty() && t[0] == ' ') t = t.substr(1);
    return t;
}

} // namespace

int UzaLEATCore::serve() {
    if (config_.model_so_path.empty()) {
        std::cerr << "[uzaLEAT] --serve needs --model-so <plugin.so>\n";
        failed_ = true;
        return 1;
    }
    if (!load_model_so(config_.model_so_path)) {
        failed_ = true;
        return 1;
    }

    // Tokenizer: embedded-in-model first (same as --chat), then --tokenizer file.
    bool tok_from_model = false;
    if (model_so_.get_tokenizer_size && model_so_.get_tokenizer_data) {
        size_t sz = model_so_.get_tokenizer_size();
        if (sz > 0) {
            std::vector<char> buf(sz);
            model_so_.get_tokenizer_data(buf.data(), sz);
            const std::string tmp_path = "_tok_cache.bin";
            {
                std::ofstream tmp(tmp_path, std::ios::binary);
                if (tmp) tmp.write(buf.data(), static_cast<std::streamsize>(sz));
            }
            try {
                tokenizer_.load(tmp_path);
                tok_from_model = true;
            } catch (const std::exception& e) {
                std::cerr << "[uzaLEAT] model tokenizer invalid: " << e.what() << "\n";
            }
            std::remove(tmp_path.c_str());
        }
    }
    if (!tok_from_model || !config_.tokenizer_path.empty()) {
        std::string tokenizer_path = config_.tokenizer_path.empty() ? "tokenizer.bin" : config_.tokenizer_path;
        if (std::ifstream(tokenizer_path).good()) {
            try { tokenizer_.load(tokenizer_path); }
            catch (const std::exception& e) {
                std::cerr << "[uzaLEAT] tokenizer load failed: " << e.what() << "\n";
            }
        }
    }
    if (tokenizer_.vocab_size() == 0) {
        std::cerr << "[uzaLEAT] --serve: tokenizer missing (pass --tokenizer)\n";
        failed_ = true;
        return 1;
    }
    config_.vocab_size = tokenizer_.vocab_size();

    if (model_so_.set_config) {
        model_so_.set_config("f3.key_dim", static_cast<double>(config_.f3_key_dim));
        model_so_.set_config("f3.dim", static_cast<double>(config_.f3_dim));
        model_so_.set_config("f3.window", static_cast<double>(config_.f3_window));
        model_so_.set_config("f3.hashes", static_cast<double>(config_.f3_hashes));
        model_so_.set_config("f3.route", static_cast<double>(config_.f3_route));
        model_so_.set_config("f3.eos", static_cast<double>(config_.f3_eos));
        model_so_.set_config("f3.eta", static_cast<double>(config_.f3_eta));
        model_so_.set_config("f3.decay", static_cast<double>(config_.f3_decay));
    }
    model_so_.init(config_.hidden_size, config_.num_layers, config_.vocab_size,
                   config_.context_size, config_.tt_rank, config_.num_experts,
                   config_.window_size, config_.update_interval);

    if (!config_.model_path.empty()) {
        if (std::ifstream(config_.model_path).good()) {
            model_so_.load(config_.model_path.c_str());
        } else {
            std::cerr << "[uzaLEAT] --serve: model file not found: " << config_.model_path << "\n";
            failed_ = true;
            return 1;
        }
    }

    int srv = ::socket(AF_INET, SOCK_STREAM, 0);
    if (srv < 0) { std::perror("[uzaLEAT] serve socket"); failed_ = true; return 1; }
    int one = 1;
    ::setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    struct sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = ::inet_addr("127.0.0.1");
    addr.sin_port = htons((uint16_t)config_.serve_port);
    if (::bind(srv, (struct sockaddr*)&addr, sizeof(addr)) != 0) {
        std::perror("[uzaLEAT] serve bind");
        ::close(srv);
        failed_ = true;
        return 1;
    }
    if (::listen(srv, 4) != 0) { std::perror("[uzaLEAT] serve listen"); ::close(srv); failed_ = true; return 1; }

    // Model id: env override wins; with --serve-opencode it is derived from
    // the --model filename (e.g. aether-a1s.uleat -> aether-a1s) so any
    // plugin/checkpoint serves under its own name with no hardcoding.
    std::string serveModelId = "uzaLEAT";
    if (config_.serve_opencode && !config_.model_path.empty()) {
        std::string base = config_.model_path;
        size_t slash = base.find_last_of('/');
        if (slash != std::string::npos) base = base.substr(slash + 1);
        size_t dot = base.find_last_of('.');
        if (dot != std::string::npos && dot > 0) base = base.substr(0, dot);
        if (!base.empty()) serveModelId = base;
    }
    if (const char* modelIdEnv = std::getenv("UZALEAT_SERVE_MODEL_ID");
        modelIdEnv && *modelIdEnv) serveModelId = modelIdEnv;

    std::cerr << "[uzaLEAT] serve: OpenAI-compatible API on http://127.0.0.1:" << config_.serve_port
              << "/v1 (model id: " << serveModelId << "). Ctrl-C to stop.\n" << std::flush;
    if (config_.serve_opencode) {
        std::cerr << "[uzaLEAT] OpenCode config (merge into ~/.config/opencode/opencode.jsonc):\n"
                  << "{\n  \"provider\": { \"uzaLEAT\": {\n"
                  << "    \"npm\": \"@ai-sdk/openai-compatible\", \"name\": \"uzaLEAT\",\n"
                  << "    \"options\": { \"baseURL\": \"http://127.0.0.1:" << config_.serve_port << "/v1\", \"apiKey\": \"local\" },\n"
                  << "    \"models\": { \"" << serveModelId << "\": { \"name\": \"" << serveModelId << "\" } }\n"
                  << "  } }\n}\n" << std::flush;
    }
    long reqCounter = 0;
    auto nowSec = []() { return (long long)std::time(nullptr); };

    // Web search via curl/DuckDuckGo Lite: returns cleaned snippet text
    // (whitespace-collapsed, <=1800 chars) or empty on any failure.
    auto webSearchClean = [](const std::string& query) -> std::string {
        std::string enc;
        for (unsigned char c : query) {
            if (std::isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~') enc += (char)c;
            else { char b[4]; std::snprintf(b, sizeof(b), "%%%02X", c); enc += b; }
        }
        std::string cmd = "curl -sL -m 10 -A 'Mozilla/5.0' 'https://lite.duckduckgo.com/lite/?q=" + enc + "' 2>/dev/null";
        std::string html;
        if (FILE* pp = ::popen(cmd.c_str(), "r")) {
            char buf[4096]; size_t nr;
            while ((nr = std::fread(buf, 1, sizeof(buf), pp)) > 0) html.append(buf, nr);
            ::pclose(pp);
        }
        std::string clean;
        bool intag = false;
        for (char c : html) {
            if (c == '<') intag = true;
            else if (c == '>') intag = false;
            else if (!intag) clean += c;
        }
        std::string collapsed;
        bool lastSpace = false;
        for (char c : clean) {
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                if (!lastSpace) collapsed += ' ';
                lastSpace = true;
            } else { collapsed += c; lastSpace = false; }
        }
        if (collapsed.size() > 1800) collapsed.resize(1800);
        return collapsed;
    };

    // IRTL (learn-while-using) state for serve mode.
    const float irtl_lr = config_.irtl_mode
        ? (config_.lr_set ? config_.learning_rate : 0.005f) *
              (config_.observe_scale_set ? config_.observe_scale : 1.0f)
        : 0.0f;
    const std::string irtl_path = !config_.autosave_path.empty()
        ? config_.autosave_path
        : (config_.model_path.empty() ? std::string("autosave.uleat") : config_.model_path);
    int irtl_since_save = 0;
    bool irtl_dirty = false;

    // Generate completion token ids for a prompt; returns visible ids.
    // Called under genMutex, so observe/save here are serialized with generate.
    auto doGenerate = [&](const std::string& prompt, int maxTok, float temp, float topP,
                          std::vector<int>& outIds) {
        auto inp = tokenizer_.encode(prompt);
        outIds.assign((size_t)std::max(1, maxTok), 0);
        int len = model_so_.generate(inp.data(), (int)inp.size(), outIds.data(), maxTok, temp, topP);
        if (len < 0) len = 0;
        if (len > (int)outIds.size()) len = (int)outIds.size();
        outIds.resize((size_t)len);
        // Web-search support (--serve-opencode only): if generation emitted a
        // well-formed <tool_call> search, fetch results and take a second
        // generation pass grounded in them. Guarded: plain text untouched.
        if (config_.serve_opencode && len > 0) {
            std::string text = tokenizer_.decode(outIds);
            size_t tq = text.find("\"search\"");
            size_t qq = (tq == std::string::npos) ? std::string::npos : text.find("\"query\"", tq);
            size_t colon = (qq == std::string::npos) ? std::string::npos : text.find(':', qq);
            size_t q1 = (colon == std::string::npos) ? std::string::npos : text.find('"', colon);
            size_t q2 = (q1 == std::string::npos) ? std::string::npos : text.find('"', q1 + 1);
            if (q1 != std::string::npos && q2 != std::string::npos && q2 > q1 + 1) {
                std::string query = text.substr(q1 + 1, q2 - q1 - 1);
                std::string enc;
                for (unsigned char c : query) {
                    if (std::isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~') enc += (char)c;
                    else { char b[4]; std::snprintf(b, sizeof(b), "%%%02X", c); enc += b; }
                }
                std::string collapsed = webSearchClean(query);
                if (!collapsed.empty()) {
                    size_t tcEnd = text.find("</tool_call>");
                    std::string shown = (tcEnd != std::string::npos) ? text.substr(0, tcEnd + 12) : text;
                    std::string prompt2 = prompt + shown + "\nTool result: " + collapsed + "\nAssistant:";
                    auto inp2 = tokenizer_.encode(prompt2);
                    std::vector<int> out2((size_t)std::max(1, maxTok), 0);
                    int len2 = model_so_.generate(inp2.data(), (int)inp2.size(), out2.data(), maxTok, temp, topP);
                    if (len2 > 0) {
                        outIds.assign(out2.begin(), out2.begin() + len2);
                        len = len2;
                    }
                }
            }
        }
        if (config_.irtl_mode && model_so_.observe && len > 0 && !inp.empty()) {
            std::vector<int> obs = inp;
            obs.insert(obs.end(), outIds.begin(), outIds.end());
            obs.push_back('\n');
            std::vector<int> oi(obs.begin(), obs.end() - 1);
            std::vector<int> ot(obs.begin() + 1, obs.end());
            std::vector<int> om(oi.size(), 1);
            ModelMetrics m{};
            model_so_.observe(oi.data(), ot.data(), om.data(), (int)oi.size(), irtl_lr, &m);
            irtl_dirty = true;
            ++irtl_since_save;
            if (config_.irtl_save_every > 0 && irtl_since_save >= config_.irtl_save_every) {
                model_so_.save(irtl_path.c_str());
                irtl_since_save = 0;
            }
        }
        return len;
    };

    std::mutex genMutex;

auto handleOne = [&](int fd) {
        std::string method, path, body;
        if (!readRequest(fd, method, path, body)) { ::close(fd); return; }
        ++reqCounter;

        // Per-request guard: a malformed request or a plugin exception must
        // never take the server down (this bridge is meant for unattended
        // long-running agent sessions).
        try {
        auto sendJson = [&](int code, const std::string& js) {
            std::string resp = httpHead(code, "application/json", js.size()) + js;
            sendAll(fd, resp);
        };

        if (method == "GET" && (path == "/v1/models" || path == "/models")) {
            sendJson(200, "{\"object\":\"list\",\"data\":[{\"id\":\"" + serveModelId + "\",\"object\":\"model\","
                          "\"created\":0,\"owned_by\":\"uzaLEAT\"}]}");
            ::close(fd);
            return;
        }
        if (method == "GET" && (path == "/" || path == "/health")) {
            sendJson(200, "{\"status\":\"ok\"}");
            ::close(fd);
            return;
        }

        bool isChat = (method == "POST" && (path == "/v1/chat/completions" || path == "/chat/completions"));
        bool isComp = (method == "POST" && (path == "/v1/completions" || path == "/completions"));
        if (!isChat && !isComp) {
            sendJson(404, "{\"error\":{\"message\":\"not found\",\"type\":\"invalid_request_error\"}}");
            ::close(fd);
            return;
        }

        long maxTokL = 512;
        if (!extractLong(body, "max_tokens", maxTokL)) extractLong(body, "max_completion_tokens", maxTokL);
        int maxTok = (int)std::min(16384L, std::max(1L, maxTokL));
        if (config_.serve_opencode) {
            // OpenCode clients request very large outputs; cap generation so
            // a client cannot make the server ramble unboundedly.
            int cap = config_.max_tokens_set ? config_.max_tokens_sample : 512;
            if (cap > 0 && maxTok > cap) maxTok = cap;
        }
        double tempD = config_.temperature, topPD = config_.top_p;
        extractDouble(body, "temperature", tempD);
        extractDouble(body, "top_p", topPD);
        bool stream = false;
        extractBool(body, "stream", stream);
        std::string modelId = "uzaLEAT";
        extractStr(body, "model", modelId);
        if (modelId.empty()) modelId = "uzaLEAT";

        std::string prompt;
        std::vector<ToolSpec> toolSpecs;
        if (isChat) {
            auto msgs = parseMessages(body);
            if (msgs.empty()) {
                sendJson(400, "{\"error\":{\"message\":\"no messages\",\"type\":\"invalid_request_error\"}}");
                ::close(fd);
                return;
            }
            for (auto& m : msgs) prompt += roleLabel(m.role) + ": " + m.content + "\n";
            toolSpecs = parseTools(body);
            if (!toolSpecs.empty()) {
                prompt += "\nAvailable tools. To call a tool, reply with ONLY one JSON object and nothing else: "
                          "{\"tool\":\"NAME\",\"arguments\":{...}}\n";
                for (auto& t : toolSpecs) {
                    prompt += "- " + t.name + ": " + t.desc + " (arguments schema: ";
                    prompt += (t.params.size() > 600 ? t.params.substr(0, 600) : t.params);
                    prompt += ")\n";
                }
            }
            prompt += "Assistant:";
        } else {
            if (!extractStr(body, "prompt", prompt)) {
                auto parts = extractAllStr(body, "prompt");
                if (!parts.empty()) prompt = parts[0];
            }
            if (prompt.empty()) {
                sendJson(400, "{\"error\":{\"message\":\"no prompt\",\"type\":\"invalid_request_error\"}}");
                ::close(fd);
                return;
            }
        }

        if (prompt.size() > 8u * 1024 * 1024) {
            sendJson(413, "{\"error\":{\"message\":\"prompt too large\",\"type\":\"invalid_request_error\"}}");
            ::close(fd);
            return;
        }
        std::string cid = "chatcmpl-uza" + std::to_string(reqCounter);
        long created = (long)nowSec();

        // Streaming: send headers + first chunk BEFORE generation and emit SSE
        // heartbeats during it, so multi-minute agent replies don't hit
        // client idle timeouts mid-task.
        std::atomic<bool> genDone{true};
        std::thread hbThread;
        auto sseChunk = [&](const std::string& deltaJson, const char* fin) {
            std::string js;
            if (isChat) {
                js = "{\"id\":\"" + cid + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                     std::to_string(created) + ",\"model\":\"" + jsonEscape(modelId) +
                     "\",\"choices\":[{\"index\":0,\"delta\":" + deltaJson + ",\"finish_reason\":" +
                     (fin ? std::string("\"") + fin + "\"" : std::string("null")) + "}]}";
            } else {
                js = "{\"id\":\"" + cid + "\",\"object\":\"text_completion.chunk\",\"created\":" +
                     std::to_string(created) + ",\"model\":\"" + jsonEscape(modelId) +
                     "\",\"choices\":[{\"index\":0,\"text\":" + deltaJson + ",\"finish_reason\":" +
                     (fin ? std::string("\"") + fin + "\"" : std::string("null")) + "}]}";
            }
            sendAll(fd, "data: " + js + "\n\n");
        };
        if (stream) {
            sendAll(fd, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n");
            if (isChat) sseChunk("{\"role\":\"assistant\",\"content\":\"\"}", nullptr);
            else sseChunk("\"\"", nullptr);
            genDone = false;
            hbThread = std::thread([&]() {
                while (!genDone.load()) {
                    std::this_thread::sleep_for(std::chrono::seconds(15));
                    if (genDone.load()) break;
                    sendAll(fd, ": keepalive\n\n");
                }
            });
        }

        std::lock_guard<std::mutex> genLock(genMutex);
        std::vector<int> ids;
        int genLen = doGenerate(prompt, maxTok, (float)tempD, (float)topPD, ids);
        if (stream) { genDone = true; if (hbThread.joinable()) hbThread.join(); }
        bool truncated = genLen >= maxTok;
        std::string fullText = tokenizer_.decode(ids);
        std::string text = applyStops(fullText);
        const char* finish = truncated ? "length" : "stop";
        std::string tcName, tcArgs, tcPrefix;
        bool hasTC = isChat && !toolSpecs.empty() && findToolCall(text, toolSpecs, tcName, tcArgs, tcPrefix);
        if (hasTC) finish = "tool_calls";

        if (!stream) {
            if (isChat) {
                std::string content = hasTC ? applyStops(tcPrefix) : text;
                std::string tcJson;
                if (hasTC) tcJson = ",\"tool_calls\":[{\"id\":\"call_uza" + std::to_string(reqCounter) +
                                       "\",\"type\":\"function\",\"function\":{\"name\":\"" + jsonEscape(tcName) +
                                       "\",\"arguments\":" + jsonEscape(tcArgs) + "}}]";
                std::string js = "{\"id\":\"" + cid + "\",\"object\":\"chat.completion\",\"created\":" +
                                 std::to_string(created) + ",\"model\":\"" + jsonEscape(modelId) +
                                 "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"" +
                                 jsonEscape(content) + "\"" + tcJson + "},\"finish_reason\":\"" + finish +
                                 "\"}],\"usage\":{\"prompt_tokens\":0,\"completion_tokens\":" +
                                 std::to_string(genLen) + ",\"total_tokens\":" + std::to_string(genLen) + "}}";
                sendJson(200, js);
            } else {
                std::string js = "{\"id\":\"" + cid + "\",\"object\":\"text_completion\",\"created\":" +
                                 std::to_string(created) + ",\"model\":\"" + jsonEscape(modelId) +
                                 "\",\"choices\":[{\"index\":0,\"text\":\"" + jsonEscape(text) +
                                 "\",\"finish_reason\":\"" + finish +
                                 "\"}],\"usage\":{\"prompt_tokens\":0,\"completion_tokens\":" +
                                 std::to_string(genLen) + ",\"total_tokens\":" + std::to_string(genLen) + "}}";
                sendJson(200, js);
            }
            ::close(fd);
            return;
        }

        // Streaming (SSE): headers/first chunk/heartbeat handled before
        // generation above; emit tool-call or token deltas from prefix decodes
        // (prefix-stable for byte-BPE tokenizers), stopping at markers.
        if (hasTC) {
            std::string pre = applyStops(tcPrefix);
            if (!pre.empty() && isChat) sseChunk("{\"content\":\"" + jsonEscape(pre) + "\"}", nullptr);
            if (isChat) {
                std::string delta = "{\"tool_calls\":[{\"index\":0,\"id\":\"call_uza" + std::to_string(reqCounter) +
                                    "\",\"type\":\"function\",\"function\":{\"name\":\"" + jsonEscape(tcName) +
                                    "\",\"arguments\":" + jsonEscape(tcArgs) + "}}]}";
                sseChunk(delta, "tool_calls");
            }
            sendAll(fd, "data: [DONE]\n\n");
            ::close(fd);
            return;
        }
        std::string prev;
        bool stopped = false;
        for (size_t i = 1; i <= ids.size(); i++) {
            std::vector<int> pre(ids.begin(), ids.begin() + (ptrdiff_t)i);
            std::string cur = applyStops(tokenizer_.decode(pre));
            if (stopped) break;
            if (cur.size() < prev.size()) { stopped = true; break; }
            std::string delta = cur.substr(prev.size());
            if (!delta.empty()) {
                if (isChat) sseChunk("{\"content\":\"" + jsonEscape(delta) + "\"}", nullptr);
                else sseChunk("\"" + jsonEscape(delta) + "\"", nullptr);
            }
            prev = cur;
            // Detect stop marker in the raw decode to avoid emitting past it.
            std::string raw = tokenizer_.decode(pre);
            if (raw.find("\nUser:") != std::string::npos || raw.find("\nSystem:") != std::string::npos) stopped = true;
        }
        if (isChat) sseChunk("{}", finish);
        else sseChunk("\"\"", finish);
        sendAll(fd, "data: [DONE]\n\n");
        ::close(fd);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[uzaLEAT] serve: request error: %s (continuing)\n", e.what());
            const std::string js = "{\"error\":{\"message\":\"internal error\",\"type\":\"server_error\"}}";
            try { sendAll(fd, httpHead(500, "application/json", js.size()) + js); } catch (...) {}
            ::close(fd);
        } catch (...) {
            try { ::close(fd); } catch (...) {}
        }    };

    // Non-blocking accept loop: Ctrl-C (SIGINT -> interrupted_) must unwind
    // promptly instead of blocking forever in accept().
    while (!interrupted_) {
        int fl = ::fcntl(srv, F_GETFL, 0);
        ::fcntl(srv, F_SETFL, fl | O_NONBLOCK);
        int fd = ::accept(srv, nullptr, nullptr);
        ::fcntl(srv, F_SETFL, fl);
        if (fd < 0) {
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
                continue;
            }
            break;
        }
        struct timeval tv{};
        tv.tv_sec = 600;
        ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
        std::thread([&handleOne, fd]() { handleOne(fd); }).detach();
    }
    ::close(srv);
    if (config_.irtl_mode && irtl_dirty) {
        model_so_.save(irtl_path.c_str());
        std::cerr << "[uzaLEAT] serve: IRTL saved on exit -> " << irtl_path << "\n";
    }
    return failed_ ? 1 : 0;
}

} // namespace uzaleat
