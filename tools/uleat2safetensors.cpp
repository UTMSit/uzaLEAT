#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <map>
#include <sstream>
#include <cstdint>
#include <algorithm>

std::string escape_json(const std::string& s) {
    std::string o = s;
    std::replace(o.begin(), o.end(), '"', '\'');
    return o;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: " << argv[0] << " <input.uleat> <output.safetensors>\n";
        return 1;
    }

    std::ifstream in(argv[1], std::ios::binary);
    if (!in) { std::cerr << "Cannot open " << argv[1] << "\n"; return 1; }

    char magic[8];
    in.read(magic, 8);
    if (std::string(magic, 6) != "ULEAT2") { std::cerr << "Invalid magic\n"; return 1; }

    int H, L, V, r;
    in.read(reinterpret_cast<char*>(&H), sizeof(int));
    in.read(reinterpret_cast<char*>(&L), sizeof(int));
    in.read(reinterpret_cast<char*>(&V), sizeof(int));
    in.read(reinterpret_cast<char*>(&r), sizeof(int));

    struct TensorInfo {
        std::string dtype = "F32";
        std::vector<int> shape;
        uint64_t data_offset[2] = {0, 0};
    };

    std::map<std::string, TensorInfo> metadata;
    uint64_t current_offset = 0;

    auto add_tensor = [&](const std::string& name, int d1, int d2) {
        uint64_t size = static_cast<uint64_t>(d1) * d2 * sizeof(float);
        TensorInfo info;
        info.dtype = "F32";
        info.shape = {d1, d2};
        info.data_offset[0] = current_offset;
        info.data_offset[1] = current_offset + size;
        metadata[name] = info;
        current_offset += size;
    };

    add_tensor("token_embd.weight", V, H);
    for (int l = 0; l < L; ++l) {
        add_tensor("layers." + std::to_string(l) + ".attention.wq.weight", H, H);
        add_tensor("layers." + std::to_string(l) + ".attention.wk.weight", H, H);
        add_tensor("layers." + std::to_string(l) + ".attention.wv.weight", H, H);
        add_tensor("layers." + std::to_string(l) + ".attention.wo.weight", H, H);
        add_tensor("layers." + std::to_string(l) + ".feed_forward.w1.weight", H, H*4);
        add_tensor("layers." + std::to_string(l) + ".feed_forward.w2.weight", H*4, H);
    }

    std::stringstream ss;
    ss << "{";
    bool first = true;
    for (auto& kv : metadata) {
        if (!first) ss << ",";
        first = false;
        ss << "\"" << escape_json(kv.first) << "\":{";
        ss << "\"dtype\":\"" << kv.second.dtype << "\",";
        ss << "\"shape\":[" << kv.second.shape[0] << "," << kv.second.shape[1] << "],";
        ss << "\"data_offsets\":[" << kv.second.data_offset[0] << "," << kv.second.data_offset[1] << "]";
        ss << "}";
    }
    ss << "}";
    std::string json_str = ss.str();

    while (json_str.size() % 8 != 0) json_str += ' ';

    std::ofstream out(argv[2], std::ios::binary);
    uint64_t header_size = json_str.size();
    out.write(reinterpret_cast<const char*>(&header_size), sizeof(uint64_t));
    out.write(json_str.data(), json_str.size());

    auto write_raw = [&](size_t size) {
        std::vector<char> buf(size);
        in.read(buf.data(), size);
        out.write(buf.data(), size);
    };

    std::vector<float> R_in(H * r);
    in.read(reinterpret_cast<char*>(R_in.data()), H * r * sizeof(float));
    std::vector<float> R_out(H * 4 * r);
    in.read(reinterpret_cast<char*>(R_out.data()), H * 4 * r * sizeof(float));

    auto matmul_write = [&](const std::vector<float>& U, int A, const std::vector<float>& R, int B) {
        std::vector<float> W(A * B, 0.0f);
        for (int i = 0; i < A; ++i) {
            for (int j = 0; j < B; ++j) {
                float sum = 0.0f;
                for (int k = 0; k < r; ++k) {
                    sum += U[i * r + k] * R[j * r + k];
                }
                W[i * B + j] = sum;
            }
        }
        out.write(reinterpret_cast<const char*>(W.data()), W.size() * sizeof(float));
    };

    write_raw(V * H * sizeof(float));

    for (int l = 0; l < L; ++l) {
        std::vector<float> U_q(H * r); in.read(reinterpret_cast<char*>(U_q.data()), H * r * sizeof(float));
        matmul_write(U_q, H, R_in, H);

        std::vector<float> U_k(H * r); in.read(reinterpret_cast<char*>(U_k.data()), H * r * sizeof(float));
        matmul_write(U_k, H, R_in, H);

        std::vector<float> U_v(H * r); in.read(reinterpret_cast<char*>(U_v.data()), H * r * sizeof(float));
        matmul_write(U_v, H, R_in, H);

        std::vector<float> U_o(H * r); in.read(reinterpret_cast<char*>(U_o.data()), H * r * sizeof(float));
        matmul_write(U_o, H, R_in, H);

        std::vector<float> U_ffn1(H * 4 * r); in.read(reinterpret_cast<char*>(U_ffn1.data()), H * 4 * r * sizeof(float));
        matmul_write(U_ffn1, H * 4, R_in, H);

        std::vector<float> U_ffn2(H * r); in.read(reinterpret_cast<char*>(U_ffn2.data()), H * r * sizeof(float));
        matmul_write(U_ffn2, H, R_out, H * 4);
    }

    std::cout << "Converted to Safetensors: " << argv[2] << "\n";
    return 0;
}
