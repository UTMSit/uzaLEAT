#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <map>
#include <cstdint>
#include <algorithm>

enum gguf_metadata_type {
    GGUF_TYPE_UINT32 = 4,
    GGUF_TYPE_STRING = 8,
    GGUF_TYPE_ARRAY  = 9
};

void write_str(std::ofstream& out, const std::string& s) {
    uint64_t len = s.size();
    out.write(reinterpret_cast<const char*>(&len), sizeof(uint64_t));
    out.write(s.data(), len);
}

struct TensorMeta {
    std::string name;
    uint32_t dims[2];
    uint64_t offset;
};

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: " << argv[0] << " <input.uleat> <output.gguf>\n";
        return 1;
    }

    std::ifstream in(argv[1], std::ios::binary);
    if (!in) { std::cerr << "Cannot open " << argv[1] << "\n"; return 1; }

    char magic[8];
    in.read(magic, 8);
    if (std::string(magic, 6) != "ULEAT2") { std::cerr << "Invalid magic. Expected ULEAT2 (TT format).\n"; return 1; }

    int H, L, V, r;
    in.read(reinterpret_cast<char*>(&H), sizeof(int));
    in.read(reinterpret_cast<char*>(&L), sizeof(int));
    in.read(reinterpret_cast<char*>(&V), sizeof(int));
    in.read(reinterpret_cast<char*>(&r), sizeof(int));

    std::cout << "Loading TT model: H=" << H << " L=" << L << " V=" << V << " Rank=" << r << "\n";

    std::vector<TensorMeta> tensors;
    uint64_t current_offset = 0;

    auto add_tensor = [&](const std::string& name, int d1, int d2) {
        TensorMeta t;
        t.name = name;
        t.dims[0] = static_cast<uint32_t>(d2);
        t.dims[1] = static_cast<uint32_t>(d1);
        t.offset = current_offset;
        tensors.push_back(t);
        current_offset += static_cast<uint64_t>(d1) * d2 * sizeof(float);
    };

    add_tensor("token_embd.weight", V, H);
    for (int l = 0; l < L; ++l) {
        add_tensor("blk." + std::to_string(l) + ".attn_q.weight", H, H);
        add_tensor("blk." + std::to_string(l) + ".attn_k.weight", H, H);
        add_tensor("blk." + std::to_string(l) + ".attn_v.weight", H, H);
        add_tensor("blk." + std::to_string(l) + ".attn_output.weight", H, H);
        add_tensor("blk." + std::to_string(l) + ".ffn_gate.weight", H, H*4);
        add_tensor("blk." + std::to_string(l) + ".ffn_down.weight", H*4, H);
    }

    std::ofstream out(argv[2], std::ios::binary);

    const char gguf_magic[4] = {'G', 'G', 'U', 'F'};
    out.write(gguf_magic, 4);
    uint32_t version = 3;
    out.write(reinterpret_cast<const char*>(&version), sizeof(uint32_t));

    uint64_t tensor_count = tensors.size();
    out.write(reinterpret_cast<const char*>(&tensor_count), sizeof(uint64_t));

    uint64_t metadata_kv_count = 4;
    out.write(reinterpret_cast<const char*>(&metadata_kv_count), sizeof(uint64_t));

    write_str(out, "general.architecture"); out.put(GGUF_TYPE_STRING); write_str(out, "llama");
    write_str(out, "llama.embedding_length"); out.put(GGUF_TYPE_UINT32); out.write(reinterpret_cast<const char*>(&H), sizeof(int));
    write_str(out, "llama.block_count"); out.put(GGUF_TYPE_UINT32); out.write(reinterpret_cast<const char*>(&L), sizeof(int));
    write_str(out, "llama.vocab_size"); out.put(GGUF_TYPE_UINT32); out.write(reinterpret_cast<const char*>(&V), sizeof(int));

    for (auto& t : tensors) {
        write_str(out, t.name);
        uint32_t n_dims = 2;
        out.write(reinterpret_cast<const char*>(&n_dims), sizeof(uint32_t));
        out.write(reinterpret_cast<const char*>(t.dims), sizeof(uint32_t) * 2);
        uint32_t dtype = 0;
        out.write(reinterpret_cast<const char*>(&dtype), sizeof(uint32_t));
        out.write(reinterpret_cast<const char*>(&t.offset), sizeof(uint64_t));
    }

    uint64_t current_pos = out.tellp();
    uint64_t pad = (32 - (current_pos % 32)) % 32;
    for (uint64_t i = 0; i < pad; ++i) out.put(0);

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
        std::cout << "De-factorizing layer " << l << "...\n";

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

    std::cout << "Converted to GGUF: " << argv[2] << "\n";
    return 0;
}
