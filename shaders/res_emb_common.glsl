#version 450

// Fixed-random token feature map used by the reservoir readout. Deterministic
// hash projection of a token id into E dimensions (dense random values when
// K == 0, or K sparse hashed entries when K > 0). No trained embedding.

float emb_val(uint tk, uint e) {
    uint h = tk * 0x9E3779B1u ^ (e + 1u) * 0x85EBCA77u;
    h ^= h >> 16; h *= 0x7FEB352Du;
    h ^= h >> 15; h *= 0x846CA68Bu;
    h ^= h >> 16;
    return float(h & 0x00FFFFFFu) * (2.0 / 16777216.0) - 1.0;
}

uint mix32(uint h) {
    h ^= h >> 16; h *= 0x7FEB352Du;
    h ^= h >> 15; h *= 0x846CA68Bu;
    h ^= h >> 16;
    return h;
}

float token_feat(uint tk, uint e, uint E, uint K) {
    if (K == 0u) return emb_val(tk, e);
    uint mask = E - 1u;
    for (uint s = 0u; s < K; ++s) {
        uint h = mix32(tk * 0x9E3779B1u ^ (s + 1u) * 0x85EBCA77u);
        if ((h & mask) == e) return 1.0f;
    }
    return 0.0f;
}

float pair_feat(uint a, uint b, uint e, uint E, uint K) {
    if (K == 0u) {
        uint h = mix32(a * 0x9E3779B1u ^ (b + 0x9E37u) * 0x85EBCA77u ^ (e + 11u) * 0xC2B2AE3Du);
        return float(h & 0x00FFFFFFu) * (2.0 / 16777216.0) - 1.0;
    }
    uint mask = E - 1u;
    for (uint s = 0u; s < K; ++s) {
        uint h = mix32(a * 0x9E3779B1u ^ (b + 0x9E37u) * 0x85EBCA77u ^ (s + 1u) * 0xC2B2AE3Du);
        if ((h & mask) == e) return 1.0f;
    }
    return 0.0f;
}
