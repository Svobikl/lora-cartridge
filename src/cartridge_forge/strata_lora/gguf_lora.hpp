// include/strata/kernels/gguf_lora.hpp - Runtime hot-swappable GGUF Multi-LoRA pool (--lora / --lora-scaled).
//
// Zero-doorbell CUDA-Graph safe design:
//   * Loads up to kMaxGgufLoraAdapters GGUF v3 LoRA files (F32 / F16 / BF16) into one contiguous FP16 VRAM slab per adapter.
//   * Active adapter indices and effective scales (user_scale * alpha / rank) live in a 260-byte device struct d_state.
//   * Updating scales via LORA_SET / POST /lora-adapters performs a single 260-byte H2D copy without invalidating or
//     recapturing CUDA Graphs.
//   * When all adapter scales are 0.0 (n_active == 0), kernels exit on the first scalar load without touching outputs
//     (bit-identical to unloaded base model).
#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace strata::kernels {

constexpr int kMaxGgufLoraAdapters = 32;
constexpr int kMaxGgufLoraRank = 128;

enum class GgufLoraTarget : int {
    kGdnQkv = 0,
    kGdnZ = 1,
    kGdnA = 2,
    kGdnB = 3,
    kGdnOut = 4,
    kQsaQ = 5,
    kQsaK = 6,
    kQsaV = 7,
    kQsaO = 8,
    kMoeGate = 9,
    kShGate = 10,
    kShUp = 11,
    kShDown = 12,
    kCount = 13,
};

struct GgufLoraEntry {
    int id = 0;
    std::string name;
    std::string path;
    float scale = 0.0f;
    float alpha = 0.0f;
    int rank = 0;
    int hooks = 0;
};

#if defined(STRATA_ENABLE_CUDA_LORA) || defined(__CUDACC__) || !defined(STRATA_NO_GPU_LORA)
bool gguf_lora_loaded();
bool gguf_lora_has(int64_t layer, GgufLoraTarget target);
bool gguf_lora_has_qsa(int64_t layer);
bool gguf_lora_has_gdn(int64_t layer);
bool gguf_lora_has_sh(int64_t layer);
bool gguf_lora_has_half0(int64_t layer);

bool gguf_lora_load(const std::vector<std::pair<std::string, float>>& specs, int64_t n_layers,
                    std::string& summary, std::string& err);
bool gguf_lora_set_scales(const std::vector<std::pair<int, float>>& updates, std::string& err);
std::string gguf_lora_json();
uint64_t gguf_lora_cache_key();
void gguf_lora_free();

void gguf_lora_add(const float* x, int x_ld, float* y, int y_ld, int64_t layer, GgufLoraTarget target,
                   int n_tok, void* stream);
void gguf_lora_add_f16(const uint16_t* x_f16, int x_ld, float* y, int y_ld, int64_t layer, GgufLoraTarget target,
                       int n_tok, void* stream);
#endif

}  // namespace strata::kernels
