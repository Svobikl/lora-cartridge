// src/kernels/cuda/gguf_lora.cu - CUDA-Graph safe GGUF Multi-LoRA loader, hot-swap scale state, and FP16->FP32 kernels.
#include "strata/kernels/gguf_lora.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/bf16_bits.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace strata::kernels {
namespace {

constexpr int kChunkTok = 256;
constexpr float kActiveEps = 1e-7f;

struct GgufLoraDevPair {
    const __half* a = nullptr;  // [rank, in_dim] row-major FP16
    const __half* b = nullptr;  // [out_dim, rank] row-major FP16
    int in_dim = 0;
    int out_dim = 0;
    int rank = 0;
    int pad = 0;
};

struct GgufLoraScaleState {
    int n_active = 0;
    int active_ids[kMaxGgufLoraAdapters] = {};
    float eff_scales[kMaxGgufLoraAdapters] = {};
};

struct HookMeta {
    int in_dim = 0;
    int out_dim = 0;
    int max_rank = 0;
    bool present = false;
};

struct GgufLoraStore {
    std::mutex mu;
    bool ready = false;
    int device = -1;
    int64_t n_layers = 0;
    int num_adapters = 0;
    std::vector<GgufLoraEntry> entries;
    std::vector<float> alpha_over_rank;
    std::vector<HookMeta> hook_meta;       // [n_layers * kCount]
    std::vector<bool> layer_has_qsa;
    std::vector<bool> layer_has_gdn;
    std::vector<bool> layer_has_sh;

    std::vector<void*> dev_allocs;
    GgufLoraDevPair* d_pairs = nullptr;    // [n_layers * kCount * num_adapters]
    GgufLoraScaleState* d_state = nullptr; // [1]
    GgufLoraScaleState h_state{};
    uint64_t cache_key = 0;

    // Three independent scratch pools for concurrent streams (cs, side2_/df_side_[0] for kQsaQ, sh_cs_ for shared_expert).
    float* d_tmp_main = nullptr;  // [kMaxGgufLoraAdapters * kChunkTok * kMaxGgufLoraRank]
    float* d_tmp_q = nullptr;
    float* d_tmp_sh = nullptr;

    void* alloc_dev(size_t bytes, std::string& err) {
        void* p = nullptr;
        const cudaError_t e = cudaMalloc(&p, bytes);
        if (e != cudaSuccess) {
            err = std::string("gguf_lora: cudaMalloc failed (") + std::to_string(bytes >> 20) + " MiB): " +
                  cudaGetErrorString(e);
            return nullptr;
        }
        dev_allocs.push_back(p);
        return p;
    }

    void reset_unlocked() {
        if (device >= 0) {
            int prev = -1;
            cudaGetDevice(&prev);
            cudaSetDevice(device);
            for (void* p : dev_allocs) cudaFree(p);
            if (prev >= 0 && prev != device) cudaSetDevice(prev);
        } else {
            for (void* p : dev_allocs) cudaFree(p);
        }
        dev_allocs.clear();
        ready = false;
        device = -1;
        n_layers = 0;
        num_adapters = 0;
        entries.clear();
        alpha_over_rank.clear();
        hook_meta.clear();
        layer_has_qsa.clear();
        layer_has_gdn.clear();
        layer_has_sh.clear();
        d_pairs = nullptr;
        d_state = nullptr;
        h_state = GgufLoraScaleState{};
        cache_key = 0;
        d_tmp_main = nullptr;
        d_tmp_q = nullptr;
        d_tmp_sh = nullptr;
    }
};

GgufLoraStore g_lora;

__device__ __forceinline__ float warp_sum_f32(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return __shfl_sync(0xFFFFFFFFu, v, 0);
}

// Multi-adapter Project A (FP32 activation input):
//   For s in 0..n_active-1:
//     aid = d_state->active_ids[s]
//     tmp[(s * nt + t) * max_rank + r] = eff_scales[aid] * sum_k x[t, k] * A_aid[r, k]
// Launch: grid(max_rank, nt), block(256)
__global__ void gguf_lora_proj_a_f32_kernel(const float* __restrict__ x, int x_ld,
                                            const GgufLoraDevPair* __restrict__ hook_pairs,
                                            const GgufLoraScaleState* __restrict__ d_state,
                                            float* __restrict__ tmp, int in_dim, int max_rank, int nt) {
    const int n_act = d_state->n_active;
    if (n_act <= 0) return;
    const int r = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const float* xr = x + (size_t) t * (size_t) x_ld;
    __shared__ float smem[8];

    for (int s = 0; s < n_act; ++s) {
        const int aid = d_state->active_ids[s];
        const GgufLoraDevPair p = hook_pairs[aid];
        float out_val = 0.0f;
        if (p.a != nullptr && r < p.rank) {
            const __half* ar = p.a + (size_t) r * (size_t) in_dim;
            float sum = 0.0f;
            for (int k = tid; k < in_dim; k += blockDim.x) {
                sum += xr[k] * __half2float(ar[k]);
            }
            sum = warp_sum_f32(sum);
            if (lane == 0) smem[warp] = sum;
            __syncthreads();
            if (warp == 0) {
                float tot = (tid < (int) (blockDim.x >> 5)) ? smem[tid] : 0.0f;
                tot = warp_sum_f32(tot);
                out_val = tot * d_state->eff_scales[aid];
            }
            __syncthreads();
        }
        if (tid == 0) {
            tmp[((size_t) s * (size_t) nt + (size_t) t) * (size_t) max_rank + (size_t) r] = out_val;
        }
    }
}

// Multi-adapter Project A (IEEE FP16 activation input, used by prefill attn_output / ffn_down_shexp / ssm_out):
// Launch: grid(max_rank, nt), block(256)
__global__ void gguf_lora_proj_a_f16_kernel(const uint16_t* __restrict__ x_f16, int x_ld,
                                            const GgufLoraDevPair* __restrict__ hook_pairs,
                                            const GgufLoraScaleState* __restrict__ d_state,
                                            float* __restrict__ tmp, int in_dim, int max_rank, int nt) {
    const int n_act = d_state->n_active;
    if (n_act <= 0) return;
    const int r = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const uint16_t* xr = x_f16 + (size_t) t * (size_t) x_ld;
    __shared__ float smem[8];

    for (int s = 0; s < n_act; ++s) {
        const int aid = d_state->active_ids[s];
        const GgufLoraDevPair p = hook_pairs[aid];
        float out_val = 0.0f;
        if (p.a != nullptr && r < p.rank) {
            const __half* ar = p.a + (size_t) r * (size_t) in_dim;
            float sum = 0.0f;
            for (int k = tid; k < in_dim; k += blockDim.x) {
                const float xv = __half2float(*reinterpret_cast<const __half*>(&xr[k]));
                sum += xv * __half2float(ar[k]);
            }
            sum = warp_sum_f32(sum);
            if (lane == 0) smem[warp] = sum;
            __syncthreads();
            if (warp == 0) {
                float tot = (tid < (int) (blockDim.x >> 5)) ? smem[tid] : 0.0f;
                tot = warp_sum_f32(tot);
                out_val = tot * d_state->eff_scales[aid];
            }
            __syncthreads();
        }
        if (tid == 0) {
            tmp[((size_t) s * (size_t) nt + (size_t) t) * (size_t) max_rank + (size_t) r] = out_val;
        }
    }
}

// Multi-adapter Project B + fused residual accumulate:
//   y[t, o] += sum_{s=0..n_active-1} sum_{r=0..rank_s-1} tmp[s, t, r] * B_aid[o, r]
// Launch: grid((out_dim + 255) / 256, nt), block(256)
__global__ void gguf_lora_proj_b_add_kernel(const float* __restrict__ tmp,
                                            const GgufLoraDevPair* __restrict__ hook_pairs,
                                            const GgufLoraScaleState* __restrict__ d_state,
                                            float* __restrict__ y, int y_ld, int out_dim, int max_rank, int nt) {
    const int n_act = d_state->n_active;
    if (n_act <= 0) return;
    const int o = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (o >= out_dim) return;

    float acc = 0.0f;
    for (int s = 0; s < n_act; ++s) {
        const int aid = d_state->active_ids[s];
        const GgufLoraDevPair p = hook_pairs[aid];
        if (p.b == nullptr || p.rank <= 0) continue;
        const float* tr = tmp + ((size_t) s * (size_t) nt + (size_t) t) * (size_t) max_rank;
        const __half* br = p.b + (size_t) o * (size_t) p.rank;
        for (int r = 0; r < p.rank; ++r) {
            acc += tr[r] * __half2float(br[r]);
        }
    }
    y[(size_t) t * (size_t) y_ld + (size_t) o] += acc;
}

bool map_weight_to_target(const std::string& weight_name, GgufLoraTarget& out) {
    if (weight_name == "attn_q.weight") { out = GgufLoraTarget::kQsaQ; return true; }
    if (weight_name == "attn_k.weight") { out = GgufLoraTarget::kQsaK; return true; }
    if (weight_name == "attn_v.weight") { out = GgufLoraTarget::kQsaV; return true; }
    if (weight_name == "attn_output.weight") { out = GgufLoraTarget::kQsaO; return true; }
    if (weight_name == "ffn_gate_shexp.weight") { out = GgufLoraTarget::kShGate; return true; }
    if (weight_name == "ffn_up_shexp.weight") { out = GgufLoraTarget::kShUp; return true; }
    if (weight_name == "ffn_down_shexp.weight") { out = GgufLoraTarget::kShDown; return true; }
    if (weight_name == "ffn_gate_inp.weight") { out = GgufLoraTarget::kMoeGate; return true; }
    if (weight_name == "attn_qkv.weight") { out = GgufLoraTarget::kGdnQkv; return true; }
    if (weight_name == "attn_gate.weight") { out = GgufLoraTarget::kGdnZ; return true; }
    if (weight_name == "ssm_alpha.weight") { out = GgufLoraTarget::kGdnA; return true; }
    if (weight_name == "ssm_beta.weight") { out = GgufLoraTarget::kGdnB; return true; }
    if (weight_name == "ssm_out.weight") { out = GgufLoraTarget::kGdnOut; return true; }
    return false;
}

bool decode_gguf_tensor_to_f16(const strata::GgufFile& gf, const strata::TensorInfo& ti, std::vector<__half>& dst,
                               std::string& err) {
    const uint64_t nelem = ti.elements();
    const uint64_t nbytes = strata::tensor_payload_bytes(ti);
    if (nbytes == 0 || ti.offset + nbytes > gf.file_size() - gf.data_start()) {
        err = "gguf_lora: out-of-bounds tensor '" + ti.name + "' in " + gf.path();
        return false;
    }
    const uint8_t* raw = gf.tensor_data(ti);
    dst.resize((size_t) nelem);
    if (ti.type == 0) {  // F32
        const float* src = reinterpret_cast<const float*>(raw);
        for (uint64_t i = 0; i < nelem; ++i) dst[(size_t) i] = __float2half(src[i]);
        return true;
    }
    if (ti.type == 1) {  // F16
        std::memcpy(dst.data(), raw, (size_t) (nelem * sizeof(__half)));
        return true;
    }
    if (ti.type == 30) {  // BF16
        const uint16_t* src = reinterpret_cast<const uint16_t*>(raw);
        for (uint64_t i = 0; i < nelem; ++i) dst[(size_t) i] = __float2half(f32_from_bf16(src[i]));
        return true;
    }
    err = "gguf_lora: unsupported tensor type " + std::string(ti.type_name()) + " for '" + ti.name + "'";
    return false;
}

std::string stem_of_path(const std::string& p) {
    size_t slash = p.find_last_of("/\\");
    std::string base = (slash == std::string::npos) ? p : p.substr(slash + 1);
    size_t dot = base.rfind('.');
    return (dot == std::string::npos) ? base : base.substr(0, dot);
}

std::string json_escape(const std::string& s) {
    std::string o;
    o.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '"') o += "\\\"";
        else if (c == '\\') o += "\\\\";
        else if (c == '\n') o += "\\n";
        else if (c == '\r') o += "\\r";
        else if (c == '\t') o += "\\t";
        else o.push_back(c);
    }
    return o;
}

bool sync_scale_state_unlocked(std::string& err) {
    GgufLoraScaleState st{};
    uint64_t h = 1469598103934665603ull;
    bool any = false;
    for (int i = 0; i < g_lora.num_adapters; ++i) {
        const float sc = g_lora.entries[(size_t) i].scale;
        const float eff = sc * g_lora.alpha_over_rank[(size_t) i];
        st.eff_scales[i] = eff;
        if (std::fabs(sc) > kActiveEps && g_lora.entries[(size_t) i].hooks > 0) {
            st.active_ids[st.n_active++] = i;
            any = true;
            uint32_t bits = 0;
            std::memcpy(&bits, &sc, sizeof(bits));
            const uint64_t mix = ((uint64_t) (uint32_t) i << 32) | (uint64_t) bits;
            for (int b = 0; b < 8; ++b) {
                h ^= (mix >> (b * 8)) & 0xffu;
                h *= 1099511628211ull;
            }
        }
    }
    const cudaError_t e = cudaMemcpy(g_lora.d_state, &st, sizeof(st), cudaMemcpyHostToDevice);
    if (e != cudaSuccess) {
        err = std::string("gguf_lora: failed to upload scale state: ") + cudaGetErrorString(e);
        return false;
    }
    g_lora.h_state = st;
    g_lora.cache_key = any ? (h == 0 ? 1ull : h) : 0ull;
    return true;
}

float* select_scratch(GgufLoraTarget target) {
    if (target == GgufLoraTarget::kQsaQ) return g_lora.d_tmp_q;
    if (target == GgufLoraTarget::kShGate || target == GgufLoraTarget::kShUp || target == GgufLoraTarget::kShDown)
        return g_lora.d_tmp_sh;
    return g_lora.d_tmp_main;
}

}  // namespace

bool gguf_lora_loaded() { return g_lora.ready && g_lora.num_adapters > 0; }

bool gguf_lora_has(int64_t layer, GgufLoraTarget target) {
    if (!g_lora.ready || layer < 0 || layer >= g_lora.n_layers) return false;
    const int ti = (int) target;
    if (ti < 0 || ti >= (int) GgufLoraTarget::kCount) return false;
    return g_lora.hook_meta[(size_t) layer * (size_t) GgufLoraTarget::kCount + (size_t) ti].present;
}

bool gguf_lora_has_qsa(int64_t layer) {
    return g_lora.ready && layer >= 0 && layer < g_lora.n_layers && g_lora.layer_has_qsa[(size_t) layer];
}

bool gguf_lora_has_gdn(int64_t layer) {
    return g_lora.ready && layer >= 0 && layer < g_lora.n_layers && g_lora.layer_has_gdn[(size_t) layer];
}

bool gguf_lora_has_sh(int64_t layer) {
    return g_lora.ready && layer >= 0 && layer < g_lora.n_layers && g_lora.layer_has_sh[(size_t) layer];
}

bool gguf_lora_has_half0(int64_t layer) {
    return gguf_lora_has_qsa(layer) || gguf_lora_has_gdn(layer);
}

uint64_t gguf_lora_cache_key() {
    return g_lora.ready ? g_lora.cache_key : 0ull;
}

void gguf_lora_free() {
    std::lock_guard<std::mutex> lk(g_lora.mu);
    g_lora.reset_unlocked();
}

bool gguf_lora_load(const std::vector<std::pair<std::string, float>>& specs, int64_t n_layers,
                    std::string& summary, std::string& err) {
    std::lock_guard<std::mutex> lk(g_lora.mu);
    g_lora.reset_unlocked();
    if (specs.empty()) return true;
    if ((int) specs.size() > kMaxGgufLoraAdapters) {
        err = "gguf_lora: at most " + std::to_string(kMaxGgufLoraAdapters) + " adapters supported, got " +
              std::to_string(specs.size());
        return false;
    }
    if (n_layers <= 0) {
        err = "gguf_lora: invalid n_layers";
        return false;
    }

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) dev = 0;
    g_lora.device = dev;
    g_lora.n_layers = n_layers;
    g_lora.num_adapters = (int) specs.size();

    const size_t n_hooks = (size_t) n_layers * (size_t) GgufLoraTarget::kCount;
    g_lora.hook_meta.assign(n_hooks, HookMeta{});
    g_lora.layer_has_qsa.assign((size_t) n_layers, false);
    g_lora.layer_has_gdn.assign((size_t) n_layers, false);
    g_lora.layer_has_sh.assign((size_t) n_layers, false);
    g_lora.entries.resize(specs.size());
    g_lora.alpha_over_rank.assign(specs.size(), 1.0f);

    std::vector<GgufLoraDevPair> host_pairs(n_hooks * specs.size(), GgufLoraDevPair{});
    uint64_t total_vram_bytes = 0;
    int total_hooks_loaded = 0;

    for (size_t ai = 0; ai < specs.size(); ++ai) {
        const std::string& path = specs[ai].first;
        const float init_scale = specs[ai].second;
        if (!std::isfinite(init_scale)) {
            g_lora.reset_unlocked();
            err = "gguf_lora: non-finite initial scale for " + path;
            return false;
        }
        try {
            strata::GgufFile gf(path);
            float file_alpha = 0.0f;
            if (const auto* av = gf.get("adapter.lora.alpha")) {
                file_alpha = (float) av->num();
            }

            struct RawPair {
                const strata::TensorInfo* ta = nullptr;
                const strata::TensorInfo* tb = nullptr;
                int64_t layer = -1;
                GgufLoraTarget target = GgufLoraTarget::kCount;
            };
            std::map<std::pair<int64_t, int>, RawPair> found;

            for (const auto& t : gf.tensors()) {
                if (t.name.rfind("blk.", 0) != 0) continue;
                const size_t dot1 = t.name.find('.', 4);
                if (dot1 == std::string::npos) continue;
                const int64_t l = std::strtoll(t.name.c_str() + 4, nullptr, 10);
                if (l < 0 || l >= n_layers) continue;

                const std::string rest = t.name.substr(dot1 + 1);
                bool is_a = false;
                std::string wname;
                if (rest.size() > 7 && rest.compare(rest.size() - 7, 7, ".lora_a") == 0) {
                    is_a = true;
                    wname = rest.substr(0, rest.size() - 7);
                } else if (rest.size() > 7 && rest.compare(rest.size() - 7, 7, ".lora_b") == 0) {
                    is_a = false;
                    wname = rest.substr(0, rest.size() - 7);
                } else {
                    continue;
                }

                GgufLoraTarget tgt;
                if (!map_weight_to_target(wname, tgt)) continue;
                auto& rp = found[{l, (int) tgt}];
                rp.layer = l;
                rp.target = tgt;
                if (is_a) rp.ta = &t;
                else rp.tb = &t;
            }

            // First pass over matched pairs: validate shapes, convert to contiguous host FP16 slab for single cudaMalloc.
            struct DecodedHook {
                int64_t layer;
                GgufLoraTarget target;
                int in_dim;
                int out_dim;
                int rank;
                size_t off_a;  // element offset in adapter_slab
                size_t off_b;
            };
            std::vector<DecodedHook> decoded;
            std::vector<__half> adapter_slab;
            std::vector<__half> buf_a, buf_b;
            int detected_rank = 0;

            for (const auto& [key, rp] : found) {
                if (!rp.ta || !rp.tb) {
                    g_lora.reset_unlocked();
                    err = "gguf_lora: unpaired lora_a/lora_b on layer " + std::to_string(rp.layer) + " in " + path;
                    return false;
                }
                if (rp.ta->shape.size() != 2 || rp.tb->shape.size() != 2 || rp.ta->shape[1] != rp.tb->shape[0]) {
                    g_lora.reset_unlocked();
                    err = "gguf_lora: shape mismatch for '" + rp.ta->name + "' / '" + rp.tb->name + "' in " + path;
                    return false;
                }
                const int in_dim = (int) rp.ta->shape[0];
                const int rank = (int) rp.ta->shape[1];
                const int out_dim = (int) rp.tb->shape[1];
                if (rank <= 0 || rank > kMaxGgufLoraRank || in_dim <= 0 || out_dim <= 0) {
                    g_lora.reset_unlocked();
                    err = "gguf_lora: unsupported rank/dims (" + std::to_string(rank) + ") in " + path;
                    return false;
                }
                if (detected_rank == 0) detected_rank = rank;

                HookMeta& hm = g_lora.hook_meta[(size_t) rp.layer * (size_t) GgufLoraTarget::kCount + (size_t) rp.target];
                if (hm.present && (hm.in_dim != in_dim || hm.out_dim != out_dim)) {
                    g_lora.reset_unlocked();
                    err = "gguf_lora: conflicting hook dimensions across adapters on layer " + std::to_string(rp.layer);
                    return false;
                }
                hm.present = true;
                hm.in_dim = in_dim;
                hm.out_dim = out_dim;
                hm.max_rank = std::max(hm.max_rank, rank);

                if (rp.target == GgufLoraTarget::kQsaQ || rp.target == GgufLoraTarget::kQsaK ||
                    rp.target == GgufLoraTarget::kQsaV || rp.target == GgufLoraTarget::kQsaO) {
                    g_lora.layer_has_qsa[(size_t) rp.layer] = true;
                } else if (rp.target == GgufLoraTarget::kShGate || rp.target == GgufLoraTarget::kShUp ||
                           rp.target == GgufLoraTarget::kShDown) {
                    g_lora.layer_has_sh[(size_t) rp.layer] = true;
                } else if (rp.target != GgufLoraTarget::kMoeGate) {
                    g_lora.layer_has_gdn[(size_t) rp.layer] = true;
                }

                if (!decode_gguf_tensor_to_f16(gf, *rp.ta, buf_a, err) ||
                    !decode_gguf_tensor_to_f16(gf, *rp.tb, buf_b, err)) {
                    g_lora.reset_unlocked();
                    return false;
                }
                const size_t off_a = adapter_slab.size();
                adapter_slab.insert(adapter_slab.end(), buf_a.begin(), buf_a.end());
                // Align each sub-tensor to 16 elements (32 bytes)
                while (adapter_slab.size() % 16 != 0) adapter_slab.push_back(__float2half(0.0f));
                const size_t off_b = adapter_slab.size();
                adapter_slab.insert(adapter_slab.end(), buf_b.begin(), buf_b.end());
                while (adapter_slab.size() % 16 != 0) adapter_slab.push_back(__float2half(0.0f));

                decoded.push_back(DecodedHook{rp.layer, rp.target, in_dim, out_dim, rank, off_a, off_b});
            }

            __half* d_slab = nullptr;
            if (!adapter_slab.empty()) {
                const size_t slab_bytes = adapter_slab.size() * sizeof(__half);
                d_slab = static_cast<__half*>(g_lora.alloc_dev(slab_bytes, err));
                if (!d_slab) {
                    g_lora.reset_unlocked();
                    return false;
                }
                const cudaError_t ce = cudaMemcpy(d_slab, adapter_slab.data(), slab_bytes, cudaMemcpyHostToDevice);
                if (ce != cudaSuccess) {
                    g_lora.reset_unlocked();
                    err = std::string("gguf_lora: cudaMemcpy slab failed: ") + cudaGetErrorString(ce);
                    return false;
                }
                total_vram_bytes += slab_bytes;
            }

            for (const auto& dh : decoded) {
                const size_t hidx =
                    ((size_t) dh.layer * (size_t) GgufLoraTarget::kCount + (size_t) dh.target) * specs.size() + ai;
                host_pairs[hidx] = GgufLoraDevPair{
                    d_slab + dh.off_a,
                    d_slab + dh.off_b,
                    dh.in_dim,
                    dh.out_dim,
                    dh.rank,
                    0,
                };
            }

            const float alpha = (file_alpha > 0.0f) ? file_alpha : (float) std::max(1, detected_rank);
            g_lora.alpha_over_rank[ai] = (detected_rank > 0) ? (alpha / (float) detected_rank) : 1.0f;
            g_lora.entries[ai] = GgufLoraEntry{
                (int) ai,
                stem_of_path(path),
                path,
                init_scale,
                alpha,
                detected_rank,
                (int) decoded.size(),
            };
            total_hooks_loaded += (int) decoded.size();
        } catch (const std::exception& ex) {
            g_lora.reset_unlocked();
            err = std::string("gguf_lora: failed loading '") + path + "': " + ex.what();
            return false;
        }
    }

    const size_t pairs_bytes = host_pairs.size() * sizeof(GgufLoraDevPair);
    g_lora.d_pairs = static_cast<GgufLoraDevPair*>(g_lora.alloc_dev(pairs_bytes, err));
    g_lora.d_state = static_cast<GgufLoraScaleState*>(g_lora.alloc_dev(sizeof(GgufLoraScaleState), err));
    const size_t scratch_bytes =
        (size_t) specs.size() * (size_t) kChunkTok * (size_t) kMaxGgufLoraRank * sizeof(float);
    g_lora.d_tmp_main = static_cast<float*>(g_lora.alloc_dev(scratch_bytes, err));
    g_lora.d_tmp_q = static_cast<float*>(g_lora.alloc_dev(scratch_bytes, err));
    g_lora.d_tmp_sh = static_cast<float*>(g_lora.alloc_dev(scratch_bytes, err));
    if (!g_lora.d_pairs || !g_lora.d_state || !g_lora.d_tmp_main || !g_lora.d_tmp_q || !g_lora.d_tmp_sh) {
        g_lora.reset_unlocked();
        return false;
    }
    if (cudaMemcpy(g_lora.d_pairs, host_pairs.data(), pairs_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        g_lora.reset_unlocked();
        err = "gguf_lora: failed uploading pair descriptor table";
        return false;
    }
    total_vram_bytes += pairs_bytes + sizeof(GgufLoraScaleState) + 3 * scratch_bytes;

    g_lora.ready = true;
    if (!sync_scale_state_unlocked(err)) {
        g_lora.reset_unlocked();
        return false;
    }

    char buf[256];
    std::snprintf(buf, sizeof(buf), "%d adapters, %d hooks, %.1f MiB FP16 VRAM, %d initially active",
                  g_lora.num_adapters, total_hooks_loaded, (double) total_vram_bytes / (1024.0 * 1024.0),
                  g_lora.h_state.n_active);
    summary = buf;
    return true;
}

bool gguf_lora_set_scales(const std::vector<std::pair<int, float>>& updates, std::string& err) {
    std::lock_guard<std::mutex> lk(g_lora.mu);
    if (!g_lora.ready) {
        if (updates.empty()) return true;
        err = "gguf_lora: engine has no loaded GGUF LoRA adapters";
        return false;
    }
    for (const auto& [id, sc] : updates) {
        if (id < 0 || id >= g_lora.num_adapters) {
            err = "gguf_lora: adapter id " + std::to_string(id) + " out of range [0, " +
                  std::to_string(g_lora.num_adapters - 1) + "]";
            return false;
        }
        if (!std::isfinite(sc)) {
            err = "gguf_lora: non-finite scale for adapter id " + std::to_string(id);
            return false;
        }
    }
    for (const auto& [id, sc] : updates) {
        g_lora.entries[(size_t) id].scale = sc;
    }
    return sync_scale_state_unlocked(err);
}

std::string gguf_lora_json() {
    std::lock_guard<std::mutex> lk(g_lora.mu);
    std::ostringstream os;
    os << "[";
    for (size_t i = 0; i < g_lora.entries.size(); ++i) {
        const auto& e = g_lora.entries[i];
        if (i > 0) os << ",";
        char sbuf[64];
        std::snprintf(sbuf, sizeof(sbuf), "%.6g", (double) e.scale);
        os << "{\"id\":" << e.id
           << ",\"name\":\"" << json_escape(e.name) << "\""
           << ",\"path\":\"" << json_escape(e.path) << "\""
           << ",\"scale\":" << sbuf
           << ",\"rank\":" << e.rank << "}";
    }
    os << "]";
    return os.str();
}

void gguf_lora_add(const float* x, int x_ld, float* y, int y_ld, int64_t layer, GgufLoraTarget target,
                   int n_tok, void* stream) {
    if (!g_lora.ready || n_tok <= 0 || layer < 0 || layer >= g_lora.n_layers) return;
    const int ti = (int) target;
    if (ti < 0 || ti >= (int) GgufLoraTarget::kCount) return;
    const size_t hook_idx = (size_t) layer * (size_t) GgufLoraTarget::kCount + (size_t) ti;
    const HookMeta& hm = g_lora.hook_meta[hook_idx];
    if (!hm.present || hm.max_rank <= 0) return;

    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const GgufLoraDevPair* d_hook_pairs = g_lora.d_pairs + hook_idx * (size_t) g_lora.num_adapters;
    float* tmp = select_scratch(target);

    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        const float* xp = x + (size_t) t0 * (size_t) x_ld;
        float* yp = y + (size_t) t0 * (size_t) y_ld;
        gguf_lora_proj_a_f32_kernel<<<dim3((unsigned) hm.max_rank, (unsigned) nt), 256, 0, cs>>>(
            xp, x_ld, d_hook_pairs, g_lora.d_state, tmp, hm.in_dim, hm.max_rank, nt);
        gguf_lora_proj_b_add_kernel<<<dim3((unsigned) ((hm.out_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
            tmp, d_hook_pairs, g_lora.d_state, yp, y_ld, hm.out_dim, hm.max_rank, nt);
    }
}

void gguf_lora_add_f16(const uint16_t* x_f16, int x_ld, float* y, int y_ld, int64_t layer, GgufLoraTarget target,
                       int n_tok, void* stream) {
    if (!g_lora.ready || n_tok <= 0 || layer < 0 || layer >= g_lora.n_layers) return;
    const int ti = (int) target;
    if (ti < 0 || ti >= (int) GgufLoraTarget::kCount) return;
    const size_t hook_idx = (size_t) layer * (size_t) GgufLoraTarget::kCount + (size_t) ti;
    const HookMeta& hm = g_lora.hook_meta[hook_idx];
    if (!hm.present || hm.max_rank <= 0) return;

    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const GgufLoraDevPair* d_hook_pairs = g_lora.d_pairs + hook_idx * (size_t) g_lora.num_adapters;
    float* tmp = select_scratch(target);

    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        const uint16_t* xp = x_f16 + (size_t) t0 * (size_t) x_ld;
        float* yp = y + (size_t) t0 * (size_t) y_ld;
        gguf_lora_proj_a_f16_kernel<<<dim3((unsigned) hm.max_rank, (unsigned) nt), 256, 0, cs>>>(
            xp, x_ld, d_hook_pairs, g_lora.d_state, tmp, hm.in_dim, hm.max_rank, nt);
        gguf_lora_proj_b_add_kernel<<<dim3((unsigned) ((hm.out_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
            tmp, d_hook_pairs, g_lora.d_state, yp, y_ld, hm.out_dim, hm.max_rank, nt);
    }
}

}  // namespace strata::kernels
