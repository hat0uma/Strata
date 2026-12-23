// Strata cleanroom dense-writer adapter loader for strata-dsv41 (DeepSeek-V4.1-Flash-1214).
// Supports:
//   1. PEFT dense-writer LoRA (.safetensors, or directory containing adapter_model.safetensors + adapter_config.json)
//      targeting layers.{L}.attn.wo_b and/or layers.{L}.ffn.shared_experts.w2 (F32 / BF16 / F16).
//   2. NInfer direction-projection GGUF (.gguf, adapter.type = "ninfer.direction")
//      targeting blk.{L}.attn_output.{basis,strength} and/or blk.{L}.ffn_down_shexp.{basis,strength}.
//   3. Standard llama.cpp LoRA GGUF (.gguf, adapter.type = "lora") for dense writers
//      (blk.{L}.attn_output_b.weight.lora_{a,b} and/or blk.{L}.ffn_down_shexp.weight.lora_{a,b}).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace strata::ds4 {

struct DenseLoraHost {
    int rank = 0;
    int in_dim = 0;
    int out_dim = 0;
    float alpha_scale = 1.0f;  // lora_alpha / rank
    std::vector<float> A;      // [rank, in_dim] row-major
    std::vector<float> B_T;    // [rank, out_dim] row-major (transposed from [out_dim, rank] for coalesced CUDA access)
};

struct DirProjHost {
    int rank = 0;
    int dim = 0;
    std::vector<float> basis_T;   // [rank, dim] row-major (transposed from GGUF [dim, rank] linear layout)
    std::vector<float> strength;  // [rank]
};

struct LayerAdapterHost {
    DenseLoraHost wo_b_lora;
    DenseLoraHost s2_lora;
    DirProjHost wo_b_dir;
    DirProjHost s2_dir;
};

struct AdapterHost {
    std::string path;
    std::string kind;  // "peft_lora", "gguf_lora", "ninfer_direction"
    uint64_t file_size = 0;
    int n_wo_b = 0;
    int n_s2 = 0;
    int max_rank = 0;
    int skipped_other = 0;
    std::vector<LayerAdapterHost> layers;
};

/// Load a dense-writer adapter from a .safetensors file, PEFT adapter directory, or .gguf file.
/// Validates dimensions against (n_layers, dim, wo_b_in, s2_in).
bool load_adapter_file(const std::string& path, int n_layers, int dim, int wo_b_in, int s2_in,
                       AdapterHost& out, std::string& err);

}  // namespace strata::ds4
