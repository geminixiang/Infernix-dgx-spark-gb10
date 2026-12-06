#pragma once
// Device side of TextConfig::loop: the sidecar's weights (loop_adapter_mlx.safetensors, sushi-compat export) laid
// out for the loop adapter ops, and the buffers of the recurrent passes.
#include "core/tensor.h"
#include "models/qwen4_exp/config.h"
#include <cstddef>
#include <cstdint>
#include <map>
#include <vector>

namespace infernix::models::qwen4_exp::execution {

struct LoopMixerWeights {
    void* a      = nullptr; // BF16 [rank, S*H] (row-major, ops::LoraShrinkWeight)
    void* bt     = nullptr; // BF16 [S*H, rank]
    float* norm  = nullptr; // FP32 [S, H]
    std::vector<float*> one_plus_dkappa; // per extra pass p (index p - 1): FP32 [S, H]
    std::vector<float*> gamma;
};

struct LoopRuntime {
    LoopRuntime(const TextConfig& config, std::int32_t max_columns);
    ~LoopRuntime();
    LoopRuntime(const LoopRuntime&)            = delete;
    LoopRuntime& operator=(const LoopRuntime&) = delete;

    std::int32_t rank = 0, width = 0, max_columns = 0;
    static constexpr std::int32_t kChunk = 1024; // columns per entry/mixer step (bounds the FP32 workspace)
    // Workspace entry.
    void* entry_a       = nullptr; // BF16 [rank, 2*S*H]
    void* entry_bt      = nullptr; // BF16 [S*H, rank]
    float* norm_s       = nullptr;
    float* norm_a       = nullptr;
    std::vector<float*> gs, gm; // per extra pass p (index p - 1): FP32 [S, H]
    std::map<std::uint32_t, LoopMixerWeights> mixers;
    // Buffers.
    void* anchor = nullptr; // BF16 [S*H, max_columns]: the residual entering core_start
    void* state  = nullptr; // BF16 [S*H, max_columns]: the previous pass's core exit
    void* cat    = nullptr; // BF16 [2*S*H, kChunk]
    void* u      = nullptr; // BF16 [rank, kChunk]
    float* delta = nullptr; // FP32 [S*H, kChunk]
    float* stats = nullptr; // FP32 [kChunk, S, 4]
    std::size_t device_bytes = 0;

private:
    std::vector<void*> allocations_;
    void* upload(const void* host, std::size_t bytes);
};

} // namespace infernix::models::qwen4_exp::execution
