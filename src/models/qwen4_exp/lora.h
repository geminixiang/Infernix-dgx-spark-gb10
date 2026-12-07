#pragma once

// A LoRA adapter (--lora) bound to a Qwen4Exp model: Model data, read at load planning. Maps a Hugging Face PEFT
// adapter targeting `lm_head` to the text output head and checks its shapes against the configuration.

#include "artifact/peft_lora.h"
#include "models/qwen4_exp/config.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>

namespace infernix::models::qwen4_exp {

struct LoraBinding {
    std::shared_ptr<const artifact::PeftLoraAdapter> adapter;
    std::optional<std::size_t> output_head; // index into adapter->modules()
    // Rank rounded up to a multiple of 16 (ops::LoraAddend's k-step), at most ops::kLoraMaxRank.
    std::uint32_t padded_rank = 0;
    float scale_multiplier    = 1.0F;

    [[nodiscard]] const artifact::PeftLoraModule& module(std::size_t index) const {
        return adapter->modules().at(index);
    }
    // The startup log's description.
    [[nodiscard]] std::string describe() const;
    // The device bytes of the factors: the fast route's BF16 A and B, or on the lossless route A's three exact planes
    // and B in FP32. A plan counts this before anything is allocated.
    [[nodiscard]] std::uint64_t device_bytes(bool lossless) const;
};

// One factor region: 256-byte aligned, so every operand keeps the alignment the kernels read it with.
[[nodiscard]] constexpr std::uint64_t lora_region_bytes(std::uint64_t bytes) noexcept { return (bytes + 255) / 256 * 256; }
// B's rows on the BF16 route: the output rows rounded up to 16 (the tensor core's m), the padded rows zero.
[[nodiscard]] constexpr std::uint64_t lora_padded_rows(std::uint64_t rows) noexcept { return (rows + 15) / 16 * 16; }

// Reads `path` against the text configuration. Refuses, naming the module and why: empty adapters, anything other than
// `lm_head`, duplicate `lm_head`, a shape that does not match [vocab_size, hidden_size], a hidden_size not divisible
// by kLoraShrinkChunk * kLoraShrinkGroup, and a rank above ops::kLoraMaxRank.
[[nodiscard]] LoraBinding bind_lora(const std::filesystem::path& path, const TextConfig& text,
                                    float lora_scale = 1.0F);

} // namespace infernix::models::qwen4_exp
