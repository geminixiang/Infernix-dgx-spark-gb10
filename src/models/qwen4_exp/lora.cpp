#include "models/qwen4_exp/lora.h"

#include "artifact/schema.h"
#include "infernix/ops/lora.h"

#include <cmath>
#include <cstdio>
#include <string>

namespace infernix::models::qwen4_exp {
namespace {

std::uint32_t round_up16(std::uint32_t value) { return (value + 15U) / 16U * 16U; }

std::string base_named(const artifact::PeftLoraAdapter& adapter) {
    return adapter.base_model().empty() ? std::string{} : " (it names " + adapter.base_model() + ")";
}

[[noreturn]] void refuse(const artifact::PeftLoraAdapter& adapter, const std::string& what) {
    throw artifact::ArtifactError("LoRA adapter " + adapter.weights_path().parent_path().string() + " is refused: " +
                                  what);
}

} // namespace

LoraBinding bind_lora(const std::filesystem::path& path, const TextConfig& text, float lora_scale) {
    auto adapter = std::make_shared<const artifact::PeftLoraAdapter>(path);
    if (!std::isfinite(lora_scale)) {
        refuse(*adapter, "its scale multiplier is not finite");
    }
    if (adapter->modules().empty()) {
        refuse(*adapter, "it holds no LoRA modules");
    }
    LoraBinding binding;
    binding.scale_multiplier = lora_scale;
    constexpr std::uint32_t kShrinkMultiple =
        static_cast<std::uint32_t>(ops::kLoraShrinkChunk * ops::kLoraShrinkGroup);
    if (text.hidden_size == 0 || text.hidden_size % kShrinkMultiple != 0) {
        refuse(*adapter, "this model's hidden_size (" + std::to_string(text.hidden_size) +
                             ") is not a positive multiple of " + std::to_string(kShrinkMultiple));
    }
    std::uint32_t max_rank = 0;
    std::string max_rank_module;
    for (std::size_t index = 0; index < adapter->modules().size(); ++index) {
        const artifact::PeftLoraModule& m = adapter->modules()[index];
        if (m.module != "lm_head") {
            refuse(*adapter, "it adapts module '" + m.module +
                                 "'; Qwen4Exp currently supports LoRA adapters targeting 'lm_head' only");
        }
        if (binding.output_head) {
            refuse(*adapter, "it holds module '" + m.module + "' twice");
        }
        if (m.in != text.hidden_size || m.out != text.vocab_size) {
            refuse(*adapter, "its module '" + m.module + "' maps [" + std::to_string(m.in) + "] to [" +
                                 std::to_string(m.out) + "], but this model's lm_head maps [" +
                                 std::to_string(text.hidden_size) + "] to [" + std::to_string(text.vocab_size) +
                                 "]: the adapter was trained for another base model" + base_named(*adapter));
        }
        if (!std::isfinite(m.scale * lora_scale)) {
            refuse(*adapter, "module '" + m.module + "' overflows with scale multiplier " + std::to_string(lora_scale));
        }
        binding.output_head = index;
        if (m.rank > max_rank) {
            max_rank        = m.rank;
            max_rank_module = m.module;
        }
    }
    binding.padded_rank = round_up16(max_rank);
    if (binding.padded_rank > static_cast<std::uint32_t>(ops::kLoraMaxRank)) {
        refuse(*adapter, "its rank is " + std::to_string(max_rank) + " (module '" + max_rank_module +
                             "'), and Infernix currently supports LoRA adapters up to rank " +
                             std::to_string(ops::kLoraMaxRank));
    }
    binding.adapter = std::move(adapter);
    return binding;
}

std::string LoraBinding::describe() const {
    if (!output_head) { return "no adapted modules"; }
    const artifact::PeftLoraModule& m = module(*output_head);
    const float effective            = m.scale * scale_multiplier;
    char scale_note[64]              = "";
    if (scale_multiplier != 1.0F) {
        std::snprintf(scale_note, sizeof(scale_note), " (x%g)", static_cast<double>(scale_multiplier));
    }
    char line[512];
    std::snprintf(line, sizeof(line),
                  "lm_head [%llu -> %llu], rank %u (padded %u), scale %g%s, %s factors, base %s",
                  static_cast<unsigned long long>(m.in), static_cast<unsigned long long>(m.out),
                  m.rank, padded_rank, static_cast<double>(effective), scale_note, adapter->dtype().c_str(),
                  adapter->base_model().empty() ? "unnamed" : adapter->base_model().c_str());
    return line;
}

std::uint64_t LoraBinding::device_bytes(bool lossless) const {
    if (!output_head) { return 0; }
    const artifact::PeftLoraModule& m = module(*output_head);
    const std::uint64_t r            = padded_rank;
    if (!lossless) {
        return lora_region_bytes(r * m.in * 2) + lora_region_bytes(lora_padded_rows(m.out) * r * 2);
    }
    return lora_region_bytes(r * m.in * 6) + lora_region_bytes(m.out * r * 4);
}

} // namespace infernix::models::qwen4_exp
