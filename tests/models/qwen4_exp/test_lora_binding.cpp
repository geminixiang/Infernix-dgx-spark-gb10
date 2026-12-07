// --lora on Qwen4Exp (models/qwen4_exp/lora.h): a PEFT adapter targeting `lm_head` bound to the text configuration,
// and every refusal (host only).

#include "artifact/safetensors_writer.h"
#include "artifact/schema.h"
#include "models/qwen4_exp/lora.h"

#include <nlohmann/json.hpp>

#include <functional>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace infernix;
using namespace infernix::models::qwen4_exp;
namespace sw = infernix::test::safetensors_writer;
using Json   = nlohmann::json;

void require(bool condition, const std::string& message) {
    if (!condition) { throw std::runtime_error(message); }
}

void rejects(const std::function<void()>& call, const std::string& needle, const std::string& label) {
    try {
        call();
    } catch (const artifact::ArtifactError& error) {
        require(std::string(error.what()).find(needle) != std::string::npos,
                label + ": refused, but the message lacks '" + needle + "': " + error.what());
        return;
    }
    throw std::runtime_error(label + ": accepted");
}

TextConfig qwen4_text(std::uint32_t hidden = 2048, std::uint32_t vocab = 248320) {
    TextConfig text;
    text.hidden_size = hidden;
    text.vocab_size  = vocab;
    return text;
}

struct Module {
    std::string path;
    std::uint64_t in, out;
    std::uint32_t rank = 29;
};

void write_adapter(const std::filesystem::path& dir, const std::vector<Module>& modules, std::uint32_t default_r = 29,
                   float default_alpha = 29.0F, const std::string& dtype = "BF16") {
    std::vector<sw::TensorSpec> tensors;
    int seed = 1;
    for (const Module& m : modules) {
        tensors.push_back({"base_model.model." + m.path + ".lora_A.weight", dtype, {m.rank, m.in},
                           sw::pattern(m.rank * m.in, seed++)});
        tensors.push_back({"base_model.model." + m.path + ".lora_B.weight", dtype, {m.out, m.rank},
                           sw::pattern(m.out * m.rank, seed++)});
    }
    sw::write(dir / "adapter_model.safetensors", tensors);
    sw::write_json(dir / "adapter_config.json",
                   {{"peft_type", "LORA"},
                    {"base_model_name_or_path", "Qwen/Qwen4-35B-A3B"},
                    {"r", default_r},
                    {"lora_alpha", default_alpha},
                    {"target_modules", {"lm_head"}},
                    {"bias", "none"}});
}

void binds_lm_head_rank29() {
    const TextConfig text = qwen4_text(2048, 248320);
    sw::TempDir dir("qwen4_exp_lora");
    write_adapter(dir.path, {{"lm_head", 2048, 248320, 29}}, 29, 29.0F, "BF16");

    const LoraBinding b = bind_lora(dir.path, text);
    require(b.output_head.has_value(), "output_head module bound");
    require(b.padded_rank == 32, "rank 29 rounds up to 32");
    const auto& m = b.module(*b.output_head);
    require(m.module == "lm_head" && m.rank == 29 && m.in == 2048 && m.out == 248320, "module geometry");
    require(m.scale == 1.0F, "alpha 29 / rank 29 == 1.0");
    require(b.describe().find("lm_head [2048 -> 248320], rank 29 (padded 32)") != std::string::npos,
            "description: " + b.describe());

    const std::uint64_t expected_fast =
        lora_region_bytes(32ULL * 2048 * 2) + lora_region_bytes(lora_padded_rows(248320) * 32ULL * 2);
    const std::uint64_t expected_lossless =
        lora_region_bytes(32ULL * 2048 * 6) + lora_region_bytes(248320ULL * 32ULL * 4);
    require(b.device_bytes(false) == expected_fast, "fast-route device bytes");
    require(b.device_bytes(true) == expected_lossless, "lossless-route device bytes");

    for (const float scale : {0.5F, 0.0F, -1.0F}) {
        const LoraBinding scaled = bind_lora(dir.path, text, scale);
        require(scaled.scale_multiplier == scale, "custom scale multiplier stored");
        require(scaled.describe().find("scale ") != std::string::npos, "scaled description: " + scaled.describe());
    }
    rejects([&] { (void)bind_lora(dir.path, text, std::numeric_limits<float>::quiet_NaN()); }, "not finite",
            "NaN lora scale");
    rejects([&] { (void)bind_lora(dir.path, text, std::numeric_limits<float>::infinity()); }, "not finite",
            "Inf lora scale");
}

void refuses() {
    const TextConfig text = qwen4_text(2048, 248320);
    {
        sw::TempDir dir("qwen4_exp_lora_empty");
        write_adapter(dir.path, {});
        rejects([&] { (void)bind_lora(dir.path, text); }, "no LoRA factors", "empty adapter");
    }
    const auto single = [&](const Module& m, const std::string& needle, const std::string& label,
                            const TextConfig& cfg) {
        sw::TempDir dir("qwen4_exp_lora_refusal");
        write_adapter(dir.path, {m}, m.rank, static_cast<float>(m.rank), "BF16");
        rejects([&] { (void)bind_lora(dir.path, cfg); }, needle, label);
    };
    single({"model.layers.0.self_attn.q_proj", 2048, 2048, 16}, "targeting 'lm_head' only", "non-lm_head module", text);
    single({"lm_head", 1024, 248320, 16}, "another base model", "wrong in shape", text);
    single({"lm_head", 2048, 151936, 16}, "another base model", "wrong out shape", text);
    single({"lm_head", 2048, 248320, 129}, "up to rank 128", "rank above 128", text);
    single({"lm_head", 1536, 248320, 16}, "not a positive multiple of 1024", "hidden_size not multiple of 1024",
           qwen4_text(1536, 248320));
}

} // namespace

int main() {
    try {
        binds_lm_head_rank29();
        refuses();
    } catch (const std::exception& error) {
        std::cerr << "FAILED: " << error.what() << "\n";
        return 1;
    }
    std::cout << "PASS\n";
    return 0;
}
