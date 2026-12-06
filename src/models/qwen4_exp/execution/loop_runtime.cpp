#include "models/qwen4_exp/execution/loop_runtime.h"
#include "core/device.h"
#include <cuda_runtime.h>
#include <nlohmann/json.hpp>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <set>
#include <string>

namespace infernix::models::qwen4_exp::execution {
namespace {

struct HostTensor {
    std::string dtype;
    std::vector<std::int64_t> shape;
    std::vector<std::uint8_t> bytes;
};

std::map<std::string, HostTensor> read_safetensors(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { throw std::runtime_error("loop sidecar: cannot open " + path); }
    std::uint64_t header_len = 0;
    in.read(reinterpret_cast<char*>(&header_len), 8);
    if (!in || header_len == 0 || header_len > (1ULL << 26)) { throw std::runtime_error("loop sidecar: bad header"); }
    std::string header(header_len, '\0');
    in.read(header.data(), static_cast<std::streamsize>(header_len));
    const nlohmann::json meta = nlohmann::json::parse(header);
    const std::streamoff base = static_cast<std::streamoff>(8 + header_len);
    std::map<std::string, HostTensor> out;
    for (const auto& [name, v] : meta.items()) {
        if (name == "__metadata__") { continue; }
        HostTensor t;
        t.dtype = v.at("dtype").get<std::string>();
        for (const auto& d : v.at("shape")) { t.shape.push_back(d.get<std::int64_t>()); }
        const auto begin = v.at("data_offsets").at(0).get<std::uint64_t>();
        const auto end   = v.at("data_offsets").at(1).get<std::uint64_t>();
        t.bytes.resize(end - begin);
        in.seekg(base + static_cast<std::streamoff>(begin));
        in.read(reinterpret_cast<char*>(t.bytes.data()), static_cast<std::streamsize>(end - begin));
        if (!in) { throw std::runtime_error("loop sidecar: short tensor " + name); }
        out.emplace(name, std::move(t));
    }
    return out;
}

std::set<std::string> g_consumed;

const HostTensor& need(const std::map<std::string, HostTensor>& m, const std::string& name, const char* dtype,
                       std::vector<std::int64_t> shape) {
    g_consumed.insert(name);
    const auto it = m.find(name);
    if (it == m.end()) { throw std::runtime_error("loop sidecar: missing " + name); }
    if (it->second.dtype != dtype || it->second.shape != shape) {
        throw std::runtime_error("loop sidecar: unexpected dtype or shape for " + name);
    }
    return it->second;
}

// BF16 [rows, cols] row-major -> BF16 [cols, rows] row-major.
std::vector<std::uint16_t> transpose_bf16(const HostTensor& t) {
    const auto rows = static_cast<std::size_t>(t.shape[0]), cols = static_cast<std::size_t>(t.shape[1]);
    const auto* src = reinterpret_cast<const std::uint16_t*>(t.bytes.data());
    std::vector<std::uint16_t> out(rows * cols);
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c = 0; c < cols; ++c) { out[c * rows + r] = src[r * cols + c]; }
    }
    return out;
}

} // namespace

void* LoopRuntime::upload(const void* host, std::size_t bytes) {
    void* p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, bytes));
    allocations_.push_back(p);
    device_bytes += bytes;
    if (host != nullptr) { CUDA_CHECK(cudaMemcpy(p, host, bytes, cudaMemcpyHostToDevice)); }
    return p;
}

LoopRuntime::LoopRuntime(const TextConfig& c, std::int32_t columns) : max_columns(columns) {
    const auto& loop = c.loop;
    const std::int64_t S = c.hc.streams, H = c.hidden_size, W = S * H;
    width                = static_cast<std::int32_t>(W);
    const auto weights   = read_safetensors(loop.dir + "/loop_adapter_mlx.safetensors");
    const auto& ea       = weights.at("workspace_entry.entry_a_t");
    rank                 = static_cast<std::int32_t>(ea.shape.size() == 2 ? ea.shape[1] : 0);
    if (rank <= 0 || rank % 16 != 0 || rank > 128) { throw std::runtime_error("loop sidecar: unsupported rank"); }
    const auto upload_t = [&](const HostTensor& t) {
        const auto host = transpose_bf16(t);
        return upload(host.data(), host.size() * 2);
    };
    const auto upload_f32 = [&](const HostTensor& t) {
        return static_cast<float*>(upload(t.bytes.data(), t.bytes.size()));
    };
    entry_a  = upload_t(need(weights, "workspace_entry.entry_a_t", "BF16", {2 * W, rank}));
    entry_bt = upload_t(need(weights, "workspace_entry.entry_b_t", "BF16", {rank, W}));
    norm_s   = upload_f32(need(weights, "workspace_entry.norm_s.weight", "F32", {S, H}));
    norm_a   = upload_f32(need(weights, "workspace_entry.norm_a.weight", "F32", {S, H}));
    for (std::uint32_t p = 1; p < loop.passes; ++p) {
        const std::string pre = "pass." + std::to_string(p) + ".";
        gs.push_back(upload_f32(need(weights, pre + "workspace_entry.gs_tanh", "F32", {S, H})));
        gm.push_back(upload_f32(need(weights, pre + "workspace_entry.gm", "F32", {S, H})));
    }
    for (const std::uint32_t l : loop.mixer_layers) {
        const std::string m = "mixer." + std::to_string(l) + ".";
        LoopMixerWeights w;
        w.a    = upload_t(need(weights, m + "mix_a_t", "BF16", {W, rank}));
        w.bt   = upload_t(need(weights, m + "mix_b_t", "BF16", {rank, W}));
        w.norm = upload_f32(need(weights, m + "norm.weight", "F32", {S, H}));
        for (std::uint32_t p = 1; p < loop.passes; ++p) {
            const std::string pre = "pass." + std::to_string(p) + "." + m;
            w.one_plus_dkappa.push_back(upload_f32(need(weights, pre + "one_plus_dkappa", "F32", {S, H})));
            w.gamma.push_back(upload_f32(need(weights, pre + "gamma", "F32", {S, H})));
        }
        mixers.emplace(l, std::move(w));
    }
    // Every tensor in the file must be consumed: a non-zero LoRA or router delta the runtime does not implement must
    // fail loudly instead of being silently ignored.
    for (const auto& [name, t] : weights) {
        if (!g_consumed.contains(name)) { throw std::runtime_error("loop sidecar: unsupported tensor " + name); }
    }
    g_consumed.clear();
    const std::size_t big = static_cast<std::size_t>(W) * static_cast<std::size_t>(max_columns) * 2;
    anchor = upload(nullptr, big);
    state  = upload(nullptr, big);
    cat    = upload(nullptr, static_cast<std::size_t>(2 * W) * kChunk * 2);
    u      = upload(nullptr, static_cast<std::size_t>(rank) * kChunk * 2);
    delta  = static_cast<float*>(upload(nullptr, static_cast<std::size_t>(W) * kChunk * 4));
    stats  = static_cast<float*>(upload(nullptr, static_cast<std::size_t>(kChunk) * S * 4 * 4));
    std::fprintf(stderr, "[loop] sidecar %s: core [%u, %u) x %u passes, %zu mixers, rank %d, %zu MiB on device\n",
                 loop.dir.c_str(), loop.core_start, loop.core_end, loop.passes, mixers.size(), rank,
                 device_bytes >> 20);
}

LoopRuntime::~LoopRuntime() {
    for (void* p : allocations_) { (void)cudaFree(p); }
}

} // namespace infernix::models::qwen4_exp::execution
