#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace lsmod {

// LS3 learned-weight pack (spec 6.3). File layout, little endian:
//   char     magic[4]       "LS3W"
//   uint32   version        1
//   uint32   tier_id        1 = Eco, 2 = Ultra
//   uint32   channel_counts context channels C | (kernel channels Cb << 8)
//   uint32   value_count    number of fp16 values that follow
//   uint32   crc32          CRC-32 (IEEE, zlib) of the fp16 payload bytes
//   uint16   values[value_count]   (IEEE fp16, layout in shaders/ls3_upscale.hlsl "learned weights")
// The pack is rejected (and LS3 runs its analytic predictor) on any mismatch, truncation, NaN/Inf
// or |value| > kLs3MaxAbsWeight.
constexpr uint32_t kLs3WeightsVersion = 1;
constexpr uint32_t kLs3HeaderBytes = 24;
constexpr float kLs3MaxAbsWeight = 64.0f;
// b2 holds LS3W[1280] float4 = 5120 floats (Ultra needs 4911).
constexpr uint32_t kLs3WeightsCbFloats = 5120;

struct Ls3NetShape {
    uint32_t ctx_channels;    // C:  8 Eco, 16 Ultra
    uint32_t kernel_channels; // Cb: 12 Eco, 24 Ultra
};

// tier_id 1 = Eco, 2 = Ultra; anything else returns {0, 0}.
Ls3NetShape Ls3ShapeForTier(uint32_t tier_id);
// Number of fp32 values the shader reads for this shape (Eco 1547, Ultra 4911).
uint32_t Ls3WeightCount(const Ls3NetShape& shape);

struct Ls3WeightPack {
    uint32_t tier_id = 0;
    Ls3NetShape shape{};
    std::vector<float> values; // decoded fp32, Ls3WeightCount(shape) entries
};

uint32_t Ls3Crc32(const uint8_t* data, size_t size);
float Ls3HalfToFloat(uint16_t h);
uint16_t Ls3FloatToHalf(float f);

// Parses an in-memory .ls3w file. Returns false and sets *error (if given) on any problem.
bool ParseLs3Weights(const uint8_t* data, size_t size, Ls3WeightPack& out, std::string* error = nullptr);
// Builds a valid .ls3w image (tools and tests).
std::vector<uint8_t> BuildLs3Weights(uint32_t tier_id, const std::vector<float>& values);
// Reads and parses a file. Returns false (with *error) when missing or invalid.
bool LoadLs3WeightsFile(const std::wstring& path, Ls3WeightPack& out, std::string* error = nullptr);
// Compiled-in pack for a tier (include/ls3_default_weights.inl). False while no trained pack is baked in.
bool Ls3BuiltinWeights(uint32_t tier_id, Ls3WeightPack& out);

} // namespace lsmod
