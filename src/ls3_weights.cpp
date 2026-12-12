#include "ls3_weights.h"

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>

#include "ls3_default_weights.inl"

namespace lsmod {

namespace {

uint32_t ReadU32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) | (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

void WriteU32(std::vector<uint8_t>& v, uint32_t x) {
    for (int i = 0; i < 4; ++i) {
        v.push_back(static_cast<uint8_t>(x >> (8 * i)));
    }
}

bool Fail(std::string* error, const char* msg) {
    if (error) {
        *error = msg;
    }
    return false;
}

} // namespace

Ls3NetShape Ls3ShapeForTier(uint32_t tier_id) {
    if (tier_id == 1) {
        return {8, 12};
    }
    if (tier_id == 2) {
        return {16, 24};
    }
    return {0, 0};
}

uint32_t Ls3WeightCount(const Ls3NetShape& s) {
    const uint32_t C = s.ctx_channels;
    const uint32_t Cb = s.kernel_channels;
    if (C == 0 || Cb == 0) {
        return 0;
    }
    // ContextNet: stem 9C + 2 blocks (3C^2 + 13C); KernelNet: stem (8 + C)Cb + Cb, block 3Cb^2 + 13Cb,
    // head 7Cb + 7.
    return 9 * C + 2 * (3 * C * C + 13 * C) + (8 + C) * Cb + Cb + 3 * Cb * Cb + 13 * Cb + 7 * Cb + 7;
}

uint32_t Ls3Crc32(const uint8_t* data, size_t size) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < size; ++i) {
        crc ^= data[i];
        for (int k = 0; k < 8; ++k) {
            crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
        }
    }
    return ~crc;
}

float Ls3HalfToFloat(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else { // subnormal
            int e = -1;
            do {
                ++e;
                mant <<= 1;
            } while ((mant & 0x400u) == 0);
            bits = sign | (static_cast<uint32_t>(127 - 15 - e) << 23) | ((mant & 0x3FFu) << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

uint16_t Ls3FloatToHalf(float f) {
    uint32_t bits;
    std::memcpy(&bits, &f, 4);
    const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
    const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x7FFFFFu;
    if (((bits >> 23) & 0xFFu) == 0xFFu) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x200u : 0u));
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (exp <= 0) {
        if (exp < -10) {
            return sign;
        }
        mant |= 0x800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        uint32_t h = mant >> shift;
        if ((mant >> (shift - 1)) & 1u) {
            ++h; // round half up
        }
        return static_cast<uint16_t>(sign | h);
    }
    uint32_t h = (static_cast<uint32_t>(exp) << 10) | (mant >> 13);
    if (mant & 0x1000u) {
        ++h; // round half up (may carry into the exponent, which is correct)
    }
    return static_cast<uint16_t>(sign | h);
}

bool ParseLs3Weights(const uint8_t* data, size_t size, Ls3WeightPack& out, std::string* error) {
    out = {};
    if (!data || size < kLs3HeaderBytes) {
        return Fail(error, "truncated header");
    }
    if (std::memcmp(data, "LS3W", 4) != 0) {
        return Fail(error, "bad magic");
    }
    if (ReadU32(data + 4) != kLs3WeightsVersion) {
        return Fail(error, "unsupported version");
    }
    const uint32_t tier = ReadU32(data + 8);
    const Ls3NetShape shape = Ls3ShapeForTier(tier);
    if (shape.ctx_channels == 0) {
        return Fail(error, "unknown tier");
    }
    const uint32_t channels = ReadU32(data + 12);
    if (channels != (shape.ctx_channels | (shape.kernel_channels << 8))) {
        return Fail(error, "channel counts do not match the tier");
    }
    const uint32_t count = ReadU32(data + 16);
    if (count != Ls3WeightCount(shape) || count > kLs3WeightsCbFloats) {
        return Fail(error, "value count does not match the tier");
    }
    if (size != kLs3HeaderBytes + static_cast<size_t>(count) * 2u) {
        return Fail(error, "file size does not match the value count");
    }
    const uint8_t* payload = data + kLs3HeaderBytes;
    if (Ls3Crc32(payload, static_cast<size_t>(count) * 2u) != ReadU32(data + 20)) {
        return Fail(error, "CRC mismatch");
    }
    out.values.resize(count);
    for (uint32_t i = 0; i < count; ++i) {
        const uint16_t h = static_cast<uint16_t>(payload[2 * i] | (payload[2 * i + 1] << 8));
        if (((h >> 10) & 0x1Fu) == 0x1Fu) {
            out = {};
            return Fail(error, "NaN or Inf weight");
        }
        const float v = Ls3HalfToFloat(h);
        if (!(std::fabs(v) <= kLs3MaxAbsWeight)) {
            out = {};
            return Fail(error, "weight out of range");
        }
        out.values[i] = v;
    }
    out.tier_id = tier;
    out.shape = shape;
    return true;
}

std::vector<uint8_t> BuildLs3Weights(uint32_t tier_id, const std::vector<float>& values) {
    const Ls3NetShape shape = Ls3ShapeForTier(tier_id);
    std::vector<uint8_t> payload;
    payload.reserve(values.size() * 2);
    for (float v : values) {
        const uint16_t h = Ls3FloatToHalf(v);
        payload.push_back(static_cast<uint8_t>(h & 0xFF));
        payload.push_back(static_cast<uint8_t>(h >> 8));
    }
    std::vector<uint8_t> file = {'L', 'S', '3', 'W'};
    WriteU32(file, kLs3WeightsVersion);
    WriteU32(file, tier_id);
    WriteU32(file, shape.ctx_channels | (shape.kernel_channels << 8));
    WriteU32(file, static_cast<uint32_t>(values.size()));
    WriteU32(file, Ls3Crc32(payload.data(), payload.size()));
    file.insert(file.end(), payload.begin(), payload.end());
    return file;
}

bool LoadLs3WeightsFile(const std::wstring& path, Ls3WeightPack& out, std::string* error) {
    out = {};
    std::ifstream f(std::filesystem::path(path), std::ios::binary);
    if (!f) {
        return Fail(error, "file not found");
    }
    std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (bytes.size() > kLs3HeaderBytes + 2u * kLs3WeightsCbFloats) {
        return Fail(error, "file too large");
    }
    return ParseLs3Weights(bytes.data(), bytes.size(), out, error);
}

bool Ls3BuiltinWeights(uint32_t tier_id, Ls3WeightPack& out) {
    using namespace ls3_default;
    if (tier_id == 1 && kLs3DefaultEcoSize > 0) {
        return ParseLs3Weights(kLs3DefaultEco, kLs3DefaultEcoSize, out) && out.tier_id == 1;
    }
    if (tier_id == 2 && kLs3DefaultUltraSize > 0) {
        return ParseLs3Weights(kLs3DefaultUltra, kLs3DefaultUltraSize, out) && out.tier_id == 2;
    }
    out = {};
    return false;
}

} // namespace lsmod
