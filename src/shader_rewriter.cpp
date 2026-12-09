#include "shader_rewriter.h"

#include <cstdio>
#include <cstring>
#include <sstream>
#include <vector>

namespace lsmod {

namespace {

struct Vec4 {
    float v[4];
};

struct ParsedOperands {
    uint32_t dst_mask = 0xF;
    uint32_t resource = 0xFFFFFFFFu;
    std::vector<Vec4> immediates;
};

// SHEX/SHDR token stream of a DXBC container (dword 1 = length in dwords).
bool ExtractShexDwords(std::span<const uint8_t> dxbc, std::vector<uint32_t>& out) {
    out.clear();
    const size_t n = dxbc.size();
    auto rd = [&](size_t off) { uint32_t v; std::memcpy(&v, dxbc.data() + off, 4); return v; };
    if (n < 0x20 || rd(0) != 0x43425844u) { // 'DXBC'
        return false;
    }
    const uint32_t chunks = rd(0x1C);
    if (chunks == 0 || 0x20 + static_cast<size_t>(chunks) * 4 > n) {
        return false;
    }
    for (uint32_t i = 0; i < chunks; ++i) {
        const size_t off = rd(0x20 + i * 4);
        if (off + 8 > n) {
            continue;
        }
        const uint32_t fourcc = rd(off);
        if (fourcc != 0x58454853u && fourcc != 0x52444853u) { // 'SHEX' / 'SHDR'
            continue;
        }
        const uint32_t size = rd(off + 4);
        if (off + 8 + size > n || size < 8) {
            return false;
        }
        out.resize(size / 4);
        std::memcpy(out.data(), dxbc.data() + off + 8, size & ~3u);
        return out.size() >= 2 && out[1] > 1;
    }
    return false;
}

// Walks the operand tokens of one instruction in [pos, end), collecting 4-component immediates.
bool ParseInstructionOperands(const uint32_t* dw, uint32_t pos, uint32_t end, ParsedOperands& out) {
    bool first = true;
    while (pos < end) {
        const uint32_t tok = dw[pos];
        if (first) {
            out.dst_mask = (tok >> 4) & 0xF;
        }
        uint32_t next = pos + 1;
        if (tok & 0x80000000u) { // extended operand token
            if (next >= end) return false;
            next = pos + 2;
        }
        const uint32_t type = (tok >> 12) & 0xFF;
        if (type == 4) { // IMMEDIATE32
            const uint32_t comps = tok & 3;
            const uint32_t words = comps == 2 ? 4 : (comps == 1 ? 1 : 0);
            pos = next + words;
            if (pos > end) return false;
            if (comps == 2) {
                Vec4 v;
                for (int c = 0; c < 4; ++c) {
                    const uint32_t bits = dw[next + c];
                    if ((bits & 0x7FFFFFFFu) > 0x7F7FFFFFu) return false; // inf / NaN
                    std::memcpy(&v.v[c], &bits, 4);
                }
                out.immediates.push_back(v);
            }
        } else {
            uint32_t dims = (tok >> 20) & 3;
            if (type == 7 && dims == 1 && next < end) {
                out.resource = dw[next];
            } else {
                pos = next;
                if (dims == 0) {
                    first = false;
                    continue;
                }
            }
            for (uint32_t shift = 22; dims != 0; shift += 3, --dims) {
                const uint32_t rep = (tok >> shift) & 7;
                if (rep == 0 || rep == 3) {
                    if (next >= end) return false;
                    next += 1;
                } else if (rep == 1 || rep == 4) {
                    next += 2;
                    if (next > end) return false;
                }
                if ((rep & 6) == 2 || rep == 4) { // relative index: an operand follows
                    if (next >= end) return false;
                    const uint32_t rel = dw[next];
                    uint32_t after = next + 1;
                    if (rel & 0x80000000u) {
                        if (after >= end) return false;
                        after = next + 2;
                    }
                    next = after;
                    if (rel & 0x300000u) {
                        if (next >= end) return false;
                        next += 1;
                    }
                }
                pos = next;
            }
        }
        first = false;
    }
    return pos == end;
}

// Immediate vec4 operands of every add/dp4/mad/mov, in program order (the LS1 CNN weights);
// add's (-0.5, -0.5, -0.5, -0.5) input centering is skipped.
bool ExtractLs1AluVec4(std::span<const uint8_t> dxbc, std::vector<Vec4>& out) {
    out.clear();
    std::vector<uint32_t> dw;
    if (!ExtractShexDwords(dxbc, dw)) {
        return false;
    }
    const uint32_t total = std::min<uint32_t>(static_cast<uint32_t>(dw.size()), dw[1]);
    for (uint32_t i = 2; i < total;) {
        const uint32_t tok = dw[i];
        const uint32_t len = (tok >> 24) & 0x7F;
        const uint32_t end = i + len;
        if (len == 0 || end > total) {
            return false;
        }
        const uint32_t op = tok & 0x7FF;
        if (op == 0 || op == 0x11 || op == 0x32 || op == 0x38) { // add, dp4, mad, mov
            uint32_t ops = i + 1;
            if (tok & 0x80000000u) { // extended opcode tokens
                uint32_t k = ops;
                do {
                    if (k >= end) return false;
                    ops = k + 1;
                } while (static_cast<int32_t>(dw[k++]) < 0);
            }
            if (ops > end) return false;
            ParsedOperands parsed;
            if (!ParseInstructionOperands(dw.data(), ops, end, parsed)) {
                return false;
            }
            if (!parsed.immediates.empty() && (op != 0x38 || parsed.dst_mask == 0xF)) {
                for (const Vec4& v : parsed.immediates) {
                    if (op == 0 && v.v[0] == -0.5f && v.v[1] == -0.5f && v.v[2] == -0.5f && v.v[3] == -0.5f) {
                        continue;
                    }
                    out.push_back(v);
                }
            }
        }
        i = end;
    }
    return !out.empty();
}

std::string F4(const Vec4& v) {
    char buf[128];
    std::snprintf(buf, sizeof(buf), "min16float4(%.9g,%.9g,%.9g,%.9g)", v.v[0], v.v[1], v.v[2], v.v[3]);
    return buf;
}

// dst += src.c * column c of the 4x4 matrix m[0..3].
void EmitMat4x4Mad(std::ostringstream& os, const char* indent, const char* dst, const char* src, const Vec4* m) {
    static const char* const kComp[4] = {"x", "y", "z", "w"};
    for (int c = 0; c < 4; ++c) {
        const Vec4 col{{m[0].v[c], m[1].v[c], m[2].v[c], m[3].v[c]}};
        os << indent << dst << " += " << src << "." << kComp[c] << " * " << F4(col) << ";\n";
    }
}

// o = bias + CReLU(h0, h1) projected through 4 matrices (p0, p1, n0, n1) at w[0..15], bias w[16].
void EmitFeatureCreluProjection(std::ostringstream& os, const Vec4* w) {
    os << "  min16float4 p0 = max(h0, 0), n0 = max(-h0, 0), p1 = max(h1, 0), n1 = max(-h1, 0);\n";
    os << "  min16float4 o = " << F4(w[16]) << ";\n";
    EmitMat4x4Mad(os, "  ", "o", "p0", w);
    EmitMat4x4Mad(os, "  ", "o", "p1", w + 4);
    EmitMat4x4Mad(os, "  ", "o", "n0", w + 8);
    EmitMat4x4Mad(os, "  ", "o", "n1", w + 12);
}

const char kCb[] = "cbuffer cb : register(b0) { uint4 InputConsts1; uint4 InputConsts2; uint4 OutputConsts; };\n";
const char kQuadLoads[] =
    "  int2 p = int2(tid.xy);\n"
    "  min16float4 v0 = min16float4(InputTexture.Load(int3(p, 0)) - 0.5f);\n"
    "  min16float4 v1 = min16float4(InputTexture.Load(int3(p + int2(0, 1), 0)) - 0.5f);\n"
    "  min16float4 v2 = min16float4(InputTexture.Load(int3(p + int2(1, 0), 0)) - 0.5f);\n"
    "  min16float4 v3 = min16float4(InputTexture.Load(int3(p + int2(1, 1), 0)) - 0.5f);\n"
    "  min16float4 a0 = max(v0, 0), a1 = max(v1, 0), a2 = max(v2, 0), a3 = max(v3, 0);\n"
    "  min16float4 b0 = max(-v0, 0), b1 = max(-v1, 0), b2 = max(-v2, 0), b3 = max(-v3, 0);\n";

// h0 += {a,b}{0..3} * 8 matrices at w0, h1 likewise at w1.
void EmitQuadHidden(std::ostringstream& os, const Vec4* w0, const Vec4* w1) {
    static const char* const kSrc[8] = {"a0", "a1", "a2", "a3", "b0", "b1", "b2", "b3"};
    for (int i = 0; i < 8; ++i) EmitMat4x4Mad(os, "  ", "h0", kSrc[i], w0 + 4 * i);
    for (int i = 0; i < 8; ++i) EmitMat4x4Mad(os, "  ", "h1", kSrc[i], w1 + 4 * i);
}

} // namespace

bool TryGenerateLs1BalancedHlsl(ShaderRole role, std::span<const uint8_t> dxbc, bool is_intel,
                                std::string& hlsl, std::string& entry) {
    hlsl.clear();
    entry.clear();
    std::vector<Vec4> w;
    std::ostringstream os;

    if (role == ShaderRole::LS1_Balanced_P1) {
        if (!ExtractLs1AluVec4(dxbc, w) || w.size() != 37) {
            return false;
        }
        static const int kP1Dy[9] = {1, 0, 2, 0, 1, 2, 0, 1, 2};
        static const int kP1Dx[9] = {0, 0, 0, 1, 1, 1, 2, 2, 2};
        os << kCb
           << "Texture2D<float4> InputTexture : register(t0);\n"
           << "RWTexture2D<float4> OutputTexture : register(u0);\n"
           << "groupshared float sY[18][18];\n"
           << "float LoadY(int2 p) {\n"
           << "  float3 c = InputTexture.Load(int3(p, 0)).rgb;\n"
           << "  [branch] if (InputConsts2.z != 0u) c = pow(max(abs(c * 0.133333f), 1e-12f), 0.454545f);\n"
           << "  return dot(c, float3(0.299f, 0.587f, 0.114f));\n"
           << "}\n"
           << "[numthreads(16,16,1)]\n"
           << "void CS_LS1_P1_TGSM(uint3 gid:SV_GroupID, uint3 gtid:SV_GroupThreadID, uint3 tid:SV_DispatchThreadID, uint gidx:SV_GroupIndex) {\n"
           << "  int2 base = int2(gid.xy) * 16 + int2(InputConsts2.xy) - 1;\n"
           << "  uint ly0 = gidx / 18u, lx0 = gidx - ly0 * 18u;\n"
           << "  sY[ly0][lx0] = LoadY(base + int2(lx0, ly0));\n"
           << "  if (gidx < 68u) { uint i2 = gidx + 256u, ly2 = i2 / 18u, lx2 = i2 - ly2 * 18u; sY[ly2][lx2] = LoadY(base + int2(lx2, ly2)); }\n"
           << "  GroupMemoryBarrierWithGroupSync();\n"
           << "  min16float4 h0 = " << F4(w[19]) << ";\n"
           << "  min16float4 h1 = " << F4(w[18]) << ";\n";
        for (int t = 0; t < 9; ++t) {
            os << "  { min16float y = min16float(sY[gtid.y+" << kP1Dy[t] << "][gtid.x+" << kP1Dx[t] << "]);\n"
               << "    h0 += y * " << F4(w[2 * t]) << ";\n"
               << "    h1 += y * " << F4(w[2 * t + 1]) << "; }\n";
        }
        EmitFeatureCreluProjection(os, &w[20]);
        os << "  OutputTexture[tid.xy] = float4(o);\n}\n";
        hlsl = os.str();
        entry = "CS_LS1_P1_TGSM";
        return true;
    }
    if (!is_intel) {
        return false;
    }
    if (role == ShaderRole::LS1_Balanced_P3) {
        if (!ExtractLs1AluVec4(dxbc, w) || w.size() != 84) {
            return false;
        }
        os << kCb
           << "Texture2D<float4> InputTexture : register(t0);\n"
           << "RWTexture2D<float> OutputTexture : register(u0);\n"
           << "[numthreads(16,16,1)]\n"
           << "void CS_LS1_P3_Mad(uint3 tid : SV_DispatchThreadID) {\n"
           << "  if (tid.x + 2u >= InputConsts1.x || tid.y + 2u >= InputConsts1.y) return;\n"
           << kQuadLoads
           << "  min16float4 h0 = " << F4(w[32]) << ", h1 = " << F4(w[65]) << ";\n";
        EmitQuadHidden(os, &w[0], &w[33]);
        EmitFeatureCreluProjection(os, &w[66]);
        os << "  o = max(o, 0) * " << F4(w[83]) << " - max(-o, 0);\n"
           << "  uint2 q = tid.xy * 2u;\n"
           << "  OutputTexture[q] = o.x; OutputTexture[q + uint2(1, 0)] = o.y;\n"
           << "  OutputTexture[q + uint2(0, 1)] = o.z; OutputTexture[q + uint2(1, 1)] = o.w;\n}\n";
        hlsl = os.str();
        entry = "CS_LS1_P3_Mad";
        return true;
    }
    if (role == ShaderRole::LS1_Balanced_P2) {
        if (!ExtractLs1AluVec4(dxbc, w) || w.size() != 83) {
            return false;
        }
        os << "Texture2D<float4> InputTexture : register(t0);\n"
           << "RWTexture2D<float4> OutputTexture : register(u0);\n"
           << "[numthreads(16,16,1)]\n"
           << "void CS_LS1_P2_Mad(uint3 tid : SV_DispatchThreadID) {\n"
           << kQuadLoads
           << "  min16float4 h0 = " << F4(w[32]) << ", h1 = " << F4(w[69]) << ";\n";
        EmitQuadHidden(os, &w[0], &w[37]);
        os << "  min16float4 p0 = max(h0, 0), n0 = max(-h0, 0), p1 = max(h1, 0), n1 = max(-h1, 0);\n"
           << "  min16float4 o = " << F4(w[82]) << ";\n";
        EmitMat4x4Mad(os, "  ", "o", "p0", &w[33]);
        EmitMat4x4Mad(os, "  ", "o", "p1", &w[70]);
        EmitMat4x4Mad(os, "  ", "o", "n0", &w[74]);
        EmitMat4x4Mad(os, "  ", "o", "n1", &w[78]);
        os << "  OutputTexture[tid.xy] = float4(o);\n}\n";
        hlsl = os.str();
        entry = "CS_LS1_P2_Mad";
        return true;
    }
    return false;
}

} // namespace lsmod
