// LS3 (NGK-TSR) compute shaders, cs_5_0. Spec: docs/superpowers/specs/2026-12-09-ls3-ngk-tsr-upscaler-design.md
//
// LS1 passes 141..145 / 147..161 are skipped and Shader 146 is replaced by (real frames):
//   Pass A0 CS_LS3_CoarsePyramid      (1/4 input) : quarter luma + 2-iteration IC Lucas-Kanade flow.
//   Pass A1 CS_LS3_ContextAndMotion   (1/2 input) : 1 LK refinement, census confidence, 3x3 foreground
//                                                  velocity dilation, static-HUD persistence.
//           CS_LS3_ContextNet         (1/2 input) : learned context features (only with a weight pack).
//   Pass B  CS_LS3_PredictKernelField (1x input)  : SPD precision tensor, activity, centroid, heat
//                                                  amplitudes; analytic predictor + optional residual net.
//   Pass C  CS_LS3_ContinuousReconstructTSR (out) : 12/16-tap Wendland kernel, 4-corner heat field,
//                                                  Oklab-clipped dual-rate history.
//   CS_LS3_NeutralBilinear                        : Shader 146 with a zero residual (fallback / tests).
// LSFG-synthesized sub-frames skip A0/A1 (motion is the last real frame's, scaled by the phase) and
// never write history.
//
// Colour helpers (spec 5.2 "ls3_color.hlsli") live in this file on purpose: the mod's shader cache
// keys on the bytes of the main .hlsl only, so a separate #include would go stale in the cache.

cbuffer LS1_CB : register(b0)
{
    uint4 InputConsts1; // x=InW, y=InH, z=CropW, w=CropH
    uint4 InputConsts2; // x=CropOffX, y=CropOffY, z=HdrSupport, w=Reserved0
    uint4 OutputConsts; // x=OutW, y=OutH, z=OutOffX, w=OutOffY
};

cbuffer LS3ParamsCB : register(b1)
{
    float InvScaleX;
    float InvScaleY;
    float PsfSigmaSq;       // unused here: derived from LS1_CB on the GPU (the CPU never sees b0)
    float PresetDetailGain;
    float TemporalStrength;
    float AntiPumpStrength;
    float ChromaClarity;
    float HdrPeakScale;
    uint FrameIndex;
    uint ModeFlags;         // see kFlag* below
    uint HalfWidth;
    uint HalfHeight;
};

// Learned weights (fp32, layout in Ls3NetLayout / tools/colab_ls3/ls3_student.py). Only read when
// kFlagNeural is set, i.e. a valid .ls3w pack was loaded for the active tier.
cbuffer LS3WeightsCB : register(b2)
{
    float4 LS3W[1280];
};

SamplerState LinearSampler : register(s0); // LS's sampler (Shader 146 parity: input and KernelField0)
SamplerState OwnSampler    : register(s1); // LS3's linear clamp sampler (all internal textures)
Texture2D<float4> InputTex       : register(t1); // LS's input (same slot Shader 146 reads)
Texture2D<float4> KernelField0   : register(t2); // R10G10B10A2_UNORM: m_xx, m_yy, m_xy codes, activity
Texture2D<float4> KernelField1   : register(t3); // R8G8B8A8_SNORM: centroid shift, heat amplitudes A1, A2
Texture2D<float4> MotionTex      : register(t4); // RGBA16F 1/2: v (input px, cur - prev), conf, h_static
Texture2D<float4> HistoryPrev    : register(t5); // output-sized history (see HistDecode)
Texture2D<float4> PrevCoarseFlow : register(t6); // RGBA16F 1/4 of the previous real frame
Texture2D<float4> CoarseFlowCur  : register(t7); // RGBA16F 1/4: offset to prev (quarter px), residual, luma
Texture2D<float>  PrevHalfLuma   : register(t8); // R16F 1/2 luma of the previous real frame
Texture2D<float4> MotionPrev     : register(t9); // MotionTex of the previous real frame (h_static)
Texture2D<float4> Context0       : register(t10);
Texture2D<float4> Context1       : register(t11);
Texture2D<float4> Context2       : register(t12);
Texture2D<float4> Context3       : register(t13);
RWTexture2D<float4> OutU0 : register(u0);
RWTexture2D<float4> OutU1 : register(u1);
RWTexture2D<float4> OutU2 : register(u2);
RWTexture2D<float4> OutU3 : register(u3);

static const float3 kLuma601 = float3(0.299f, 0.587f, 0.114f);
static const uint kFlagReal = 1u;
static const uint kFlagUltra = 2u;
static const uint kFlagResetHistory = 8u;
static const uint kFlagNeural = 64u;
static const uint kFlagHistory = 128u; // history textures are bound (temporal or anti-pump on)

float Luma(float3 c) { return dot(c, kLuma601); }
bool FlagSet(uint f) { return (ModeFlags & f) != 0u; }
float SynthPhase() { return (float)((ModeFlags >> 8) & 255u) * (1.0f / 255.0f); }

// HdrMode only applies when LS itself runs in HDR (HdrSupport != 0): 0 SDR, 1 HDR10 PQ, 2 scRGB.
uint HdrMode() { return InputConsts2.z != 0u ? ((ModeFlags >> 4) & 3u) : 0u; }

// ---------------------------------------------------------------------------- colour (spec 5.2)
float3 SrgbToLinear(float3 c)
{
    c = saturate(c);
    return c <= 0.04045f ? c / 12.92f : pow(abs((c + 0.055f) / 1.055f), 2.4f);
}

float3 LinearToSrgb(float3 c)
{
    c = saturate(c);
    return c <= 0.0031308f ? c * 12.92f : 1.055f * pow(abs(c), 1.0f / 2.4f) - 0.055f;
}

// ST.2084 on 1.0 = 100 nits (code 1.0 = 10000 nits = 100.0).
float3 PqEotf(float3 n)
{
    const float3 p = pow(abs(saturate(n)), 1.0f / 78.84375f);
    return 100.0f * pow(abs(max(p - 0.8359375f, 0.0f) / (18.8515625f - 18.6875f * p)), 1.0f / 0.1593017578125f);
}

float3 PqOetf(float3 L)
{
    const float3 y = pow(abs(saturate(L * 0.01f)), 0.1593017578125f);
    return pow(abs((0.8359375f + 18.8515625f * y) / (1.0f + 18.6875f * y)), 78.84375f);
}

float3 Bt2020To709(float3 c)
{
    return float3(dot(c, float3(1.6604910f, -0.5876411f, -0.0728499f)),
                  dot(c, float3(-0.1245505f, 1.1328999f, -0.0083494f)),
                  dot(c, float3(-0.0181508f, -0.1005789f, 1.1187297f)));
}

float3 Bt709To2020(float3 c)
{
    return float3(dot(c, float3(0.6274040f, 0.3292820f, 0.0433136f)),
                  dot(c, float3(0.0690970f, 0.9195400f, 0.0113612f)),
                  dot(c, float3(0.0163916f, 0.0880132f, 0.8955950f)));
}

float SafeCbrt(float x) { return (x < 0.0f ? -1.0f : 1.0f) * exp2(log2(max(abs(x), 1e-12f)) * (1.0f / 3.0f)); }

float3 LinearToOklab(float3 c)
{
    const float l = SafeCbrt(dot(c, float3(0.4122214708f, 0.5363325363f, 0.0514459929f)));
    const float m = SafeCbrt(dot(c, float3(0.2119034982f, 0.6806995451f, 0.1073969566f)));
    const float s = SafeCbrt(dot(c, float3(0.0883024619f, 0.2817188376f, 0.6299787005f)));
    return float3(0.2104542553f * l + 0.7936177850f * m - 0.0040720468f * s,
                  1.9779984951f * l - 2.4285922050f * m + 0.4505937099f * s,
                  0.0259040371f * l + 0.7827717662f * m - 0.8086757660f * s);
}

float3 OklabToLinear(float3 lab)
{
    float l = lab.x + 0.3963377774f * lab.y + 0.2158037573f * lab.z;
    float m = lab.x - 0.1055613458f * lab.y - 0.0638541728f * lab.z;
    float s = lab.x - 0.0894841775f * lab.y - 1.2914855480f * lab.z;
    l = l * l * l;
    m = m * m * m;
    s = s * s * s;
    return float3(4.0767416621f * l - 3.3077115913f * m + 0.2309699292f * s,
                  -1.2684380046f * l + 2.6097574011f * m - 0.3413193965f * s,
                  -0.0041960863f * l - 0.7034186147f * m + 1.7076147010f * s);
}

// Perceptual space: where edges are measured and detail is added. SDR = sRGB code values,
// PQ = its own code values, scRGB = explosion-proof max-channel compression c+ / (1 + max(c+)).
float3 InputToPerceptual(float3 c)
{
    if (HdrMode() == 2u)
    {
        c = max(c, 0.0f);
        return c / (1.0f + max(c.r, max(c.g, c.b)));
    }
    return c;
}

// Filter space: where the kernel taps are averaged (linear light: sRGB EOTF, PQ EOTF in BT.2020,
// compressed linear for scRGB).
float3 InputToFilter(float3 c)
{
    const uint m = HdrMode();
    if (m == 0u)
        return SrgbToLinear(c);
    if (m == 1u)
        return PqEotf(c);
    return InputToPerceptual(c);
}

float3 FilterToPerceptual(float3 f)
{
    const uint m = HdrMode();
    if (m == 0u)
        return LinearToSrgb(f);
    if (m == 1u)
        return PqOetf(f);
    return f;
}

// TSR space: linear BT.709 (1.0 = SDR white / 100 nits) for Oklab statistics.
float3 PerceptualToTsrLinear(float3 p)
{
    const uint m = HdrMode();
    if (m == 0u)
        return SrgbToLinear(p);
    if (m == 1u)
        return Bt2020To709(PqEotf(p));
    p = max(p, 0.0f);
    return p / (1.0f - min(max(p.r, max(p.g, p.b)), 0.995f));
}

float3 TsrLinearToPerceptual(float3 c)
{
    const uint m = HdrMode();
    if (m == 0u)
        return LinearToSrgb(c);
    if (m == 1u)
        return PqOetf(max(Bt709To2020(c), 0.0f));
    c = max(c, 0.0f);
    return c / (1.0f + max(c.r, max(c.g, c.b)));
}

float3 PerceptualToOutput(float3 p)
{
    if (HdrMode() == 2u)
    {
        p = max(p, 0.0f);
        return p / (1.0f - min(max(p.r, max(p.g, p.b)), 0.995f)) * max(HdrPeakScale, 1.0f);
    }
    return saturate(p); // SDR and PQ code values live in [0, 1]
}

// History encoding: SDR keeps sqrt(linear) in R10G10B10A2 (uniform 10 bits), HDR keeps linear fp16.
float3 HistEncode(float3 lin) { return HdrMode() == 0u ? sqrt(saturate(lin)) : max(lin, -1.0f); }
float3 HistDecode(float3 h) { return HdrMode() == 0u ? h * h : h; }

// Constant-hue gamut projection (SDR): shrink Oklab chroma until linear sRGB is inside [0, 1].
float3 OklabToSdrLinear(float3 lab)
{
    lab.x = saturate(lab.x);
    float3 rgb = OklabToLinear(lab);
    // Single exit (no early return): fxc's flow analysis flags early returns here as X4000.
    [branch]
    if (any(rgb < -1e-4f) || any(rgb > 1.0001f))
    {
        float lo = 0.0f, hi = 1.0f;
        [unroll]
        for (uint i = 0u; i < 6u; ++i)
        {
            const float mid = 0.5f * (lo + hi);
            const float3 c = OklabToLinear(float3(lab.x, lab.yz * mid));
            if (all(c >= 0.0f) && all(c <= 1.0f))
                lo = mid;
            else
                hi = mid;
        }
        rgb = OklabToLinear(float3(lab.x, lab.yz * lo));
    }
    return saturate(rgb);
}

// Subtle mid-tone, mid-chroma recovery: neutral on greys, saturated primaries, black and white.
float3 ApplyChromaClarity(float3 lab)
{
    const float C = length(lab.yz);
    const float wC = smoothstep(0.015f, 0.05f, C) * (1.0f - smoothstep(0.12f, 0.25f, C));
    const float wL = saturate(4.0f * lab.x * (1.0f - lab.x));
    lab.yz *= 1.0f + ChromaClarity * wC * wL;
    return lab;
}

// Periodic 64x64 R2 dither, +-0.5 code value (never moves an exact 8-bit code).
float DitherR2(uint2 xy)
{
    const uint2 p = (xy + FrameIndex * uint2(37u, 17u)) & 63u;
    return frac(0.5f + (float)p.x * 0.7548776662f + (float)p.y * 0.5698402910f) - 0.5f;
}

// SDR dither, faded out within one LSB of 0 and 1 so pure black and pure white stay exact.
float3 DitherSdr(float3 c, uint2 xy)
{
    const float3 k = saturate(min(c, 1.0f - c) * 255.0f);
    return saturate(c + k * (DitherR2(xy) * (1.0f / 255.0f)));
}

// Exact Shader 146 input mapping (output pixel -> input UV, crop and offset included).
float2 Ls1InputUv(uint2 xy)
{
    const float2 outDim = float2(OutputConsts.xy);
    const float4 in1 = float4(InputConsts1);
    const float2 scale = outDim / in1.xy;
    return (float2(InputConsts2.xy) * scale + float2(xy) + 0.5f) / (scale * in1.zw);
}

// Reconstruction PSF variance in input texels^2: (0.42 / S)^2, S = isotropic output/crop scale.
float PsfSigmaSqFromCb()
{
    const float2 s = float2(OutputConsts.xy) / max(float2(InputConsts1.zw), 1.0f);
    const float S = max(min(s.x, s.y), 0.25f);
    return (0.42f / S) * (0.42f / S);
}

// ---------------------------------------------------------------------------- learned weights
// Layout (all fp32, consecutive): ContextNet then KernelNet.
//   ContextNet (C = 8 Eco / 16 Ultra): stem W[8][C], b[C]; 2 x block(C)
//   KernelNet  (Cb = 12 / 24, Ci = 8 + C): stem W[Ci][Cb], b[Cb]; 1 x block(Cb); head W[Cb][7], b[7]
//   block(n): dw W[9][n], b[n]; expand W[n][2n], b[2n]; project W[n][n], b[n]   (3n^2 + 13n floats)
float Wf(uint i) { return LS3W[i >> 2][i & 3u]; }
uint CtxCh() { return FlagSet(kFlagUltra) ? 16u : 8u; }
uint KerCh() { return FlagSet(kFlagUltra) ? 24u : 12u; }
uint BlockSize(uint n) { return 3u * n * n + 13u * n; }
uint CtxBlockOffset(uint blk) { const uint C = CtxCh(); return 9u * C + blk * BlockSize(C); }
uint KerOffset() { const uint C = CtxCh(); return 9u * C + 2u * BlockSize(C); }
uint KerBlockOffset() { const uint Cb = KerCh(); return KerOffset() + (8u + CtxCh()) * Cb + Cb; }
uint KerHeadOffset() { return KerBlockOffset() + BlockSize(KerCh()); }

#define LS3_GS_GET(ARR, POS, CH) f16tof32(ARR[POS][(CH) >> 1] >> (((CH) & 1u) * 16u))

// One DW3x3 + PW expand (n -> 2n) + SimpleGate + PW project + residual block, evaluated at tile
// position (PY, PX) of the fp16-pair groupshared array ARR (row width WIDTH). Result in OUT[MAXC].
#define LS3_NAF_BLOCK(ARR, WIDTH, PY, PX, NCH, MAXC, WOFF, OUT)                                       \
    {                                                                                                 \
        float dw_[MAXC];                                                                              \
        [unroll] for (uint c_ = 0u; c_ < MAXC; ++c_)                                                  \
        {                                                                                             \
            dw_[c_] = 0.0f;                                                                           \
            if (c_ < NCH)                                                                             \
            {                                                                                         \
                float a_ = Wf(WOFF + 9u * NCH + c_);                                                  \
                [unroll] for (uint k_ = 0u; k_ < 9u; ++k_)                                            \
                    a_ += Wf(WOFF + k_ * NCH + c_) *                                                  \
                          LS3_GS_GET(ARR, ((PY) + k_ / 3u - 1u) * (WIDTH) + (PX) + k_ % 3u - 1u, c_); \
                dw_[c_] = a_;                                                                         \
            }                                                                                         \
        }                                                                                             \
        const uint eo_ = WOFF + 10u * NCH;                                                            \
        const uint eb_ = eo_ + 2u * NCH * NCH;                                                        \
        float g_[MAXC];                                                                               \
        [unroll] for (uint o_ = 0u; o_ < MAXC; ++o_)                                                  \
        {                                                                                             \
            g_[o_] = 0.0f;                                                                            \
            if (o_ < NCH)                                                                             \
            {                                                                                         \
                float e1_ = Wf(eb_ + o_);                                                             \
                float e2_ = Wf(eb_ + NCH + o_);                                                       \
                [unroll] for (uint j_ = 0u; j_ < MAXC; ++j_)                                          \
                {                                                                                     \
                    if (j_ < NCH)                                                                     \
                    {                                                                                 \
                        e1_ += Wf(eo_ + j_ * 2u * NCH + o_) * dw_[j_];                                \
                        e2_ += Wf(eo_ + j_ * 2u * NCH + NCH + o_) * dw_[j_];                          \
                    }                                                                                 \
                }                                                                                     \
                g_[o_] = e1_ * e2_;                                                                   \
            }                                                                                         \
        }                                                                                             \
        const uint po_ = eb_ + 2u * NCH;                                                              \
        [unroll] for (uint q_ = 0u; q_ < MAXC; ++q_)                                                  \
        {                                                                                             \
            OUT[q_] = 0.0f;                                                                           \
            if (q_ < NCH)                                                                             \
            {                                                                                         \
                float p_ = Wf(po_ + NCH * NCH + q_);                                                  \
                [unroll] for (uint j2_ = 0u; j2_ < MAXC; ++j2_)                                       \
                {                                                                                     \
                    if (j2_ < NCH)                                                                    \
                        p_ += Wf(po_ + j2_ * NCH + q_) * g_[j2_];                                     \
                }                                                                                     \
                OUT[q_] = LS3_GS_GET(ARR, (PY) * (WIDTH) + (PX), q_) + p_;                            \
            }                                                                                         \
        }                                                                                             \
    }

// =============================================================================
// CS_LS3_NeutralBilinear: Shader 146 with a zero residual (LS1-exact bilinear base).
// =============================================================================
[numthreads(16, 16, 1)]
void CS_LS3_NeutralBilinear(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x >= OutputConsts.x || tid.y >= OutputConsts.y)
        return;
    const float3 base = InputTex.SampleLevel(LinearSampler, Ls1InputUv(tid.xy), 0.0f).rgb;
    const float Y = Luma(base);
    const float Cr = base.r - Y;
    const float Cb = base.b - Y;
    float3 rgb;
    rgb.r = Y + 1.000339f * Cr; // LS1 inverse BT.601 (exact Shader 146 coefficients)
    rgb.g = Y - 0.509082f * Cr - 0.194016f * Cb;
    rgb.b = Y + 0.999972f * Cb;
    if (InputConsts2.z != 0u)
        rgb = max(rgb, 0.0f) * max(HdrPeakScale, 1.0f);
    OutU0[tid.xy + OutputConsts.zw] = float4(rgb, 1.0f);
}

// =============================================================================
// Pass A0: CS_LS3_CoarsePyramid (1/4 input texture). u0 = CoarseFlowCur.
// Offset o (quarter px) points from the current pixel to where it was in the previous real frame.
// =============================================================================
groupshared float s_q[22][22]; // quarter luma, halo 3

float QuarterLumaAt(int2 q, float2 invTex)
{
    // 4 bilinear taps, each the exact mean of a 2x2 block: the mean of the 4x4 input block.
    const float2 b = float2(q * 4);
    float s = Luma(InputToPerceptual(InputTex.SampleLevel(OwnSampler, (b + float2(1.0f, 1.0f)) * invTex, 0.0f).rgb));
    s += Luma(InputToPerceptual(InputTex.SampleLevel(OwnSampler, (b + float2(3.0f, 1.0f)) * invTex, 0.0f).rgb));
    s += Luma(InputToPerceptual(InputTex.SampleLevel(OwnSampler, (b + float2(1.0f, 3.0f)) * invTex, 0.0f).rgb));
    s += Luma(InputToPerceptual(InputTex.SampleLevel(OwnSampler, (b + float2(3.0f, 3.0f)) * invTex, 0.0f).rgb));
    return s * 0.25f;
}

float PrevQuarter(float2 pos, float2 invQ) // pos in quarter texels (centre = q + 0.5)
{
    return PrevCoarseFlow.SampleLevel(OwnSampler, pos * invQ, 0.0f).w;
}

static const int2 kSadTaps[5] = { int2(0, 0), int2(-2, -2), int2(2, -2), int2(-2, 2), int2(2, 2) };

float CoarseCost(float2 o, uint2 t, float2 pc, float2 invQ)
{
    float sad = 0.0f;
    [unroll]
    for (uint k = 0u; k < 5u; ++k)
        sad += abs(PrevQuarter(pc + float2(kSadTaps[k]) + o, invQ) - s_q[t.y + kSadTaps[k].y][t.x + kSadTaps[k].x]);
    return sad * 0.2f + 0.002f * length(o); // small bias toward short vectors on ties
}

[numthreads(16, 16, 1)]
void CS_LS3_CoarsePyramid(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID,
                          uint3 tid : SV_DispatchThreadID, uint gidx : SV_GroupIndex)
{
    uint2 texDim;
    InputTex.GetDimensions(texDim.x, texDim.y);
    const int2 qDim = int2((texDim + 3u) / 4u);
    const float2 invTex = 1.0f / float2(texDim);
    const float2 invQ = 1.0f / float2(qDim);
    const int2 base = int2(gid.xy) * 16 - 3;

    [unroll]
    for (uint k = 0u; k < 2u; ++k)
    {
        const uint idx = gidx + k * 256u;
        if (idx < 484u)
        {
            const uint y = idx / 22u;
            const uint x = idx - y * 22u;
            s_q[y][x] = QuarterLumaAt(clamp(base + int2(x, y), int2(0, 0), qDim - 1), invTex);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (tid.x >= (uint)qDim.x || tid.y >= (uint)qDim.y)
        return;
    const uint2 t = gtid.xy + 3u; // centre in s_q
    const float cur = s_q[t.y][t.x];
    float2 o = 0.0f;
    float resid = 1.0f;

    if (!FlagSet(kFlagResetHistory))
    {
        const float2 pc = float2(tid.xy) + 0.5f;
        // Predictive candidates: zero, previous flow here and 4 neighbours (constant velocity), ring.
        float best = CoarseCost(0.0f, t, pc, invQ);
        [unroll]
        for (uint c = 0u; c < 13u; ++c)
        {
            float2 cand;
            if (c < 5u)
            {
                const int2 offs[5] = { int2(0, 0), int2(4, 0), int2(-4, 0), int2(0, 4), int2(0, -4) };
                cand = PrevCoarseFlow.Load(int3(clamp(int2(tid.xy) + offs[c], int2(0, 0), qDim - 1), 0)).xy;
            }
            else
            {
                const int2 ring[8] = { int2(3, 0), int2(-3, 0), int2(0, 3), int2(0, -3),
                                       int2(6, 0), int2(-6, 0), int2(0, 6), int2(0, -6) };
                cand = float2(ring[c - 5u]);
            }
            cand = clamp(cand, -7.0f, 7.0f);
            const float cost = CoarseCost(cand, t, pc, invQ);
            if (cost < best)
            {
                best = cost;
                o = cand;
            }
        }

        // 2 inverse-compositional Lucas-Kanade iterations on a 5x5 window (template = current).
        float3 H = float3(1e-4f, 0.0f, 1e-4f);
        [unroll]
        for (int wy = -2; wy <= 2; ++wy)
        {
            [unroll]
            for (int wx = -2; wx <= 2; ++wx)
            {
                const uint2 s = uint2(int2(t) + int2(wx, wy));
                const float gx = 0.5f * (s_q[s.y][s.x + 1] - s_q[s.y][s.x - 1]);
                const float gy = 0.5f * (s_q[s.y + 1][s.x] - s_q[s.y - 1][s.x]);
                H += float3(gx * gx, gx * gy, gy * gy);
            }
        }
        const float det = H.x * H.z - H.y * H.y;
        resid = best;
        [unroll]
        for (uint it = 0u; it < 2u; ++it)
        {
            float2 b = 0.0f;
            float e1 = 0.0f;
            [unroll]
            for (int wy2 = -2; wy2 <= 2; ++wy2)
            {
                [unroll]
                for (int wx2 = -2; wx2 <= 2; ++wx2)
                {
                    const uint2 s = uint2(int2(t) + int2(wx2, wy2));
                    const float gx = 0.5f * (s_q[s.y][s.x + 1] - s_q[s.y][s.x - 1]);
                    const float gy = 0.5f * (s_q[s.y + 1][s.x] - s_q[s.y - 1][s.x]);
                    const float e = PrevQuarter(pc + float2(wx2, wy2) + o, invQ) - s_q[s.y][s.x];
                    b += float2(gx, gy) * e;
                    e1 += abs(e);
                }
            }
            resid = e1 * (1.0f / 25.0f); // error at the estimate before this update
            if (det > 1e-7f)
            {
                const float2 d = float2(H.z * b.x - H.y * b.y, H.x * b.y - H.y * b.x) / det;
                o = clamp(o - clamp(d, -1.5f, 1.5f), -7.0f, 7.0f);
            }
        }
    }
    OutU0[tid.xy] = float4(o, resid, cur);
}

// =============================================================================
// Pass A1: CS_LS3_ContextAndMotion (1/2 input texture). u0 = HalfLuma (R16F), u1 = MotionTex.
// =============================================================================
groupshared float s_h[24][24];    // half luma, halo 4
groupshared float4 s_mv[18][18];  // raw motion (v, conf, |v|^2), halo 1

float HalfLumaAt(int2 h, float2 invTex)
{
    return Luma(InputToPerceptual(InputTex.SampleLevel(OwnSampler, float2(h * 2 + 1) * invTex, 0.0f).rgb));
}

uint Census3x3(float c, float n0, float n1, float n2, float n3, float n4, float n5, float n6, float n7)
{
    const float th = 0.004f;
    return (n0 > c + th ? 1u : 0u) | (n1 > c + th ? 2u : 0u) | (n2 > c + th ? 4u : 0u) |
           (n3 > c + th ? 8u : 0u) | (n4 > c + th ? 16u : 0u) | (n5 > c + th ? 32u : 0u) |
           (n6 > c + th ? 64u : 0u) | (n7 > c + th ? 128u : 0u);
}

[numthreads(16, 16, 1)]
void CS_LS3_ContextAndMotion(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID,
                             uint3 tid : SV_DispatchThreadID, uint gidx : SV_GroupIndex)
{
    uint2 texDim;
    InputTex.GetDimensions(texDim.x, texDim.y);
    const int2 hDim = int2((texDim + 1u) / 2u);
    const float2 invTex = 1.0f / float2(texDim);
    const float2 invH = 1.0f / float2(hDim);
    const int2 base = int2(gid.xy) * 16 - 4;
    const bool hasPrev = !FlagSet(kFlagResetHistory);

    [unroll]
    for (uint k = 0u; k < 3u; ++k)
    {
        const uint idx = gidx + k * 256u;
        if (idx < 576u)
        {
            const uint y = idx / 24u;
            const uint x = idx - y * 24u;
            s_h[y][x] = HalfLumaAt(clamp(base + int2(x, y), int2(0, 0), hDim - 1), invTex);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // Raw motion for the 18x18 positions (halo 1) the 3x3 dilation needs.
    [unroll]
    for (uint k2 = 0u; k2 < 2u; ++k2)
    {
        const uint idx = gidx + k2 * 256u;
        if (idx < 324u)
        {
            const uint my = idx / 18u;
            const uint mx = idx - my * 18u;
            const int2 p = clamp(int2(gid.xy) * 16 - 1 + int2(mx, my), int2(0, 0), hDim - 1);
            const uint2 t = uint2(p - base); // centre in s_h (3..20 for in-range tiles)
            float4 mv = float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (hasPrev)
            {
                const float2 pc = float2(p) + 0.5f;
                // Coarse init (quarter px -> half px), then 1 LK step on a 5x5 window.
                float2 o = 2.0f * CoarseFlowCur.SampleLevel(OwnSampler, pc * invH, 0.0f).xy;
                const float coarseResid = CoarseFlowCur.SampleLevel(OwnSampler, pc * invH, 0.0f).z;
                float3 H = float3(1e-4f, 0.0f, 1e-4f);
                float2 b = 0.0f;
                [unroll]
                for (int wy = -2; wy <= 2; ++wy)
                {
                    [unroll]
                    for (int wx = -2; wx <= 2; ++wx)
                    {
                        const uint2 s = uint2(int2(t) + int2(wx, wy));
                        const float gx = 0.5f * (s_h[s.y][s.x + 1] - s_h[s.y][s.x - 1]);
                        const float gy = 0.5f * (s_h[s.y + 1][s.x] - s_h[s.y - 1][s.x]);
                        const float e = PrevHalfLuma.SampleLevel(OwnSampler, (pc + float2(wx, wy) + o) * invH, 0.0f) - s_h[s.y][s.x];
                        H += float3(gx * gx, gx * gy, gy * gy);
                        b += float2(gx, gy) * e;
                    }
                }
                const float det = H.x * H.z - H.y * H.y;
                if (det > 1e-7f)
                    o -= clamp(float2(H.z * b.x - H.y * b.y, H.x * b.y - H.y * b.x) / det, -1.0f, 1.0f);
                o = clamp(o, -14.0f, 14.0f);

                // Census confidence: current 3x3 vs the previous frame at the matched position.
                const float2 q = pc + o;
                const float pC = PrevHalfLuma.SampleLevel(OwnSampler, q * invH, 0.0f);
                const uint cc = Census3x3(s_h[t.y][t.x], s_h[t.y - 1][t.x - 1], s_h[t.y - 1][t.x], s_h[t.y - 1][t.x + 1],
                                          s_h[t.y][t.x - 1], s_h[t.y][t.x + 1], s_h[t.y + 1][t.x - 1], s_h[t.y + 1][t.x], s_h[t.y + 1][t.x + 1]);
                const uint pcen = Census3x3(pC,
                    PrevHalfLuma.SampleLevel(OwnSampler, (q + float2(-1, -1)) * invH, 0.0f),
                    PrevHalfLuma.SampleLevel(OwnSampler, (q + float2(0, -1)) * invH, 0.0f),
                    PrevHalfLuma.SampleLevel(OwnSampler, (q + float2(1, -1)) * invH, 0.0f),
                    PrevHalfLuma.SampleLevel(OwnSampler, (q + float2(-1, 0)) * invH, 0.0f),
                    PrevHalfLuma.SampleLevel(OwnSampler, (q + float2(1, 0)) * invH, 0.0f),
                    PrevHalfLuma.SampleLevel(OwnSampler, (q + float2(-1, 1)) * invH, 0.0f),
                    PrevHalfLuma.SampleLevel(OwnSampler, (q + float2(0, 1)) * invH, 0.0f),
                    PrevHalfLuma.SampleLevel(OwnSampler, (q + float2(1, 1)) * invH, 0.0f));
                const float ham = (float)countbits(cc ^ pcen);
                const float photo = abs(pC - s_h[t.y][t.x]);
                const float conf = saturate(1.0f - ham * 0.25f) * exp(-photo * 12.0f) *
                                   exp(-max(coarseResid - 0.02f, 0.0f) * 8.0f);
                const float2 v = -2.0f * o; // input px, current - previous
                mv = float4(v, conf, dot(v, v));
            }
            s_mv[my][mx] = mv;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (tid.x >= (uint)hDim.x || tid.y >= (uint)hDim.y)
        return;
    const uint2 t = gtid.xy + 4u;
    const float lumaC = s_h[t.y][t.x];
    OutU0[tid.xy] = float4(lumaC, 0.0f, 0.0f, 0.0f);

    // 3x3 max-magnitude foreground velocity dilation.
    float4 best = s_mv[gtid.y + 1u][gtid.x + 1u];
    [unroll]
    for (uint dy = 0u; dy < 3u; ++dy)
    {
        [unroll]
        for (uint dx = 0u; dx < 3u; ++dx)
        {
            const float4 m = s_mv[gtid.y + dy][gtid.x + dx];
            if (m.w > best.w + 0.25f)
                best = m;
        }
    }

    // Static-HUD persistence: rises 0.30 per unchanged real frame, released at once on change.
    float h = 0.0f;
    if (hasPrev)
    {
        const float delta = abs(lumaC - PrevHalfLuma.Load(int3(tid.xy, 0)));
        h = delta > 0.04f ? 0.0f : min(MotionPrev.Load(int3(tid.xy, 0)).w + 0.30f, 1.0f);
    }
    OutU1[tid.xy] = float4(best.xy, best.z, h);
}

// =============================================================================
// CS_LS3_ContextNet (1/2 input texture, only with weights): u0..u3 = Context0..3 (RGBA8_SNORM).
// Stem PW 8 -> C, 2 x [DW3x3, PW C -> 2C, SimpleGate, PW C -> C, residual].
// =============================================================================
groupshared float3 s_hc[22][22]; // half perceptual colour, halo 3
groupshared uint s_cst[400][8];   // stem, 20x20, fp16 pairs (C <= 16)
groupshared uint s_cb1[324][8];   // block 1 output, 18x18

void CtxFeatures(uint y, uint x, out float f[8])
{
    const float3 c = s_hc[y][x];
    const float L = Luma(c);
    float lo = 1e9f, hi = -1e9f, blur = 0.0f;
    [unroll]
    for (int dy = -1; dy <= 1; ++dy)
    {
        [unroll]
        for (int dx = -1; dx <= 1; ++dx)
        {
            const float n = Luma(s_hc[y + dy][x + dx]);
            lo = min(lo, n);
            hi = max(hi, n);
            blur += n * ((dx == 0 ? 2.0f : 1.0f) * (dy == 0 ? 2.0f : 1.0f) / 16.0f);
        }
    }
    f[0] = c.r;
    f[1] = c.g;
    f[2] = c.b;
    f[3] = L;
    f[4] = 2.0f * (Luma(s_hc[y][x + 1]) - Luma(s_hc[y][x - 1]));
    f[5] = 2.0f * (Luma(s_hc[y + 1][x]) - Luma(s_hc[y - 1][x]));
    f[6] = hi - lo;
    f[7] = 4.0f * (L - blur);
}

[numthreads(16, 16, 1)]
void CS_LS3_ContextNet(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID,
                       uint3 tid : SV_DispatchThreadID, uint gidx : SV_GroupIndex)
{
    uint2 texDim;
    InputTex.GetDimensions(texDim.x, texDim.y);
    const int2 hDim = int2((texDim + 1u) / 2u);
    const float2 invTex = 1.0f / float2(texDim);
    const int2 base = int2(gid.xy) * 16 - 3;
    const uint C = CtxCh();

    [unroll]
    for (uint k = 0u; k < 2u; ++k)
    {
        const uint idx = gidx + k * 256u;
        if (idx < 484u)
        {
            const uint y = idx / 22u;
            const uint x = idx - y * 22u;
            const int2 h = clamp(base + int2(x, y), int2(0, 0), hDim - 1);
            s_hc[y][x] = InputToPerceptual(InputTex.SampleLevel(OwnSampler, float2(h * 2 + 1) * invTex, 0.0f).rgb);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    [unroll]
    for (uint k2 = 0u; k2 < 2u; ++k2)
    {
        const uint idx = gidx + k2 * 256u;
        if (idx < 400u)
        {
            const uint y = idx / 20u;
            const uint x = idx - y * 20u;
            float f[8];
            CtxFeatures(y + 1u, x + 1u, f);
            [unroll]
            for (uint cp = 0u; cp < 8u; ++cp)
            {
                float v2[2];
                [unroll]
                for (uint e = 0u; e < 2u; ++e)
                {
                    const uint c = cp * 2u + e;
                    float a = 0.0f;
                    if (c < C)
                    {
                        a = Wf(8u * C + c);
                        [unroll]
                        for (uint i = 0u; i < 8u; ++i)
                            a += Wf(i * C + c) * f[i];
                    }
                    v2[e] = a;
                }
                s_cst[idx][cp] = f32tof16(v2[0]) | (f32tof16(v2[1]) << 16);
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();

    [unroll]
    for (uint k3 = 0u; k3 < 2u; ++k3)
    {
        const uint idx = gidx + k3 * 256u;
        if (idx < 324u)
        {
            const uint y = idx / 18u;
            const uint x = idx - y * 18u;
            float o1[16];
            LS3_NAF_BLOCK(s_cst, 20u, y + 1u, x + 1u, C, 16, CtxBlockOffset(0u), o1)
            [unroll]
            for (uint cp = 0u; cp < 8u; ++cp)
                s_cb1[idx][cp] = f32tof16(o1[cp * 2u]) | (f32tof16(o1[cp * 2u + 1u]) << 16);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (tid.x >= (uint)hDim.x || tid.y >= (uint)hDim.y)
        return;
    float o2[16];
    LS3_NAF_BLOCK(s_cb1, 18u, gtid.y + 1u, gtid.x + 1u, C, 16, CtxBlockOffset(1u), o2)
    OutU0[tid.xy] = clamp(float4(o2[0], o2[1], o2[2], o2[3]), -1.0f, 1.0f);
    OutU1[tid.xy] = clamp(float4(o2[4], o2[5], o2[6], o2[7]), -1.0f, 1.0f);
    if (C > 8u)
    {
        OutU2[tid.xy] = clamp(float4(o2[8], o2[9], o2[10], o2[11]), -1.0f, 1.0f);
        OutU3[tid.xy] = clamp(float4(o2[12], o2[13], o2[14], o2[15]), -1.0f, 1.0f);
    }
}

// =============================================================================
// Pass B: CS_LS3_PredictKernelField (input texture resolution). u0 = KF0, u1 = KF1.
// =============================================================================
groupshared float3 s_col[20][20]; // perceptual RGB, halo 2           (4.8 KB)
groupshared float3 s_ten[18][18]; // Di Zenzo tensor (jxx, jxy, jyy) (3.9 KB)
groupshared uint s_bst[324][12];  // kernel-net stem, fp16 pairs     (15.5 KB, neural only)

// Spec 5.4 per-texel SPD encoding: diagonals first, then |m_xy| <= 0.98 sqrt(m_xx m_yy) of the
// *decoded quantized* diagonals, then m_xy quantized toward zero around code 512 (exact zero).
float4 EncodeKernelField0(float mxx, float myy, float mxy, uint activity)
{
    const float kxx = round(saturate((mxx - 0.25f) * 0.25f) * 1023.0f);
    const float kyy = round(saturate((myy - 0.25f) * 0.25f) * 1023.0f);
    const float qxx = 0.25f + kxx * (4.0f / 1023.0f);
    const float qyy = 0.25f + kyy * (4.0f / 1023.0f);
    const float bound = 0.98f * sqrt(qxx * qyy);
    const float m = clamp(mxy, -bound, bound);
    const float kxy = clamp(512.0f + sign(m) * floor(abs(m) * (512.0f / 3.0f)), 0.0f, 1023.0f);
    return float4(kxx, kyy, kxy, 0.0f) / 1023.0f + float4(0.0f, 0.0f, 0.0f, (float)activity / 3.0f);
}

void KernelFeatures(uint y, uint x, out float f[8]) // y, x: position in s_ten (s_col is +1)
{
    const float3 c = s_col[y + 1u][x + 1u];
    const float3 J = s_ten[y][x];
    float blur = 0.0f;
    [unroll]
    for (int dy = -1; dy <= 1; ++dy)
    {
        [unroll]
        for (int dx = -1; dx <= 1; ++dx)
            blur += Luma(s_col[y + 1u + dy][x + 1u + dx]) * ((dx == 0 ? 2.0f : 1.0f) * (dy == 0 ? 2.0f : 1.0f) / 16.0f);
    }
    f[0] = c.r;
    f[1] = c.g;
    f[2] = c.b;
    f[3] = Luma(c);
    f[4] = 4.0f * J.x;
    f[5] = 4.0f * J.y;
    f[6] = 4.0f * J.z;
    f[7] = 4.0f * (Luma(c) - blur);
}

float4 SampleContext(uint i, float2 uv)
{
    if (i == 0u)
        return Context0.SampleLevel(OwnSampler, uv, 0.0f);
    if (i == 1u)
        return Context1.SampleLevel(OwnSampler, uv, 0.0f);
    if (i == 2u)
        return Context2.SampleLevel(OwnSampler, uv, 0.0f);
    return Context3.SampleLevel(OwnSampler, uv, 0.0f);
}

[numthreads(16, 16, 1)]
void CS_LS3_PredictKernelField(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID,
                               uint3 tid : SV_DispatchThreadID, uint gidx : SV_GroupIndex)
{
    uint2 dim;
    InputTex.GetDimensions(dim.x, dim.y);
    const int2 maxC = max(int2(dim) - 1, int2(0, 0));
    const int2 base = int2(gid.xy) * 16 - 2;

    [unroll]
    for (uint k = 0u; k < 2u; ++k)
    {
        const uint idx = gidx + k * 256u;
        if (idx < 400u)
        {
            const uint y = idx / 20u;
            const uint x = idx - y * 20u;
            const int2 c = clamp(base + int2(x, y), int2(0, 0), maxC);
            s_col[y][x] = InputToPerceptual(InputTex.Load(int3(c, 0)).rgb);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // Per-channel Sobel (normalized to per-pixel slope) summed into one tensor: isoluminant
    // colour edges are seen even when luma is flat.
    [unroll]
    for (uint k2 = 0u; k2 < 2u; ++k2)
    {
        const uint idx = gidx + k2 * 256u;
        if (idx < 324u)
        {
            const uint y = idx / 18u + 1u;
            const uint x = idx - (y - 1u) * 18u + 1u;
            const float3 gx = (s_col[y - 1][x + 1] + 2.0f * s_col[y][x + 1] + s_col[y + 1][x + 1] -
                               s_col[y - 1][x - 1] - 2.0f * s_col[y][x - 1] - s_col[y + 1][x - 1]) * 0.125f;
            const float3 gy = (s_col[y + 1][x - 1] + 2.0f * s_col[y + 1][x] + s_col[y + 1][x + 1] -
                               s_col[y - 1][x - 1] - 2.0f * s_col[y - 1][x] - s_col[y - 1][x + 1]) * 0.125f;
            s_ten[y - 1u][x - 1u] = float3(dot(gx, gx), dot(gx, gy), dot(gy, gy));
        }
    }
    GroupMemoryBarrierWithGroupSync();

    const bool neural = FlagSet(kFlagNeural);
    const uint Cb = KerCh();
    const uint Cc = CtxCh();
    if (neural)
    {
        // Kernel-net stem over the 18x18 tile: 8 local features + C bilinear context channels.
        const uint so = KerOffset();
        const uint sb = so + (8u + Cc) * Cb;
        [unroll]
        for (uint k3 = 0u; k3 < 2u; ++k3)
        {
            const uint idx = gidx + k3 * 256u;
            if (idx < 324u)
            {
                const uint y = idx / 18u;
                const uint x = idx - y * 18u;
                float f[8];
                KernelFeatures(y, x, f);
                const int2 texel = clamp(base + 1 + int2(x, y), int2(0, 0), maxC);
                const float2 uv = (float2(texel) + 0.5f) / float2(dim);
                float ctx[16];
                [unroll]
                for (uint ci = 0u; ci < 4u; ++ci)
                {
                    float4 cv = float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (ci * 4u < Cc)
                        cv = SampleContext(ci, uv);
                    ctx[ci * 4u + 0u] = cv.x;
                    ctx[ci * 4u + 1u] = cv.y;
                    ctx[ci * 4u + 2u] = cv.z;
                    ctx[ci * 4u + 3u] = cv.w;
                }
                [unroll]
                for (uint cp = 0u; cp < 12u; ++cp)
                {
                    float v2[2];
                    [unroll]
                    for (uint e = 0u; e < 2u; ++e)
                    {
                        const uint c = cp * 2u + e;
                        float a = 0.0f;
                        if (c < Cb)
                        {
                            a = Wf(sb + c);
                            [unroll]
                            for (uint i = 0u; i < 8u; ++i)
                                a += Wf(so + i * Cb + c) * f[i];
                            [unroll]
                            for (uint j = 0u; j < 16u; ++j)
                            {
                                if (j < Cc)
                                    a += Wf(so + (8u + j) * Cb + c) * ctx[j];
                            }
                        }
                        v2[e] = a;
                    }
                    s_bst[idx][cp] = f32tof16(v2[0]) | (f32tof16(v2[1]) << 16);
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (tid.x >= dim.x || tid.y >= dim.y)
        return;

    const uint tx = gtid.x + 1u; // centre in s_ten
    const uint ty = gtid.y + 1u;
    float3 J = 4.0f * s_ten[ty][tx];
    J += 2.0f * (s_ten[ty - 1][tx] + s_ten[ty + 1][tx] + s_ten[ty][tx - 1] + s_ten[ty][tx + 1]);
    J += s_ten[ty - 1][tx - 1] + s_ten[ty - 1][tx + 1] + s_ten[ty + 1][tx - 1] + s_ten[ty + 1][tx + 1];
    J *= 1.0f / 16.0f;

    const float half_diff = 0.5f * (J.x - J.z);
    const float root = sqrt(half_diff * half_diff + J.y * J.y);
    const float l1 = 0.5f * (J.x + J.z) + root;
    const float l2 = 0.5f * (J.x + J.z) - root;
    float coh = (l1 - l2) / (l1 + l2 + 1e-7f);
    coh *= coh;
    coh *= saturate(sqrt(l1) * 20.0f); // weak gradients (noise, gradients) stay isotropic

    // Across-edge direction n (dominant eigenvector), along-edge t.
    float2 n = float2(l1 - J.z, J.y);
    n = dot(n, n) > 1e-12f ? normalize(n) : float2(1.0f, 0.0f);

    // Residual net (zero when no weight pack): stretch, scale, angle, centroid, dA1, A2.
    float r[7] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    if (neural)
    {
        float bo[24];
        LS3_NAF_BLOCK(s_bst, 18u, ty, tx, Cb, 24, KerBlockOffset(), bo)
        const uint ho = KerHeadOffset();
        [unroll]
        for (uint q = 0u; q < 7u; ++q)
        {
            float a = Wf(ho + Cb * 7u + q);
            [unroll]
            for (uint c = 0u; c < 24u; ++c)
            {
                if (c < Cb)
                    a += Wf(ho + c * 7u + q) * bo[c];
            }
            r[q] = a;
        }
        r[0] = clamp(r[0], -2.0f, 2.0f);
        r[1] = clamp(r[1], -2.0f, 2.0f);
        r[2] = clamp(r[2], -1.5707963f, 1.5707963f);
        n = float2(n.x * cos(r[2]) - n.y * sin(r[2]), n.x * sin(r[2]) + n.y * cos(r[2]));
    }
    const float2 t = float2(-n.y, n.x);

    // Covariance: stretched along the edge (averages stair steps), squeezed across it, plus PSF.
    const float sigma0 = 0.45f * exp(r[1]);
    const float st = sigma0 * (1.0f + 6.0f * coh) * exp(r[0]);
    const float sn = sigma0 / (1.0f + coh);
    const float psf = PsfSigmaSqFromCb();
    const float sxx = st * t.x * t.x + sn * n.x * n.x + psf;
    const float syy = st * t.y * t.y + sn * n.y * n.y + psf;
    const float sxy = st * t.x * t.y + sn * n.x * n.y;
    const float inv_det = 1.0f / max(sxx * syy - sxy * sxy, 1e-8f);

    // Activity: 0 flat, 1 mild, 2 edge/detail, 3 high-contrast.
    const uint cx = gtid.x + 2u; // centre in s_col
    const uint cy = gtid.y + 2u;
    float lo = 1e9f, hi = -1e9f, blur = 0.0f;
    [unroll]
    for (int dy = -1; dy <= 1; ++dy)
    {
        [unroll]
        for (int dx = -1; dx <= 1; ++dx)
        {
            const float L = Luma(s_col[cy + dy][cx + dx]);
            lo = min(lo, L);
            hi = max(hi, L);
            blur += L * ((dx == 0 ? 2.0f : 1.0f) * (dy == 0 ? 2.0f : 1.0f) / 16.0f);
        }
    }
    const float range = hi - lo;
    // A colour-only edge has no luma range but still a tensor response.
    const float act = max(range, 2.0f * sqrt(l1));
    const uint activity = act < 0.02f ? 0u : (act < 0.06f ? 1u : (range < 0.40f ? 2u : 3u));

    OutU0[tid.xy] = EncodeKernelField0(syy * inv_det, sxx * inv_det, -sxy * inv_det, activity);

    // Heat amplitudes: A1 = luma high-pass, removed on coherent edges (re-adding it would rebuild
    // the staircase); A2 analytic 0. Stored x4 so the SNORM step is 1/508 of a code value.
    const float A1 = (Luma(s_col[cy][cx]) - blur) * (1.0f - coh) + r[5] * 0.25f;
    const float A2 = r[6] * 0.25f;
    OutU1[tid.xy] = clamp(float4(r[3], r[4], A1 * 4.0f, A2 * 4.0f), -1.0f, 1.0f);
}

// =============================================================================
// Pass C: CS_LS3_ContinuousReconstructTSR (output resolution). u0 = LS's output, u1 = history
// write (real frames with kFlagHistory only; null on sub-frames).
// =============================================================================
groupshared uint s_anyDetail;

float3 HistoryCatmullRom(float2 pos, float2 invDim) // pos in output pixels (centre = x + 0.5)
{
    const float2 sp = pos - 0.5f;
    const float2 tc1 = floor(sp) + 0.5f;
    const float2 f = sp - floor(sp);
    const float2 w0 = f * (-0.5f + f * (1.0f - 0.5f * f));
    const float2 w1 = 1.0f + f * f * (-2.5f + 1.5f * f);
    const float2 w2 = f * (0.5f + f * (2.0f - 1.5f * f));
    const float2 w3 = f * f * (-0.5f + 0.5f * f);
    const float2 w12 = w1 + w2;
    const float2 tc0 = (tc1 - 1.0f) * invDim;
    const float2 tc3 = (tc1 + 2.0f) * invDim;
    const float2 tc12 = (tc1 + w2 / w12) * invDim;
    float3 acc = HistoryPrev.SampleLevel(OwnSampler, float2(tc12.x, tc0.y), 0.0f).rgb * (w12.x * w0.y);
    acc += HistoryPrev.SampleLevel(OwnSampler, float2(tc0.x, tc12.y), 0.0f).rgb * (w0.x * w12.y);
    acc += HistoryPrev.SampleLevel(OwnSampler, tc12, 0.0f).rgb * (w12.x * w12.y);
    acc += HistoryPrev.SampleLevel(OwnSampler, float2(tc3.x, tc12.y), 0.0f).rgb * (w3.x * w12.y);
    acc += HistoryPrev.SampleLevel(OwnSampler, float2(tc12.x, tc3.y), 0.0f).rgb * (w12.x * w3.y);
    const float wsum = w12.x * w0.y + w0.x * w12.y + w12.x * w12.y + w3.x * w12.y + w12.x * w3.y;
    return acc / max(wsum, 1e-4f);
}

float3 ClipTowardMean(float3 h, float3 mean, float3 ext)
{
    const float3 d = h - mean;
    const float3 r = abs(d) / max(ext, 1e-5f);
    const float m = max(r.x, max(r.y, r.z));
    return m > 1.0f ? mean + d / m : h;
}

float3 FinishOutput(float3 lab, uint2 outXy, float3 negResidual)
{
    lab = ApplyChromaClarity(lab);
    float3 o;
    [branch]
    if (HdrMode() == 0u)
        o = DitherSdr(LinearToSrgb(OklabToSdrLinear(lab)), outXy);
    else
        o = PerceptualToOutput(TsrLinearToPerceptual(OklabToLinear(lab))) + negResidual;
    return o;
}

[numthreads(16, 16, 1)]
void CS_LS3_ContinuousReconstructTSR(uint3 tid : SV_DispatchThreadID, uint gidx : SV_GroupIndex)
{
    if (gidx == 0u)
        s_anyDetail = 0u;
    GroupMemoryBarrierWithGroupSync();

    const bool inside = tid.x < OutputConsts.x && tid.y < OutputConsts.y;
    const float2 inUv = Ls1InputUv(tid.xy);
    const float4 kf0 = KernelField0.SampleLevel(LinearSampler, inUv, 0.0f);
    // Bilinear activity > 0 as soon as one of the 4 texels is not flat.
    if (inside && kf0.a > (0.5f / 3.0f))
        s_anyDetail = 1u;
    GroupMemoryBarrierWithGroupSync();

    if (!inside)
        return;
    const uint2 outXy = tid.xy + OutputConsts.zw;
    const bool real = FlagSet(kFlagReal);
    const bool hist = FlagSet(kFlagHistory);
    const float3 bilRaw = InputTex.SampleLevel(LinearSampler, inUv, 0.0f).rgb;
    const float3 negResidual = HdrMode() == 2u ? min(bilRaw, 0.0f) * max(HdrPeakScale, 1.0f) : 0.0f;

    // Coherent flat tile: plain bilinear fetch, no accumulation (alpha = 0), history still written.
    if (s_anyDetail == 0u)
    {
        const float3 per = InputToPerceptual(bilRaw);
        if (real && hist)
            OutU1[outXy] = float4(HistEncode(PerceptualToTsrLinear(per)), 1.0f);
        float3 o = PerceptualToOutput(per) + negResidual;
        if (HdrMode() == 0u)
            o = DitherSdr(o, outXy);
        OutU0[outXy] = float4(o, 1.0f);
        return;
    }

    uint2 texDim;
    InputTex.GetDimensions(texDim.x, texDim.y);
    const int2 maxC = int2(texDim) - 1;

    // 4-corner heat field and centroid from the 4 surrounding KernelField1 texels.
    const float2 pc = inUv * float2(texDim) - 0.5f;
    const int2 q0 = int2(floor(pc));
    const float2 fq = pc - float2(q0);
    float2 cen = 0.0f;
    float heat1 = 0.0f, heat2 = 0.0f;
    [unroll]
    for (uint qc = 0u; qc < 4u; ++qc)
    {
        const int2 o = int2(qc & 1u, qc >> 1);
        const float w = (o.x == 1 ? fq.x : 1.0f - fq.x) * (o.y == 1 ? fq.y : 1.0f - fq.y);
        const float4 k1 = KernelField1.Load(int3(clamp(q0 + o, int2(0, 0), maxC), 0));
        const float r = length(fq - float2(o));
        cen += w * k1.xy;
        heat1 += w * k1.z * cos(1.5707963f * r);
        heat2 += w * k1.w * cos(3.1415927f * r);
    }

    const float2 p = pc + cen * 0.45f;
    const int2 c0 = int2(floor(p));
    const float2 f = p - float2(c0);
    const float mxx = 0.25f + kf0.r * 4.0f;
    const float myy = 0.25f + kf0.g * 4.0f;
    const float mxy = (kf0.b * 1023.0f - 512.0f) * (3.0f / 512.0f);
    const bool ultra = FlagSet(kFlagUltra);

    // Temporal weight for this frame (0 = spatial only).
    float strength = real ? TemporalStrength : AntiPumpStrength;
    if (!hist || FlagSet(kFlagResetHistory))
        strength = 0.0f;
    const int2 nearest = int2(f >= 0.5f) + 1; // nearest of the 4x4 taps

    float3 acc = 0.0f;
    float wsum = 0.0f;
    float lo = 1e9f, hi = -1e9f;
    float3 m1 = 0.0f, m2 = 0.0f;
    [unroll]
    for (int j = 0; j < 4; ++j)
    {
        [unroll]
        for (int i = 0; i < 4; ++i)
        {
            const bool corner = (i == 0 || i == 3) && (j == 0 || j == 3);
            const float3 c = InputTex.Load(int3(clamp(c0 + int2(i - 1, j - 1), int2(0, 0), maxC), 0)).rgb;
            if (!corner || ultra) // Eco: 12 taps
            {
                const float2 d = float2(i - 1, j - 1) - f;
                const float r2 = mxx * d.x * d.x + 2.0f * mxy * d.x * d.y + myy * d.y * d.y;
                float w = max(1.0f - 0.25f * r2, 0.0f); // Wendland-style compact kernel, never negative
                w = w * w * w;
                acc += w * InputToFilter(c);
                wsum += w;
            }
            if (i >= 1 && i <= 2 && j >= 1 && j <= 2)
            {
                const float L = Luma(InputToPerceptual(c));
                lo = min(lo, L);
                hi = max(hi, L);
            }
            if (strength > 0.0f && abs(i - nearest.x) <= 1 && abs(j - nearest.y) <= 1)
            {
                const float3 lab = LinearToOklab(PerceptualToTsrLinear(InputToPerceptual(c)));
                m1 += lab;
                m2 += lab * lab;
            }
        }
    }
    float3 per = FilterToPerceptual(wsum > 1e-4f ? acc / wsum : InputToFilter(bilRaw));

    // Detail: PSF-attenuated 4-corner heat field, faded on HDR highlights, clamped to the 2x2 hull
    // so it can never overshoot (no halos). Only luma moves, chroma is kept.
    const float psf = PsfSigmaSqFromCb();
    const float att1 = exp(-0.5f * 2.4674011f * psf); // (pi/2)^2
    const float att2 = exp(-0.5f * 9.8696044f * psf); // pi^2
    const float mpk = max(per.r, max(per.g, per.b));
    const float hdrAtt = HdrMode() == 2u ? (1.0f - mpk) * (1.0f - mpk) : 1.0f;
    const float Y = Luma(per);
    const float dY = PresetDetailGain * hdrAtt * (att1 * heat1 + att2 * heat2) * 0.25f;
    per += clamp(Y + dY, min(lo, Y), max(hi, Y)) - Y;

    float3 lab = LinearToOklab(PerceptualToTsrLinear(per));
    if (strength > 0.0f)
    {
        // Motion of the last real frame; on sub-frames scaled by the interpolation phase.
        float4 mc = MotionTex.SampleLevel(OwnSampler, inUv, 0.0f);
        if (!real)
            mc.xy *= SynthPhase();
        const float conf = saturate(mc.z) * (1.0f - saturate(mc.w));
        const float2 vOut = mc.xy * float2(OutputConsts.xy) / max(float2(InputConsts1.zw), 1.0f);
        const float2 hp = float2(outXy) + 0.5f - vOut;
        const float2 lo2 = float2(OutputConsts.zw);
        const float2 hi2 = lo2 + float2(OutputConsts.xy);
        if (all(hp >= lo2) && all(hp <= hi2) && conf > 0.0f)
        {
            uint2 hDim;
            HistoryPrev.GetDimensions(hDim.x, hDim.y);
            const float3 hLab = LinearToOklab(HistDecode(HistoryCatmullRom(hp, 1.0f / float2(hDim))));
            const float3 mean = m1 * (1.0f / 9.0f);
            const float3 sigma = sqrt(max(m2 * (1.0f / 9.0f) - mean * mean, 0.0f));
            const float gamma = real ? lerp(0.65f, 1.15f, conf) : 0.5f;
            // The box always contains this frame's own sample: a static detail the 3x3 statistics
            // can't explain (sharp edge, HUD text) is kept instead of being pulled toward the mean,
            // so real and generated frames converge to the same image (no shimmer between them).
            const float3 ext = max(gamma * sigma + float3(0.004f, 0.002f, 0.002f), abs(lab - mean));
            const float3 clipped = ClipTowardMean(hLab, mean, ext);
            lab = lerp(lab, clipped, saturate(strength * conf));
        }
    }
    if (real && hist)
        OutU1[outXy] = float4(HistEncode(OklabToLinear(lab)), 1.0f);
    OutU0[outXy] = float4(FinishOutput(lab, outXy, negResidual), 1.0f);
}
