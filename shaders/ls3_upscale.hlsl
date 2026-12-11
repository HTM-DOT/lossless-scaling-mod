// LS3 (NGK-TSR) compute shaders, cs_5_0. Spec: docs/superpowers/specs/2026-12-09-ls3-ngk-tsr-upscaler-design.md
//
// Slice 1 (spatial NGK, TemporalStrength = 0): LS1 passes 141..145 / 147..161 are skipped and
// Shader 146 is replaced by
//   Pass B  CS_LS3_PredictKernelField  (input res)  : per-texel SPD precision tensor M, activity class,
//                                                     centroid shift and detail amplitude.
//   Pass C  CS_LS3_ContinuousReconstruct (output)   : 12 (Eco) / 16 (Ultra) tap Wendland kernel shaped
//                                                     by M, in linear RGB, plus clamped detail.
//   CS_LS3_NeutralBilinear                          : Shader 146 with a zero residual (fallback / tests).
// shortcut: Pass B is an analytic Di Zenzo structure-tensor predictor, not the distilled network
// (no trained .ls3w yet); Pass A0/A1 motion and TSR are not in this slice.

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
    uint ModeFlags;         // bit0 real frame, bit1 Ultra, bit2 neutral, bit3 reset history, bits4..5 HdrMode
    uint HalfWidth;
    uint HalfHeight;
};

SamplerState LinearSampler : register(s0);
Texture2D<float4> InputTex     : register(t1); // LS's input (same slot Shader 146 reads)
Texture2D<float4> KernelField0 : register(t2); // R10G10B10A2_UNORM: m_xx, m_yy, m_xy codes, activity
Texture2D<float4> KernelField1 : register(t3); // R8G8B8A8_SNORM: centroid shift, detail amplitude
RWTexture2D<float4> OutU0      : register(u0); // Pass C / neutral: LS's output; Pass B: KernelField0
RWTexture2D<float4> OutU1      : register(u1); // Pass B: KernelField1

static const float3 kLuma601 = float3(0.299f, 0.587f, 0.114f);
static const uint kFlagUltra = 2u;

float Luma(float3 c) { return dot(c, kLuma601); }

// HdrMode only applies when LS itself runs in HDR (HdrSupport != 0): 0 SDR, 1 HDR10 PQ, 2 scRGB.
uint HdrMode() { return InputConsts2.z != 0u ? ((ModeFlags >> 4) & 3u) : 0u; }

float3 SrgbToLinear(float3 c)
{
    c = saturate(c);
    return c <= 0.04045f ? c / 12.92f : pow((c + 0.055f) / 1.055f, 2.4f);
}

float3 LinearToSrgb(float3 c)
{
    c = saturate(c);
    return c <= 0.0031308f ? c * 12.92f : 1.055f * pow(c, 1.0f / 2.4f) - 0.055f;
}

// Perceptual space: where edges are measured and detail is added. SDR = sRGB code values,
// scRGB = explosion-proof max-channel compression c / (1 + max(c)), PQ = its own encoding.
// shortcut: PQ is filtered in its PQ encoding (no ST.2084 EOTF / BT.2020->709); upgrade with the TSR slice.
float3 InputToPerceptual(float3 c)
{
    if (HdrMode() == 2u)
    {
        c = max(c, 0.0f);
        return c / (1.0f + max(c.r, max(c.g, c.b)));
    }
    return c;
}

// Filter space: where the kernel taps are averaged (linear light for SDR).
float3 InputToFilter(float3 c) { return HdrMode() == 0u ? SrgbToLinear(c) : InputToPerceptual(c); }
float3 FilterToPerceptual(float3 f) { return HdrMode() == 0u ? LinearToSrgb(f) : f; }

float3 PerceptualToOutput(float3 p)
{
    if (HdrMode() == 2u)
    {
        p = max(p, 0.0f);
        return p / (1.0f - min(max(p.r, max(p.g, p.b)), 0.995f)) * max(HdrPeakScale, 1.0f);
    }
    return saturate(p); // SDR and PQ code values live in [0, 1]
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
// Pass B: CS_LS3_PredictKernelField (input texture resolution)
// =============================================================================
groupshared float3 s_col[20][20]; // perceptual RGB, halo 2           (4.8 KB)
groupshared float3 s_ten[18][18]; // Di Zenzo tensor (jxx, jxy, jyy) (3.9 KB)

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
    const float2 t = float2(-n.y, n.x);

    // Covariance: stretched along the edge (averages stair steps), squeezed across it, plus PSF.
    const float sigma0 = 0.45f;
    const float st = sigma0 * (1.0f + 6.0f * coh);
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

    // Detail amplitude: luma high-pass, removed on coherent edges (re-adding it would rebuild the
    // staircase). Stored x4 so the SNORM step is 1/508 of a code value.
    const float A1 = (Luma(s_col[cy][cx]) - blur) * (1.0f - coh);
    OutU1[tid.xy] = float4(0.0f, 0.0f, clamp(A1 * 4.0f, -1.0f, 1.0f), 0.0f);
}

// =============================================================================
// Pass C: CS_LS3_ContinuousReconstruct (output resolution, writes LS's output UAV)
// =============================================================================
groupshared uint s_anyDetail;

[numthreads(16, 16, 1)]
void CS_LS3_ContinuousReconstruct(uint3 tid : SV_DispatchThreadID, uint gidx : SV_GroupIndex)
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
    const float3 bil = InputTex.SampleLevel(LinearSampler, inUv, 0.0f).rgb;

    // Coherent flat tile: plain bilinear fetch for the whole 16x16 group.
    if (s_anyDetail == 0u)
    {
        OutU0[outXy] = float4(PerceptualToOutput(InputToPerceptual(bil)), 1.0f);
        return;
    }

    uint2 texDim;
    InputTex.GetDimensions(texDim.x, texDim.y);
    const int2 maxC = int2(texDim) - 1;
    const float4 kf1 = KernelField1.SampleLevel(LinearSampler, inUv, 0.0f);
    const float2 p = inUv * float2(texDim) - 0.5f + kf1.xy * 0.45f;
    const int2 c0 = int2(floor(p));
    const float2 f = p - float2(c0);
    const float mxx = 0.25f + kf0.r * 4.0f;
    const float myy = 0.25f + kf0.g * 4.0f;
    const float mxy = (kf0.b * 1023.0f - 512.0f) * (3.0f / 512.0f);
    const bool ultra = (ModeFlags & kFlagUltra) != 0u;

    float3 acc = 0.0f;
    float wsum = 0.0f;
    float lo = 1e9f, hi = -1e9f;
    [unroll]
    for (int j = 0; j < 4; ++j)
    {
        [unroll]
        for (int i = 0; i < 4; ++i)
        {
            const bool corner = (i == 0 || i == 3) && (j == 0 || j == 3);
            if (corner && !ultra)
                continue; // Eco: 12 taps
            const float3 c = InputTex.Load(int3(clamp(c0 + int2(i - 1, j - 1), int2(0, 0), maxC), 0)).rgb;
            const float2 d = float2(i - 1, j - 1) - f;
            const float r2 = mxx * d.x * d.x + 2.0f * mxy * d.x * d.y + myy * d.y * d.y;
            float w = max(1.0f - 0.25f * r2, 0.0f); // Wendland-style compact kernel, never negative
            w = w * w * w;
            acc += w * InputToFilter(c);
            wsum += w;
            if (i >= 1 && i <= 2 && j >= 1 && j <= 2)
            {
                const float L = Luma(InputToPerceptual(c));
                lo = min(lo, L);
                hi = max(hi, L);
            }
        }
    }
    float3 per = FilterToPerceptual(wsum > 1e-4f ? acc / wsum : InputToFilter(bil));

    // Detail: PSF-attenuated amplitude, faded on HDR highlights, clamped to the 2x2 hull so it
    // can never overshoot (no halos). Only luma moves, chroma is kept.
    const float psf = PsfSigmaSqFromCb();
    const float atten = exp(-0.5f * 2.4674011f * psf); // (pi/2)^2
    const float mpk = max(per.r, max(per.g, per.b));
    const float hdrAtt = HdrMode() == 2u ? (1.0f - mpk) * (1.0f - mpk) : 1.0f;
    const float Y = Luma(per);
    const float Yd = clamp(Y + PresetDetailGain * atten * hdrAtt * kf1.z * 0.25f, min(lo, Y), max(hi, Y));
    per += Yd - Y;

    OutU0[outXy] = float4(PerceptualToOutput(per), 1.0f);
}
