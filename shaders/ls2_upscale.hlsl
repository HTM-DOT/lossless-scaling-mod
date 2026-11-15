// LS2 Upscaling Compute Shaders (Shader Model 5.0) for Lossless Scaling 3.2.2.0
//
// LS2 keeps LS1's reconstruction contract (Shader 146, recovered by D3DDisassemble):
//   base   = bilinear(InputTexture t1, LS1 crop-aware UV)
//   Y'     = luma601(base) + residual(EffectTexture t0, output UV)
//   RGB    = LS1 inverse: R = Y' + 1.000339*(R-Y), G = Y' - 0.509082*(R-Y) - 0.194016*(B-Y),
//            B = Y' + 0.999972*(B-Y)
// and adds, on top of it, only:
//   * edge-tangent (morphological) anti-aliasing at input resolution
//   * deringing: the reconstructed luma is clamped to the local 2x2 input hull (no halos)
//   * optional contrast-adaptive sharpening (default 0)
// With AntiAliasing = DeringingStrength = Sharpness = 0 and DetailStrength = 1 the output is
// numerically equivalent to LS1's Shader 146 (verified by the WARP test-suite).
//
// V1 deviated from that contract: it swapped LS1's two G coefficients (green/magenta tint),
// used a different crop mapping (geometry shift), and stacked Lanczos + anisotropic warp +
// 2x2 unsharp mask + Laplacian residual (the "artificial filter" look) with no AA.
//
// Entry points:
//   CS_LS2_FusedDetail  : fast single-pass detail residual (replaces LS1 passes 1..3 / LS1_P pass 1)
//   CS_LS2_Reconstruct  : replaces Shader 146

cbuffer LS1_CB : register(b0)
{
    uint4 InputConsts1; // x=InW, y=InH, z=CropW, w=CropH
    uint4 InputConsts2; // x=CropOffX, y=CropOffY, z=HdrSupport, w=Reserved0
    uint4 OutputConsts; // x=OutW, y=OutH, z=OutOffX, w=OutOffY
};

cbuffer LS2ParamsCB : register(b1)
{
    float Sharpness;
    float DeringingStrength;
    float AntiAliasing;
    float DetailStrength;
    float HdrPeakScale;
    float3 _Pad;
};

SamplerState LinearSampler : register(s0);

static const float3 kLuma601 = float3(0.299f, 0.587f, 0.114f);

// -----------------------------------------------------------------------------
// Pass A: Fused detail residual (fast path)
// Writes a (2*InW) x (2*InH) luma residual in the same convention as LS1's R8_SNORM
// EffectTexture: residual = sharp edge-directed interpolation - bilinear interpolation,
// clamped to the local 2x2 hull, so it only restores edge acutance that bilinear loses
// (no Laplacian boost, no halos).
// -----------------------------------------------------------------------------
Texture2D<float4> DetailInputTex : register(t0);
RWTexture2D<float2> OutDetailTex : register(u0); // .x = luma residual, .y = edge magnitude

groupshared float s_tile[20][20]; // 16x16 + 2-texel halo on each side

float LoadLuma(int2 coord, int2 maxCoord)
{
    float3 rgb = DetailInputTex.Load(int3(clamp(coord, int2(0, 0), maxCoord), 0)).rgb;
    if (InputConsts2.z != 0u)
    {
        rgb = pow(max(abs(rgb * (1.0f / 7.5f)), 1e-6f), 1.0f / 2.2f); // Shader 147 HDR transfer
    }
    return dot(rgb, kLuma601);
}

float CatmullRom(float p0, float p1, float p2, float p3, float t)
{
    float t2 = t * t;
    float t3 = t2 * t;
    return 0.5f * ((2.0f * p1) + (-p0 + p2) * t + (2.0f * p0 - 5.0f * p1 + 4.0f * p2 - p3) * t2 +
                   (-p0 + 3.0f * p1 - 3.0f * p2 + p3) * t3);
}

// Separable Catmull-Rom vs bilinear at fractional position (fx, fy) inside texel cell (cx, cy)
// (cx, cy are tile coordinates of the top-left texel of the 2x2 cell).
float SubpixelResidual(int cx, int cy, float fx, float fy)
{
    float rows[4];
    [unroll]
    for (int j = -1; j <= 2; ++j)
    {
        rows[j + 1] = CatmullRom(s_tile[cy + j][cx - 1], s_tile[cy + j][cx], s_tile[cy + j][cx + 1],
                                 s_tile[cy + j][cx + 2], fx);
    }
    float sharp = CatmullRom(rows[0], rows[1], rows[2], rows[3], fy);

    float a = s_tile[cy][cx], b = s_tile[cy][cx + 1];
    float c = s_tile[cy + 1][cx], d = s_tile[cy + 1][cx + 1];
    float bil = lerp(lerp(a, b, fx), lerp(c, d, fx), fy);
    float lo = min(min(a, b), min(c, d));
    float hi = max(max(a, b), max(c, d));
    return clamp(sharp, lo, hi) - bil;
}

[numthreads(16, 16, 1)]
void CS_LS2_FusedDetail(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID,
                        uint3 tid : SV_DispatchThreadID, uint gidx : SV_GroupIndex)
{
    const int2 inDim = int2(InputConsts1.xy);
    const int2 maxCoord = max(inDim - 1, int2(0, 0));
    const int2 origin = int2(gid.xy) * 16 - int2(2, 2);

    for (uint i = gidx; i < 400u; i += 256u)
    {
        int ly = (int)(i / 20u);
        int lx = (int)(i - (uint)ly * 20u);
        s_tile[ly][lx] = LoadLuma(origin + int2(lx, ly), maxCoord);
    }
    GroupMemoryBarrierWithGroupSync();

    if (tid.x >= InputConsts1.x || tid.y >= InputConsts1.y)
        return;

    const int tx = (int)gtid.x + 2; // tile coordinates of this input texel
    const int ty = (int)gtid.y + 2;

    // Output subpixel (2p+i) sits at input-texel offset -0.25 (i=0) or +0.25 (i=1) from texel p,
    // i.e. inside cell (p-1, p) at frac 0.75, or inside cell (p, p+1) at frac 0.25.
    float rTL = SubpixelResidual(tx - 1, ty - 1, 0.75f, 0.75f);
    float rTR = SubpixelResidual(tx,     ty - 1, 0.25f, 0.75f);
    float rBL = SubpixelResidual(tx - 1, ty,     0.75f, 0.25f);
    float rBR = SubpixelResidual(tx,     ty,     0.25f, 0.25f);

    float gx = (s_tile[ty][tx + 1] - s_tile[ty][tx - 1]) * 0.5f;
    float gy = (s_tile[ty + 1][tx] - s_tile[ty - 1][tx]) * 0.5f;
    float edge = saturate(length(float2(gx, gy)) * 4.0f);

    uint2 o = tid.xy * 2u;
    OutDetailTex[o + uint2(0, 0)] = float2(rTL, edge);
    OutDetailTex[o + uint2(1, 0)] = float2(rTR, edge);
    OutDetailTex[o + uint2(0, 1)] = float2(rBL, edge);
    OutDetailTex[o + uint2(1, 1)] = float2(rBR, edge);
}

// -----------------------------------------------------------------------------
// Pass B: LS1-exact reconstruction + AA + deringing (replaces Shader 146)
// -----------------------------------------------------------------------------
Texture2D<float4> EffectTex : register(t0); // LS1 R8_SNORM residual or CS_LS2_FusedDetail output (.x)
Texture2D<float4> InputTex  : register(t1);
RWTexture2D<float4> OutputTex : register(u0);

float LumaOf(float3 c) { return dot(c, kLuma601); }

[numthreads(16, 16, 1)]
void CS_LS2_Reconstruct(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x >= OutputConsts.x || tid.y >= OutputConsts.y)
        return;

    // --- Exact Shader 146 coordinate mapping ---
    const float2 outDim = float2(OutputConsts.xy);
    const float4 in1 = float4(InputConsts1);
    const float2 scale = outDim / in1.xy;
    const float2 tpix = float2(tid.xy);
    const float2 outUv = (tpix + 0.5f) / outDim;
    const float2 inUv = (float2(InputConsts2.xy) * scale + tpix + 0.5f) / (scale * in1.zw);

    float3 base = InputTex.SampleLevel(LinearSampler, inUv, 0.0f).rgb;
    float delta = EffectTex.SampleLevel(LinearSampler, outUv, 0.0f).x * DetailStrength;

    uint2 texDim;
    InputTex.GetDimensions(texDim.x, texDim.y);
    const float2 texel = 1.0f / float2(max(texDim, uint2(1, 1)));

    // --- Edge-tangent anti-aliasing (input resolution, bilinear taps) ---
    if (AntiAliasing > 0.0f)
    {
        float lN = LumaOf(InputTex.SampleLevel(LinearSampler, inUv + float2(0, -texel.y), 0.0f).rgb);
        float lS = LumaOf(InputTex.SampleLevel(LinearSampler, inUv + float2(0,  texel.y), 0.0f).rgb);
        float lW = LumaOf(InputTex.SampleLevel(LinearSampler, inUv + float2(-texel.x, 0), 0.0f).rgb);
        float lE = LumaOf(InputTex.SampleLevel(LinearSampler, inUv + float2( texel.x, 0), 0.0f).rgb);
        float2 g = float2(lE - lW, lS - lN);
        float gLen = length(g);
        if (gLen > 1e-3f)
        {
            float2 tangent = float2(-g.y, g.x) / gLen;
            float3 cP = InputTex.SampleLevel(LinearSampler, inUv + tangent * texel * 0.75f, 0.0f).rgb;
            float3 cM = InputTex.SampleLevel(LinearSampler, inUv - tangent * texel * 0.75f, 0.0f).rgb;
            // A true edge is constant along its tangent; texture/corners are not -> skip those.
            float coherence = saturate(1.0f - 4.0f * abs(LumaOf(cP) - LumaOf(cM)));
            float w = AntiAliasing * smoothstep(0.03f, 0.18f, gLen) * coherence;
            base = lerp(base, 0.5f * (cP + cM), 0.5f * w);
        }
    }

    const float Y = LumaOf(base);
    const float Cr = base.r - Y; // R - Y
    const float Cb = base.b - Y; // B - Y
    float Yo = Y + delta;

    // --- Deringing: clamp reconstructed luma to the local 2x2 input hull ---
    if (DeringingStrength > 0.0f || Sharpness > 0.0f)
    {
        float2 p = inUv * float2(texDim) - 0.5f;
        int2 c0 = int2(floor(p));
        int2 maxC = int2(texDim) - 1;
        float l00 = LumaOf(InputTex.Load(int3(clamp(c0, int2(0, 0), maxC), 0)).rgb);
        float l10 = LumaOf(InputTex.Load(int3(clamp(c0 + int2(1, 0), int2(0, 0), maxC), 0)).rgb);
        float l01 = LumaOf(InputTex.Load(int3(clamp(c0 + int2(0, 1), int2(0, 0), maxC), 0)).rgb);
        float l11 = LumaOf(InputTex.Load(int3(clamp(c0 + int2(1, 1), int2(0, 0), maxC), 0)).rgb);
        float lo = min(min(l00, l10), min(l01, l11));
        float hi = max(max(l00, l10), max(l01, l11));

        if (Sharpness > 0.0f)
        {
            // CAS-style: sharpen less where local contrast is already high.
            float contrast = hi - lo;
            float amount = Sharpness * 0.5f * saturate(1.0f - contrast * 2.0f);
            Yo += (Yo - 0.25f * (l00 + l10 + l01 + l11)) * amount;
        }
        const float margin = 0.02f;
        float clamped = clamp(Yo, lo - margin, hi + margin);
        Yo = lerp(Yo, clamped, saturate(DeringingStrength));
    }

    // --- LS1 inverse BT.601 reconstruction (exact Shader 146 coefficients) ---
    float3 rgb;
    rgb.r = Yo + 1.000339f * Cr;
    rgb.g = Yo - 0.509082f * Cr - 0.194016f * Cb;
    rgb.b = Yo + 0.999972f * Cb;

    if (InputConsts2.z != 0u)
        rgb = max(rgb, 0.0f) * max(HdrPeakScale, 1.0f);

    OutputTex[tid.xy + OutputConsts.zw] = float4(rgb, 1.0f);
}
