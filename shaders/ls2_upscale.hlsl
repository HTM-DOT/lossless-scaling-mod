// LS2 Upscaling Compute Shaders (Shader Model 5.0) for Lossless Scaling 3.2.2.0
//
// LS2 pipeline (per frame, all inside LS1's own dispatch sequence):
//   1. CS_LS2_EdgeAA      (input resolution)  : morphological anti-aliasing with edge-end search.
//      Runs BEFORE LS1's CNN so the trained detail network sees an anti-aliased image and cannot
//      re-create the staircases (aliasing must be removed before upscaling magnifies it).
//   2. Detail residual    (2x input)          : LS1's trained CNN on the AA'd input, or the fast
//                                               CS_LS2_FusedDetail pass.
//   3. CS_LS2_Reconstruct (output resolution) : replaces Shader 146.
//        UpscaleMode 0 = LS1-exact bilinear base (numerically identical to Shader 146 when all
//                        extras are 0, kept for regression tests),
//        UpscaleMode 1 = edge-adaptive directional reconstruction (default): a 4x4 kernel
//                        stretched along the local edge and compressed across it, deringed
//                        against the 2x2 neighbourhood,
//      then adds the luma detail residual, clamps halos, optional contrast-adaptive sharpening,
//      and recomposes colour with LS1's exact inverse BT.601 coefficients (no colour shift).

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
    float UpscaleMode;
    float2 _Pad;
};

SamplerState LinearSampler : register(s0);

static const float3 kLuma601 = float3(0.299f, 0.587f, 0.114f);

float LumaOf(float3 c) { return dot(c, kLuma601); }

// =============================================================================
// Pass 1: CS_LS2_EdgeAA - morphological AA at input resolution
// =============================================================================
Texture2D<float4> AaInputTex : register(t0);
RWTexture2D<float4> AaOutputTex : register(u0);

static const float kEdgeSearchSteps[10] = {1.0f, 1.0f, 1.0f, 1.0f, 1.5f, 2.0f, 2.0f, 2.0f, 4.0f, 8.0f};

float AaLumaAt(float2 uv) { return LumaOf(AaInputTex.SampleLevel(LinearSampler, uv, 0.0f).rgb); }

[numthreads(8, 8, 1)]
void CS_LS2_EdgeAA(uint3 tid : SV_DispatchThreadID)
{
    uint2 dim;
    AaInputTex.GetDimensions(dim.x, dim.y);
    if (tid.x >= dim.x || tid.y >= dim.y)
        return;

    const int2 p = int2(tid.xy);
    const int2 maxC = int2(dim) - 1;
    const float2 inv = 1.0f / float2(dim);
    const float2 uv = (float2(p) + 0.5f) * inv;

    const float4 cM = AaInputTex.Load(int3(p, 0));
    const float lM = LumaOf(cM.rgb);
    const float lN = LumaOf(AaInputTex.Load(int3(clamp(p + int2(0, -1), 0, maxC), 0)).rgb);
    const float lS = LumaOf(AaInputTex.Load(int3(clamp(p + int2(0, 1), 0, maxC), 0)).rgb);
    const float lW = LumaOf(AaInputTex.Load(int3(clamp(p + int2(-1, 0), 0, maxC), 0)).rgb);
    const float lE = LumaOf(AaInputTex.Load(int3(clamp(p + int2(1, 0), 0, maxC), 0)).rgb);

    const float lMax = max(lM, max(max(lN, lS), max(lW, lE)));
    const float lMin = min(lM, min(min(lN, lS), min(lW, lE)));
    const float range = lMax - lMin;
    if (AntiAliasing <= 0.0f || range < max(0.0312f, lMax * 0.125f))
    {
        AaOutputTex[tid.xy] = cM;
        return;
    }

    const float lNW = LumaOf(AaInputTex.Load(int3(clamp(p + int2(-1, -1), 0, maxC), 0)).rgb);
    const float lNE = LumaOf(AaInputTex.Load(int3(clamp(p + int2(1, -1), 0, maxC), 0)).rgb);
    const float lSW = LumaOf(AaInputTex.Load(int3(clamp(p + int2(-1, 1), 0, maxC), 0)).rgb);
    const float lSE = LumaOf(AaInputTex.Load(int3(clamp(p + int2(1, 1), 0, maxC), 0)).rgb);

    // Edge orientation from second derivatives.
    const float edgeVert = abs(0.25f * lNW - 0.5f * lN + 0.25f * lNE) + abs(0.5f * lW - lM + 0.5f * lE) +
                           abs(0.25f * lSW - 0.5f * lS + 0.25f * lSE);
    const float edgeHorz = abs(0.25f * lNW - 0.5f * lW + 0.25f * lSW) + abs(0.5f * lN - lM + 0.5f * lS) +
                           abs(0.25f * lNE - 0.5f * lE + 0.25f * lSE);
    const bool horz = edgeHorz >= edgeVert; // horizontal edge -> blend vertically

    const float l1 = horz ? lN : lW;
    const float l2 = horz ? lS : lE;
    const float grad1 = l1 - lM;
    const float grad2 = l2 - lM;
    const bool steep1 = abs(grad1) >= abs(grad2);
    const float gradScaled = 0.25f * max(abs(grad1), abs(grad2));

    float stepLen = horz ? inv.y : inv.x;
    float lAvg;
    if (steep1)
    {
        stepLen = -stepLen;
        lAvg = 0.5f * (l1 + lM);
    }
    else
    {
        lAvg = 0.5f * (l2 + lM);
    }

    float2 uvEdge = uv;
    if (horz) uvEdge.y += 0.5f * stepLen; else uvEdge.x += 0.5f * stepLen;
    const float2 offs = horz ? float2(inv.x, 0.0f) : float2(0.0f, inv.y);

    // Walk along the edge in both directions until the edge ends.
    float2 uv1 = uvEdge - offs;
    float2 uv2 = uvEdge + offs;
    float end1 = AaLumaAt(uv1) - lAvg;
    float end2 = AaLumaAt(uv2) - lAvg;
    bool done1 = abs(end1) >= gradScaled;
    bool done2 = abs(end2) >= gradScaled;
    [unroll]
    for (int i = 1; i < 10; ++i)
    {
        if (done1 && done2) break;
        if (!done1) { uv1 -= offs * kEdgeSearchSteps[i]; end1 = AaLumaAt(uv1) - lAvg; done1 = abs(end1) >= gradScaled; }
        if (!done2) { uv2 += offs * kEdgeSearchSteps[i]; end2 = AaLumaAt(uv2) - lAvg; done2 = abs(end2) >= gradScaled; }
    }

    const float dist1 = horz ? (uv.x - uv1.x) : (uv.y - uv1.y);
    const float dist2 = horz ? (uv2.x - uv.x) : (uv2.y - uv.y);
    // Texture, not a staircase: the "edge" ends within ~2 texels on both sides. Leave it intact.
    const float spanTexels = (dist1 + dist2) / (horz ? inv.x : inv.y);
    if (spanTexels < 3.5f)
    {
        AaOutputTex[tid.xy] = cM;
        return;
    }
    const bool dir1 = dist1 < dist2;
    const float distFinal = min(dist1, dist2);
    const float edgeLen = dist1 + dist2;
    float pixelOffset = -distFinal / max(edgeLen, 1e-6f) + 0.5f;
    const bool centerSmaller = lM < lAvg;
    const bool correct = ((dir1 ? end1 : end2) < 0.0f) != centerSmaller;
    pixelOffset = correct ? pixelOffset : 0.0f;

    // Sub-pixel aliasing (isolated pixels / thin features). Kept moderate so UI text stays crisp.
    const float lAvg3x3 = (2.0f * (lN + lS + lW + lE) + lNW + lNE + lSW + lSE) / 12.0f;
    const float subA = saturate(abs(lAvg3x3 - lM) / range);
    const float subB = (-2.0f * subA + 3.0f) * subA * subA;
    const float subPix = subB * subB * 0.5f;
    const float finalOffset = max(pixelOffset, subPix);

    float2 uvF = uv;
    if (horz) uvF.y += finalOffset * stepLen; else uvF.x += finalOffset * stepLen;
    const float4 cAA = AaInputTex.SampleLevel(LinearSampler, uvF, 0.0f);
    AaOutputTex[tid.xy] = lerp(cM, cAA, saturate(AntiAliasing));
}

// =============================================================================
// Pass 2 (fast path): CS_LS2_FusedDetail - single-pass luma detail residual
// (2*InW) x (2*InH), same convention as LS1's R8_SNORM EffectTexture:
// residual = edge-directed (Catmull-Rom, hull-clamped) - bilinear.
// =============================================================================
Texture2D<float4> DetailInputTex : register(t0);
RWTexture2D<float2> OutDetailTex : register(u0);

groupshared float s_tile[20][20];

float LoadLuma(int2 coord, int2 maxCoord)
{
    float3 rgb = DetailInputTex.Load(int3(clamp(coord, int2(0, 0), maxCoord), 0)).rgb;
    if (InputConsts2.z != 0u)
        rgb = pow(max(abs(rgb * (1.0f / 7.5f)), 1e-6f), 1.0f / 2.2f); // Shader 147 HDR transfer
    return dot(rgb, kLuma601);
}

float CatmullRom(float p0, float p1, float p2, float p3, float t)
{
    float t2 = t * t;
    float t3 = t2 * t;
    return 0.5f * ((2.0f * p1) + (-p0 + p2) * t + (2.0f * p0 - 5.0f * p1 + 4.0f * p2 - p3) * t2 +
                   (-p0 + 3.0f * p1 - 3.0f * p2 + p3) * t3);
}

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

    const int tx = (int)gtid.x + 2;
    const int ty = (int)gtid.y + 2;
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

// =============================================================================
// Pass 3: CS_LS2_Reconstruct - replaces Shader 146
// =============================================================================
Texture2D<float4> EffectTex : register(t0); // LS1 residual (R8_SNORM) or fused residual (.x)
Texture2D<float4> InputTex  : register(t1); // AA'd input (or LS's input when AA is off)
RWTexture2D<float4> OutputTex : register(u0);

// Windowed-sinc approximation (Lanczos-2-like) on squared distance, support r^2 < 4.
float KernelWeight(float r2)
{
    r2 = min(r2, 4.0f);
    float base = (0.4f * r2 - 1.0f);
    base = base * base * 1.5625f - 0.5625f;   // (25/16)(2/5 r^2 - 1)^2 - (25/16 - 1)
    float win = (0.25f * r2 - 1.0f);
    return base * win * win;
}

float3 EdgeAdaptiveSample(float2 inUv, uint2 texDim)
{
    const float2 p = inUv * float2(texDim) - 0.5f;
    const int2 c0 = int2(floor(p));
    const float2 f = p - float2(c0);
    const int2 maxC = int2(texDim) - 1;

    float3 col[4][4];
    float lum[4][4];
    [unroll]
    for (int y = 0; y < 4; ++y)
    {
        [unroll]
        for (int x = 0; x < 4; ++x)
        {
            col[y][x] = InputTex.Load(int3(clamp(c0 + int2(x - 1, y - 1), int2(0, 0), maxC), 0)).rgb;
            lum[y][x] = LumaOf(col[y][x]);
        }
    }

    // Structure tensor of the central 2x2 (central differences, bilinear weights). Unlike a
    // vector sum of gradients, it measures how CONSISTENT the orientation is: a clean edge has
    // one dominant eigenvalue (coherence ~1) and gets an elongated kernel; fine texture has
    // gradients in many directions (coherence ~0) and keeps an isotropic kernel, so its real
    // detail is not smeared along an arbitrary direction.
    float jxx = 0.0f, jyy = 0.0f, jxy = 0.0f;
    float lo = 1e9f, hi = -1e9f;
    [unroll]
    for (int j = 1; j <= 2; ++j)
    {
        [unroll]
        for (int i = 1; i <= 2; ++i)
        {
            float w = ((i == 1) ? (1.0f - f.x) : f.x) * ((j == 1) ? (1.0f - f.y) : f.y);
            float gx = lum[j][i + 1] - lum[j][i - 1];
            float gy = lum[j + 1][i] - lum[j - 1][i];
            jxx += w * gx * gx;
            jyy += w * gy * gy;
            jxy += w * gx * gy;
            lo = min(lo, lum[j][i]);
            hi = max(hi, lum[j][i]);
        }
    }
    const float tr = jxx + jyy;
    const float disc = sqrt(max((jxx - jyy) * (jxx - jyy) + 4.0f * jxy * jxy, 0.0f));
    const float l1 = 0.5f * (tr + disc), l2 = 0.5f * (tr - disc);
    const float coherence = (tr > 1e-8f) ? ((l1 - l2) / (l1 + l2 + 1e-8f)) : 0.0f;
    const float ang = 0.5f * atan2(2.0f * jxy, jxx - jyy);
    const float2 n = float2(cos(ang), sin(ang));                        // edge normal
    const float2 t = float2(-n.y, n.x);                                 // edge tangent
    // Step-ness: on a real step edge every neighbour difference across the 4x4 has the same sign
    // (monotonic), while texture - even strongly oriented texture like stripes or bricks -
    // alternates. Coherence alone cannot tell them apart; monotonicity can.
    float sdx = 0.0f, adx = 0.0f, sdy = 0.0f, ady = 0.0f;
    [unroll]
    for (int rr = 0; rr < 4; ++rr)
    {
        [unroll]
        for (int c = 0; c < 3; ++c)
        {
            const float dx = lum[rr][c + 1] - lum[rr][c];
            const float dy = lum[c + 1][rr] - lum[c][rr];
            sdx += dx; adx += abs(dx);
            sdy += dy; ady += abs(dy);
        }
    }
    const float mono = (abs(sdx) + abs(sdy)) / (adx + ady + 1e-5f);
    // Anisotropy: clean, consistently oriented STEP edge -> 1; flat or textured -> 0.
    const float stepness = saturate((mono - 0.35f) / 0.5f);
    const float anis = coherence * coherence * stepness * saturate(sqrt(l1) / (0.02f + 2.0f * (hi - lo)));
    const float stretchAlong = 1.0f / (1.0f + 2.5f * anis);  // wider support along the edge (tuned: staircase metric)
    const float squeezeAcross = 1.0f + 0.5f * anis;          // narrower support across it

    float3 acc = 0.0f;
    float wsum = 0.0f;
    float3 cMin = col[1][1], cMax = col[1][1];
    float3 wMin = col[1][1], wMax = col[1][1];
    [unroll]
    for (int yy = 0; yy < 4; ++yy)
    {
        [unroll]
        for (int xx = 0; xx < 4; ++xx)
        {
            float2 d = float2(xx - 1, yy - 1) - f;
            float a = dot(d, t) * stretchAlong;
            float c = dot(d, n) * squeezeAcross;
            // Step edges: sharp windowed-sinc. Texture: smooth Gaussian (no negative lobes, so no
            // overshoot that would later need clamping and distort real detail).
            const float r2 = a * a + c * c;
            const float lanc = KernelWeight(r2);
            float w = lerp(lerp(exp(-1.8f * r2), lanc, 0.5f), lanc, stepness);
            acc += col[yy][xx] * w;
            wsum += w;
            wMin = min(wMin, col[yy][xx]);
            wMax = max(wMax, col[yy][xx]);
            if (xx >= 1 && xx <= 2 && yy >= 1 && yy <= 2)
            {
                cMin = min(cMin, col[yy][xx]);
                cMax = max(cMax, col[yy][xx]);
            }
        }
    }
    float3 r = acc / max(wsum, 1e-5f);
    // Adaptive anti-ringing: on coherent edges clamp to the 2x2 hull (no halos); in texture use
    // the 4x4 hull so legitimate fine-detail peaks survive (the 2x2 clamp flattened texture).
    // Adaptive anti-ringing: step edges -> clamp to the 2x2 hull (no halos); texture -> only
    // a 4x4-hull safety clamp so legitimate fine-detail peaks survive.
    const float3 tight = clamp(r, cMin, cMax);
    const float3 loose = r;
    return lerp(loose, tight, stepness);
}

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

    uint2 texDim;
    InputTex.GetDimensions(texDim.x, texDim.y);
    texDim = max(texDim, uint2(1, 1));

    // Luma of the 2x2 input texels around the sample point: drives the flat-area early exit and
    // the deringing hull (loaded once, used twice).
    const float2 pc = inUv * float2(texDim) - 0.5f;
    const int2 cc = int2(floor(pc));
    const int2 mc = int2(texDim) - 1;
    const float l00 = LumaOf(InputTex.Load(int3(clamp(cc, int2(0, 0), mc), 0)).rgb);
    const float l10 = LumaOf(InputTex.Load(int3(clamp(cc + int2(1, 0), int2(0, 0), mc), 0)).rgb);
    const float l01 = LumaOf(InputTex.Load(int3(clamp(cc + int2(0, 1), int2(0, 0), mc), 0)).rgb);
    const float l11 = LumaOf(InputTex.Load(int3(clamp(cc + int2(1, 1), int2(0, 0), mc), 0)).rgb);
    const float lo = min(min(l00, l10), min(l01, l11));
    const float hi = max(max(l00, l10), max(l01, l11));

    float3 base = InputTex.SampleLevel(LinearSampler, inUv, 0.0f).rgb;
    // Flat / low-contrast areas gain nothing from the 16-tap directional kernel: keep the
    // bilinear sample there (most of a game frame) and spend the work on real edges only.
    [branch]
    if (UpscaleMode >= 0.5f && hi - lo > 0.04f)
        base = EdgeAdaptiveSample(inUv, texDim);
    const float delta = EffectTex.SampleLevel(LinearSampler, outUv, 0.0f).x * DetailStrength;

    const float Y = LumaOf(base);
    const float Cr = base.r - Y; // R - Y
    const float Cb = base.b - Y; // B - Y
    float Yo = Y + delta;

    if (DeringingStrength > 0.0f || Sharpness > 0.0f)
    {
        if (Sharpness > 0.0f)
        {
            float contrast = hi - lo;
            float amount = Sharpness * 0.5f * saturate(1.0f - contrast * 2.0f);
            Yo += (Yo - 0.25f * (l00 + l10 + l01 + l11)) * amount;
        }
        const float margin = 0.02f;
        float clamped = clamp(Yo, lo - margin, hi + margin);
        Yo = lerp(Yo, clamped, saturate(DeringingStrength));
    }

    // LS1 inverse BT.601 reconstruction (exact Shader 146 coefficients).
    float3 rgb;
    rgb.r = Yo + 1.000339f * Cr;
    rgb.g = Yo - 0.509082f * Cr - 0.194016f * Cb;
    rgb.b = Yo + 0.999972f * Cb;

    if (InputConsts2.z != 0u)
        rgb = max(rgb, 0.0f) * max(HdrPeakScale, 1.0f);

    OutputTex[tid.xy + OutputConsts.zw] = float4(rgb, 1.0f);
}
