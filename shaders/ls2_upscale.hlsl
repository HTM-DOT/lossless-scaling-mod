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
    float ColorEdges;   // 0..1: edges between colours of the same brightness also get AA and the edge kernel
    float _Pad;
};

SamplerState LinearSampler : register(s0);

static const float3 kLuma601 = float3(0.299f, 0.587f, 0.114f);

float LumaOf(float3 c) { return dot(c, kLuma601); }

// =============================================================================
// Pass 1: CS_LS2_EdgeAA - morphological AA at input resolution
// =============================================================================
Texture2D<float4> AaInputTex : register(t0);
RWTexture2D<float4> AaOutputTex : register(u0);

static const float kEdgeSearchSteps[8] = {1.0f, 1.0f, 1.0f, 1.5f, 2.0f, 2.0f, 4.0f, 8.0f};
groupshared float3 s_aaCol[18][18];

// The edge search reads one scalar per texel: luma, or for an edge between two colours of the same
// brightness ([LS2] ColorEdges) the colour channel that changes most across it.
float AaKeyAt(float2 uv, float3 axis) { return dot(AaInputTex.SampleLevel(LinearSampler, uv, 0.0f).rgb, axis); }

// Picks the channel (as a unit axis) with the largest range in cr.
float3 MaxChannelAxis(float3 cr)
{
    return (cr.r >= cr.g && cr.r >= cr.b) ? float3(1.0f, 0.0f, 0.0f)
                                         : ((cr.g >= cr.b) ? float3(0.0f, 1.0f, 0.0f) : float3(0.0f, 0.0f, 1.0f));
}

[numthreads(16, 16, 1)]
void CS_LS2_EdgeAA(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID,
                   uint3 tid : SV_DispatchThreadID, uint gidx : SV_GroupIndex)
{
    uint2 dim;
    AaInputTex.GetDimensions(dim.x, dim.y);
    const int2 maxC = max(int2(dim) - 1, int2(0, 0));
    const int2 p = int2(tid.xy);
    const int2 base = int2(gid.xy) * 16;

    // Each thread loads its own pixel once (avoids double-loading cM and integer division).
    const float4 cM = AaInputTex.Load(int3(min(p, maxC), 0));
    const int tx = (int)gtid.x + 1;
    const int ty = (int)gtid.y + 1;
    s_aaCol[ty][tx] = cM.rgb;

    if (gidx < 68u)
    {
        int lx, ly;
        if (gidx < 18u)      { lx = (int)gidx;        ly = 0; }
        else if (gidx < 36u) { lx = (int)(gidx - 18u); ly = 17; }
        else if (gidx < 52u) { lx = 0;                ly = (int)(gidx - 35u); }
        else                 { lx = 17;               ly = (int)(gidx - 51u); }
        const int2 coord = clamp(base + int2(lx - 1, ly - 1), int2(0, 0), maxC);
        s_aaCol[ly][lx] = AaInputTex.Load(int3(coord, 0)).rgb;
    }
    GroupMemoryBarrierWithGroupSync();

    if (tid.x >= dim.x || tid.y >= dim.y)
        return;

    const float3 cN = s_aaCol[ty - 1][tx];
    const float3 cS = s_aaCol[ty + 1][tx];
    const float3 cW = s_aaCol[ty][tx - 1];
    const float3 cE = s_aaCol[ty][tx + 1];

    // Luma first (identical to the luma-only version); only where luma sees no edge, the colour
    // channel with the largest range may carry one (red next to a blue of the same brightness).
    float3 axis = kLuma601;
    float strength = AntiAliasing;
    {
        const float lM0 = dot(cM.rgb, kLuma601);
        const float lMax0 = max(lM0, max(max(dot(cN, kLuma601), dot(cS, kLuma601)), max(dot(cW, kLuma601), dot(cE, kLuma601))));
        const float lMin0 = min(lM0, min(min(dot(cN, kLuma601), dot(cS, kLuma601)), min(dot(cW, kLuma601), dot(cE, kLuma601))));
        if (lMax0 - lMin0 < max(0.0312f, lMax0 * 0.125f))
        {
            const float3 cHi = max(cM.rgb, max(max(cN, cS), max(cW, cE)));
            const float3 cr = cHi - min(cM.rgb, min(min(cN, cS), min(cW, cE)));
            axis = MaxChannelAxis(cr);
            const float kRange = dot(cr, axis);
            strength = (ColorEdges > 0.0f && kRange >= max(0.0625f, dot(cHi, axis) * 0.125f)) ? AntiAliasing * saturate(ColorEdges) : 0.0f;
        }
    }
    if (strength <= 0.0f)
    {
        AaOutputTex[tid.xy] = cM;
        return;
    }

    const float lM = dot(cM.rgb, axis);
    const float lN = dot(cN, axis);
    const float lS = dot(cS, axis);
    const float lW = dot(cW, axis);
    const float lE = dot(cE, axis);
    const float lNW = dot(s_aaCol[ty - 1][tx - 1], axis);
    const float lNE = dot(s_aaCol[ty - 1][tx + 1], axis);
    const float lSW = dot(s_aaCol[ty + 1][tx - 1], axis);
    const float lSE = dot(s_aaCol[ty + 1][tx + 1], axis);

    const float2 inv = 1.0f / float2(dim);
    const float2 uv = (float2(p) + 0.5f) * inv;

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

    // Walk along the edge in both directions with bilinear interpolation.
    float2 uv1 = uvEdge - offs;
    float2 uv2 = uvEdge + offs;
    float end1 = AaKeyAt(uv1, axis) - lAvg;
    float end2 = AaKeyAt(uv2, axis) - lAvg;
    bool done1 = abs(end1) >= gradScaled;
    bool done2 = abs(end2) >= gradScaled;
    [unroll]
    for (int i = 1; i < 8; ++i)
    {
        if (!done1) { uv1 -= offs * kEdgeSearchSteps[i]; end1 = AaKeyAt(uv1, axis) - lAvg; done1 = abs(end1) >= gradScaled; }
        if (!done2) { uv2 += offs * kEdgeSearchSteps[i]; end2 = AaKeyAt(uv2, axis) - lAvg; done2 = abs(end2) >= gradScaled; }
    }

    const float dist1 = horz ? (uv.x - uv1.x) : (uv.y - uv1.y);
    const float dist2 = horz ? (uv2.x - uv.x) : (uv2.y - uv.y);
    // Reject short spans (fine texture) and require longer spans on 1px strokes (bitmap UI text).
    const float spanTexels = (dist1 + dist2) / (horz ? inv.x : inv.y);
    const bool isRidge1px = (grad1 * grad2 > 0.0f) &&
                            (min(abs(grad1), abs(grad2)) > 0.35f * max(abs(grad1), abs(grad2)));
    if (spanTexels < (isRidge1px ? 4.5f : 3.5f))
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
    const float finalOffset = correct ? pixelOffset : 0.0f;
    if (finalOffset <= 0.0f)
    {
        AaOutputTex[tid.xy] = cM;
        return;
    }

    float2 uvF = uv;
    if (horz) uvF.y += finalOffset * stepLen; else uvF.x += finalOffset * stepLen;
    const float4 cAA = AaInputTex.SampleLevel(LinearSampler, uvF, 0.0f);
    AaOutputTex[tid.xy] = lerp(cM, cAA, saturate(strength));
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

min16float CatmullRom(min16float p0, min16float p1, min16float p2, min16float p3, min16float t)
{
    min16float t2 = t * t;
    min16float t3 = t2 * t;
    return min16float(0.5f) * ((min16float(2.0f) * p1) + (-p0 + p2) * t +
                               (min16float(2.0f) * p0 - min16float(5.0f) * p1 + min16float(4.0f) * p2 - p3) * t2 +
                               (-p0 + min16float(3.0f) * p1 - min16float(3.0f) * p2 + p3) * t3);
}

float SubpixelResidual(int cx, int cy, float fx_in, float fy_in)
{
    const min16float fx = min16float(fx_in);
    const min16float fy = min16float(fy_in);
    min16float rows[4];
    [unroll]
    for (int j = -1; j <= 2; ++j)
    {
        rows[j + 1] = CatmullRom(min16float(s_tile[cy + j][cx - 1]), min16float(s_tile[cy + j][cx]),
                                 min16float(s_tile[cy + j][cx + 1]), min16float(s_tile[cy + j][cx + 2]), fx);
    }
    min16float sharp = CatmullRom(rows[0], rows[1], rows[2], rows[3], fy);
    min16float a = min16float(s_tile[cy][cx]), b = min16float(s_tile[cy][cx + 1]);
    min16float c = min16float(s_tile[cy + 1][cx]), d = min16float(s_tile[cy + 1][cx + 1]);
    min16float bil = lerp(lerp(a, b, fx), lerp(c, d, fx), fy);
    min16float lo = min(min(a, b), min(c, d));
    min16float hi = max(max(a, b), max(c, d));
    return float(clamp(sharp, lo, hi) - bil);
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
// Pass 3: CS_LS2_ReconstructBilinear / CS_LS2_Reconstruct{Flat,Edge} - replaces Shader 146
// =============================================================================
Texture2D<float4> EffectTex     : register(t0); // LS1 residual (R8_SNORM) or fused residual (.x)
Texture2D<float4> InputTex      : register(t1); // AA'd input (or LS's input when AA is off)
Buffer<uint>      EdgeArgsSrv   : register(t2); // [0]=tgX, [1]=1, [2]=1, [3]=edgeCount
Buffer<uint>      EdgeCoordsSrv : register(t3); // packed (x | (y << 16))
RWTexture2D<float4> OutputTex     : register(u0);
RWBuffer<uint>      EdgeArgsUav   : register(u1);
RWBuffer<uint>      EdgeCoordsUav : register(u2);

// Windowed-sinc approximation (Lanczos-2-like) on squared distance, support r^2 < 4.
float KernelWeight(float r2)
{
    r2 = min(r2, 4.0f);
    float base = 0.4f * r2 - 1.0f;
    base = base * base * 1.5625f - 0.5625f;
    float win = 0.25f * r2 - 1.0f;
    return base * win * win;
}

min16float KernelWeightMin16(min16float r2)
{
    r2 = min(r2, min16float(4.0f));
    min16float base = min16float(0.4f) * r2 - min16float(1.0f);
    base = base * base * min16float(1.5625f) - min16float(0.5625f);
    min16float win = min16float(0.25f) * r2 - min16float(1.0f);
    return base * win * win;
}

void WriteReconstructOut(uint2 xy, float3 base, float delta, float lo, float hi, float lAvg4)
{
    const float Y = LumaOf(base);
    const float Cr = base.r - Y; // R - Y
    const float Cb = base.b - Y; // B - Y
    float Yo = Y + delta;

    if (Sharpness > 0.0f)
    {
        // RCAS idea (FSR 1): sharpen up to the local 2x2 input hull, never past it, so no new halo
        // appears. It now acts at full strength on high-contrast edges such as UI text; the old
        // version faded out above 0.5 contrast, i.e. exactly on text, and left it soft.
        const float sharp = Yo + (Yo - lAvg4) * Sharpness;
        Yo = clamp(sharp, min(lo, Yo), max(hi, Yo));
    }
    if (DeringingStrength > 0.0f)
    {
        const float clamped = clamp(Yo, lo, hi);
        Yo = lerp(Yo, clamped, saturate(DeringingStrength));
    }

    // LS1 inverse BT.601 reconstruction (exact Shader 146 coefficients).
    float3 rgb;
    rgb.r = Yo + 1.000339f * Cr;
    rgb.g = Yo - 0.509082f * Cr - 0.194016f * Cb;
    rgb.b = Yo + 0.999972f * Cb;

    if (InputConsts2.z != 0u)
    {
        rgb = max(rgb, 0.0f) * max(HdrPeakScale, 1.0f);
    }
    else if (DeringingStrength > 0.0f)
    {
        const float span = hi - lo;
        if (span > 0.001f && span < 0.045f)
        {
            const float n1 = frac(52.9829189f * frac(dot(float2(xy), float2(0.06711056f, 0.00583715f))));
            const float n2 = frac(52.9829189f * frac(dot(float2(xy) + 17.0f, float2(0.06711056f, 0.00583715f))));
            rgb += (n1 - n2) * (0.5f / 255.0f);
        }
    }

    OutputTex[xy + OutputConsts.zw] = float4(rgb, 1.0f);
}

[numthreads(16, 16, 1)]
void CS_LS2_ReconstructBilinear(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x >= OutputConsts.x || tid.y >= OutputConsts.y)
        return;

    const float2 outDim = float2(OutputConsts.xy);
    const float4 in1 = float4(InputConsts1);
    const float2 scale = outDim / in1.xy;
    const float2 tpix = float2(tid.xy);
    const float2 outUv = (tpix + 0.5f) / outDim;
    const float2 inUv = (float2(InputConsts2.xy) * scale + tpix + 0.5f) / (scale * in1.zw);

    const float3 base = InputTex.SampleLevel(LinearSampler, inUv, 0.0f).rgb;
    const float delta = EffectTex.SampleLevel(LinearSampler, outUv, 0.0f).x * DetailStrength;

    float lo = 0.0f, hi = 0.0f, lAvg4 = 0.0f;
    if (DeringingStrength > 0.0f || Sharpness > 0.0f)
    {
        uint2 texDim;
        InputTex.GetDimensions(texDim.x, texDim.y);
        texDim = max(texDim, uint2(1, 1));
        const float2 gC = (floor(inUv * float2(texDim) - 0.5f) + 1.0f) / float2(texDim);
        const float4 lC = InputTex.GatherRed(LinearSampler, gC) * kLuma601.r +
                          InputTex.GatherGreen(LinearSampler, gC) * kLuma601.g +
                          InputTex.GatherBlue(LinearSampler, gC) * kLuma601.b;
        lo = min(min(lC.x, lC.y), min(lC.z, lC.w));
        hi = max(max(lC.x, lC.y), max(lC.z, lC.w));
        lAvg4 = dot(lC, 0.25f);
    }

    WriteReconstructOut(tid.xy, base, delta, lo, hi, lAvg4);
}

void LoadBlock4x4(float2 inUv, uint2 texDim, out float3 col[4][4], out float lum[4][4], out float2 f)
{
    const float2 p = inUv * float2(texDim) - 0.5f;
    const int2 c0 = int2(floor(p));
    f = p - float2(c0);
    const int2 maxC = int2(texDim) - 1;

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
}

// [LS2] ColorEdges: a 2x2 cell whose luma is flat but whose colour is not (two colours of the same
// brightness) counts as an edge. 0.06 on one channel is well above the 0.025 luma gate, so grey and
// near-grey content never takes this path.
bool IsColorEdge2x2(float3 c00, float3 c10, float3 c01, float3 c11)
{
    const float3 cr = max(max(c00, c10), max(c01, c11)) - min(min(c00, c10), min(c01, c11));
    return ColorEdges > 0.0f && max(cr.r, max(cr.g, cr.b)) > 0.06f;
}

// Where the central 2x2 has flat luma but a colour edge, the edge metric runs on the channel that
// changes most, so the kernel follows the colour edge. Returns true and the luma lo/hi/avg of the
// central 2x2 (sharpening and deringing stay in luma) when it re-keyed lum.
bool KeyBlockOnColor(float3 col[4][4], inout float lum[4][4], out float lLo, out float lHi, out float lAvg)
{
    lLo = min(min(lum[1][1], lum[1][2]), min(lum[2][1], lum[2][2]));
    lHi = max(max(lum[1][1], lum[1][2]), max(lum[2][1], lum[2][2]));
    lAvg = 0.25f * (lum[1][1] + lum[1][2] + lum[2][1] + lum[2][2]);
    if (lHi - lLo > 0.025f || !IsColorEdge2x2(col[1][1], col[1][2], col[2][1], col[2][2]))
        return false;
    const float3 axis = MaxChannelAxis(max(max(col[1][1], col[1][2]), max(col[2][1], col[2][2])) -
                                       min(min(col[1][1], col[1][2]), min(col[2][1], col[2][2])));
    [unroll]
    for (int y = 0; y < 4; ++y)
    {
        [unroll]
        for (int x = 0; x < 4; ++x)
            lum[y][x] = dot(col[y][x], axis);
    }
    return true;
}

void ComputeEdgeMetric(float3 col[4][4], float lum[4][4], float2 f,
                       out float lo, out float hi, out float lAvg4,
                       out float mxx, out float myy, out float mxy,
                       out float3 cMin, out float3 cMax)
{
    // Structure tensor of the central 2x2 (central differences, bilinear weights).
    float jxx = 0.0f, jyy = 0.0f, jxy = 0.0f;
    lo = 1e9f;
    hi = -1e9f;
    [unroll]
    for (int j = 1; j <= 2; ++j)
    {
        [unroll]
        for (int i = 1; i <= 2; ++i)
        {
            const float w = ((i == 1) ? (1.0f - f.x) : f.x) * ((j == 1) ? (1.0f - f.y) : f.y);
            const float gx = lum[j][i + 1] - lum[j][i - 1];
            const float gy = lum[j + 1][i] - lum[j - 1][i];
            jxx += w * gx * gx;
            jyy += w * gy * gy;
            jxy += w * gx * gy;
            lo = min(lo, lum[j][i]);
            hi = max(hi, lum[j][i]);
        }
    }
    lAvg4 = 0.25f * (lum[1][1] + lum[1][2] + lum[2][1] + lum[2][2]);

    const float tr = jxx + jyy;
    const float disc = sqrt(max((jxx - jyy) * (jxx - jyy) + 4.0f * jxy * jxy, 0.0f));
    const float l1 = 0.5f * (tr + disc), l2 = 0.5f * (tr - disc);
    const float coherence = (tr > 1e-8f) ? ((l1 - l2) / (l1 + l2 + 1e-8f)) : 0.0f;

    // Exact principal eigenvector without atan2/sin/cos.
    const float2 ev = (jxx >= jyy) ? float2(l1 - jyy, jxy) : float2(jxy, l1 - jxx);
    const float ev2 = dot(ev, ev);
    const float2 n = (ev2 > 1e-12f) ? (ev * rsqrt(ev2)) : float2(1.0f, 0.0f);
    const float2 t = float2(-n.y, n.x);

    // Step-ness: real step edges are monotonic across the 4x4; fine texture alternates.
    float sdx = 0.0f, adx = 0.0f, sdy = 0.0f, ady = 0.0f;
    [unroll]
    for (int rr = 0; rr < 4; ++rr)
    {
        sdx += lum[rr][3] - lum[rr][0];
        sdy += lum[3][rr] - lum[0][rr];
        [unroll]
        for (int c = 0; c < 3; ++c)
        {
            adx += abs(lum[rr][c + 1] - lum[rr][c]);
            ady += abs(lum[c + 1][rr] - lum[c][rr]);
        }
    }
    const float mono = (abs(sdx) + abs(sdy)) / (adx + ady + 1e-5f);
    const float stepness = saturate((mono - 0.35f) / 0.5f);
    const float anis = coherence * coherence * stepness * saturate(sqrt(l1) / (0.02f + 2.0f * (hi - lo)));
    const float2 tS = t / (1.0f + 2.5f * anis);
    const float2 nS = n * (1.0f + 0.5f * anis);
    mxx = tS.x * tS.x + nS.x * nS.x;
    myy = tS.y * tS.y + nS.y * nS.y;
    mxy = 2.0f * (tS.x * tS.y + nS.x * nS.y);
    cMin = min(min(col[1][1], col[1][2]), min(col[2][1], col[2][2]));
    cMax = max(max(col[1][1], col[1][2]), max(col[2][1], col[2][2]));
}

float3 EdgeAdaptiveSample(float2 inUv, uint2 texDim, out float lo, out float hi, out float lAvg4)
{
    float3 col[4][4];
    float lum[4][4];
    float2 f;
    LoadBlock4x4(inUv, texDim, col, lum, f);
    float lLo, lHi, lAvg;
    const bool keyed = KeyBlockOnColor(col, lum, lLo, lHi, lAvg);

    float mxx, myy, mxy;
    float3 cMin, cMax;
    ComputeEdgeMetric(col, lum, f, lo, hi, lAvg4, mxx, myy, mxy, cMin, cMax);
    if (keyed)
    {
        lo = lLo;
        hi = lHi;
        lAvg4 = lAvg;
    }

    float3 acc = 0.0f;
    float wsum = 0.0f;
    [unroll]
    for (int yy = 0; yy < 4; ++yy)
    {
        const float dy = float(yy - 1) - f.y;
        const float myy_dy2 = myy * dy * dy;
        const float mxy_dy = mxy * dy;
        [unroll]
        for (int xx = 0; xx < 4; ++xx)
        {
            const float dx = float(xx - 1) - f.x;
            const float r2 = dx * (mxx * dx + mxy_dy) + myy_dy2;
            const float w = KernelWeight(r2);
            acc += col[yy][xx] * w;
            wsum += w;
        }
    }
    const float3 r = acc / max(wsum, 1e-5f);
    return clamp(r, cMin, cMax);
}

float3 EdgeAdaptiveSampleXe(float2 inUv, uint2 texDim, out float lo, out float hi, out float lAvg4)
{
    float3 col[4][4];
    float lum[4][4];
    float2 f;
    LoadBlock4x4(inUv, texDim, col, lum, f);
    float lLo, lHi, lAvg;
    const bool keyed = KeyBlockOnColor(col, lum, lLo, lHi, lAvg);

    float mxxF, myyF, mxyF;
    float3 cMin, cMax;
    ComputeEdgeMetric(col, lum, f, lo, hi, lAvg4, mxxF, myyF, mxyF, cMin, cMax);
    if (keyed)
    {
        lo = lLo;
        hi = lHi;
        lAvg4 = lAvg;
    }

    const min16float mxx = min16float(mxxF);
    const min16float myy = min16float(myyF);
    const min16float mxy = min16float(mxyF);
    const min16float fx = min16float(f.x);
    const min16float fy = min16float(f.y);

    min16float3 acc = min16float3(0.0f, 0.0f, 0.0f);
    min16float wsum = min16float(0.0f);
    [unroll]
    for (int yy = 0; yy < 4; ++yy)
    {
        const min16float dy = min16float(float(yy - 1)) - fy;
        const min16float myy_dy2 = myy * dy * dy;
        const min16float mxy_dy = mxy * dy;
        [unroll]
        for (int xx = 0; xx < 4; ++xx)
        {
            const min16float dx = min16float(float(xx - 1)) - fx;
            const min16float r2 = dx * (mxx * dx + mxy_dy) + myy_dy2;
            const min16float w = KernelWeightMin16(r2);
            acc += min16float3(col[yy][xx]) * w;
            wsum += w;
        }
    }
    const float3 r = float3(acc) / max(float(wsum), 1e-5f);
    return clamp(r, cMin, cMax);
}

groupshared uint s_ctaEdgeCount;
groupshared uint s_ctaEdgeBase;

[numthreads(16, 16, 1)]
void CS_LS2_ReconstructFlat(uint3 tid : SV_DispatchThreadID, uint gidx : SV_GroupIndex)
{
    if (gidx == 0u)
        s_ctaEdgeCount = 0u;
    GroupMemoryBarrierWithGroupSync();

    bool isEdge = false;
    uint localIdx = 0u;

    if (tid.x < OutputConsts.x && tid.y < OutputConsts.y)
    {
        const float2 outDim = float2(OutputConsts.xy);
        const float4 in1 = float4(InputConsts1);
        const float2 scale = outDim / in1.xy;
        const float2 tpix = float2(tid.xy);
        const float2 inUv = (float2(InputConsts2.xy) * scale + tpix + 0.5f) / (scale * in1.zw);

        uint2 texDim;
        InputTex.GetDimensions(texDim.x, texDim.y);
        texDim = max(texDim, uint2(1, 1));
        const float2 pc = inUv * float2(texDim) - 0.5f;
        const int2 cc = int2(floor(pc));
        const int2 mc = int2(texDim) - 1;
        const float3 c00 = InputTex.Load(int3(clamp(cc, int2(0, 0), mc), 0)).rgb;
        const float3 c10 = InputTex.Load(int3(clamp(cc + int2(1, 0), int2(0, 0), mc), 0)).rgb;
        const float3 c01 = InputTex.Load(int3(clamp(cc + int2(0, 1), int2(0, 0), mc), 0)).rgb;
        const float3 c11 = InputTex.Load(int3(clamp(cc + int2(1, 1), int2(0, 0), mc), 0)).rgb;
        const float l00 = LumaOf(c00);
        const float l10 = LumaOf(c10);
        const float l01 = LumaOf(c01);
        const float l11 = LumaOf(c11);
        const float lo = min(min(l00, l10), min(l01, l11));
        const float hi = max(max(l00, l10), max(l01, l11));

        if (hi - lo > 0.025f || IsColorEdge2x2(c00, c10, c01, c11))
        {
            isEdge = true;
            InterlockedAdd(s_ctaEdgeCount, 1u, localIdx);
        }
        else
        {
            const float3 base = InputTex.SampleLevel(LinearSampler, inUv, 0.0f).rgb;
            const float delta = EffectTex.SampleLevel(LinearSampler, (tpix + 0.5f) / outDim, 0.0f).x * DetailStrength;
            WriteReconstructOut(tid.xy, base, delta, lo, hi, 0.25f * (l00 + l10 + l01 + l11));
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (gidx == 0u && s_ctaEdgeCount > 0u)
    {
        InterlockedAdd(EdgeArgsUav[3], s_ctaEdgeCount, s_ctaEdgeBase);
        const uint newTotal = s_ctaEdgeBase + s_ctaEdgeCount;
        InterlockedMax(EdgeArgsUav[0], (newTotal + 63u) >> 6u);
        EdgeArgsUav[1] = 1u;
        EdgeArgsUav[2] = 1u;
    }
    GroupMemoryBarrierWithGroupSync();

    if (isEdge)
        EdgeCoordsUav[s_ctaEdgeBase + localIdx] = (tid.x & 0xFFFFu) | (tid.y << 16u);
}

void RunReconstructEdge(uint tidX, bool useXe)
{
    if (tidX >= EdgeArgsSrv[3])
        return;

    const uint packed = EdgeCoordsSrv[tidX];
    const uint2 xy = uint2(packed & 0xFFFFu, packed >> 16u);

    const float2 outDim = float2(OutputConsts.xy);
    const float4 in1 = float4(InputConsts1);
    const float2 scale = outDim / in1.xy;
    const float2 tpix = float2(xy);
    const float2 inUv = (float2(InputConsts2.xy) * scale + tpix + 0.5f) / (scale * in1.zw);

    uint2 texDim;
    InputTex.GetDimensions(texDim.x, texDim.y);
    texDim = max(texDim, uint2(1, 1));

    float lo, hi, lAvg4;
    const float3 base = useXe ? EdgeAdaptiveSampleXe(inUv, texDim, lo, hi, lAvg4)
                              : EdgeAdaptiveSample(inUv, texDim, lo, hi, lAvg4);
    const float delta = EffectTex.SampleLevel(LinearSampler, (tpix + 0.5f) / outDim, 0.0f).x * DetailStrength;
    WriteReconstructOut(xy, base, delta, lo, hi, lAvg4);
}

[numthreads(64, 1, 1)]
void CS_LS2_ReconstructEdge(uint3 tid : SV_DispatchThreadID)
{
    RunReconstructEdge(tid.x, false);
}

// Intel Iris Xe packed-FP16 edge reconstruction kernel for Pass B.
[numthreads(64, 1, 1)]
void CS_LS2_ReconstructEdgeXe(uint3 tid : SV_DispatchThreadID)
{
    RunReconstructEdge(tid.x, true);
}

// Single-pass fallback if edge-compaction buffers could not be allocated.
[numthreads(16, 16, 1)]
void CS_LS2_Reconstruct(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x >= OutputConsts.x || tid.y >= OutputConsts.y)
        return;

    const float2 outDim = float2(OutputConsts.xy);
    const float4 in1 = float4(InputConsts1);
    const float2 scale = outDim / in1.xy;
    const float2 tpix = float2(tid.xy);
    const float2 inUv = (float2(InputConsts2.xy) * scale + tpix + 0.5f) / (scale * in1.zw);

    uint2 texDim;
    InputTex.GetDimensions(texDim.x, texDim.y);
    texDim = max(texDim, uint2(1, 1));

    const float2 pc = inUv * float2(texDim) - 0.5f;
    const int2 cc = int2(floor(pc));
    const int2 mc = int2(texDim) - 1;
    const float3 c00 = InputTex.Load(int3(clamp(cc, int2(0, 0), mc), 0)).rgb;
    const float3 c10 = InputTex.Load(int3(clamp(cc + int2(1, 0), int2(0, 0), mc), 0)).rgb;
    const float3 c01 = InputTex.Load(int3(clamp(cc + int2(0, 1), int2(0, 0), mc), 0)).rgb;
    const float3 c11 = InputTex.Load(int3(clamp(cc + int2(1, 1), int2(0, 0), mc), 0)).rgb;
    const float l00 = LumaOf(c00);
    const float l10 = LumaOf(c10);
    const float l01 = LumaOf(c01);
    const float l11 = LumaOf(c11);
    float lo = min(min(l00, l10), min(l01, l11));
    float hi = max(max(l00, l10), max(l01, l11));
    float lAvg4 = 0.25f * (l00 + l10 + l01 + l11);

    float3 base;
    [branch]
    if (hi - lo > 0.025f || IsColorEdge2x2(c00, c10, c01, c11))
        base = EdgeAdaptiveSample(inUv, texDim, lo, hi, lAvg4);
    else
        base = InputTex.SampleLevel(LinearSampler, inUv, 0.0f).rgb;

    const float delta = EffectTex.SampleLevel(LinearSampler, (tpix + 0.5f) / outDim, 0.0f).x * DetailStrength;
    WriteReconstructOut(tid.xy, base, delta, lo, hi, lAvg4);
}
