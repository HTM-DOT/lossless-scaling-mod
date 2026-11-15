// LSFG 4 Frame Synthesis (Shader Model 5.0) for Lossless Scaling 3.2.2.0
//
// Drop-in replacement for LSFG 3.1 Shader 256 (RT_RCDATA 256, SHA-256 3af0031e...).
// The binding contract below was recovered by D3DDisassemble of the shipped DXBC and
// cross-checked with REA/Ghidra on LSFG3::InterpolateFrame (0x180021940):
//
//   t0 = frame at phase 0 (weighted by 1 - Timestamp)
//   t1 = frame at phase 1 (weighted by Timestamp)
//   t2 = candidate flow A : .xy -> displacement toward t0, .zw -> toward t1 (half scale)
//   t3 = candidate flow B : same layout as t2
//   t4 = 4 confidence logits (x: A->t0, y: A->t1, z: B->t0, w: B->t1)
//   s0 = colour sampler, s1 = flow sampler, u0 = output, b0 = LSFG3 cb
//
// V1 mis-read this contract (t3 as "previous-frame flow", t4 as a UI mask, t0/t1 swapped).
// That produced the "teleporting" artefacts: the quadratic term was the difference of two
// unrelated candidate flows, and wherever logit A exceeded ~0.75 the unwarped previous frame
// was pasted in. This version reproduces Shader 256 exactly (ConsistencyWeight = 0 is
// numerically equivalent) and only adds safe, local robustness terms:
//
//   1. Bidirectional consistency: for each candidate flow, the two endpoint samples (t0 via
//      .xy and t1 via .zw) must agree. Disagreement means the flow is wrong for that pixel,
//      so both of its logits are penalised and the softmax shifts to the other candidate.
//   2. Scene-cut / camera-teleport guard (CS_LSFG4_SceneCut): when the two real frames are
//      globally unrelated, interpolation can only produce garbage, so the nearest real frame
//      is shown instead.
//   3. Optional occlusion fallback (off by default): where BOTH candidates are inconsistent,
//      blend toward the nearest real frame instead of a smeared warp.

cbuffer cb : register(b0)
{
    uint2 InputOffset;
    uint  FirstIter;
    uint  FirstIterS;
    uint  AdvancedColorKind;
    uint  HdrSupport;
    float ResolutionInvScale;
    float Timestamp;
    float UiThreshold;
    float3 _Pad;
};

cbuffer LSFG4ParamsCB : register(b1)
{
    float ConsistencyWeight;
    float SceneCutThreshold;
    float OcclusionFallback;
    float LogitSmoothing;     // 0..1: average confidence with 4 neighbours (stable candidate choice)
    float FlowSmoothing;      // 0..1: bilateral smoothing of flow vectors (noisy fast motion)
    float3 _Pad5;
};

SamplerState Sampler  : register(s0);
SamplerState Sampler1 : register(s1);

Texture2D<float4> Frame0Tex : register(t0);
Texture2D<float4> Frame1Tex : register(t1);
Texture2D<float4> FlowATex  : register(t2);
Texture2D<float4> FlowBTex  : register(t3);
Texture2D<float4> LogitsTex : register(t4);
Buffer<float>     SceneCutBuf : register(t5);   // [0] = 1.0 when a scene cut was detected

RWTexture2D<float4> OutputTex : register(u0);

static const float kLog2E = 1.442695f;

float PerceptualLuma(float3 rgb)
{
    // HDR scRGB values are compressed so the consistency metric stays in a ~0..1 range.
    float3 c = (HdrSupport != 0u) ? rgb / (1.0f + rgb) : rgb;
    return dot(c, float3(0.299f, 0.587f, 0.114f));
}

// Edge-preserving flow smoothing: neighbours (4 px away, 8 taps; tuned on the racing test) are averaged only where their
// vector is close to the centre one, so per-pixel noise in fast motion is removed while motion
// boundaries (car vs road, HUD vs world) keep their sharp transition.
float4 BilateralFlow(Texture2D<float4> tex, float2 uv, float4 center, float2 dim)
{
    const float2 o = 4.0f / dim;
    const float2 offs[8] = {float2(1, 0), float2(-1, 0), float2(0, 1), float2(0, -1),
                            float2(0.7f, 0.7f), float2(-0.7f, 0.7f), float2(0.7f, -0.7f), float2(-0.7f, -0.7f)};
    float4 acc = center;
    float wsum = 1.0f;
    const float scale = 1.0f / (1.0f + 0.25f * length(center.xy)); // tolerance grows with speed
    [unroll]
    for (int i = 0; i < 8; ++i)
    {
        const float4 f = tex.SampleLevel(Sampler1, uv + offs[i] * o, 0.0f) * ResolutionInvScale;
        const float4 d = f - center;
        const float w = exp(-dot(d, d) * scale * scale * 0.5f);
        acc += f * w;
        wsum += w;
    }
    return lerp(center, acc / wsum, saturate(FlowSmoothing));
}

// Low-passed luma around an endpoint: two bilinear taps half a pixel away on a diagonal.
float PatchLuma(Texture2D<float4> tex, float2 uv, float2 h)
{
    return 0.5f * (PerceptualLuma(tex.SampleLevel(Sampler, uv + h, 0.0f).rgb) +
                   PerceptualLuma(tex.SampleLevel(Sampler, uv - h, 0.0f).rgb));
}

[numthreads(16, 16, 1)]
void CS_LSFG4_Synthesis(uint3 tid : SV_DispatchThreadID)
{
    uint2 dim0;
    Frame0Tex.GetDimensions(dim0.x, dim0.y);
    const float2 dim = float2(dim0);
    const float ts = Timestamp;
    const float its = 1.0f - ts;

    const float2 pix = float2(tid.xy) + 0.5f;
    const float2 uv = pix / dim;

    // --- Exact Shader 256 sampling -----------------------------------------------------
    float4 fA = FlowATex.SampleLevel(Sampler1, uv, 0.0f) * ResolutionInvScale;
    float4 fB = FlowBTex.SampleLevel(Sampler1, uv, 0.0f) * ResolutionInvScale;
    if (FlowSmoothing > 0.0f)
    {
        fA = BilateralFlow(FlowATex, uv, fA, dim);
        fB = BilateralFlow(FlowBTex, uv, fB, dim);
    }

    const float2 uvA0 = (pix + fA.xy * (2.0f * ts)) / dim;   // candidate A into frame 0
    const float2 uvB0 = (pix + fB.xy * (2.0f * ts)) / dim;   // candidate B into frame 0
    const float2 uvA1 = (pix + fA.zw * (2.0f * its)) / dim;  // candidate A into frame 1
    const float2 uvB1 = (pix + fB.zw * (2.0f * its)) / dim;  // candidate B into frame 1

    float4 logits;
    logits.x = LogitsTex.SampleLevel(Sampler, uvA0, 0.0f).x;
    logits.z = LogitsTex.SampleLevel(Sampler, uvB0, 0.0f).z;
    logits.y = LogitsTex.SampleLevel(Sampler, uvA1, 0.0f).y;
    logits.w = LogitsTex.SampleLevel(Sampler, uvB1, 0.0f).w;
    if (LogitSmoothing > 0.0f)
    {
        // Noisy flow at high speed makes the per-pixel candidate choice flip between neighbours
        // (speckles / torn patches). Blending each logit with its 4 neighbours (1.5 px away, at
        // the same warped positions) keeps the choice spatially coherent.
        const float2 o = 1.5f / dim;
        float4 nb;
        nb.x = LogitsTex.SampleLevel(Sampler, uvA0 + float2(o.x, 0), 0.0f).x + LogitsTex.SampleLevel(Sampler, uvA0 - float2(o.x, 0), 0.0f).x +
               LogitsTex.SampleLevel(Sampler, uvA0 + float2(0, o.y), 0.0f).x + LogitsTex.SampleLevel(Sampler, uvA0 - float2(0, o.y), 0.0f).x;
        nb.y = LogitsTex.SampleLevel(Sampler, uvA1 + float2(o.x, 0), 0.0f).y + LogitsTex.SampleLevel(Sampler, uvA1 - float2(o.x, 0), 0.0f).y +
               LogitsTex.SampleLevel(Sampler, uvA1 + float2(0, o.y), 0.0f).y + LogitsTex.SampleLevel(Sampler, uvA1 - float2(0, o.y), 0.0f).y;
        nb.z = LogitsTex.SampleLevel(Sampler, uvB0 + float2(o.x, 0), 0.0f).z + LogitsTex.SampleLevel(Sampler, uvB0 - float2(o.x, 0), 0.0f).z +
               LogitsTex.SampleLevel(Sampler, uvB0 + float2(0, o.y), 0.0f).z + LogitsTex.SampleLevel(Sampler, uvB0 - float2(0, o.y), 0.0f).z;
        nb.w = LogitsTex.SampleLevel(Sampler, uvB1 + float2(o.x, 0), 0.0f).w + LogitsTex.SampleLevel(Sampler, uvB1 - float2(o.x, 0), 0.0f).w +
               LogitsTex.SampleLevel(Sampler, uvB1 + float2(0, o.y), 0.0f).w + LogitsTex.SampleLevel(Sampler, uvB1 - float2(0, o.y), 0.0f).w;
        logits = lerp(logits, 0.5f * logits + 0.125f * nb, saturate(LogitSmoothing));
    }

    const float4 cA0 = Frame0Tex.SampleLevel(Sampler, uvA0, 0.0f);
    const float4 cB0 = Frame0Tex.SampleLevel(Sampler, uvB0, 0.0f);
    const float4 cA1 = Frame1Tex.SampleLevel(Sampler, uvA1, 0.0f);
    const float4 cB1 = Frame1Tex.SampleLevel(Sampler, uvB1, 0.0f);

    // --- LSFG 4: bidirectional endpoint consistency (area-based) --------------------------
    // Each endpoint is summarised by a low-passed patch (centre + two bilinear taps half a pixel
    // away on a diagonal, i.e. a ~4x4 texel footprint) instead of a single sample, and the
    // mismatch is normalised by local contrast. Single-sample comparisons are noisy on fine
    // texture and made the candidate choice flicker pixel-to-pixel (small shimmering artefacts).
    float errA = 0.0f, errB = 0.0f;
    if (ConsistencyWeight > 0.0f)
    {
        const float2 h = 0.5f / dim;
        const float pA0 = (PerceptualLuma(cA0.rgb) + PatchLuma(Frame0Tex, uvA0, h)) * 0.5f;
        const float pA1 = (PerceptualLuma(cA1.rgb) + PatchLuma(Frame1Tex, uvA1, h)) * 0.5f;
        const float pB0 = (PerceptualLuma(cB0.rgb) + PatchLuma(Frame0Tex, uvB0, h)) * 0.5f;
        const float pB1 = (PerceptualLuma(cB1.rgb) + PatchLuma(Frame1Tex, uvB1, h)) * 0.5f;
        errA = abs(pA0 - pA1);
        errB = abs(pB0 - pB1);
        // Relative test: only the EXCESS error over the better candidate is penalised, scaled by
        // that best error, so textured areas (where both endpoints differ a little) stay neutral
        // while a candidate whose endpoints clearly disagree loses to the consistent one.
        const float best = min(errA, errB);
        const float norm = 1.0f / (0.03f + best);
        const float2 excess = float2(errA - best, errB - best) * norm * (2.0f * ConsistencyWeight);
        logits -= min(float4(excess.x, excess.x, excess.y, excess.y), 6.0f);
        // Keep exp2 well-conditioned after the shift (softmax is shift-invariant).
        logits -= max(max(logits.x, logits.y), max(logits.z, logits.w));
    }

    // --- Exact Shader 256 softmax blend ----------------------------------------------------
    float4 w = exp2(logits * kLog2E);
    w /= (w.x + w.y + w.z + w.w);

    float4 num = cA1 * ts * w.y;
    num += cA0 * its * w.x;
    num += cB0 * its * w.z;
    num += cB1 * ts * w.w;
    float den = w.y * ts;
    den += its * w.x;
    den += its * w.z;
    den += ts * w.w;
    float4 result = num / (den + 0.0f);

    // --- LSFG 4: failure fallbacks ---------------------------------------------------------
    const bool nearFrame0 = ts < 0.5f;
    if (OcclusionFallback > 0.0f)
    {
        const float bothBad = (ConsistencyWeight > 0.0f) ? smoothstep(0.12f, 0.30f, min(errA, errB)) : 0.0f;
        if (bothBad > 0.0f)
        {
            const float4 nearest = nearFrame0 ? Frame0Tex.SampleLevel(Sampler, uv, 0.0f)
                                              : Frame1Tex.SampleLevel(Sampler, uv, 0.0f);
            result = lerp(result, nearest, bothBad * saturate(OcclusionFallback));
        }
    }

    if (SceneCutThreshold > 0.0f && SceneCutBuf[0] > 0.5f)
    {
        result = nearFrame0 ? Frame0Tex.SampleLevel(Sampler, uv, 0.0f)
                            : Frame1Tex.SampleLevel(Sampler, uv, 0.0f);
    }

    OutputTex[tid.xy] = result;
}

// -----------------------------------------------------------------------------
// Scene-cut / teleport detector (one 16x16 thread group, Loads only, no sampler state).
// Each thread averages 16 point loads of its 1/16 x 1/16 cell; cells are then merged into
// 16 COARSE blocks (a 4x4 grid of the frame). Coarse blocks are what makes it robust: a camera
// pan over fine texture changes small-cell means a lot (a false cut = a visible hitch), but
// leaves quarter-frame colour statistics almost unchanged; a real cut, respawn or menu switch
// changes nearly all of them, together with the global luma mean / spread.
// -----------------------------------------------------------------------------
RWBuffer<float> OutSceneCut : register(u0);

groupshared float3 s_cell0[256];
groupshared float3 s_cell1[256];
groupshared float s_blockDiff[16];

float3 CellMean(Texture2D<float4> tex, uint2 cell, uint2 dim)
{
    float3 acc = 0.0f;
    [unroll]
    for (uint y = 0; y < 4; ++y)
    {
        [unroll]
        for (uint x = 0; x < 4; ++x)
        {
            float2 f = (float2(cell) + (float2(x, y) + 0.5f) / 4.0f) / 16.0f;
            uint2 p = min(uint2(f * float2(dim)), dim - 1u);
            acc += tex.Load(int3(p, 0)).rgb;
        }
    }
    acc *= (1.0f / 16.0f);
    return (HdrSupport != 0u) ? acc / (1.0f + acc) : acc;
}

float ColorDistance(float3 a, float3 b)
{
    const float3 d = a - b;
    const float dy = dot(d, float3(0.299f, 0.587f, 0.114f));
    const float dc = length(float2(d.r - d.g, d.b - d.g)) * 0.5f;
    return abs(dy) + dc;
}

[numthreads(16, 16, 1)]
void CS_LSFG4_SceneCut(uint3 gtid : SV_GroupThreadID, uint gidx : SV_GroupIndex)
{
    uint2 dim;
    Frame0Tex.GetDimensions(dim.x, dim.y);
    dim = max(dim, uint2(1, 1));

    s_cell0[gidx] = CellMean(Frame0Tex, gtid.xy, dim);
    s_cell1[gidx] = CellMean(Frame1Tex, gtid.xy, dim);
    GroupMemoryBarrierWithGroupSync();

    if (gidx < 16)
    {
        const uint bx = gidx & 3u, by = gidx >> 2;
        float3 m0 = 0.0f, m1 = 0.0f;
        [unroll]
        for (uint j = 0; j < 4; ++j)
        {
            [unroll]
            for (uint i = 0; i < 4; ++i)
            {
                const uint c = (by * 4u + j) * 16u + (bx * 4u + i);
                m0 += s_cell0[c];
                m1 += s_cell1[c];
            }
        }
        s_blockDiff[gidx] = ColorDistance(m0 / 16.0f, m1 / 16.0f);
    }
    GroupMemoryBarrierWithGroupSync();

    if (gidx == 0)
    {
        float meanDiff = 0.0f;
        float changed = 0.0f;
        [unroll]
        for (uint b = 0; b < 16; ++b)
        {
            meanDiff += s_blockDiff[b];
            changed += (s_blockDiff[b] > 0.5f * SceneCutThreshold) ? 1.0f : 0.0f;
        }
        meanDiff /= 16.0f;

        // Global luma mean / spread over all 256 cells.
        float mu0 = 0.0f, mu1 = 0.0f, sq0 = 0.0f, sq1 = 0.0f;
        for (uint k = 0; k < 256; ++k)
        {
            const float y0 = dot(s_cell0[k], float3(0.299f, 0.587f, 0.114f));
            const float y1 = dot(s_cell1[k], float3(0.299f, 0.587f, 0.114f));
            mu0 += y0; mu1 += y1; sq0 += y0 * y0; sq1 += y1 * y1;
        }
        mu0 /= 256.0f; mu1 /= 256.0f;
        const float sd0 = sqrt(max(sq0 / 256.0f - mu0 * mu0, 0.0f));
        const float sd1 = sqrt(max(sq1 / 256.0f - mu1 * mu1, 0.0f));
        const float globalDiff = abs(mu0 - mu1) + abs(sd0 - sd1);

        const bool cut = (SceneCutThreshold > 0.0f) && (meanDiff > SceneCutThreshold) && (changed >= 12.0f) &&
                         (globalDiff > 0.5f * SceneCutThreshold);
        OutSceneCut[0] = cut ? 1.0f : 0.0f;
    }
}
