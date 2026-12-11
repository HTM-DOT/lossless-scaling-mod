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

// X4714 (temp registers x threads over the recommended budget) is a performance advisory, not a
// bug; with D3DCOMPILE_WARNINGS_ARE_ERRORS it would make the whole file fail to compile.
#pragma warning(disable : 4714)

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
    float PreSmoothed;        // 1.0 when CS_LSFG4_SmoothFlow already filtered t2/t3 at flow res
    float HudGuard;           // >0: show pixels whose cross neighbourhood is unchanged unwarped, whatever the flow
    float OcclusionStart;     // endpoint error where OcclusionFallback starts (full effect at +0.18)
    float GhostFree;          // 0..1: one source per pixel instead of a mix of both frames (no double images)
    float EdgeSnap;           // 0..1: at motion edges take one neighbouring flow vector whole instead of an interpolated mix
    float _GfPad1;
    float _GfPad2;
};

SamplerState Sampler  : register(s0);
SamplerState Sampler1 : register(s1);

Texture2D<float4> Frame0Tex : register(t0);
Texture2D<float4> Frame1Tex : register(t1);
Texture2D<float4> FlowATex  : register(t2);
Texture2D<float4> FlowBTex  : register(t3);
Texture2D<float4> LogitsTex : register(t4);
Buffer<float>     SceneCutBuf : register(t5);   // [0] = 1.0 when a scene cut was detected
Texture2D<float>  Luma0Half : register(t6);     // Half-res luma (from Shader 255 u1) for Frame0
Texture2D<float>  Luma1Half : register(t7);     // Half-res luma (from Shader 255 u1) for Frame1

RWTexture2D<float4> OutputTex : register(u0);
RWTexture2D<float4> OutSmoothFlowB : register(u1);
RWTexture2D<float>  PyrOut0 : register(u0);
RWTexture2D<float>  PyrOut1 : register(u1);
RWTexture2D<float>  PyrOut2 : register(u2);
RWTexture2D<float>  PyrOut3 : register(u3);
RWTexture2D<float>  PyrOut4 : register(u4);
RWTexture2D<float>  PyrOut5 : register(u5);
RWTexture2D<float>  PyrOut6 : register(u6);

static const float kLog2E = 1.442695f;
static const float2 kFlowOffs[8] = {
    float2(1, 0), float2(-1, 0), float2(0, 1), float2(0, -1),
    float2(0.7f, 0.7f), float2(-0.7f, 0.7f), float2(0.7f, -0.7f), float2(-0.7f, -0.7f)
};

float PerceptualLuma(float3 rgb)
{
    // HDR scRGB values are compressed so the consistency metric stays in a ~0..1 range.
    float3 c = (HdrSupport != 0u) ? rgb / (1.0f + rgb) : rgb;
    return dot(c, float3(0.299f, 0.587f, 0.114f));
}

// 1 when a warp source lies inside the frame. On fast camera turns the frame that does not yet (or
// no longer) shows the content entering at the screen edge has its source outside: the clamp sampler
// would repeat the border pixel into streaks, so robust mode drops that sample.
float InFrame(float2 uv)
{
    return (all(uv >= 0.0f) && all(uv <= 1.0f)) ? 1.0f : 0.0f;
}

// Edge-preserving flow smoothing at flow resolution (avoids running 16 extra taps + exp per
// output pixel in CS_LSFG4_Synthesis when flows are half-resolution).
float4 BilateralFlowAtFlowRes(Texture2D<float4> tex, uint2 tid, float2 uv, float2 o)
{
    const float4 rawC = tex.Load(int3(tid, 0));
    const float4 c = rawC * ResolutionInvScale;
    const float invScale = 1.0f / (0.75f + 0.16f * length(c.xy));
    const float k = -0.5f * kLog2E * ResolutionInvScale * ResolutionInvScale * invScale * invScale;
    float4 acc = rawC;
    float wsum = 1.0f;
    [unroll]
    for (int i = 0; i < 8; ++i)
    {
        const float4 fRaw = tex.SampleLevel(Sampler1, uv + kFlowOffs[i] * o, 0.0f);
        const float4 d = fRaw - rawC;
        const float w = exp2(dot(d, d) * k);
        acc += fRaw * w;
        wsum += w;
    }
    return lerp(rawC, acc / wsum, saturate(FlowSmoothing));
}

[numthreads(16, 16, 1)]
void CS_LSFG4_SmoothFlow(uint3 tid : SV_DispatchThreadID)
{
    uint2 flowDim;
    OutputTex.GetDimensions(flowDim.x, flowDim.y);
    if (tid.x >= flowDim.x || tid.y >= flowDim.y)
        return;

    uint2 frameDim;
    Frame0Tex.GetDimensions(frameDim.x, frameDim.y);
    const float2 o = 4.0f / max(float2(frameDim), float2(1.0f, 1.0f));
    const float2 uv = (float2(tid.xy) + 0.5f) / float2(flowDim);

    OutputTex[tid.xy] = BilateralFlowAtFlowRes(FlowATex, tid.xy, uv, o);
    OutSmoothFlowB[tid.xy] = BilateralFlowAtFlowRes(FlowBTex, tid.xy, uv, o);
}

// Inline fallback when CS_LSFG4_SmoothFlow could not run (e.g. non-Texture2D binding in a test).
float4 BilateralFlow(Texture2D<float4> tex, float2 uv, float4 center, float2 dim)
{
    const float2 o = 4.0f / dim;
    const float2 offs[8] = {float2(1, 0), float2(-1, 0), float2(0, 1), float2(0, -1),
                            float2(0.7f, 0.7f), float2(-0.7f, 0.7f), float2(0.7f, -0.7f), float2(-0.7f, -0.7f)};
    float4 acc = center;
    float wsum = 1.0f;
    const float invScale = 1.0f / (0.75f + 0.16f * length(center.xy)); // tolerance grows with speed
    const float k = -0.5f * invScale * invScale * kLog2E;
    [unroll]
    for (int i = 0; i < 8; ++i)
    {
        const float4 f = tex.SampleLevel(Sampler1, uv + offs[i] * o, 0.0f) * ResolutionInvScale;
        const float4 d = f - center;
        const float w = exp2(dot(d, d) * k);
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

// [LSFG4] HudGuard. Static overlay text over a moving scene (HUD, subtitles, counters) gets the
// background's candidate flows (the flow is computed at low resolution), so it is warped and shimmers.
// The static lock below normally needs near-zero flow; with HudGuard it also accepts any flow when the
// pixel AND its 4 neighbours (1 px away) are unchanged between the two real frames. A moving flat area
// passes too, but there the unwarped and warped colours are equal. Known miss: a small object that
// crosses an unchanged background between the two real frames is not drawn at its middle position.
float MaxRgbDiffAt(float2 uv)
{
    const float3 d = abs(Frame0Tex.SampleLevel(Sampler, uv, 0.0f).rgb - Frame1Tex.SampleLevel(Sampler, uv, 0.0f).rgb);
    return max(d.r, max(d.g, d.b));
}

bool StaticLockAllowed(float2 uv, float2 dim, float flowSq)
{
    if (flowSq < 0.2025f)
        return true;
    if (HudGuard <= 0.0f)
        return false;
    const float2 ox = float2(1.0f / dim.x, 0.0f);
    const float2 oy = float2(0.0f, 1.0f / dim.y);
    const float m = max(max(MaxRgbDiffAt(uv + ox), MaxRgbDiffAt(uv - ox)),
                        max(MaxRgbDiffAt(uv + oy), MaxRgbDiffAt(uv - oy)));
    return m < 0.015f;
}

// [LSFG4] EdgeSnap. The flow is computed at a lower resolution and read with bilinear filtering,
// so in the 1..2 px band around a moving high-contrast edge the vector is an average of the
// object's motion and the background's, right for neither: that band is the halo. Where the four
// flow texels around a pixel clearly disagree, try each of them whole and keep the one whose two
// endpoints match best, so every pixel follows either the object or the background.
// Cost: 4 loads per pixel; the 10 extra taps run only on real motion edges (a gap of more than
// 1 px and more than a quarter of the motion), not on every pixel of a panning camera.
float EndpointErr(float2 pix, float4 f, float2 dim, float ts, float its)
{
    const float2 u0 = (pix + f.xy * (2.0f * ts)) / dim;
    const float2 u1 = (pix + f.zw * (2.0f * its)) / dim;
    return abs(PerceptualLuma(Frame0Tex.SampleLevel(Sampler, u0, 0.0f).rgb) - PerceptualLuma(Frame1Tex.SampleLevel(Sampler, u1, 0.0f).rgb));
}

float4 SnapFlowAtEdge(Texture2D<float4> tex, float4 f, float2 pix, float2 uv, float2 dim, float ts, float its)
{
    uint2 fdim;
    tex.GetDimensions(fdim.x, fdim.y);
    const int2 mx = int2(fdim) - 1;
    const int2 b = clamp(int2(floor(uv * float2(fdim) - 0.5f)), int2(0, 0), mx);
    // Spread from a running min/max (2 registers instead of keeping all four vectors live:
    // CS_LSFG4_Synthesis is already close to the temp-register budget of a 256-thread group).
    float4 lo = 1e30f, hi = -1e30f;
    float mag = 0.0f;
    [unroll]
    for (int i = 0; i < 4; ++i)
    {
        const float4 c = tex.Load(int3(min(b + int2(i & 1, i >> 1), mx), 0)) * ResolutionInvScale;
        lo = min(lo, c);
        hi = max(hi, c);
        mag = max(mag, dot(c, c));
    }
    const float4 range = hi - lo;
    [branch]
    if (dot(range, range) < max(1.0f, 0.0625f * mag)) return f; // no motion edge here: keep the cheap path
    float best = EndpointErr(pix, f, dim, ts, its);
    float4 bestF = f;
    [unroll]
    for (int j = 0; j < 4; ++j)
    {
        const float4 c = tex.Load(int3(min(b + int2(j & 1, j >> 1), mx), 0)) * ResolutionInvScale;
        const float e = EndpointErr(pix, c, dim, ts, its);
        if (e + 0.01f < best) { best = e; bestF = c; } // clear wins only, so the choice does not flicker
    }
    return lerp(f, bestF, saturate(EdgeSnap));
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
    if (FlowSmoothing > 0.0f && PreSmoothed < 0.5f)
    {
        fA = BilateralFlow(FlowATex, uv, fA, dim);
        fB = BilateralFlow(FlowBTex, uv, fB, dim);
    }
    [branch]
    if (EdgeSnap > 0.0f)
    {
        fA = SnapFlowAtEdge(FlowATex, fA, pix, uv, dim, ts, its);
        fB = SnapFlowAtEdge(FlowBTex, fB, pix, uv, dim, ts, its);
    }

    const float flowSq = max(max(dot(fA.xy, fA.xy), dot(fA.zw, fA.zw)),
                             max(dot(fB.xy, fB.xy), dot(fB.zw, fB.zw)));
    bool staticLocked = false;
    [branch]
    if (ConsistencyWeight > 0.0f && (flowSq < 0.2025f || HudGuard > 0.0f))
    {
        const float4 u0 = Frame0Tex.SampleLevel(Sampler, uv, 0.0f);
        const float4 u1 = Frame1Tex.SampleLevel(Sampler, uv, 0.0f);
        const float3 du = abs(u0.rgb - u1.rgb);
        [branch]
        if (max(du.r, max(du.g, du.b)) < 0.015f)
        {
            // Nested: HLSL does not short-circuit &&, the neighbour fetches must stay conditional.
            [branch]
            if (StaticLockAllowed(uv, dim, flowSq))
            {
                OutputTex[tid.xy] = lerp(u0, u1, ts);
                staticLocked = true;
            }
        }
    }

    if (!staticLocked)
    {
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
    [branch]
    if (ConsistencyWeight > 0.0f && (OcclusionFallback > 0.0f || GhostFree > 0.0f || dot(fA - fB, fA - fB) > 1e-4f))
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
        const float bidirA = 1.0f / (1.0f + abs(logits.x - logits.y) * 0.75f);
        const float bidirB = 1.0f / (1.0f + abs(logits.z - logits.w) * 0.75f);
        const float2 pen = min(excess * float2(bidirA, bidirB), 6.0f);
        logits -= float4(pen.x, pen.x, pen.y, pen.y);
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
    if (GhostFree > 0.0f)
    {
        // A ghost is two copies of an object mixed into one pixel. Keep only the winning
        // candidate, and where its two endpoints disagree keep only the nearer one: a pixel
        // that comes from a single place in a single frame cannot show a double image.
        const bool pickA = (w.x + w.y) >= (w.z + w.w);
        const float4 e0 = pickA ? cA0 : cB0;
        const float4 e1 = pickA ? cA1 : cB1;
        const float disagree = (ConsistencyWeight > 0.0f) ? smoothstep(0.03f, 0.10f, pickA ? errA : errB) : 1.0f;
        const float4 oneSrc = lerp(lerp(e0, e1, ts), nearFrame0 ? e0 : e1, disagree);
        result = lerp(result, oneSrc, saturate(GhostFree));
    }
    if (OcclusionFallback > 0.0f)
    {
        const float bothBad = (ConsistencyWeight > 0.0f) ? smoothstep(OcclusionStart, OcclusionStart + 0.18f, min(errA, errB)) : 0.0f;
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
}

// Lightweight synthesis core shared by CS_LSFG4_SynthesisFast and CS_LSFG4_SynthesisFastHalf.
// Flow smoothing is already pre-smoothed at flow res and LogitSmoothing / OcclusionFallback are off.
// Fallback when every warp source of a pixel is off-screen: the nearest real frame.
float4 NearestFrame(float2 uv, float ts)
{
    return (ts < 0.5f) ? Frame0Tex.SampleLevel(Sampler, uv, 0.0f) : Frame1Tex.SampleLevel(Sampler, uv, 0.0f);
}

float4 RunSynthesisFast(uint2 tid_xy, bool use_half_luma)
{
    uint2 dim0;
    Frame0Tex.GetDimensions(dim0.x, dim0.y);
    const float2 dim = float2(dim0);
    const float ts = Timestamp;
    const float its = 1.0f - ts;

    const float2 pix = float2(tid_xy) + 0.5f;
    const float2 uv = pix / dim;
    float4 outColor = 0.0f;

    [branch]
    if (SceneCutThreshold > 0.0f && SceneCutBuf[0] > 0.5f)
    {
        outColor = (ts < 0.5f) ? Frame0Tex.SampleLevel(Sampler, uv, 0.0f)
                               : Frame1Tex.SampleLevel(Sampler, uv, 0.0f);
    }
    else
    {
        const float4 fA = FlowATex.SampleLevel(Sampler1, uv, 0.0f) * ResolutionInvScale;
        const float4 fB = FlowBTex.SampleLevel(Sampler1, uv, 0.0f) * ResolutionInvScale;
        const float flowSq = max(max(dot(fA.xy, fA.xy), dot(fA.zw, fA.zw)),
                                 max(dot(fB.xy, fB.xy), dot(fB.zw, fB.zw)));

        bool staticLocked = false;
        [branch]
        if (ConsistencyWeight > 0.0f && (flowSq < 0.2025f || HudGuard > 0.0f))
        {
            const float4 u0 = Frame0Tex.SampleLevel(Sampler, uv, 0.0f);
            const float4 u1 = Frame1Tex.SampleLevel(Sampler, uv, 0.0f);
            const float3 du = abs(u0.rgb - u1.rgb);
            [branch]
            if (max(du.r, max(du.g, du.b)) < 0.015f)
            {
                [branch]
                if (StaticLockAllowed(uv, dim, flowSq))
                {
                    outColor = lerp(u0, u1, ts);
                    staticLocked = true;
                }
            }
        }

        [branch]
        if (!staticLocked)
        {
        const float2 uvA0 = (pix + fA.xy * (2.0f * ts)) / dim;
        const float2 uvA1 = (pix + fA.zw * (2.0f * its)) / dim;
        // Robust mode only: ConsistencyWeight = 0 must stay bit-identical to Shader 256.
        const bool edgeAware = ConsistencyWeight > 0.0f;
        const float vA0 = edgeAware ? InFrame(uvA0) : 1.0f;
        const float vA1 = edgeAware ? InFrame(uvA1) : 1.0f;

        // When both candidate flows agree, candidate B samples identical coordinates and consistency
        // excess is zero: 4 texture fetches reproduce the 14-fetch path identically.
        const float4 df = fA - fB;
        [branch]
        if (dot(df, df) <= 1e-4f)
        {
            const float4 l0 = LogitsTex.SampleLevel(Sampler, uvA0, 0.0f);
            const float4 l1 = LogitsTex.SampleLevel(Sampler, uvA1, 0.0f);
            const float4 c0 = Frame0Tex.SampleLevel(Sampler, uvA0, 0.0f);
            const float4 c1 = Frame1Tex.SampleLevel(Sampler, uvA1, 0.0f);
            float4 lg = float4(l0.x, l1.y, l0.z, l1.w);
            lg -= max(max(lg.x, lg.y), max(lg.z, lg.w));
            const float4 w = exp2(lg * kLog2E);
            const float w0 = (w.x + w.z) * its * vA0;
            const float w1 = (w.y + w.w) * ts * vA1;
            outColor = (w0 + w1 > 0.0f) ? (c0 * w0 + c1 * w1) / (w0 + w1) : NearestFrame(uv, ts);

            [branch]
            if (ConsistencyWeight > 0.0f && flowSq < 2.25f)
            {
                const float3 dc = abs(c0.rgb - c1.rgb);
                if (max(dc.r, max(dc.g, dc.b)) > 0.08f)
                {
                    const float4 u0 = Frame0Tex.SampleLevel(Sampler, uv, 0.0f);
                    const float4 u1 = Frame1Tex.SampleLevel(Sampler, uv, 0.0f);
                    const float3 du = abs(u0.rgb - u1.rgb);
                    if (max(du.r, max(du.g, du.b)) < 0.015f)
                    {
                        outColor = lerp(u0, u1, ts);
                    }
                }
            }
        }
        else
        {
            const float2 uvB0 = (pix + fB.xy * (2.0f * ts)) / dim;
            const float2 uvB1 = (pix + fB.zw * (2.0f * its)) / dim;
            const float vB0 = edgeAware ? InFrame(uvB0) : 1.0f;
            const float vB1 = edgeAware ? InFrame(uvB1) : 1.0f;
            const float4 valid = float4(vA0, vA1, vB0, vB1);
            // A candidate with an off-screen endpoint has no meaningful endpoint disagreement.
            const float2 bothValid = float2(vA0 * vA1, vB0 * vB1);

            float4 logits;
            logits.x = LogitsTex.SampleLevel(Sampler, uvA0, 0.0f).x;
            logits.z = LogitsTex.SampleLevel(Sampler, uvB0, 0.0f).z;
            logits.y = LogitsTex.SampleLevel(Sampler, uvA1, 0.0f).y;
            logits.w = LogitsTex.SampleLevel(Sampler, uvB1, 0.0f).w;

            [branch]
            if (use_half_luma && HdrSupport == 0u && AdvancedColorKind == 0u && ConsistencyWeight > 0.0f)
            {
                // Fetch 1-byte half-res lumas first so defeated candidates avoid RGBA16F frame reads.
                uint2 lumaDim;
                Luma0Half.GetDimensions(lumaDim.x, lumaDim.y);
                const float2 lumaUvScale = dim / max(2.0f * ResolutionInvScale * float2(lumaDim), float2(1.0f, 1.0f));
                const min16float lA0 = min16float(Luma0Half.SampleLevel(Sampler, uvA0 * lumaUvScale, 0.0f));
                const min16float lA1 = min16float(Luma1Half.SampleLevel(Sampler, uvA1 * lumaUvScale, 0.0f));
                const min16float lB0 = min16float(Luma0Half.SampleLevel(Sampler, uvB0 * lumaUvScale, 0.0f));
                const min16float lB1 = min16float(Luma1Half.SampleLevel(Sampler, uvB1 * lumaUvScale, 0.0f));
                const min16float errA = abs(lA0 - lA1);
                const min16float errB = abs(lB0 - lB1);
                const min16float best = min(errA, errB);
                const min16float norm = min16float(1.0f) / (min16float(0.03f) + best);
                const min16float2 excess = min16float2(errA - best, errB - best) * norm * min16float(2.0f * ConsistencyWeight);
                const min16float bidirA = min16float(1.0f) / (min16float(1.0f) + abs(min16float(logits.x - logits.y)) * min16float(0.75f));
                const min16float bidirB = min16float(1.0f) / (min16float(1.0f) + abs(min16float(logits.z - logits.w)) * min16float(0.75f));
                const min16float2 pen = min(excess * min16float2(bidirA, bidirB) * min16float2(bothValid), min16float(6.0f));
                min16float4 mlg = min16float4(logits) - min16float4(pen.x, pen.x, pen.y, pen.y);
                mlg -= max(max(mlg.x, mlg.y), max(mlg.z, mlg.w));

                min16float4 mw = exp2(mlg * min16float(kLog2E)) * min16float4(valid);
                const min16float mwSum = mw.x + mw.y + mw.z + mw.w;
                mw /= max(mwSum, min16float(1e-4f));

                const min16float mts = min16float(ts);
                const min16float mits = min16float(its);
                [branch]
                if (mwSum <= min16float(0.0f))
                {
                    outColor = NearestFrame(uv, ts);
                }
                else if ((mw.z + mw.w) < min16float(0.005f))
                {
                    const float4 cA0 = Frame0Tex.SampleLevel(Sampler, uvA0, 0.0f);
                    const float4 cA1 = Frame1Tex.SampleLevel(Sampler, uvA1, 0.0f);
                    const float w0 = float(mw.x * mits);
                    const float w1 = float(mw.y * mts);
                    outColor = (cA0 * w0 + cA1 * w1) / max(w0 + w1, 1e-6f);
                }
                else if ((mw.x + mw.y) < min16float(0.005f))
                {
                    const float4 cB0 = Frame0Tex.SampleLevel(Sampler, uvB0, 0.0f);
                    const float4 cB1 = Frame1Tex.SampleLevel(Sampler, uvB1, 0.0f);
                    const float w0 = float(mw.z * mits);
                    const float w1 = float(mw.w * mts);
                    outColor = (cB0 * w0 + cB1 * w1) / max(w0 + w1, 1e-6f);
                }
                else
                {
                    const float4 cA0 = Frame0Tex.SampleLevel(Sampler, uvA0, 0.0f);
                    const float4 cB0 = Frame0Tex.SampleLevel(Sampler, uvB0, 0.0f);
                    const float4 cA1 = Frame1Tex.SampleLevel(Sampler, uvA1, 0.0f);
                    const float4 cB1 = Frame1Tex.SampleLevel(Sampler, uvB1, 0.0f);
                    const float wA0 = float(mw.x * mits);
                    const float wA1 = float(mw.y * mts);
                    const float wB0 = float(mw.z * mits);
                    const float wB1 = float(mw.w * mts);
                    outColor = (cA0 * wA0 + cA1 * wA1 + cB0 * wB0 + cB1 * wB1) / max(wA0 + wA1 + wB0 + wB1, 1e-6f);
                }

                [branch]
                if (flowSq < 2.25f && float(best) > 0.08f)
                {
                    const float4 u0 = Frame0Tex.SampleLevel(Sampler, uv, 0.0f);
                    const float4 u1 = Frame1Tex.SampleLevel(Sampler, uv, 0.0f);
                    const float3 du = abs(u0.rgb - u1.rgb);
                    if (max(du.r, max(du.g, du.b)) < 0.015f)
                    {
                        outColor = lerp(u0, u1, ts);
                    }
                }
            }
            else
            {
                const float4 cA0 = Frame0Tex.SampleLevel(Sampler, uvA0, 0.0f);
                const float4 cB0 = Frame0Tex.SampleLevel(Sampler, uvB0, 0.0f);
                const float4 cA1 = Frame1Tex.SampleLevel(Sampler, uvA1, 0.0f);
                const float4 cB1 = Frame1Tex.SampleLevel(Sampler, uvB1, 0.0f);

                float best = 0.0f;
                if (ConsistencyWeight > 0.0f)
                {
                    const float2 h = 0.5f / dim;
                    const float pA0 = (PerceptualLuma(cA0.rgb) + PatchLuma(Frame0Tex, uvA0, h)) * 0.5f;
                    const float pA1 = (PerceptualLuma(cA1.rgb) + PatchLuma(Frame1Tex, uvA1, h)) * 0.5f;
                    const float pB0 = (PerceptualLuma(cB0.rgb) + PatchLuma(Frame0Tex, uvB0, h)) * 0.5f;
                    const float pB1 = (PerceptualLuma(cB1.rgb) + PatchLuma(Frame1Tex, uvB1, h)) * 0.5f;
                    const float errA = abs(pA0 - pA1);
                    const float errB = abs(pB0 - pB1);
                    best = min(errA, errB);
                    const float norm = 1.0f / (0.03f + best);
                    const float2 excess = float2(errA - best, errB - best) * norm * (2.0f * ConsistencyWeight);
                    const float bidirA = 1.0f / (1.0f + abs(logits.x - logits.y) * 0.75f);
                    const float bidirB = 1.0f / (1.0f + abs(logits.z - logits.w) * 0.75f);
                    const float2 pen = min(excess * float2(bidirA, bidirB) * bothValid, 6.0f);
                    logits -= float4(pen.x, pen.x, pen.y, pen.y);
                    logits -= max(max(logits.x, logits.y), max(logits.z, logits.w));
                }

                float4 w = exp2(logits * kLog2E) * valid;
                const float wSum = w.x + w.y + w.z + w.w;
                w /= max(wSum, 1e-20f);

                float4 num = cA1 * ts * w.y;
                num += cA0 * its * w.x;
                num += cB0 * its * w.z;
                num += cB1 * ts * w.w;
                float den = w.y * ts;
                den += its * w.x;
                den += its * w.z;
                den += ts * w.w;
                outColor = (wSum > 0.0f) ? num / den : NearestFrame(uv, ts);

                [branch]
                if (ConsistencyWeight > 0.0f && flowSq < 2.25f && best > 0.08f)
                {
                    const float4 u0 = Frame0Tex.SampleLevel(Sampler, uv, 0.0f);
                    const float4 u1 = Frame1Tex.SampleLevel(Sampler, uv, 0.0f);
                    const float3 du = abs(u0.rgb - u1.rgb);
                    if (max(du.r, max(du.g, du.b)) < 0.015f)
                    {
                        outColor = lerp(u0, u1, ts);
                    }
                }
            }
        }
        }
    }
    return outColor;
}

[numthreads(16, 16, 1)]
void CS_LSFG4_SynthesisFast(uint3 tid : SV_DispatchThreadID)
{
    OutputTex[tid.xy] = RunSynthesisFast(tid.xy, false);
}

[numthreads(16, 16, 1)]
void CS_LSFG4_SynthesisFastHalf(uint3 tid : SV_DispatchThreadID)
{
    OutputTex[tid.xy] = RunSynthesisFast(tid.xy, true);
}

// -----------------------------------------------------------------------------
// Temporal candidate C_T ([LSFG4] TemporalPrior=1, LSFG5.md §5.4.2 / §8 Phase 2).
// Reference: tools/emulate_lsfg5_offline.py (carry_prior, temporal, Pair(flc=...), synth).
// The winning flow of the previous source pair is carried, at constant velocity, to the current
// sub-frame by a forward splat and joins the synthesis as a third candidate.
// -----------------------------------------------------------------------------
Texture2D<float4> HistoryTex  : register(t8); // flow res: prior pair's winning V (full-res px), its phase, valid
Texture2D<float4> TemporalTex : register(t9); // flow res: carried prior V (full-res px), confidence
RWTexture2D<uint>   SplatKey    : register(u0);
RWTexture2D<float4> OutTemporal : register(u0);
RWTexture2D<float4> OutWinner   : register(u1);
RWTexture2D<uint>   SplatKeyIn  : register(u2);

float2 FlowCellSize(uint2 fdim)
{
    uint2 dim0;
    Frame0Tex.GetDimensions(dim0.x, dim0.y);
    return float2(dim0) / float2(fdim);
}

// Each history cell lands at x + (1 - tau_hist + tau) V; a 2x2 footprint leaves no holes inside a
// uniformly moving region, and the largest |V| wins a cell (the moving object over its background).
[numthreads(16, 16, 1)]
void CS_LSFG5_SplatPrior(uint3 tid : SV_DispatchThreadID)
{
    uint2 fdim;
    HistoryTex.GetDimensions(fdim.x, fdim.y);
    if (any(tid.xy >= fdim)) return;
    const float4 h = HistoryTex.Load(int3(tid.xy, 0));
    if (h.w < 0.5f) return;
    const float k = 1.0f - h.z + Timestamp;
    const float2 t = float2(tid.xy) + 0.5f + k * h.xy / FlowCellSize(fdim) - 0.5f;
    const int2 base = int2(floor(t));
    // 12 bits of |V| (1/16 px, +1 so 0 means empty) over a 20-bit source index (flow grids < 1M cells).
    const uint key = ((min(uint(length(h.xy) * 16.0f), 4094u) + 1u) << 20) | (tid.y * fdim.x + tid.x);
    [unroll]
    for (int i = 0; i < 4; ++i)
    {
        const int2 c = base + int2(i & 1, i >> 1);
        if (all(c >= 0) && all(c < int2(fdim))) InterlockedMax(SplatKey[c], key);
    }
}

// C_T per cell (splat winner, or the 2-step pull where nothing landed) plus, into OutWinner, the
// current pair's winning V: it becomes the history when the next source pair starts.
[numthreads(16, 16, 1)]
void CS_LSFG5_ResolvePrior(uint3 tid : SV_DispatchThreadID)
{
    uint2 fdim;
    HistoryTex.GetDimensions(fdim.x, fdim.y);
    if (any(tid.xy >= fdim)) return;
    const float2 cell = FlowCellSize(fdim);

    // Flows, logits and history share the flow grid (t2 dims): Load = SampleLevel at the cell centre,
    // without the sampler cost (0.20 -> 0.06 ms on Iris Xe).
    const float4 fa = FlowATex.Load(int3(tid.xy, 0)) * ResolutionInvScale;
    const float4 fb = FlowBTex.Load(int3(tid.xy, 0)) * ResolutionInvScale;
    const float4 lg = LogitsTex.Load(int3(tid.xy, 0));
    const float4 f = (max(lg.x, lg.y) >= max(lg.z, lg.w)) ? fa : fb;
    const bool cut = SceneCutThreshold > 0.0f && SceneCutBuf[0] > 0.5f;
    OutWinner[tid.xy] = float4(f.zw - f.xy, Timestamp, cut ? 0.0f : 1.0f);

    const uint key = SplatKeyIn[tid.xy];
    float4 prior;
    [branch]
    if (key != 0u)
    {
        const uint idx = key & 0xFFFFFu;
        const uint sy = idx / fdim.x;
        prior = float4(HistoryTex.Load(int3(idx - sy * fdim.x, sy, 0)).xy, 1.0f, 0.0f);
    }
    else
    {
        const float4 h0 = HistoryTex.Load(int3(tid.xy, 0));
        const float k = 1.0f - h0.z + Timestamp;
        const float2 g = float2(tid.xy) + 0.5f;
        float2 q = g - k * h0.xy / cell;
        q = g - k * HistoryTex.SampleLevel(Sampler1, q / float2(fdim), 0.0f).xy / cell;
        const float4 hp = HistoryTex.SampleLevel(Sampler1, q / float2(fdim), 0.0f);
        prior = float4(hp.xy, hp.w, 0.0f);
    }
    OutTemporal[tid.xy] = prior;
}

// CS_LSFG4_SynthesisFast (full-res luma path) with C_T as a third candidate: same consistency
// penalty, logits max(A, B) per side. Without C_T (confidence < 0.5) it is LSFG 4's 2-candidate blend.
// select = TemporalPrior=2 / LSFG 5: every endpoint's score (logit - penalty) also gets the learned linear term
// kSelectW . features (tools/emulate_lsfg5_offline.py synth_select / SELECT_W), fitted by tools/colab/train_selector.py
// on 149 burst pairs of 4 games (leave-one-game-out: -8..-51% bad pixels vs LSFG 4). One softmax: every feature is
// known once the endpoints are sampled, so the selector adds no second pass and no live per-endpoint colours.
static const float kSelectW[11] = {0.6896f, 0.9552f, -0.2244f, 0.2502f, -0.1821f, 0.1171f,
                                   -1.1296f, 0.1247f, 2.2668f, 1.2463f, -0.6281f};

void RunSynthesisTemporal(uint2 tid_xy, bool select) // writes OutputTex (fxc: no early-return value)
{
    uint2 dim0;
    Frame0Tex.GetDimensions(dim0.x, dim0.y);
    const float2 dim = float2(dim0);
    const float ts = Timestamp;
    const float its = 1.0f - ts;
    const float2 pix = float2(tid_xy) + 0.5f;
    const float2 uv = pix / dim;

    [branch]
    if (SceneCutThreshold > 0.0f && SceneCutBuf[0] > 0.5f) { OutputTex[tid_xy] = NearestFrame(uv, ts); return; }
    const float4 fA = FlowATex.SampleLevel(Sampler1, uv, 0.0f) * ResolutionInvScale;
    const float4 fB = FlowBTex.SampleLevel(Sampler1, uv, 0.0f) * ResolutionInvScale;
    const float4 pc = TemporalTex.SampleLevel(Sampler1, uv, 0.0f);
    const float4 fC = float4(-0.5f * pc.xy, 0.5f * pc.xy);
    const float4 dA = fC - fA, dB = fC - fB;
    const float cOk = pc.z > 0.5f ? 1.0f : 0.0f;
    // C_T within 1 px^2 of A or B adds nothing new (most pixels, wherever the CNN tracked): plain LSFG 4.
    // The selector was trained with C_T on every pixel, so it keeps the 3-candidate path there.
    [branch]
    if (!select && (cOk <= 0.0f || min(dot(dA, dA), dot(dB, dB)) <= 1.0f)) { OutputTex[tid_xy] = RunSynthesisFast(tid_xy, false); return; }
    const float flowSq = max(max(dot(fA.xy, fA.xy), dot(fA.zw, fA.zw)), max(dot(fB.xy, fB.xy), dot(fB.zw, fB.zw)));

    const float4 u0 = Frame0Tex.SampleLevel(Sampler, uv, 0.0f);
    const float4 u1 = Frame1Tex.SampleLevel(Sampler, uv, 0.0f);
    const float3 du = abs(u0.rgb - u1.rgb);
    const float duMax = max(du.r, max(du.g, du.b));
    [branch]
    if (duMax < 0.015f && (flowSq < 0.2025f || HudGuard > 0.0f))
    {
        [branch]
        if (StaticLockAllowed(uv, dim, flowSq)) { OutputTex[tid_xy] = lerp(u0, u1, ts); return; }
    }

    const float4 F[3] = {fA, fB, fC};
    const float2 h = 0.5f / dim;
    const float env = 4.0f * ts * its; // the selector's F1 preference was learned at t = 0.5 only
    // select: endpoint colours are fetched again in the final blend, so no float4 per endpoint stays live
    // (register pressure halved the Intel SIMD width); pre = the selector terms known per endpoint here.
    float4 c[6];
    float v[6], lg[6], pre[6], err[3];
    [unroll]
    for (int i = 0; i < 3; ++i)
    {
        const float2 a = (pix + F[i].xy * (2.0f * ts)) / dim;
        const float2 b = (pix + F[i].zw * (2.0f * its)) / dim;
        v[2 * i] = InFrame(a) * ((i == 2) ? cOk : 1.0f);
        v[2 * i + 1] = InFrame(b) * ((i == 2) ? cOk : 1.0f);
        const float4 ca = Frame0Tex.SampleLevel(Sampler, a, 0.0f);
        const float4 cb = Frame1Tex.SampleLevel(Sampler, b, 0.0f);
        if (!select) { c[2 * i] = ca; c[2 * i + 1] = cb; }
        const float4 la = LogitsTex.SampleLevel(Sampler, a, 0.0f);
        const float4 lb = LogitsTex.SampleLevel(Sampler, b, 0.0f);
        lg[2 * i] = (i == 0) ? la.x : ((i == 1) ? la.z : max(la.x, la.z));
        lg[2 * i + 1] = (i == 0) ? lb.y : ((i == 1) ? lb.w : max(lb.y, lb.w));
        // PatchLuma inlined: the diagonal gradient is a selector feature.
        const float ya0 = PerceptualLuma(Frame0Tex.SampleLevel(Sampler, a + h, 0.0f).rgb);
        const float yb0 = PerceptualLuma(Frame0Tex.SampleLevel(Sampler, a - h, 0.0f).rgb);
        const float ya1 = PerceptualLuma(Frame1Tex.SampleLevel(Sampler, b + h, 0.0f).rgb);
        const float yb1 = PerceptualLuma(Frame1Tex.SampleLevel(Sampler, b - h, 0.0f).rgb);
        err[i] = abs((PerceptualLuma(ca.rgb) + 0.5f * (ya0 + yb0)) - (PerceptualLuma(cb.rgb) + 0.5f * (ya1 + yb1))) * 0.5f;
        pre[2 * i] = pre[2 * i + 1] = 0.0f;
        if (select)
        {
            const float l0 = lg[2 * i] * 0.25f, l1 = lg[2 * i + 1] * 0.25f;
            const float both = kSelectW[4] * abs(l0 - l1) + kSelectW[6] * length(F[i].zw - F[i].xy) * (1.0f / 16.0f) +
                                 ((i == 2) ? kSelectW[9] : 0.0f);
            pre[2 * i] = both + kSelectW[2] * l0 + kSelectW[3] * l1 + kSelectW[5] * v[2 * i + 1] +
                         kSelectW[10] * abs(tanh(16.0f * (ya0 - yb0)));
            pre[2 * i + 1] = both + kSelectW[2] * l1 + kSelectW[3] * l0 + kSelectW[5] * v[2 * i] +
                             kSelectW[10] * abs(tanh(16.0f * (ya1 - yb1))) + kSelectW[8] * env;
        }
    }
    const float best = min(err[0], err[1]); // drives LSFG 4's static fallback, as in the emulator
    const float bestAll = (cOk > 0.0f) ? min(best, err[2]) : best;
    const float norm = 1.0f / (0.03f + bestAll);
    float agree[3] = {0.0f, 0.0f, 0.0f};
    if (select) // per candidate: distance to the nearest other candidate (C only when valid)
    {
        const float dAB = length(fA - fB), dAC = length(fA - fC), dBC = length(fB - fC);
        agree[0] = (cOk > 0.0f) ? min(dAB, dAC) : dAB;
        agree[1] = (cOk > 0.0f) ? min(dAB, dBC) : dAB;
        agree[2] = min(dAC, dBC);
    }
    float sc[6];
    float m = -1e30f;
    [unroll]
    for (int j = 0; j < 3; ++j)
    {
        const float exc = (err[j] - bestAll) * norm * 2.0f;
        const float bidir = 1.0f / (1.0f + abs(lg[2 * j] - lg[2 * j + 1]) * 0.75f);
        float pen = (j == 2 && cOk <= 0.0f) ? 1e4f : min(exc * ConsistencyWeight * bidir * v[2 * j] * v[2 * j + 1], 6.0f);
        if (select)
            pen -= kSelectW[0] * err[j] * 10.0f + kSelectW[1] * min(exc, 20.0f) * 0.25f + kSelectW[7] * min(agree[j], 32.0f) * 0.125f;
        sc[2 * j] = lg[2 * j] - pen + pre[2 * j];
        sc[2 * j + 1] = lg[2 * j + 1] - pen + pre[2 * j + 1];
        m = max(m, max(sc[2 * j], sc[2 * j + 1]));
    }
    float wt[6];
    [unroll]
    for (int e0 = 0; e0 < 6; ++e0) wt[e0] = exp2((sc[e0] - m) * kLog2E) * v[e0] * ((e0 & 1) ? ts : its);

    float4 num = 0.0f;
    float den = 0.0f;
    [unroll]
    for (int k2 = 0; k2 < 6; ++k2)
    {
        float4 ck;
        if (select)
        {
            const int kk = k2 >> 1;
            ck = (k2 & 1) ? Frame1Tex.SampleLevel(Sampler, (pix + F[kk].zw * (2.0f * its)) / dim, 0.0f)
                          : Frame0Tex.SampleLevel(Sampler, (pix + F[kk].xy * (2.0f * ts)) / dim, 0.0f);
        }
        else
        {
            ck = c[k2];
        }
        num += ck * wt[k2];
        den += wt[k2];
    }
    float4 outColor = (den > 0.0f) ? num / den : NearestFrame(uv, ts);
    if (flowSq < 2.25f && best > 0.08f && duMax < 0.015f) outColor = lerp(u0, u1, ts);
    OutputTex[tid_xy] = outColor;
}

[numthreads(16, 16, 1)]
void CS_LSFG5_SynthesisTemporal(uint3 tid : SV_DispatchThreadID)
{
    RunSynthesisTemporal(tid.xy, false);
}

[numthreads(16, 16, 1)]
void CS_LSFG5_SynthesisSelect(uint3 tid : SV_DispatchThreadID)
{
    RunSynthesisTemporal(tid.xy, true);
}

// -----------------------------------------------------------------------------
// Exact replacement for LSFG 3.1 Shader 255 (LSFG3_LumaPyramidSPD) with [branch]
// HDR transfer (skips 48 wasted log/exp transcendentals per thread in SDR mode).
// -----------------------------------------------------------------------------
groupshared float s_pyr[32][32];

float SamplePyrLuma(float2 uv)
{
    float3 c = Frame0Tex.SampleLevel(Sampler, uv, 0.0f).rgb;
    [branch] if (AdvancedColorKind == 1u)
        c = pow(max(abs(c), 1e-12f), 0.454545f);
    else if (HdrSupport != 0u)
        c = pow(max(abs(c * 0.133333f), 1e-12f), 0.454545f);
    return dot(c, float3(0.299f, 0.587f, 0.114f));
}

[numthreads(32, 32, 1)]
void CS_LSFG4_LumaPyramid(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uint3 tid : SV_DispatchThreadID)
{
    uint2 dim;
    Frame0Tex.GetDimensions(dim.x, dim.y);
    const float2 inv = ResolutionInvScale / max(float2(dim), float2(1.0f, 1.0f));
    const uint2 p = tid.xy * 2u;

    const float y00 = SamplePyrLuma((float2(p) + 0.5f) * inv);
    const float y10 = SamplePyrLuma((float2(p + uint2(1u, 0u)) + 0.5f) * inv);
    const float y01 = SamplePyrLuma((float2(p + uint2(0u, 1u)) + 0.5f) * inv);
    const float y11 = SamplePyrLuma((float2(p + uint2(1u, 1u)) + 0.5f) * inv);

    PyrOut0[p] = y00;
    PyrOut0[p + uint2(1u, 0u)] = y10;
    PyrOut0[p + uint2(0u, 1u)] = y01;
    PyrOut0[p + uint2(1u, 1u)] = y11;

    const float m1 = 0.25f * (y00 + y10 + y01 + y11);
    PyrOut1[tid.xy] = m1;
    s_pyr[gtid.y][gtid.x] = m1;
    GroupMemoryBarrierWithGroupSync();

    if (((gtid.x | gtid.y) & 1u) == 0u)
    {
        const float m2 = 0.25f * (m1 + s_pyr[gtid.y][gtid.x + 1u] + s_pyr[gtid.y + 1u][gtid.x] + s_pyr[gtid.y + 1u][gtid.x + 1u]);
        PyrOut2[tid.xy >> 1] = m2;
        s_pyr[gtid.y][gtid.x] = m2;
    }
    GroupMemoryBarrierWithGroupSync();

    if (((gtid.x | gtid.y) & 3u) == 0u)
    {
        const float m3 = 0.25f * (s_pyr[gtid.y][gtid.x] + s_pyr[gtid.y][gtid.x + 2u] + s_pyr[gtid.y + 2u][gtid.x] + s_pyr[gtid.y + 2u][gtid.x + 2u]);
        PyrOut3[tid.xy >> 2] = m3;
        s_pyr[gtid.y][gtid.x] = m3;
    }
    GroupMemoryBarrierWithGroupSync();

    if (((gtid.x | gtid.y) & 7u) == 0u)
    {
        const float m4 = 0.25f * (s_pyr[gtid.y][gtid.x] + s_pyr[gtid.y][gtid.x + 4u] + s_pyr[gtid.y + 4u][gtid.x] + s_pyr[gtid.y + 4u][gtid.x + 4u]);
        PyrOut4[tid.xy >> 3] = m4;
        s_pyr[gtid.y][gtid.x] = m4;
    }
    GroupMemoryBarrierWithGroupSync();

    if (((gtid.x | gtid.y) & 15u) == 0u)
    {
        const float m5 = 0.25f * (s_pyr[gtid.y][gtid.x] + s_pyr[gtid.y][gtid.x + 8u] + s_pyr[gtid.y + 8u][gtid.x] + s_pyr[gtid.y + 8u][gtid.x + 8u]);
        PyrOut5[tid.xy >> 4] = m5;
        s_pyr[gtid.y][gtid.x] = m5;
    }
    GroupMemoryBarrierWithGroupSync();

    if ((gtid.x | gtid.y) == 0u)
    {
        const float m6 = 0.25f * (s_pyr[0][0] + s_pyr[0][16] + s_pyr[16][0] + s_pyr[16][16]);
        PyrOut6[gid.xy] = m6;
    }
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
