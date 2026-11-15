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
    float _Pad4;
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
    const float4 fA = FlowATex.SampleLevel(Sampler1, uv, 0.0f) * ResolutionInvScale;
    const float4 fB = FlowBTex.SampleLevel(Sampler1, uv, 0.0f) * ResolutionInvScale;

    const float2 uvA0 = (pix + fA.xy * (2.0f * ts)) / dim;   // candidate A into frame 0
    const float2 uvB0 = (pix + fB.xy * (2.0f * ts)) / dim;   // candidate B into frame 0
    const float2 uvA1 = (pix + fA.zw * (2.0f * its)) / dim;  // candidate A into frame 1
    const float2 uvB1 = (pix + fB.zw * (2.0f * its)) / dim;  // candidate B into frame 1

    float4 logits;
    logits.x = LogitsTex.SampleLevel(Sampler, uvA0, 0.0f).x;
    logits.z = LogitsTex.SampleLevel(Sampler, uvB0, 0.0f).z;
    logits.y = LogitsTex.SampleLevel(Sampler, uvA1, 0.0f).y;
    logits.w = LogitsTex.SampleLevel(Sampler, uvB1, 0.0f).w;

    const float4 cA0 = Frame0Tex.SampleLevel(Sampler, uvA0, 0.0f);
    const float4 cB0 = Frame0Tex.SampleLevel(Sampler, uvB0, 0.0f);
    const float4 cA1 = Frame1Tex.SampleLevel(Sampler, uvA1, 0.0f);
    const float4 cB1 = Frame1Tex.SampleLevel(Sampler, uvB1, 0.0f);

    // --- LSFG 4: bidirectional endpoint consistency ---------------------------------------
    const float errA = abs(PerceptualLuma(cA0.rgb) - PerceptualLuma(cA1.rgb));
    const float errB = abs(PerceptualLuma(cB0.rgb) - PerceptualLuma(cB1.rgb));
    if (ConsistencyWeight > 0.0f)
    {
        // A luma mismatch of 0.1 lowers a candidate's logit by 1.6 * weight (~5x less likely).
        const float k = 16.0f * ConsistencyWeight;
        logits -= float4(errA, errA, errB, errB) * k;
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
        const float bothBad = smoothstep(0.12f, 0.30f, min(errA, errB));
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
// Scene-cut / teleport detector: one 16x16 thread group compares 256 block means of the
// two real frames (each block mean = 16 point loads, so no sampler state is needed).
// Block means are robust to camera pans (content moves but block colour statistics stay
// similar), while a cut, respawn or menu switch changes most blocks at once.
// -----------------------------------------------------------------------------
RWBuffer<float> OutSceneCut : register(u0);

groupshared float s_diff[256];
groupshared float s_changed[256];

float3 BlockMean(Texture2D<float4> tex, uint2 cell, uint2 dim)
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

[numthreads(16, 16, 1)]
void CS_LSFG4_SceneCut(uint3 gtid : SV_GroupThreadID, uint gidx : SV_GroupIndex)
{
    uint2 dim;
    Frame0Tex.GetDimensions(dim.x, dim.y);
    dim = max(dim, uint2(1, 1));

    const float3 m0 = BlockMean(Frame0Tex, gtid.xy, dim);
    const float3 m1 = BlockMean(Frame1Tex, gtid.xy, dim);
    const float3 d = abs(m0 - m1);
    const float diff = dot(d, float3(0.299f, 0.587f, 0.114f)) + 0.5f * (abs(d.r - d.g) + abs(d.b - d.g));

    s_diff[gidx] = diff;
    s_changed[gidx] = (diff > 0.5f * SceneCutThreshold) ? 1.0f : 0.0f;
    GroupMemoryBarrierWithGroupSync();

    [unroll]
    for (uint stride = 128; stride > 0; stride >>= 1)
    {
        if (gidx < stride)
        {
            s_diff[gidx] += s_diff[gidx + stride];
            s_changed[gidx] += s_changed[gidx + stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (gidx == 0)
    {
        const float meanDiff = s_diff[0] / 256.0f;
        const float changedFrac = s_changed[0] / 256.0f;
        const bool cut = (SceneCutThreshold > 0.0f) && (meanDiff > SceneCutThreshold) && (changedFrac > 0.6f);
        OutSceneCut[0] = cut ? 1.0f : 0.0f;
    }
}
