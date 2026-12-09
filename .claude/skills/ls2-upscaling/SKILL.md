---
name: ls2-upscaling
description: Use when a task changes or debugs only the LS2 upscaling path of this mod (upscaler, escalonamento) - shaders/ls2_upscale.hlsl, src/ls2_pipeline.cpp, src/shader_rewriter.cpp, include/ls2_pipeline.h, LS2ParamsCB, [LS2] INI keys, replacement of LS1 resources 141..161, GPU cost of upscaling, or defects in the upscaled image (staircase/escadinha edges, ringing, flattened texture, colour shifts, blur). If the task also touches LSFG 4 frame generation, load lsfg4-framegen too.
---

# LS2: upscaling

## Termos
- **LS1**: o upscaler original do Lossless Scaling, que é uma CNN treinada seguida de uma reconstrução. **LS2**: o substituto que este mod dá para ele.
- **Recurso N**: o ID RT_RCDATA de um compute shader (DXBC) dentro do `Lossless_ori.dll` original. O mod reconhece o shader pelo SHA-256 e, no `Dispatch`, roda o HLSL próprio no lugar.
- **Resíduo de detalhe**: o delta de luma em 2× que a CNN (ou o pass fused) soma à base ampliada.
- **Configuração neutra**: `Upscaler=bilinear`, `Sharpness=0`, `DeringingStrength=0`, `AntiAliasing=0`, `DetailStrength=1`. Com ela, o LS2 precisa reproduzir o recurso 146 do LS1.

## Escopo
**Cobre:** anti-aliasing na entrada, resíduo de detalhe (recursos **141..145** e **147..161**), reconstrução final (**146**, `LS1_Shared_Reconstruct`) e a regeração da CNN do LS1.

**Não cobre (não carregue esta skill para isso):**
| Assunto | Onde |
|---|---|
| Frame generation LSFG | skill `lsfg4-framegen` |
| Classificação de shader por SHA-256, compilação e cache do HLSL em runtime (`CompileCachedHlslBlob`), `ReadIniFloat`, leitor compartilhado de `Mode`/`Enable`, hook de `Dispatch`, multi-device, captura/pacing, cursor, telemetria | `src/mod_hooks.cpp`, `src/capture_opt.cpp`, sem skill |

Regressão de custo de origem desconhecida: rode o bench (veja em Validação) e carregue a skill do pipeline cujo tempo subiu.

## Arquivos e símbolos
| Peça | Local |
|---|---|
| Shaders | `shaders/ls2_upscale.hlsl`: `CS_LS2_EdgeAA`, `CS_LS2_FusedDetail`, `CS_LS2_Reconstruct`, `CS_LS2_ReconstructBilinear`, `CS_LS2_ReconstructFlat`, `CS_LS2_ReconstructEdge`, `CS_LS2_ReconstructEdgeXe` |
| Interceptação | `LS2Pipeline::TryInterceptDispatch` (`src/ls2_pipeline.cpp`) |
| CNN ou fused | `LS2Pipeline::UseFusedFor(ShaderRole)` |
| Parâmetros na GPU | `LS2Pipeline::UpdateParamsBuffer` (variável local `params`) |
| CNN do LS1 regerada | `TryGenerateLs1BalancedHlsl` (`src/shader_rewriter.cpp`): Balanced P1..P3 em `min16float` com os pesos do DXBC; P1 em qualquer vendor, P2/P3 só na Intel |
| CB original b0 | `LS1_CB`, 48 B (`include/lossless_types.h`): layout imposto pelo binário, imutável |
| CB do mod b1 | `LS2ParamsCB`, 32 B ↔ `cbuffer LS2ParamsCB` no HLSL |
| Config | `struct ModConfig` (`include/lossless_types.h`), `LoadModConfigFromIni` (`src/mod_hooks.cpp`) |
| Spec (`MOD_SPEC_LS2_LSFG4.md`) | `## Pillar 1` = engenharia reversa do LS1 e desenho do LS2 · `### V3.3` = reforma anterior do LS2 · `### V4.3` = tabela de qualidade atual · `### V4.5` = custo de GPU |

## Escolha de shader por frame
**Detalhe**, conforme `[LS2] DetailSource`:
| Valor | Balanced (147..161) | Performance (141..145) |
|---|---|---|
| `auto` | CNN do LS1 | `CS_LS2_FusedDetail` |
| `cnn` | CNN do LS1 | CNN do LS1 |
| `fused` | `FusedDetail` no lugar do P1, P2/P3 pulados | `FusedDetail` |

- Se `EnsureResourcesUnlocked` falhar, o frame volta para a CNN.
- Com `AntiAliasing > 0`, `CS_LS2_EdgeAA` roda na resolução de entrada e o P1 do próprio LS1 é redespachado sobre a entrada já com AA. Ou seja, o caminho CNN não fica idêntico ao LS1 original.
- O resíduo fused é `R16G16_FLOAT` 2×InW × 2×InH: `.x` = delta de luma, `.y` = magnitude de borda.

**Reconstrução (146)**, conforme `[LS2] Upscaler`:
- `bilinear` ou `ls1` → `ReconstructBilinear` (base exata do LS1).
- Qualquer outro valor (padrão `edge`) → `ReconstructFlat` sombreia os pixels planos e compacta as bordas numa lista. Depois `ReconstructEdge` (ou `EdgeXe` na Intel, se compilou) roda via `DispatchIndirect`.
- Se os recursos de compactação ou os shaders Flat/Edge faltarem → fallback para `CS_LS2_Reconstruct` em um pass.

Depois de cada dispatch do mod, restaure **todo slot de CS que o mod alterou** (SRV, UAV, CB, sampler, shader) para o valor anterior, seguindo o salvar/restaurar que já existe em `TryInterceptDispatch`.

## Receita: nova chave `[LS2] Foo`
**Bool ou enum que o shader não lê:** adicione o campo em `ModConfig`, uma leitura com `GetPrivateProfileIntW`/`GetPrivateProfileStringW` em `LoadModConfigFromIni` junto às linhas `cfg.ls2_*`, e a chave no INI. Pule os passos 1, 2 e 4.

**Float que o shader lê:**
1. `include/lossless_types.h`: renomeie `Pad1` (ou `Pad2`, se `Pad1` já estiver em uso) de `LS2ParamsCB` para `Foo`.
2. HLSL: troque `float2 _Pad` por `float Foo; float _Pad;` (ou só remova, se os dois pads já estiverem em uso). **Sem padding livre:** acrescente 16 B (Foo + 3 pads) dos dois lados e mude o `static_assert` e o `TestAbiLayouts` para 48. O HLSL compila com `D3DCOMPILE_WARNINGS_ARE_ERRORS`.
3. `ModConfig`: `float ls2_foo = <default>;`. Em `LoadModConfigFromIni`: `cfg.ls2_foo = std::clamp(ReadIniFloat(ini, L"LS2", L"Foo", cfg.ls2_foo), min, max);`.
4. `UpdateParamsBuffer`: `params.Foo = config_.ls2_foo;`.
5. `ls2_lsfg4_mod.ini`: a chave com um comentário de uma linha.
6. `LS2Pipeline::SetParamsForTesting` não tem argumentos com default. Acrescente `float foo` e atualize **todas** as chamadas em `tests/test_mod_core.cpp`: o valor neutro na chamada da configuração neutra e `def.ls2_foo` nas chamadas com defaults. O valor neutro é o que deixa a saída idêntica ao LS1.
7. Se o clamp importar, adicione um `CHECK` em `TestSha256AndIniConfig`.

## Validação
1. Na raiz do repo: `cmake --build build && build/ls2_lsfg4_tests.exe`.
2. **Se a saída tiver `[SKIP] real-shader fidelity tests`**, o `Lossless_ori.dll`/`Lossless_orig.dll`/`Lossless.dll` não foi encontrado em `C:\Program Files (x86)\Steam\steamapps\common\Lossless Scaling\`. Nesse caso a mudança **não foi validada**: reporte como não verificada.
3. Os testes rodam no WARP (não Intel), então `ReconstructEdgeXe` e o P2/P3 regerados nunca são exercitados. Diga isso ao reportar.

Assertivas que precisam continuar passando (`tests/test_mod_core.cpp`):
| Teste | Assertiva |
|---|---|
| `TestLs2AgainstRealLs1` | a configuração neutra reproduz o 146 (diferença < 1e-4) · Balanced + `auto` usa a CNN |
| idem | defaults: saída finita, média < 0.02 do LS1 e bordas realmente alteradas (diferença máxima > 1e-3) · fused: finito, média < 0.03 · alpha = 1 · cor chapada não desloca (< 2e-3) |
| `TestLs2QualityVsGroundTruth` | PSNR de borda > LS1 + 0.5 dB e > bilinear − 0.3 dB · AA de entrada melhora as bordas · PSNR geral > LS1 |
| idem | escadinha < 0.7 × LS1 e < 0.7 × bilinear · largura de borda < 0.75 × bilinear |
| idem | correlação de textura > 0.80 · energia de textura < 1.65 · ΔE de bordas < LS1 e < bilinear + 1.0 |
| `TestLs1RewriterAgainstRealShaders` | a CNN regerada bate com os shaders reais (obrigatório ao mexer em `shader_rewriter.cpp`) |

Custo: na raiz do repo, `build/ls2_lsfg4_bench.exe [caminho\Lossless_ori.dll] shaders 1280 720 1920 1080`. Os 4 números de resolução só valem se forem passados juntos. A saída é a mediana em ms por adaptador, no stdout. Compare antes/depois **no mesmo adaptador**. Os números da V4.5 (GTX 1650: LS2 Balanced ≈ 1.14 ms, LS1 0.76–0.97 ms) servem só como ordem de grandeza.

Relatório de qualidade: copie o layout da tabela de `### V4.3` (escadinha, ΔE de bordas, ΔE saturado, correlação de textura, energia de textura) e preencha com os valores impressos por `TestLs2QualityVsGroundTruth`.

## Fatos fixos
- Na reconstrução por borda, o structure tensor (coerência) × monotonicidade separa degrau de textura. Degrau leva sinc janelado esticado + clamp anti-ringing 2×2. Textura leva kernel linear sem clamp. A V3 orientava pela soma de gradientes e clampava todo pixel, o que derrubou a correlação de textura para 0.79.
- `ReconstructEdge` e `ReconstructEdgeXe` compartilham `RunReconstructEdge`. A diferença está em `EdgeAdaptiveSample` contra `EdgeAdaptiveSampleXe`: mudança numa função precisa ir para a outra.
- Luma em Rec.601 (`kLuma601`). `HdrPeakScale` está fixo em 1.0 em `UpdateParamsBuffer` e não tem chave no INI.
- Se `UseFusedFor` pular a CNN, o resíduo fused precisa ter sido escrito naquele frame (`has_fresh_residual_`).
