---
name: lsfg4-framegen
description: Use when a task changes or debugs only the LSFG 4 frame-generation path of this mod (framegen, geração de quadros) - shaders/lsfg4_interpolate.hlsl, src/lsfg4_pipeline.cpp, include/lsfg4_pipeline.h, LSFG4ParamsCB, [LSFG4] INI keys, replacement of LSFG 3.1 resources 255/256, GPU cost of generated frames, or artefacts in interpolated frames (ghosting, wrong-candidate warps, scene-cut teleports, fast-motion edge noise, tremido em movimento rápido). If the task also touches LS2 upscaling, load ls2-upscaling too.
---

# LSFG 4: frame generation

## Termos
- **LSFG 3.1**: o frame generation original do Lossless Scaling. **LSFG 4**: o substituto que este mod dá para a etapa de síntese dele.
- **LSFG 5**: entrada própria na lista (bit 4, `[LSFG5] Mode`, API 3); é o mesmo pipeline do LSFG 4 com `TemporalPrior=2` forçado (`LSFG4Pipeline::SetLsfg5`): candidato temporal C_T + seletor aprendido. `ModHooks::Lsfg4Active()` fica true nos dois; `Lsfg5Active()` só no 5.
- **Recurso N**: o ID RT_RCDATA de um compute shader (DXBC) dentro do `Lossless_ori.dll` original. O mod reconhece o shader pelo SHA-256 e, no `Dispatch`, roda o HLSL próprio no lugar.
- **Flows candidatos**: os dois vetores de movimento por pixel que o LSFG 3.1 calcula. O mod **lê** os flows, não os gera.

## Escopo
**Cobre:** a síntese (recurso **256**, `LSFG3_Shared_WarpSynth`), a luma pyramid (**255**, `LSFG3_Shared_LumaPyramid`), o scene cut e o ring de constant buffers do LSFG 4.

**Não cobre (não carregue esta skill para isso):**
| Assunto | Onde |
|---|---|
| Upscaling LS1/LS2 | skill `ls2-upscaling` |
| Classificação de shader por SHA-256, compilação e cache do HLSL em runtime (`CompileCachedHlslBlob`), `ReadIniFloat`, leitor compartilhado de `Mode`/`Enable`, hook de `Dispatch`, multi-device, captura/pacing, cursor, telemetria | `src/mod_hooks.cpp`, `src/capture_opt.cpp`, sem skill |
| Override Intel em `ApplySettings` (`IntelPerformanceFlow`, `IntelClampLatency`) | `src/dllmain.cpp`, sem skill |
| Fluxo óptico do LSFG 3.1 (254..302 exceto 255/256) | código original, não alterado |

Regressão de custo de origem desconhecida: rode o bench (veja em Validação) e carregue a skill do pipeline cujo tempo subiu.

## Arquivos e símbolos
| Peça | Local |
|---|---|
| Shaders | `shaders/lsfg4_interpolate.hlsl`: `CS_LSFG4_Synthesis`, `CS_LSFG4_SynthesisFast`, `CS_LSFG4_SynthesisFastHalf`, `CS_LSFG4_SceneCut`, `CS_LSFG4_SmoothFlow`, `CS_LSFG4_LumaPyramid` |
| Interceptação do 256 | `LSFG4Pipeline::TryInterceptDispatch` (`src/lsfg4_pipeline.cpp`) |
| Interceptação do 255 e cache de luma em meia resolução | `InterceptLumaPyramidUnlocked`, `FindLumaHalf` |
| Parâmetros na GPU | `LSFG4Pipeline::UpdateParamsBuffer` (variável local `p`) |
| CB original b0 | `LSFG3_CB`, 48 B (`include/lossless_types.h`): layout imposto pelo binário, imutável |
| CB do mod b1 | `LSFG4ParamsCB`, 32 B ↔ `cbuffer LSFG4ParamsCB` no HLSL |
| Config | `struct ModConfig` (`include/lossless_types.h`), `LoadModConfigFromIni` (`src/mod_hooks.cpp`) |
| Spec (`MOD_SPEC_LS2_LSFG4.md`) | `## Pillar 2` = engenharia reversa do LSFG 3.1 e desenho do LSFG 4 · `### V3.4` = correções antigas de artefato · `### V4.4` = qualidade em movimento rápido (pans de 8/16/24 px) · `### V4.5` = custo de GPU |

## Escolha de shader por frame (dentro de `TryInterceptDispatch`)
1. **SmoothFlow** roda se `FlowSmoothing > 0` e t2/t3 têm o mesmo tamanho. Ele escreve os flows suavizados, que passam a ser bindados como t2/t3, e define `PreSmoothed = 1`.
2. **SceneCut** roda uma vez por par de frames se `SceneCutThreshold > 0`. O recurso 254 (Crop) marca a flag como suja.
3. A síntese é escolhida assim:
   - **SynthesisFast**: `LogitSmoothing ≤ 0`, `OcclusionFallback ≤ 0` e (SmoothFlow rodou ou `FlowSmoothing ≤ 0`).
   - **SynthesisFastHalf**: as condições do Fast, mais `ConsistencyWeight > 0` e luma em meia resolução em cache para os dois frames (copiada do u1 do 255).
   - Senão: **Synthesis** completo.
4. **C_T** (`TemporalPrior=1`, ou `2`/LSFG 5): se a síntese escolhida não é a completa e já existe um par real anterior, `CS_LSFG5_SplatPrior` + `CS_LSFG5_ResolvePrior` (t8 history, t9 C_T, flow res) e a síntese vira `CS_LSFG5_SynthesisTemporal` (1) ou `CS_LSFG5_SynthesisSelect` (2).
   - Pesos do seletor: `kSelectW` (11 features, passe único). Treino: `tools/colab/sel_extract.py` (dumps com `FlowCaptureBurst=2`) → `tools/colab/train_selector.py` (L-BFGS, deixa um jogo fora); espelho NumPy em `tools/emulate_lsfg5_offline.py` (`SELECT_W`). Mude os três juntos.

## Bindings da síntese
| Slot | Conteúdo | Origem |
|---|---|---|
| t0, t1 | frame anterior, frame seguinte | LSFG 3.1 |
| t2, t3 | flows candidatos A/B (ou os suavizados) | LSFG 3.1 / SmoothFlow |
| t4 | logits dos candidatos | LSFG 3.1 |
| t5 | flag de scene cut (`Buffer<float>`) | mod |
| t6, t7 | luma em meia resolução (só FastHalf) | mod |
| s0, s1 | samplers | LSFG 3.1 |
| u0 | frame gerado | LSFG 3.1 |
| b0 / b1 | `LSFG3_CB` / `LSFG4ParamsCB` | LSFG 3.1 / mod |

Passes auxiliares: SmoothFlow escreve u0/u1 (os flows suavizados); SceneCut escreve u0 (a flag).
Depois de cada dispatch do mod, restaure **todo slot de CS que o mod alterou** (SRV, UAV, CB, sampler, shader) para o valor anterior, seguindo o salvar/restaurar que já existe em `TryInterceptDispatch`.

## Receita: nova chave `[LSFG4] Foo`
**Bool ou enum que o shader não lê:** adicione o campo em `ModConfig`, uma leitura com `GetPrivateProfileIntW`/`GetPrivateProfileStringW` em `LoadModConfigFromIni` junto às linhas `cfg.lsfg4_*`, e a chave no INI. Pule os passos 1, 2 e 4.

**Float que o shader lê:**
1. `include/lossless_types.h`: renomeie `Pad1` (ou `Pad2`, se `Pad1` já estiver em uso) de `LSFG4ParamsCB` para `Foo`.
2. HLSL: troque `float2 _Pad5` por `float Foo; float _Pad5;` (ou só remova, se os dois pads já estiverem em uso). **Sem padding livre:** acrescente 16 B (Foo + 3 pads) dos dois lados e mude o `static_assert` e o `TestAbiLayouts` para 48. O HLSL compila com `D3DCOMPILE_WARNINGS_ARE_ERRORS`.
3. `ModConfig`: `float lsfg4_foo = <default>;`. Em `LoadModConfigFromIni`: `cfg.lsfg4_foo = std::clamp(ReadIniFloat(ini, L"LSFG4", L"Foo", cfg.lsfg4_foo), min, max);`.
4. `UpdateParamsBuffer`: `p.Foo = config_.lsfg4_foo;`.
5. `ls2_lsfg4_mod.ini`: a chave com um comentário de uma linha.
6. `LSFG4Pipeline::SetParamsForTesting`: acrescente no fim `float foo = <valor neutro>`. O valor neutro é o que deixa a saída idêntica a antes da mudança, para os testes existentes não mudarem.
7. Se o clamp importar, adicione um `CHECK` em `TestSha256AndIniConfig`.

## Validação
1. Na raiz do repo: `cmake --build build && build/ls2_lsfg4_tests.exe`.
2. **Se a saída tiver `[SKIP] real-shader fidelity tests`**, o `Lossless_ori.dll`/`Lossless_orig.dll`/`Lossless.dll` não foi encontrado em `C:\Program Files (x86)\Steam\steamapps\common\Lossless Scaling\`. Nesse caso a mudança **não foi validada**: reporte como não verificada.
3. Os testes rodam no WARP (não Intel), então o caminho Intel (sem troca do 255, `IntelPerformanceFlow`) nunca é exercitado. Diga isso ao reportar.

Assertivas que precisam continuar passando (`tests/test_mod_core.cpp`):
| Teste | Assertiva |
|---|---|
| `TestLsfg4AgainstRealShader256` | `ConsistencyWeight=0` reproduz o Shader 256 (diferença < 1e-3); a saída robusta é finita |
| idem | consistência ligada: erro de candidato errado < 0.45 × Shader 256 |
| idem, movimento rápido ruidoso | consistência ligada e FlowSmoothing=0: soma dos erros < Shader 256 · FlowSmoothing=1: soma < 0.92 × Shader 256 · banda de borda do carro com FlowSmoothing=1 < 1.05 × Shader 256 |
| idem, scene cut | frames iguais = 0 · pan de câmera = 0 · frames sem relação = 1 |
| `TestLsfg4LumaPyramidAgainstShader255` | pyramid do mod = 255 com diferença ≤ 1 LSB; com luma em cache roda FastHalf e a saída é finita |
| `TestCbRingSafety` | `dynamic_cb_ring_` (`kRingSize` CBs dinâmicos, só no LSFG 4) só reaproveita um slot quando o mod tem a última referência |

Custo: na raiz do repo, `build/ls2_lsfg4_bench.exe [caminho\Lossless_ori.dll] shaders 1280 720 1920 1080`. Os 4 números de resolução só valem se forem passados juntos. A saída é a mediana em ms por adaptador, no stdout. Compare antes/depois **no mesmo adaptador**. Os números da V4.5 (GTX 1650: síntese ≈ 1.00 ms, Shader 256 ≈ 0.45 ms) servem só como ordem de grandeza.

Relatório de qualidade: copie o layout da tabela de `### V4.4` e preencha com a linha impressa por `TestLsfg4AgainstRealShader256` para cada velocidade (colunas: Shader 256 | LSFG4 sem smoothing | LogitSmoothing 0.5 | LogitSmoothing 1.0 | FlowSmoothing 1.0, mais a banda de borda do carro).

## Fatos fixos
- Ponteiros `ID3D11Resource*` guardados como identidade (`last_cut_frame0_`, `last_cut_frame1_`, `LumaHalfSlot::source`) nunca são derreferenciados.
- Intel iGPU: o 255 não é substituído. `IntelPerformanceFlow=1` faz o LSFG 3.1 usar a rede de fluxo óptico mais barata, "Performance" (280..302); a síntese continua lendo os flows por t2/t3.
- `LogitSmoothing` mediu cerca de 1% de ganho (V4.4) e fica em 0 por padrão.
- Gate do LSFG 5 (149 pares burst, 4 jogos, 2026-12-09): chroma/ordinal/divergência como features do seletor e a feature |Y − Y base| não ganharam nada no CV; ficaram fora. Custo no Iris Xe (339×188): seletor 0,58 ms vs LSFG 4 in-game 0,29 ms.
