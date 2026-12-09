---
trigger: always_on
description: Regras do projeto LS2 / LSFG 4 (mod do Lossless Scaling)
---
# Regras do projeto

- Contexto completo: `HANDOFF_PROMPT.md`; mapas curtos dos pipelines: `.claude/skills/lsfg4-framegen/SKILL.md` e `.claude/skills/ls2-upscaling/SKILL.md` (leia só o que tocar no assunto).
- Responda em português; código, comentários e docs em inglês. Nada de `.md` de resumo/relatório sem pedido.
- Build/teste: `rtk cmake --build build` e `build\ls2_lsfg4_tests.exe` (exige `ALL TESTS PASSED.` e nenhum `[SKIP]`). Custo: `build\ls2_lsfg4_bench.exe "<Lossless_ori.dll>" shaders 678 376 678 376` (tamanho do fluxo no jogo; meça sempre na Iris Xe).
- Qualidade do LSFG: só vale contra o gabarito real (`FlowCapture=N` + `tools\analyze_flow_dump.py`). Nunca escolha fluxo por consistência e meça com consistência.
- Nunca leia `.dds`, `telemetry.csv`, `mod.log` ou `graph.json` inteiros: use `grep`/`head` ou o script de análise.
- Peça permissão antes de instalar (`powershell -ExecutionPolicy Bypass -File .\tools\install.ps1`), commitar ou dar push.
- O Claude Code trabalha nesta mesma pasta: combine com o usuário quem edita quais arquivos e faça commit antes de passar a vez.
- Após mudanças estruturais: `rtk graphify update . --force`.
