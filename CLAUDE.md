# CLAUDE.md

Projeto: mod LS2 / LSFG 4 para Lossless Scaling — C++ (CMake, `src/` `include/` `tests/`), shaders HLSL (`shaders/`), hook de UI em C# (`ui_hook/`), scripts PowerShell (`tools/`).

## Economia extrema de resposta
- Seja direto e conciso. Proibido criar `.md` de resumo, relatório ou documentação extra sem pedido explícito.

## Proibição de leitura cega de cenas/assets
- NUNCA use `Read`/`cat` em arquivos inteiros de cena, prefab, tilemap ou dados serializados grandes (`.tscn`, `.tres`, `.prefab`, `.unity`, `.json` de mapas, logs, `build/`).
- Para inspecioná-los use só `grep -n` ou `head -n 40` via bash.

## Command batching (Regra Toki)
- Nunca rode vários comandos bash em turnos separados. Agrupe verificação, listagem e criação numa linha com `&&` ou `;`.

## Anti over-engineering (Regra Ponytail)
- Antes de codar, escolha a implementação mais simples que resolve o problema na arquitetura atual.
- Sem abstrações, sistemas genéricos ou singletons extras sem pedido.

## Navegação guiada
- Antes de buscas globais, consulte o grafo: `graphify-out/GRAPH_REPORT.md` (`head -n 60`),
  `graphify explain "Simbolo"`, `graphify path "A" "B"`.
- Após mudanças estruturais: `graphify update .` (respeita `.graphifyignore`).
- Saída de terminal passa pelo RTK (hook global `rtk hook claude`).

## Build/teste
- Build: `cmake --build build` · Testes: `build/ls2_lsfg4_tests.exe`.
