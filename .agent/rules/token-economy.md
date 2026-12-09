---
trigger: always_on
description: Diretrizes permanentes de economia extrema de tokens e contexto
---
# Regra Permanente de Economia de Tokens

- **Uso Obrigatório do RTK:** Sempre que executar comandos verbosos no terminal (`git status`, `git diff`, `git log`, builds, testes, `cargo`, `npm`, `dotnet`, `pytest`, `ls`, `find`, `cmake`, `ctest`), prefixe com `rtk` (ex: `rtk git diff`, `rtk cmake --build build`) para comprimir a saída antes de entrar no contexto.
- **Artifacts Ultra-Enxutos:** Ao gerar `task.md`, `implementation_plan.md` ou `walkthrough.md`, use apenas bullet points curtos (máximo de 10 a 15 linhas por arquivo). Proibido escrever textos longos, resumos redundantes ou documentação extra não solicitada.
- **Proibição de Leitura Cega de Cenas/Assets:** Nunca leia arquivos inteiros de cena, prefab, tilemap ou JSON grande (`.tscn`, `.tres`, `.prefab`, `.unity`, `graph.json`). Use busca direcionada (`grep -n`) ou leia apenas o trecho exato de linhas necessárias.
- **Navegação pelo Grafo Primeiro:** Antes de varrer o repositório com buscas globais, consulte o grafo gerado pelo Graphify (`graphify-out/GRAPH_REPORT.md`, `graphify explain "<Símbolo>"`, `graphify path "<A>" "<B>"`) para localizar exatamente o script e a função relevantes.
- **Agrupamento de Comandos (Batching):** Agrupe verificações e comandos sequenciais de terminal em uma única chamada usando `&&` ou `;` para gastar menos turnos.
- **Anti Over-Engineering:** Implemente sempre a solução mais simples compatível com a arquitetura atual do projeto. Não crie abstrações, managers genéricos ou refatorações fora do escopo pedido.
- **Economia de Browser/Visual:** Nunca acione o Browser Subagent nem tire capturas de tela da interface/jogo, a menos que o usuário peça explicitamente.
