---
description: Atualiza o grafo de código local do Graphify apenas nos arquivos de código-fonte
---
// turbo
1. Atualize o grafo local do código-fonte ignorando builds, binários e assets (via `.graphifyignore`):
```powershell
rtk graphify update . --force
```
