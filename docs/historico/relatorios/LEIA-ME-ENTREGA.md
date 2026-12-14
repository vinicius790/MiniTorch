# Entrega — MiniTorch 5.1.0

> **Nota:** este arquivo é a nota de entrega da linha 5.1.0 e permanece como registro histórico. O estado da versão atual (10.0.1) está na seção 10.0.1 do `CHANGELOG.md` e em `docs/RELEASE_5_2_0.md`.

Esta pasta contém uma cópia de trabalho derivada do RAR `04-01-minitorch.rar`, evoluída para **MiniTorch 5.1.0**. O RAR original permanece intacto. A cópia conserva o histórico Git recebido e está na branch local `work/minitorch-roadmap-implementation`. Não houve push, publicação PyPI ou release remota.

## Leia nesta ordem

1. `../planos/PLANO_MESTRE_DESENVOLVIMENTO_EVOLUCAO.md` — análise, arquitetura, pesquisa, roadmap e estado de cada tarefa.
2. `RELATORIO_IMPLEMENTACAO_ROADMAP.md` — alterações de código, tarefas concluídas/parciais/condicionais e limitações.
3. `RELATORIO_TESTES_E_COBERTURA_5.1.0.md` — resultados segmentados e limites da cobertura; o relatório 5.0.0 permanece histórico.
4. `RELATORIO_BASELINE_MINITORCH.md` — snapshot original 1.1.0 e adendo de baseline 5.0.0.
5. `../../MIGRACAO_5.md` — mudanças de suporte e APIs para a linha 5.x.
6. `CHANGELOG.md` — resumo cronológico das mudanças.
7. `../manifests/INVENTARIO_ARQUIVO_MINITORCH.json` e `../manifests/MANIFESTO_SHA256_EXTRACAO.json` — referência da extração original, antes das alterações.

## Principais implementações 5.0.0

- Corrigida a acumulação de gradientes para microbatches com tamanhos diferentes, inclusive o último lote incompleto.
- Implementada retomada de samplers/DataLoader entre épocas por `state_dict`/`load_state_dict` e `save_state`/`load_state`, com NPZ+JSON sem pickle, validação, escrita atômica e restauração dos RNGs de transforms compatíveis.
- Documentadas/testadas convenções de subgradientes para pontos não diferenciáveis.
- Adicionados testes de invariantes de serialização e testes opcionais baseados em propriedades com Hypothesis.
- Adicionada matriz de testes em shards, cobertura branch-aware e gate de 95%.
- Adicionado harness pyperf e baseline smoke exploratório; nenhum kernel foi otimizado com base em dados não controlados.
- Atualizados metadados e suporte para Python ≥3.11; CI abrange 3.11–3.15 e versões mínima/atual de NumPy.
- Adicionados jobs CI para lint, segurança, verificação de tipos, build/instalação isolada, docs e workflow manual de benchmark.

## Validação local

- **683 testes coletados e aprovados em grupos/subprocessos**; o módulo opcional Hypothesis foi ignorado porque a dependência não estava instalada localmente.
- **33/33 casos de exemplos** (31 scripts mais dois testes auxiliares) aprovados em execuções separadas.
- **97% de cobertura branch-aware**, acima do gate de 95%.
- Referência API, `git diff --check`, `compileall` e sintaxe YAML dos workflows passaram.
- Consulte `RELATORIO_TESTES_E_COBERTURA_5.0.0.md` para a validação; wheel e sdist 5.0.0 são entregues como artefatos separados do ZIP.

A execução monolítica da matriz ultrapassa ocasionalmente o limite de 120 segundos do ambiente utilizado; as suites foram executadas em partições. Ruff, mypy, pip-audit, Hypothesis e pyperf, assim como Python 3.14/3.15 e NumPy 1.24.4/2.5.5, estão configurados como jobs/extras mas não foram verificados localmente. Não há remote Git para observar resultados de CI.

## Itens condicionais

Backends GPU/CuPy, ONNX, JIT/IR e autodiff de segunda ordem permanecem condicionais a hardware ou requisitos de interoperabilidade/arquitetura. Não foram adicionados artificialmente. Os 200 hashes da SPEC permanecem marcados como não verificáveis sem fonte/canonicalização.

## Preservação

SHA-256 do RAR original: `32a95679459310774561f2253a44f68d8ddcafc30a1ba4f432bd2023720dd41a`. O manifesto de extração representa o conteúdo original; os hashes de release da cópia 5.0.0 são fornecidos em `../manifests/MANIFESTO_RELEASE_5.0.0.json`.


## Expansão 5.1.0

A revisão atual acrescenta Adafactor, validação cruzada, MixUp/CutMix, blocos de visão e modelos ViT/U-Net/MobileNetV2, checkpoint de treino, adaptador opcional de Tokenizers e adaptador opcional Gymnasium. Os adaptadores externos são extras separados; NumPy continua como única dependência obrigatória de runtime. Consulte `docs/MIGRACAO_5_1.md`, `docs/guias/12`–`16` e `docs/REFERENCIAS_E_ECOSSISTEMA.md`.

## Validação 5.1.0

- 737 testes aprovados e 3 skips opcionais em execuções segmentadas; os 38 exemplos executáveis e dois testes auxiliares passaram em blocos independentes.
- 38 scripts de exemplo, além de dois testes auxiliares (40 casos), aprovados.
- A cobertura branch-aware 5.1.0 não foi medida; não reutilize o resultado 97% do relatório 5.0.0.
- Ruff/mypy/pip-audit/Hypothesis/pyperf e integração real Tokenizers/Gymnasium dependem dos extras/runner externo. A CI inclui jobs para essas verificações, sem resultado remoto observado aqui.
- Não foram implementados GPU/CuPy, ONNX genérico, JIT/IR ou higher-order autodiff; os itens continuam condicionais conforme o plano.
