# RELATÓRIO DE IMPLEMENTAÇÃO — MINITORCH 5.0.0

**Data:** 24/11/2026  
**Versão de origem no RAR:** 1.1.0  
**Versão aplicada à cópia:** 5.0.0  
**Branch local:** `work/minitorch-roadmap-implementation`  
**Commit-base preservado:** `bd58aa918f64b29c92d265df3d25c50d72c5fc7c`  
**RAR original:** preservado sem alterações.

> Este relatório descreve o que está implementado, o que foi executado e o que apenas foi configurado para validação externa. Não confundir configuração de CI com resultado remoto aprovado.

## 1. Resultado executivo

A cópia foi evoluída para `5.0.0` e recebeu alterações funcionais em treinamento e dados, ferramentas de verificação, documentação e CI. O runtime continua NumPy-only; Hypothesis, Ruff, pyperf, mypy e pip-audit são dependências de desenvolvimento/CI. Não foram adicionados backends GPU, ONNX, JIT ou dependências de tracking externo, pois esses itens estão condicionados a requisitos/hardware que não existem no escopo confirmado.

## 2. Estado por tarefa do plano

### Fase 0 — Baseline, proveniência e correções

| ID | Estado | Implementação/evidência |
|---|---|---|
| M0-01 | **Concluído** | RAR original preservado; extração/cópia separadas; inventário e SHA-256 da extração mantidos. |
| M0-02 | **Concluído** | `tests/__init__.py` vazio restaurado somente na cópia porque o HEAD Git o rastreava. |
| M0-03 | **Concluído com ressalva operacional** | 683 testes coletados e aprovados em grupos; um módulo Hypothesis ignorado por dependência ausente; execução monolítica excede limite local. |
| M0-04 | **Concluído** | Cobertura branch-aware acumulada: 97%; `coverage report --fail-under=95` aprovado. |
| M0-05 | **Concluído como transparência de proveniência** | `docs/SPEC.md` e índices deixam claro que os 200 hashes não têm derivação/canonicalização comprovadas; nenhum valor foi inventado. |
| M0-06 | **Concluído** | SECURITY e política de estabilidade coerentes com a linha 5.x. |
| M0-07 | **Concluído** | `load_exported` avisa que importação de `.py` executa código; docstring e referência de API sincronizadas. |
| M0-08 | **Concluído** | Acumulação de gradientes ponderada por número de amostras; regressão confirma equivalência do lote de 5 com microbatches `2 + 2 + 1`. |

### Fase 1 — Compatibilidade, toolchain e supply chain

| ID | Estado | Implementação/evidência |
|---|---|---|
| M1-01 | **Configurado; validação externa pendente** | CI inclui Python 3.11–3.15; localmente só Python 3.13.5. |
| M1-02 | **Concluído** | Python mínimo passou a 3.11 (`requires-python >=3.11`), classifiers e guia de migração atualizados; 3.10 não é suportado em 5.x. |
| M1-03 | **Configurado; validação externa pendente** | CI contempla NumPy 1.24.4 e 2.5.5; ambiente local possui 2.3.5. |
| M1-04 | **Configurado; lint externo pendente** | Ruff 0.17.6 fixado em `pyproject.toml`, pre-commit e CI; Ruff não está instalado localmente. |
| M1-05 | **Configurado; auditoria externa pendente** | `pip-audit==2.10.1` adicionado ao extra `security` e job CI. |
| M1-06 | **Concluído** | Wheel e sdist `5.0.0` construídos; wheel instalado em venv limpo e import/metadata/CLI conferidos. |
| M1-07 | **Configurado; CI remota pendente** | Checkout, setup-python e upload-artifact fixados por SHA completo; Dependabot semanal incluído. Não há remote para observar workflow. |
| M1-08 | **Configurado; type-check externo pendente** | mypy 2.4.0 configurado para `serialization.py` e `transforms.py`; mypy não está instalado localmente. |

### Fase 2 — Robustez matemática e casos-limite

| ID | Estado | Implementação/evidência |
|---|---|---|
| M2-01 | **Parcial (dependência externa)** | Hypothesis 6.170.17 no extra `dev`; módulo de testes import-skips quando não instalado. |
| M2-02 | **Implementado; execução pendente** | Propriedades para broadcasting, sum/mean, shape e geração de valores adicionadas; não executadas localmente sem Hypothesis. |
| M2-03 | **Implementado; execução pendente** | Propriedades de gradientes analíticos/gradcheck adicionadas; não executadas localmente sem Hypothesis. |
| M2-04 | **Concluído** | Testes de NPZ sem pickle, round-trip, corrupção e escrita atômica. |
| M2-05 | **Concluído** | Samplers/DataLoader com `state_dict`/`load_state_dict` e `save_state`/`load_state`; estado RNG/transforms compatíveis, fingerprint integrado, persistência JSON+NPZ sem pickle e restauração entre épocas. |
| M2-06 | **Concluído** | Convenções de subgradiente documentadas e testadas para ReLU, abs, clamp, max/min e maximum/minimum. |

### Fase 3 — Desempenho baseado em medição

| ID | Estado | Implementação/evidência |
|---|---|---|
| M3-01 | **Implementado; benchmark rigoroso pendente** | Harness pyperf para matmul, conv2d, pooling, atenção, softmax, cross-entropy e treino MLP; workflow manual disponível. pyperf não instalado localmente. |
| M3-02 | **Parcial** | Baseline smoke local com metadados em `docs/benchmarks/baseline-5.0.0-smoke.json`. Não é comparativo rigoroso. |
| M3-03 | **Adiado com justificativa** | Não foram feitas otimizações especulativas sem pyperf controlado antes/depois e regressão de correção. |
| M3-04 | **Parcial** | Casos de softmax/cross-entropy no harness; `tracemalloc` não cobre todas as alocações nativas de NumPy/BLAS. |

### Fase 4 — Extensões condicionais

| ID | Estado | Justificativa |
|---|---|---|
| M4-01 | **Condicional; não implementado** | Abstração de backend só se houver necessidade real de um segundo backend; hoje NumPy é o único runtime suportado. |
| M4-02 | **Condicional; não implementado** | CuPy/GPU exige hardware e CI GPU, ausentes neste ambiente. |
| M4-03 | **Condicional; não implementado** | Higher-order autodiff completa exigiria redesenho do backward; o plano não identificou requisito concreto. |
| M4-04 | **Condicional; não implementado** | ONNX depende de demanda de interoperabilidade e especificação de operadores exportáveis. |
| M4-05 | **Adiado** | JIT/IR/compilador não foi introduzido para preservar clareza pedagógica e evitar arquitetura sem caso de uso demonstrado. |

## 3. Alterações funcionais e ferramentas adicionadas

- `src/minitorch/training.py`: corrigida a ponderação de gradientes em acumulação de microbatches desiguais.
- `src/minitorch/data.py`: estado serializável de sampler/DataLoader; validação de configuração/dataset; RNG de transforms integrados; escrita atômica JSON+NPZ sem pickle; restauração entre épocas.
- `tests/test_training_data.py`: regressões para lotes incompletos, retomada, prefetch, transforms e estados inválidos.
- `tests/test_data_utils.py`: invariantes de serialização e falhas de arquivo.
- `tests/test_subgradients.py` e `docs/SUBGRADIENTS.md`: política numérica explícita nos pontos não diferenciáveis.
- `tests/test_properties_hypothesis.py`: propriedades opcionais para arrays e gradientes.
- `tools/test_matrix.py`: matriz de testes em shards e cobertura acumulada.
- `tools/bench_pyperf.py`: harness pyperf e modo smoke sem dependência adicional.
- `.github/workflows/ci.yml`: lint, matriz Python/NumPy, testes, cobertura, auditoria de dependências, type-check, build/instalação e docs.
- `.github/workflows/benchmarks.yml`: execução manual de benchmark e upload de JSON.
- `.github/dependabot.yml`: atualização semanal de Actions e pacotes Python.
- `pyproject.toml`, `CITATION.cff`, `src/minitorch/__init__.py`, `docs/API.md`, `CHANGELOG.md`: metadados da versão 5.0.0.

## 4. Validação final observada

Os resultados detalhados, contagens por grupo e valores do relatório de cobertura estão em [docs/historico/relatorios/RELATORIO_TESTES_E_COBERTURA_5.0.0.md](RELATORIO_TESTES_E_COBERTURA_5.0.0.md).

- **683 testes coletados e aprovados por grupos/subprocessos**; um módulo Hypothesis opcional foi ignorado porque `hypothesis` não estava instalado no ambiente local.
- **31 scripts de exemplo**, mais dois testes auxiliares: 33/33 aprovados em execuções separadas.
- **97% de cobertura branch-aware** no relatório acumulado; o gate de 95% passou.
- `python tools/gen_api_ref.py --check`: aprovado.
- `git diff --check`: aprovado.
- `python -m compileall -q src tests tools examples`: aprovado.
- Workflows CI, Benchmarks e Dependabot: YAML parseado com sucesso.
- O CLI será validado no venv isolado após o build do artefato desta versão.
- `pip check` do ambiente global reportou conflito alheio ao MiniTorch: `moviepy 2.2.1` requer `Pillow<12`, mas o ambiente possui `Pillow 12.3.0`; a validação de pacote é feita num venv separado.
- A execução monolítica da matriz excede ocasionalmente o limite de 120 s do ambiente da conversa; grupos e scripts foram executados separadamente.

## 5. Ferramentas/runtimes não observados localmente

Ruff, mypy, pip-audit, Hypothesis, pyperf, Python 3.14/3.15 e NumPy 1.24.4/2.5.5 não estão instalados neste ambiente. Os jobs de CI estão configurados para executar as respectivas verificações, mas não foi possível disparar/observar um pipeline remoto: o repositório extraído não contém remote configurado. Estes itens permanecem **configurados, ainda não verificados em CI externa**.

## 6. Integridade e preservação

- SHA-256 do RAR original: `32a95679459310774561f2253a44f68d8ddcafc30a1ba4f432bd2023720dd41a`.
- O arquivo original não foi alterado.
- `../manifests/MANIFESTO_SHA256_EXTRACAO.json` descreve a extração inicial; não é hash do projeto 5.0.0.
- Não houve push, publicação PyPI, criação de release remota nem implantação.
- Nenhum código de terceiros foi transplantado integralmente; as referências foram avaliadas por adequação e mantidas como links/referências quando copiar código violaria propósito, compatibilidade ou licença.


## 7. Implementação complementar da release 5.1.0

A revisão 5.1.0 amplia o projeto sem remover nenhum arquivo do ZIP recebido. Foram comparados os 547 caminhos originais e todos continuam presentes na árvore atual. As mudanças abaixo são adições ou atualizações sobre os arquivos existentes.

### 7.1 Código funcional

- `src/minitorch/optim/adafactor.py`: Adafactor com estados fatorados e validação de formatos.
- `src/minitorch/model_selection.py`: KFold, StratifiedKFold, GroupKFold e TimeSeriesSplit com gap/janela temporal.
- `src/minitorch/batch_augment.py`: BatchMixup, BatchCutMix e mixed_loss; entradas inteiras são promovidas para float antes da mistura.
- `src/minitorch/nn/vision.py` e `src/minitorch/models.py`: PatchEmbedding, StochasticDepth, convolução depthwise separável, InvertedResidual, VisionTransformer, U-Net e MobileNetV2.
- `src/minitorch/tokenizers.py`: adaptador opcional para tokenizer JSON Hugging Face, com lazy import e IDs preservados.
- `src/minitorch/rl/gymnasium_adapter.py`: adaptador opcional para API moderna Gymnasium, preservando `terminated` e `truncated`.
- `src/minitorch/training.py` e `src/minitorch/data.py`: retomada de treino/loader, estados dos RNGs e logger JSONL já integrados com testes.

### 7.2 Materiais e pipeline

- Guias `docs/guias/12`–`16`, catálogo de referências, migração 5.1, exemplos executáveis e referência automática de API foram ampliados.
- `pyproject.toml` expõe extras `[tokenizers]` e `[gymnasium]`; a dependência NumPy continua sendo a única dependência obrigatória de runtime.
- CI tem job `optional-integrations`, que instala `[dev,tokenizers,gymnasium]` e testa o round-trip real do tokenizer e o ambiente CartPole. A existência do job foi verificada no YAML; nenhum resultado de runner remoto foi observado nesta sessão.

### 7.3 Validação observada

| Grupo | Resultado |
|---|---:|
| core-autograd | 250 aprovados |
| nn-language | 132 aprovados |
| training-data-optim | 126 aprovados |
| specialized | 108 aprovados, 1 skip (Hypothesis ausente) |
| integration-docs | 81 aprovados, 2 skips (Tokenizers/Gymnasium reais ausentes) |
| examples | 40 aprovados (38 scripts + 2 auxiliares) |
| **Total** | **737 aprovados, 3 skips** |

Os resultados são segmentados. A execução integral em um só processo não foi usada como critério de contagem. A cobertura de 97% registrada no relatório 5.0.0 não é atribuída à 5.1.0; a cobertura branch-aware da nova release deve ser recalculada no runner com o extra `dev`. Ruff, mypy, pip-audit, Hypothesis e pyperf não estão instalados no ambiente local atual.

### 7.4 O que não foi falsamente declarado

- Não foram implementados GPU/CUDA/CuPy, ONNX genérico, JIT/IR nem autodiff de ordem superior; permanecem M4 condicionais.
- O tokenizer real e Gymnasium real têm testes e job dedicados, mas os pacotes não estão instalados localmente; somente seus contratos foram testados localmente.
- Não foi feita otimização especulativa dos kernels sem benchmark formal pyperf.
- Não houve push, publicação PyPI ou release externa.
