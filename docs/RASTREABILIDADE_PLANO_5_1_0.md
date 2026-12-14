# Rastreabilidade da aplicação do Plano Mestre — MiniTorch 5.1.0

**Base:** MiniTorch 5.1.0 recebido e expandido em 26/11/2026.  
**Fonte normativa:** `PLANO_MESTRE_MINITORCH_5.1.0_EXPANDIDO.md *(não incluído nesta versão do repositório)*`.  
**Regra:** implementação existente e teste aprovado são coisas distintas de job
configurado, integração ignorada ou iniciativa condicional.

## 1. Estado resumido por fase

| Fase | Requisitos | Estado da cópia | Evidência primária | Limite/pendência |
|---|---|---|---|---|
| M0 | Preservação, inventário, baseline e correções de confiança | Implementada na cópia | `docs/historico/manifests/INVENTARIO_ARQUIVO_MINITORCH.json`, `docs/historico/manifests/MANIFESTO_SHA256_EXTRACAO.json`, `tools/test_matrix.py`, `tools/run_examples.py`, `tests/test_matrix_tool.py`, `tests/test_examples_runner.py`, `docs/VALIDACAO_5_1_0.md` | Repetir baseline no CI remoto após disponibilizar remote/runners. |
| M1 | Python/NumPy, Ruff, mypy, pip-audit, build e supply chain | Configurada; build local parcial | `pyproject.toml`, `.github/workflows/ci.yml`, `.pre-commit-config.yaml`, `dependabot.yml`, `MANIFEST.in` | Ruff, mypy, pip-audit e versões alternativas dependem de extras/CI; sdist install é gate adicional da entrega. |
| M2 | Propriedades, gradientes, serialização e RNG | Implementação e testes presentes | `tests/test_properties_hypothesis.py`, `test_gradcheck_ops.py`, `test_subgradients.py`, `test_expansion_training_checkpoint.py` | Hypothesis não instalado localmente; executar em CI/ambiente `dev`. |
| M3 | Harness, baseline e otimização medida | Harness e smoke presentes | `tools/bench_pyperf.py`, `docs/benchmarks/` | pyperf rigoroso não executado; kernels não são otimizados sem evidência. |
| M4 | Backend extra, GPU, higher-order, ONNX, JIT/IR | Condicional, não implementada | ADR-004 e seção 30 do plano | Exige requisito, proposta e ADR específico; não é pendência acidental. |
| M5 | APIs funcionais 5.1.0 | Implementada | `src/minitorch/`, `tests/test_expansion_*.py`, guias 12–19 | Tokenizers/Gymnasium reais exigem extras; testes simulados não substituem integração. |

## 2. Rastreabilidade das tarefas M0

| ID | Implementação/arquivo | Teste ou evidência | Estado |
|---|---|---|---|
| M0-01 | Inventário, SHA da origem e cópia isolada | `docs/historico/manifests/INVENTARIO_ARQUIVO_MINITORCH.json`; manifesto de extração; hashes da entrega | Aplicado na cópia; origem mantida fora da árvore de trabalho. |
| M0-02 | `tests/__init__.py` restaurado na cópia | comparação com HEAD incluído e inventário | Aplicado; divergência histórica preservada no relatório. |
| M0-03 | Matriz segmentada em `tools/test_matrix.py` | `_validate_matrix()` e suites por grupo | Aplicado; execução monolítica não é requisito para evidência segmentada. |
| M0-04 | Cobertura branch-aware por shards e exemplos | `docs/COVERAGE_BRANCH_5_1_0_2026-11-26.md` | 96% com 10.722 statements/303 não cobertos e 2.974 branches/263 parciais; repetir com coverage mínimo de `dev` e CI. |
| M0-05 | Política honesta dos hashes FNV de `docs/SPEC.md` | `docs/README.md`, `README.md`, testes de documentação | Derivação ainda não verificada; não afirmar integridade da fixture. |
| M0-06 | Política 5.x alinhada ao SemVer | `SECURITY.md`, `docs/ESTABILIDADE.md` | Aplicado. |
| M0-07 | Aviso de execução de export `.py` | `SECURITY.md`, `export.py`, guias/API | Aplicado; export não é sandbox. |
| M0-08 | Ponderação de microbatches desiguais | `training.py`, `tests/test_training_data.py` | Aplicado; contrato de perdas médias documentado. |

## 3. Rastreabilidade das tarefas M1

| ID | Arquivos/controle | Estado | Como concluir |
|---|---|---|---|
| M1-01 | CI Python 3.11–3.15 e Windows 3.13 | Configurado | Observar jobs verdes em runner remoto. |
| M1-02 | `requires-python >=3.11`, classifiers e docs | Aplicado | Revisitar somente em decisão de suporte futura. |
| M1-03 | Jobs NumPy 1.24.4 e 2.5.5 | Configurado | Observar os jobs com combinações compatíveis. |
| M1-04 | Ruff 0.17.6 em pyproject/pre-commit/CI | Configurado | Executar `ruff check .` e `ruff format --check .`. |
| M1-05 | `pip-audit` em extra `security` e job | Configurado | Executar e triar advisories no momento da release. |
| M1-06 | Build wheel/sdist e instalação isolada | Verificado localmente pelo backend setuptools | Wheel e sdist reconstruídos e instalados em alvos isolados sem rede; import, versão, `py.typed` e CLI passaram. CI deve repetir com `python -m build`. |
| M1-07 | Actions pinadas por SHA e Dependabot | Configurado | Observar CI; revisar upgrades propostos. |
| M1-08 | Escopo mypy restrito e workflow dedicado | Configurado | Executar o type-check e ampliar escopo gradualmente. |

## 4. Rastreabilidade das tarefas M2/M3

| ID | Código/testes | Estado | Limite |
|---|---|---|---|
| M2-01 | Extra `dev` com Hypothesis | Configurado | Biblioteca não instalada no ambiente local da revisão. |
| M2-02 | Propriedades de broadcast e sum/mean | Implementado | Executar módulo Hypothesis com versão fixada. |
| M2-03 | Propriedades de gradientes + gradchecks existentes | Implementado/configurado | Hypothesis externo pendente; gradchecks determinísticos são executados. |
| M2-04 | Serialização NPZ, corrupção, atomicidade | Implementado | Testes locais em `test_data_utils.py` e checkpoint. |
| M2-05 | Estado RNG/samplers/DataLoader | Implementado | Garantia explicitamente limitada à fronteira de época. |
| M2-06 | Convenções de subgradiente | Implementado | `docs/SUBGRADIENTS.md` e `test_subgradients.py`. |
| M3-01 | `tools/bench_pyperf.py` e workflow manual | Implementado/configurado | pyperf real ausente no ambiente. |
| M3-02 | Baseline JSON smoke | Implementado | Exploratório; não comparável como benchmark formal. |
| M3-03 | Otimização de kernels | Adiado corretamente | Requer hotspot, hipótese e medição antes/depois. |
| M3-04 | Memória softmax/cross-entropy | Parcial | `tracemalloc` não cobre buffers nativos NumPy/BLAS integralmente. |

## 5. Rastreabilidade M5: expansão funcional

| Recurso | API/código | Testes | Guia/exemplo | Estado |
|---|---|---|---|---|
| Adafactor | `optim.Adafactor` | `test_expansion_optimizer_vision.py`, `test_optim_extra.py` | Guia 15; `adafactor_regression.py` | Aplicado. |
| Seleção de modelos | `KFold`, `StratifiedKFold`, `GroupKFold`, `TimeSeriesSplit` | `test_expansion_model_selection.py` | Guia 13; `cross_validation.py` | Aplicado. |
| MixUp/CutMix | `BatchMixup`, `BatchCutMix`, `mixed_loss` | `test_expansion_batch_augment.py` | Guia 13; `mixup_cutmix.py` | Aplicado. |
| Visão moderna | blocos vision, ViT, U-Net, MobileNetV2 | `test_expansion_optimizer_vision.py`, `test_models_text.py` | Guia 12; `vision_architectures.py` | Aplicado; sem pesos pré-treinados. |
| Checkpoints completos | `TrainingCheckpoint`, save/load, `JSONLLogger` | `test_expansion_training_checkpoint.py` | Guias 14/19; `resumable_training.py` | Aplicado; retomada entre épocas. |
| Tokenizers | `HuggingFaceTokenizer` | `test_expansion_optional_adapters.py` | Guia 16; `huggingface_tokenizer.py` | Contrato estrutural validado; integração upstream pendente do extra. |
| Gymnasium | `GymnasiumAdapter` | `test_expansion_optional_adapters.py` | Guias 10/16; `gymnasium_adapter.py` | Contrato estrutural validado; CartPole real pendente do extra. |

## 6. Regras de manutenção e prova

- Cada alteração de produção deve apontar teste e documento correspondentes.
- Cada módulo de teste deve pertencer exatamente a uma partição de `GROUPS`;
  `_validate_matrix()` protege ausentes, duplicados e caminhos obsoletos.
- Cada exemplo (38/38 aprovados nesta revisão) é executado por `tools/run_examples.py` em processo isolado e com
  `PYTHONIOENCODING=cp1252:strict`; timeout é aplicado por script para que uma
  demonstração não bloqueie a matriz. Os subprocessos também contribuem para a
  cobertura quando `--coverage` está ativo.
- Skips são registrados separadamente dos aprovados e exigem razão verificável.
- Cobertura de uma revisão usa o mesmo arquivo `.coverage` para todos os shards;
  não se misturam branches, revisões ou versões.
- Smoke benchmark nunca é citado como resultado de pyperf rigoroso.
- M4 só avança por proposta e ADR aprovados.

## 7. Evidência adicional — revisão de 26/11/2026

- Testes pytest: 710 aprovados e 3 skips; `integration-docs` 92/2 skips; exemplos executáveis: 38/38; testes auxiliares de catálogo/CLI: 2/2.
- O runner `tools/run_examples.py` foi integrado a `tools/test_matrix.py`, com IDs estáveis, processo por script, CP1252 estrito, timeout e suporte a `coverage run --append`.
- Cobertura acumulada da revisão: 96%, no mesmo `.coverage` para shards e exemplos.
- Wheel e sdist reconstruídos e instalados em alvos isolados; o sdist contém o plano expandido integral.
- `docs/VALIDACAO_5_1_0.md` e `docs/historico/relatorios/RELATORIO_TESTES_E_COBERTURA_5.1.0.md` registram o ambiente e os bloqueios.

## 8. Próxima execução necessária

1. Criar ambiente limpo e instalar `.[dev,security,tokenizers,gymnasium]`.
2. Executar lint, format, type-check e pip-audit.
3. Executar a matriz completa e cobertura branch-aware com versões mínimas
   declaradas em `pyproject.toml`.
4. Executar integrações Tokenizers/Gymnasium com as bibliotecas reais.
5. Observar a matriz Python/NumPy/Windows em CI externa.
6. Instalar wheel e sdist em ambientes limpos e arquivar logs.
7. Executar pyperf rigoroso em runner estável; apenas então reavaliar M3-03/M3-04.

Nenhum dos itens acima deve ser marcado como aprovado antes da execução
correspondente. A ausência de acesso a DNS/remote/runners deve aparecer no
relatório como bloqueio externo, não como falha funcional nem como aprovação.
