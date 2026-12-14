# Rastreabilidade da release MiniTorch 5.2.0

Este documento liga as entregas M6 do adendo do Plano Mestre 5.2.0 *(documento não incluído nesta versão do repositório)* a código, testes e evidências. “Implementado” significa que o código e os testes locais existem; não significa que todos os ambientes externos foram validados.

| Requisito | Implementação | Testes / evidência | Estado nesta revisão |
|---|---|---|---|
| M6-01 — semeadura coordenada | `src/minitorch/reproducibility.py::seed_everything` | `tests/test_reproducibility_experiment.py::test_seed_everything_covers_python_numpy_minitorch_and_module_rngs` | Implementado; Python 3.13.5 / NumPy 2.3.5 local. |
| M6-02 — captura/restauração RNG transacional | `capture_rng_state`, `restore_rng_state`, `reproducibility_context` | testes de replay, rollback e restauração de contexto em `tests/test_reproducibility_experiment.py` | Implementado e testado; concorrência com globais compartilhados não é suportada. |
| M6-03 — execução auditável offline | `src/minitorch/experiment.py::ExperimentRun` | manifesto, SHA-256, status de falha, bloqueio de traversal em `tests/test_reproducibility_experiment.py` | Implementado e testado localmente. |
| M6-04 — RNG no checkpoint | `src/minitorch/training.py`; campo `rng_state`, fallback legado 5.1.x | `tests/test_expansion_training_checkpoint.py` | Implementado; leitura legada coberta por teste. |
| M6-05 — validação do treino/callbacks | `src/minitorch/training.py` | `tests/test_training_data.py` e `tests/test_expansion_training_checkpoint.py` | Implementado para os parâmetros listados no adendo; não implica validação de todo argumento customizado de usuário. |
| M6-06 — restore atômico de otimizadores | `src/minitorch/optim/optimizer.py`, `adafactor.py` | `tests/test_optim.py`, `tests/test_optim_extra.py` | Implementado; validação do mapeamento de parâmetros e serialização NPZ de `None`. |
| M6-07 — robustez SGD/LBFGS | `src/minitorch/optim/sgd.py`, `lbfgs.py` | regressões em `tests/test_optim.py` e `tests/test_optim_extra.py` | Implementado; busca Armijo restaura parâmetros se nenhum passo é aceito. |
| M6-08 — diagnóstico local | `src/minitorch/__main__.py`, `doctor` | `tests/test_doctor_cli.py`; `python -m minitorch doctor --json` | Implementado; detecta apenas o ambiente visível, não executa auditoria de supply chain. |
| M6-09 — fluxos completos | `projects/*/train.py` e README por projeto | `tests/test_reference_projects.py` | Cinco projetos smoke-tested; dados de imagem/série/texto são sintéticos ou demonstrativos. |
| M6-10 — documentação e release | `README.md`, `CHANGELOG.md`, `docs/guias/20–21`, `docs/MIGRACAO_5_2.md`, `docs/RELEASE_5_2_0.md`, `MODEL_CARD.md` | `tests/test_docs.py`, `tests/test_release_metadata.py`, `tools/gen_api_ref.py --check` | Implementado; release classificada como Beta. |

## Verificações locais registradas — 26/11/2026

- Matriz pytest por grupos: **750 testes distintos aprovados, 3 skips** (Hypothesis, Tokenizers e Gymnasium ausentes no ambiente local). A partição `examples` contém dois testes auxiliares de catálogo/CLI; seus checks foram reexecutados por chunk, mas contam como dois casos distintos.
- Scripts de demonstração: **38/38 aprovados**, executados em 13 chunks e subprocessos independentes.
- Projetos de referência: 16 testes (cinco pipelines smoke, parser CSV, cinco `--help` e cinco casos de parâmetros inválidos) incluídos no total de 750.
- Cobertura acumulada com os shards pytest e exemplos: 11.110 statements, 10.734 linhas cobertas, 3.152 branches, 2.818 branches cobertos, 308 parciais. A cobertura combinada reportada é 95,02%; cobertura de linhas é 96,62% e cobertura de branches é 89,40%.
- A execução local usou coverage.py 7.13.3, abaixo de `coverage>=7.17.5` declarado no extra `dev`; portanto a medição é evidência diagnóstica, não substitui o gate oficial com a versão declarada.
- `pytest` local 9.0.2 também está abaixo de `pytest>=9.2` no extra `dev`. A suíte foi executada com a versão disponível, sem instalar pacotes externos.
- Python local 3.13.5 e NumPy 2.3.5. A matriz 3.11–3.15, NumPy mínimo/atual, Windows, Ruff, mypy, pip-audit, Hypothesis, pyperf formal e integrações upstream precisam de CI/ambiente com os extras.
- Os cinco projetos usam dados sintéticos por padrão. O projeto tabular também aceita CSV local com colunas numéricas; o usuário é responsável por licença, qualidade, proveniência e protocolo do dataset.

## Como reproduzir

```bash
python tools/test_matrix.py --no-coverage
python tools/run_examples.py --chunk-index 0
python -m minitorch doctor --json
python tools/gen_api_ref.py --check
python -m compileall -q src tests tools examples projects
```

Para a cobertura agregada, instale o extra `dev` especificado no `pyproject.toml` e execute `python tools/test_matrix.py --coverage --fail-under 95` em um ambiente que cumpra as versões mínimas. Os resultados locais desta revisão foram acumulados por shards; não se afirma que uma chamada monolítica da suíte foi concluída.
