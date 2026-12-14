# Validação e estado operacional — MiniTorch 5.1.0

**Revisão:** 26/11/2026  
**Ambiente:** Python 3.13.5 · NumPy 2.3.5 · pytest 9.0.2 · pytest-cov 7.0.0 · coverage 7.13.3  
**Base:** ZIP `MiniTorch_5.1.0_PLANO_MESTRE_APLICADO_COMPLETO.zip`, extraído em cópia de trabalho.  
**Estratégia:** matriz em grupos; exemplos em subprocessos independentes, chunks estáveis e timeout por script.

## 1. Resultados dos testes automatizados

| Partição pytest | Aprovados | Ignorados | Observação |
|---|---:|---:|---|
| `core-autograd` | 250 | 0 | Tensor, operações, autograd, gradchecks e regressões. |
| `nn-language` | 132 | 0 | Redes neurais, atenção, RNN, LLM e modelos. |
| `training-data-optim` | 126 | 0 | Dados, treinamento, otimização e expansões M5. |
| `specialized` | 108 | 1 | Hypothesis não instalado; o módulo opcional foi ignorado. |
| `integration-docs` | 92 | 2 | Integrações upstream reais Tokenizers/Gymnasium não instaladas; contratos locais passaram. |
| `tests/test_examples.py` | 2 | 0 | Catálogo dos exemplos e CLI em CP1252 estrito. |
| **Total de casos pytest** | **710** | **3** | Os skips não são somados às aprovações. |

## 2. Exemplos executáveis

**38 de 38 scripts aprovados**, executados em subprocessos isolados, console CP1252 estrito, chunks `examples-00` a `examples-12` e timeout individual configurável. Os exemplos `gymnasium_adapter.py` e `huggingface_tokenizer.py` informam corretamente como instalar os extras ausentes; isso valida o modo sem dependência, não a integração upstream real.

`tools/test_matrix.py` chama `tools/run_examples.py`; em execuções muito longas, cada chunk pode ser disparado separadamente sem perder seu identificador original. A execução longa única ultrapassou o limite de tempo da sessão em algumas tentativas, por isso os chunks foram observados separadamente. Nenhum chunk foi omitido da validação final.

## 3. Cobertura branch-aware 5.1.0

**96% — gate local de 95% aprovado.**

O arquivo `.coverage` foi iniciado limpo e acumulou os grupos de pytest e os 38 exemplos da mesma revisão. O relatório completo está em `docs/COVERAGE_BRANCH_5_1_0_2026-11-26.md`.

| Métrica | Resultado |
|---|---:|
| Statements | 10.722 |
| Statements não cobertos | 303 |
| Branches | 2.974 |
| Branches parciais | 263 |
| Cobertura total | 96% |

A medição usou coverage 7.13.3, inferior ao mínimo declarado no extra `dev` (7.17.5). O gate local passou com a versão disponível, mas a mesma validação deve ser repetida no ambiente completo e em CI. Os 97% históricos pertencem à versão 5.0.0 e não foram reutilizados.

## 4. Verificações adicionais

- `python tools/gen_api_ref.py --check`: executado e aprovado.
- `python -m compileall -q src tests tools examples`: executado e aprovado.
- `git diff --check`: executado e aprovado antes do congelamento da entrega.
- `python tools/test_matrix.py --group integration-docs --no-coverage`: 92 aprovados e 2 skips opcionais.
- `python -m pytest -q tests/test_examples.py`: 2 aprovados.
- Os 38 scripts passaram em chunks 0–12 com `tools/run_examples.py`; com `--coverage`, todos contribuíram para o mesmo arquivo `.coverage`.
- Wheel 5.1.0 e sdist 5.1.0 reconstruídos a partir da árvore atual usando pip/setuptools backend sem rede.
- Wheel instalado em alvo isolado e sdist instalado em alvo isolado com `--no-index --no-deps`; versão, `py.typed` e `python -m minitorch info` passaram nos dois.
- Sdist inspecionado: contém `PLANO_MESTRE_MINITORCH_5.1.0_EXPANDIDO.md *(não incluído nesta versão do repositório)*`, guias 17–19, testes e código de validação.
- `python tools/bench_pyperf.py --smoke`: baseline exploratório arquivado em `docs/benchmarks/baseline-5.1.0-smoke-2026-11-26.json`; não é comparação de desempenho rigorosa.

## 5. Bloqueios externos e limites

O ambiente não conseguiu resolver DNS para instalar os extras. Permaneceram indisponíveis: Hypothesis, Ruff, mypy, pyperf, pip-audit, Tokenizers e Gymnasium. Além disso, pytest 9.0.2 está abaixo do mínimo configurado (`>=9.2,<10`) e coverage 7.13.3 abaixo de `>=7.17.5,<8`. As ferramentas e jobs estão configurados, mas suas verificações não são declaradas como executadas localmente.

Não havia remote Git configurado nem runner remoto acessível; por isso, Python 3.11/3.12/3.14/3.15, Windows, NumPy mínimo/atual, Ruff, mypy, pip-audit e integrações reais ainda precisam ser observados em CI. A configuração de um workflow não equivale ao seu resultado.

O smoke benchmark não substitui pyperf multiprocesso. Nenhuma otimização de kernel foi introduzida sem evidência formal. Os itens M4 (backend abstrato, GPU/CuPy, higher-order autodiff, ONNX e JIT/IR) continuam condicionais e não foram simulados como concluídos.

## 6. Estado de execução do plano

| Fase | Estado verificado nesta revisão |
|---|---|
| M0 — integridade, baseline e correções | Aplicada na cópia; caminhos de origem preservados; matriz e runner rastreáveis. |
| M1 — compatibilidade, toolchain e supply chain | CI/extras configurados; wheel e sdist locais construídos e instalados; lint/types/security/matriz externa pendentes. |
| M2 — propriedades e invariantes | Testes determinísticos aprovados; Hypothesis configurado, mas não executado sem extra. |
| M3 — profiling e desempenho | Harness e smoke presentes; pyperf rigoroso pendente; kernels não otimizados especulativamente. |
| M4 — expansões arquiteturais | Condicionais por decisão do próprio plano; exigem caso de uso, proposta e ADR. |
| M5 — expansão funcional 5.1.0 | Implementações, testes, exemplos e guias presentes; integrações reais opcionais aguardam extras. |

## 7. Comandos de reprodução

Execute da raiz do repositório:

```bash
python tools/test_matrix.py --no-coverage
python tools/test_matrix.py --coverage --fail-under 95
python tools/run_examples.py --chunk-index 0 --coverage
python tools/gen_api_ref.py --check
python -m compileall -q src tests tools examples
python tools/bench_pyperf.py --smoke --output docs/benchmarks/local-smoke.json
```

Para uma execução segmentada de cobertura, inicie com um grupo sem `--append-coverage`; todos os grupos e chunks seguintes devem usar `--append-coverage`. Gere o relatório somente após o último shard. Não misture `.coverage` de revisões distintas.
