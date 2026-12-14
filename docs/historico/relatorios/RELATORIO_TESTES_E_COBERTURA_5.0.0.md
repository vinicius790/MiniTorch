# Relatório de testes e cobertura — MiniTorch 5.0.0

**Data:** 24/11/2026  
**Python local:** 3.13.5  
**NumPy no ambiente de teste:** 2.3.5  
**Comando de cobertura:** `python -m coverage report --show-missing --fail-under=95`

## Resultado da suíte segmentada

| Grupo | Resultado |
|---|---:|
| `core-autograd` | 250 aprovados |
| `nn-language` | 132 aprovados |
| `training-data-optim` | 91 aprovados |
| `specialized` | 108 aprovados; módulo opcional Hypothesis ignorado na coleta |
| `integration-docs` | 69 aprovados |
| `examples` | 33 aprovados (31 scripts + 2 verificações auxiliares) |
| **Total** | **683 aprovados; 1 módulo opcional ignorado** |

Os módulos e exemplos foram executados por grupos/subprocessos menores para manter as falhas localizáveis. A execução monolítica da matriz excedeu ocasionalmente o limite de 120 segundos do ambiente da conversa; isso não é apresentado como uma execução integral concluída.

## Cobertura acumulada por branches

| Indicador | Resultado |
|---|---:|
| Instruções | 9.885 |
| Instruções não cobertas | 187 |
| Branches | 2.660 |
| Branches parcialmente cobertos | 181 |
| **Cobertura total reportada** | **97%** |
| Gate configurado | 95% |
| Resultado do gate | **Aprovado** |

A cobertura foi acumulada entre shards com `pytest-cov`, `--cov-branch` e `--cov-append`; o relatório final passou o limite de 95%. A tabela de cobertura por módulo mostra áreas que ainda merecem testes adicionais, sobretudo `data.py`, `mnist_data.py`, `train_mnist.py`, `utils/checkpoint.py` e alguns módulos de `nn`/otimização. Cobertura global não significa que todas as linhas ou todos os ramos estejam cobertos.

## Limitações de ambiente

- `hypothesis` não estava instalado localmente; o módulo de property tests usa `pytest.importorskip` e foi ignorado na coleta. O extra `dev` e a CI instalam Hypothesis para executar essas propriedades no runner.
- Ruff, mypy, pip-audit e pyperf não estavam instalados localmente. Seus extras e jobs estão configurados, mas nenhum resultado remoto pode ser afirmado sem remote/workflow executado.
- Python 3.14/3.15 e NumPy 1.24.4/2.5.5 estão na matriz de CI, mas não foram testados neste ambiente.

## Outros checks

- Referência da API: `python tools/gen_api_ref.py --check` — aprovado.
- Espaçamento/diff: `git diff --check` — aprovado.
- Compilação de fontes: `python -m compileall -q src tests tools examples` — aprovado.
- Sintaxe YAML: CI, workflow Benchmarks e Dependabot — parseados com sucesso.
- Build: wheel e sdist 5.0.0 construídos; sdist convertido em wheel com sucesso.
- Instalação isolada: wheel 5.0.0 instalado em venv separado; importação, `py.typed` e `python -m minitorch info` — aprovados.
