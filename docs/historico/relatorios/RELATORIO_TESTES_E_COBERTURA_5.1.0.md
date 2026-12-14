# Relatório de testes — MiniTorch 5.1.0

**Data:** 24/11/2026  
**Python:** 3.13.5  
**NumPy no ambiente principal de testes:** 2.3.5  
**Pytest:** 9.0.2  
**Estratégia:** `tools/test_matrix.py`, grupos isolados e exemplos em shards.

## Resultado da matriz local

| Grupo | Aprovados | Ignorados | Motivo do skip |
|---|---:|---:|---|
| `core-autograd` | 250 | 0 | — |
| `nn-language` | 132 | 0 | — |
| `training-data-optim` | 126 | 0 | — |
| `specialized` | 108 | 1 | `Hypothesis` não está instalado localmente; extra `dev`/CI o instala. |
| `integration-docs` | 81 | 2 | `tokenizers` e `gymnasium` reais não estão instalados localmente. |
| `examples` | 40 | 0 | 38 scripts executáveis + existência dos exemplos + teste de ajuda CP1252. |
| **Total** | **737** | **3** | **740 itens contabilizados** |

Os testes de contrato dos adaptadores Tokenizers/Gymnasium passaram usando backends/ambientes simulados. Os dois testes que abrem tokenizer JSON da biblioteca Hugging Face real e um ambiente CartPole real foram coletados, mas ignorados por ausência das dependências no ambiente local. O job `optional-integrations` instala ambos os extras e executa esses testes em CI; não há resultado de runner remoto disponível nesta sessão.

## Validações adicionais executadas

- `python tools/gen_api_ref.py --check`: aprovado após regenerar 38 arquivos da referência.
- `python -m pytest -q tests/test_docs.py tests/test_api_reference.py tests/test_release_metadata.py`: 26 aprovados.
- `python tools/test_matrix.py --group integration-docs --no-coverage`: 81 aprovados, 2 ignorados.
- `python tools/test_matrix.py --group examples --example-chunk ...`: todos os 38 scripts executados em blocos; 40 casos aprovados.
- `git diff --check`: aprovado.
- `python -m compileall -q src tests tools examples`: aprovado.
- YAML de CI, benchmarks e Dependabot: parseado com PyYAML sem erro.
- `python -m minitorch info`: identificou MiniTorch 5.1.0, 90 módulos/camadas nn, 70 funções funcionais, 15 otimizadores e 14 modelos prontos.
- Wheel 5.1.0 instalado em venv separado; importação, `py.typed`, adaptadores sem dependências opcionais e CLI aprovados.
- Wheel e source distribution foram construídos a partir do projeto 5.1.0; ambos foram instalados em ambiente virtual isolado (a instalação do sdist usou `--no-build-isolation` porque o ambiente não tem rede para baixar build dependencies).

## Cobertura e ferramentas não observadas

A cobertura branch-aware da release 5.1.0 **não foi medida nesta revisão**. O percentual de 97% pertence ao relatório histórico da versão 5.0.0 e não deve ser reutilizado como cobertura da 5.1.0.

Ruff, mypy, pip-audit, Hypothesis e pyperf não estão instalados localmente neste ambiente. As configurações/CI existem, mas a execução remota não foi observada porque o repositório extraído não tem remote configurado. Python 3.14/3.15 e NumPy mínimo/atual também estão configurados na matriz, mas não foram executados localmente.

## Limitações explícitas

- A execução integral em um único processo não foi usada como evidência; a matriz foi dividida em partições para evitar o limite de duração do ambiente.
- Testes simulados de adaptadores não equivalem à validação com as dependências reais; por isso os skips aparecem acima.
- GPU/CuPy, ONNX genérico, JIT/IR e autodiff de ordem superior permanecem condicionais conforme o plano.
- Não houve publicação, push, release remota ou implantação.
