# Cobertura MiniTorch 5.2.0 — 26/11/2026

A cobertura foi acumulada no mesmo arquivo `.coverage` com os cinco grupos principais, os 13 chunks de exemplos e o grupo de projetos de referência. Foi gerado um relatório diagnóstico de execução local, não uma certificação de CI.

## Resumo

| Métrica | Resultado |
|---|---:|
| Statements | 11.110 |
| Linhas cobertas | 10.734 / 11.110 |
| Cobertura de linhas | 96,62% |
| Branches | 3.152 |
| Branches cobertos | 2.818 |
| Branches parciais | 308 |
| Cobertura de branches | 89,40% |
| Cobertura combinada do `coverage report` | 95,02% |
| Módulos com 100% de cobertura | 27 |

**Interpretação:** a cobertura combinada reportada alcançou 95,02%, enquanto a cobertura de branches isolada é 89,40%. Não se deve descrever este resultado como “95% dos branches cobertos”. O limite `--fail-under=95` do relatório combinado é diferente da taxa isolada de branches.

## Limitações do ambiente

- coverage.py utilizado: **7.13.3**, abaixo de `coverage>=7.17.5` declarado no extra `dev`.
- pytest utilizado: **9.0.2**, abaixo de `pytest>=9.2` declarado no extra `dev`.
- Hypothesis não estava instalado; seus testes de propriedades foram ignorados.
- Tokenizers e Gymnasium reais não estavam instalados; os dois testes de integração upstream foram ignorados. Os doubles/contratos locais foram testados.
- A matriz foi executada por grupos e chunks. A execução monolítica longa não é declarada concluída.

## Resultado

Este é um retrato útil para identificar módulos com menor cobertura (por exemplo, `experiment.py`, `reproducibility.py`, `batch_augment.py`, `nn/vision.py` e adaptadores opcionais). Antes de promover o percentual a gate oficial da release, repita em ambiente que instale o extra `dev` integral e as integrações opcionais.
