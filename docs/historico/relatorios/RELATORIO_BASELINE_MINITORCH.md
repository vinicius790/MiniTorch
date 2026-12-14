# RELATÓRIO DE BASELINE — 04-01-MINITORCH

> Este documento mantém o snapshot do baseline inicial. As diferenças posteriores da cópia de trabalho e os resultados atualizados estão registrados na seção **Atualização após aplicação do roadmap** e em `RELATORIO_IMPLEMENTACAO_ROADMAP.md`.

**Data:** 24/11/2026  
**Versão do pacote:** 1.1.0  
**Commit HEAD incluído no RAR:** `bd58aa918f64b29c92d265df3d25c50d72c5fc7c`

## Extração e integridade

- Arquivo recebido: `04-01-minitorch.rar`.
- Original preservado; extração realizada em diretório separado.
- Formato reconhecido: RAR5, sem senha, não sólido.
- Inventário: 723 entradas; 526 arquivos regulares + 197 diretórios extraídos.
- Total de dados extraídos: 2.576.940 bytes.
- SHA-256 do RAR: `32a95679459310774561f2253a44f68d8ddcafc30a1ba4f432bd2023720dd41a`.
- Manifesto SHA-256 dos arquivos extraídos: `../manifests/MANIFESTO_SHA256_EXTRACAO.json`.
- Inventário de entradas: `../manifests/INVENTARIO_ARQUIVO_MINITORCH.json`.
- Não foram identificados caminhos absolutos, traversal `..` ou links simbólicos no inventário verificado.

## Estrutura principal

| Área | Quantidade ou observação |
|---|---:|
| `src/minitorch/*.py` | 75 arquivos |
| `tests/test_*.py` | 37 módulos |
| `examples/*.py` | 31 scripts |
| `docs/guias/*.md` | 11 guias |
| `docs/**/*.md` | 53 documentos Markdown |
| Testes coletados pelo Pytest | 669 casos |
| Fixture `tests/fixtures/vectors.bin` | 112.036 bytes |

## Ambiente de verificação

- Python 3.13.5
- NumPy 2.3.5
- pytest 9.0.2
- pytest-cov 7.0.0
- Ruff, mypy, Pyright e Hypothesis não estavam instalados.

## Resultados dos testes

| Grupo | Resultado |
|---|---:|
| API, Tensor, operações e autograd | 80 aprovados |
| NN, atenção, RNN e LLM | 109 aprovados |
| Distribuições, generativos, grafos, RL, quantização, explicabilidade e métricas | 112 aprovados |
| Otimização, treinamento, dados, regressões e metadados | 157 aprovados |
| Núcleo extra, regressões, CLI, ferramentas, documentação e exemplos | 124 aprovados |
| Gradchecks de operações | 87 aprovados |
| **Total por grupos** | **669 aprovados** |

A suíte foi validada por grupos. As tentativas de execução de toda a suíte em um único processo ultrapassaram o limite de 120 segundos deste ambiente. O comando recomendado pelo próprio projeto é `python tools/dev.py test`, que utiliza `--import-mode=importlib`; mesmo com esse modo, a execução integral excedeu o limite. A cobertura global ≥95% não foi confirmada nesta análise.

## Divergência de estado Git

No baseline inicial, o Git worktree extraído apresentava `D tests/__init__.py`: o arquivo vazio era rastreado no commit HEAD, mas estava ausente do conteúdo do RAR. Essa discrepância foi registrada e, na tranche posterior, reconciliada restaurando o arquivo vazio somente na cópia de trabalho. Não há remote configurado no repositório incluído.

## Modificações na primeira etapa de baseline (snapshot histórico)

Naquela etapa, os arquivos alterados foram:

- `SECURITY.md` — alinhamento da linha de versões suportadas à versão estável 1.x e aviso explícito de que `load_exported` executa código Python.
- `docs/README.md` — correção da afirmação sobre a verificação dos hashes.
- `docs/SPEC.md` — inclusão de aviso sobre a ausência de derivação e validação de correspondência dos 200 valores.
- `../planos/PLANO_MESTRE_DESENVOLVIMENTO_EVOLUCAO.md` — plano técnico completo.

Nenhum arquivo em `src/minitorch/` foi alterado.

## Validação posterior às mudanças documentais

- `pytest -q tests/test_release_metadata.py tests/test_api_reference.py tests/test_fixtures.py tests/test_docs.py tests/test_examples.py`: **57 aprovados**.
- `python tools/gen_api_ref.py --check`: concluído sem erro.
- `git diff --check`: executado antes do empacotamento.

## Itens não comprovados

- Cobertura total ≥95%.
- A correspondência dos 200 hashes de `docs/SPEC.md` com a fixture.
- Compatibilidade em Python 3.14/3.15 e NumPy 2.5.5.
- Lint com Ruff atualizado.
- Auditoria de dependências e repositório upstream.


## Atualização após aplicação do roadmap — 24/11/2026

A análise inicial acima é o snapshot anterior às alterações. A cópia de trabalho agora está na branch local `work/minitorch-roadmap-implementation`. O arquivo vazio `tests/__init__.py`, que estava ausente no RAR mas consta no HEAD incluído (`e69de29…`), foi restaurado apenas na cópia para reconciliar a árvore com o commit de origem.

- O plano mestre, o presente relatório, o inventário e o manifesto estão integrados à raiz do projeto. O manifesto continua representando a extração original, não os arquivos adicionados depois.
- A suíte agora coleta **670 testes** (foi adicionado um teste para o aviso de segurança de `load_exported`). Todos os 670 passaram em execuções particionadas; a execução de exemplos passou com 33 casos sem cobertura.
- Cobertura com branches: **97%** nas partições executadas com cobertura (`coverage report --fail-under=95` aprovado). A execução integral do comando oficial ainda excede o limite deste ambiente; não declarar execução integral única como concluída.
- Wheel 1.1.0 construído e instalado isoladamente; importação, `py.typed` e CLI `minitorch info` passaram.
- A alteração em `src/minitorch/export.py` é somente documentação de segurança. Nenhum cálculo, gradiente ou operação de Tensor foi alterado.
- A validação de Python 3.14/3.15, outras versões de NumPy, Ruff, pip-audit, mypy/Pyright e Hypothesis permanece pendente por indisponibilidade dessas ferramentas/versões no ambiente.

O detalhamento por ID de tarefa, arquivos afetados, logs e pendências está em [docs/historico/relatorios/RELATORIO_IMPLEMENTACAO_ROADMAP.md](RELATORIO_IMPLEMENTACAO_ROADMAP.md).


## Atualização de baseline — release local 5.0.0

Esta seção complementa, sem sobrescrever, o snapshot original 1.1.0 acima. A cópia de trabalho evoluída agora declara `5.0.0` em `pyproject.toml`, `minitorch.__version__`, `CITATION.cff`, `docs/API.md` e `CHANGELOG.md`.

- Coleta local: **683 itens de teste**; todos os 683 casos coletados passaram em grupos e execuções separadas. O módulo opcional de Hypothesis foi ignorado durante a coleta porque a dependência não está instalada nesta máquina.
- Exemplos: **31 scripts** mais dois testes auxiliares, totalizando 33 casos, passaram em shards separados.
- Cobertura: **97% branch-aware**, acumulada entre os grupos e shards; `coverage report --fail-under=95` passou.
- Ferramentas e runtimes não disponíveis localmente: Ruff, mypy, pip-audit, Hypothesis, pyperf, Python 3.14/3.15 e NumPy 1.24.4/2.5.5. A CI foi configurada para executar essas verificações, mas nenhum resultado remoto está disponível porque o repositório não possui remote configurado.
- O comando monolítico de matriz excede ocasionalmente o limite de execução de 120 s deste ambiente. Os módulos, documentação e exemplos foram executados por grupos/subprocessos menores.
- `pip check` do ambiente global reportou um conflito externo entre `moviepy 2.2.1` e `Pillow 12.3.0`; o teste final de empacotamento será feito em venv isolado, onde esse pacote não participa do runtime do MiniTorch.
- O baseline smoke de benchmark está em `docs/benchmarks/baseline-5.0.0-smoke.json`; não é medição científica nem comparativo antes/depois.

O manifesto SHA-256 continua descrevendo a extração original, não a cópia modificada. O RAR original permanece intacto. Veja `RELATORIO_IMPLEMENTACAO_ROADMAP.md` para os estados por ID de tarefa.


## Adendo — baseline da expansão 5.1.0

O baseline original 1.1.0 e o adendo de release 5.0.0 acima permanecem históricos. A nova revisão declara `5.1.0`, preserva os caminhos recebidos no ZIP e acrescenta sete grupos de funcionalidades educacionais/interoperabilidade.

- Foram conferidos os 547 arquivos/caminhos regulares da entrada; nenhum desapareceu na cópia de trabalho.
- A árvore possui 38 scripts de exemplo e 16 guias.
- A matriz por partições registrou 737 testes aprovados e três skips: Hypothesis, Tokenizers e Gymnasium, porque os pacotes opcionais não estavam disponíveis no ambiente local.
- Os dois adaptadores opcionais também têm CI dedicada para instalar as bibliotecas reais e executar testes de integração. Esse job está configurado, mas não há resultado remoto nesta sessão.
- Cobertura branch-aware de 5.1.0 não foi medida; 97% pertence ao relatório histórico 5.0.0 e não deve ser reutilizado como medida da nova revisão.
- O projeto continua NumPy-first e as dependências Tokenizers/Gymnasium são extras opcionais.
