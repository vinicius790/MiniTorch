# MiniTorch 10.0.1 — correções e evidências

**Data da cópia de trabalho:** 1º de dezembro de 2026  
**Versão declarada:** `10.0.1`  
**Base:** árvore 10.0.0 contida em `04-01-minitorch.rar` e histórico Git incluído no arquivo.

## Escopo desta correção

A versão 10.0.1 preserva a API 10.0.0 e corrige dois comportamentos funcionais:

1. `nn.utils.clip_grad_norm_` materializa iteráveis de parâmetros uma única vez, evita overflow intermediário no cálculo de normas p e valida limites/tipos. Uma norma não finita é lançada como erro quando solicitado; sem essa opção, os gradientes são mantidos intactos para não converter valores infinitos em NaN por escala zero.
2. `nn.utils.summary` agora restaura o estado `training` de cada módulo individualmente. Um submódulo deixado em `eval()` não é reativado acidentalmente quando o modelo pai está em treinamento.

Foram acrescentados testes de regressão para iteradores geradores, normas grandes, parâmetros inválidos, gradientes não finitos e árvores de módulos com modos mistos.

## Empacotamento e CI

- `tools/dev.py build` usa `python -m build --sdist --wheel` e chama `tools/check_dist.py`.
- O verificador confere nome/versão no metadata, entry points, arquivos essenciais, conteúdo de documentação/testes/projetos e caminhos seguros dos arquivos wheel/sdist.
- O job `build` da CI lê a versão de `pyproject.toml`; não contém um número de versão fixo para validar o wheel ou sdist.
- A licença é declarada como expressão SPDX `MIT`, e `setuptools>=77.0.3` assegura suporte ao formato PEP 639.
- Os exemplos de treinamento/explicabilidade têm timeout padrão de 120 segundos por processo, mantendo o isolamento entre scripts.
- O pin de Mypy foi atualizado para `2.4.1`; as referências oficiais e decisões de não integração foram registradas em `docs/REFERENCIAS_E_ECOSSISTEMA.md`.
- Relatórios e checksums históricos de 5.0.0/5.1.0 são preservados no sdist como proveniência histórica, não como hashes da versão 10.0.1.

## Validação local observada

| Verificação | Resultado |
|---|---:|
| Núcleo e autograd | 444 aprovados |
| Redes neurais e linguagem | 136 aprovados |
| Treinamento, dados e otimizadores | 136 aprovados |
| Funcionalidades especializadas | 108 aprovados, 1 ignorado (Hypothesis não instalado) |
| Integração e documentação | 131 aprovados, 2 ignorados (Tokenizers e Gymnasium opcionais ausentes) |
| Projetos de referência | 16 aprovados |
| Catálogo/CLI dos exemplos | 2 aprovados |
| Exemplos executáveis | 38 de 38 aprovados em processos separados; o exemplo de explicabilidade exigiu timeout local de 120 s |
| Metadados, API, documentação e verificador de release | 86 aprovados na execução direcionada |
| Wheel e sdist | Reconstruídos pelo backend setuptools, verificados, instalados em venvs separados e CLI executada nos dois |

**Total de verificações pytest distintas:** 973 aprovados e 3 ignorados (971 distribuídos nos demais grupos e 2 do catálogo/CLI de exemplos). Os 38 exemplos foram executados à parte, e o catálogo/CLI também é coberto por `tests/test_examples.py`. A matriz foi concluída por grupos independentes para isolar falhas e controlar o tempo; os 38 exemplos foram executados em 13 blocos separados. Uma tentativa de executar todos os grupos e exemplos em um único processo excedeu o limite da sessão, por isso os resultados consolidados vêm das execuções individuais concluídas. A ferramenta de exemplos agora usa 120 segundos por script por padrão.

Ruff, mypy, pyperf, pip-audit e Hypothesis não estavam instalados no ambiente. Tokenizers e Gymnasium também estavam ausentes, e seus testes de integração opcionais foram corretamente ignorados. Python 3.11/3.12/3.14/3.15 e Windows não foram executados localmente. A instalação do frontend `build` não foi possível por falta de acesso à rede; wheel e sdist foram produzidos diretamente pelo backend `setuptools.build_meta` disponível e instalados localmente com isolamento de aplicação e sem resolução de dependências.

## Comandos para reproduzir

```bash
python -m pip install -e ".[dev]"
python tools/dev.py test-matrix
python tools/dev.py cov
python tools/dev.py lint
python tools/dev.py build
python tools/check_dist.py
```

Antes de publicar, confirme a matriz completa na CI, incluindo a integração real dos extras opcionais, a auditoria de dependências e a instalação isolada de wheel e sdist. Nenhum pacote foi publicado e nenhum resultado remoto foi presumido.


## Anexo de engenharia: corpus sintético (2026-12-01)

A entrega ZIP de engenharia passou a incluir `benchmark_data/generated/`, um
pacote complementar opcional com 18 arquivos `.npy` em três tarefas. O corpus
tem **163.678.464 bytes** de arrays (cerca de 156 MiB), seed `20261201` e foi
gerado com NumPy `2.3.5`. O manifesto registra shapes, dtypes, tamanhos e hashes.

- `python tools/benchmark_corpus.py verify`: 18/18 arquivos verificados, hashes
  SHA-256 e headers NPY aprovados.
- `benchmarks/profile_corpus.py`: executado nas três tarefas com DataLoader e
  prefetch; as métricas resultantes são apenas smoke local do pipeline.
- `benchmarks/train_corpus.py`: treinos de uma época executados com sucesso nas
  três tarefas usando o perfil smoke; cada execução gerou config, environment,
  checkpoint, modelo, métricas e manifesto `ExperimentRun`.
- Testes direcionados após a ampliação: 47 aprovados.

Os dados são sintéticos, não são uma avaliação científica e ficam fora do Git,
wheel e sdist. A CI testa o perfil smoke para não baixar nem armazenar binários
grandes. Ver `docs/adr/0026-corpus-de-benchmark-separado.md`.


### Validação ampliada final (2026-12-01)

- Matriz pytest concluída por shards: **973 aprovados, 3 ignorados**. Os ignores são os testes que precisam de Hypothesis, Tokenizers e Gymnasium, não disponíveis no ambiente.
- Os 38 exemplos Python passaram em blocos isolados, com os 13 blocos concluídos.
- O corpus large foi verificado novamente: 18 arquivos, 163.678.464 bytes e SHA-256 íntegros.
- `tools/gen_api_ref.py --check` e `compileall` passaram.
- Wheel e sdist foram reconstruídos a partir do código final. O verificador confirmou arquivos obrigatórios, caminhos seguros e ausência dos binários grandes nas distribuições Python. As duas distribuições foram instaladas separadamente e suas CLIs responderam a `--help`.
- O ZIP principal é um pacote de engenharia opcional que inclui o corpus; o wheel/sdist e o Git não o incluem.


## Reorganização de estrutura (2026-12-01)

A árvore de fontes foi reorganizada sem alterar o comportamento de runtime:

- documentação e checksums de versões antigas estão em `docs/historico/`;
- a fixture de teste e seu helper estão em `tests/fixtures/` e `tests/support/`;
- `train_mnist.py` permanece como atalho de compatibilidade na raiz;
- `docs/PROJECT_STRUCTURE.md` documenta responsabilidades e regras para novos arquivos;
- `docs/adr/0027-organizacao-da-arvore.md` registra contexto, decisão e rollback.

Validações desta reorganização: 975 testes aprovados e 3 ignorados nos seis
grupos funcionais/documentais concluídos (ignores por Hypothesis, Tokenizers e
Gymnasium ausentes); 38 exemplos não foram reexecutados integralmente nesta
reorganização, pois a tentativa contínua excedeu o limite de execução da sessão
após concluir os primeiros três blocos. Esses scripts não foram alterados.
`tools/gen_api_ref.py --check`, `tools/benchmark_corpus.py verify`, o verificador
de distribuição e os links Markdown locais passaram. Wheel e sdist foram
reconstruídos com `setuptools.build_meta`, instalados em destinos isolados e
verificados por importação e CLI. O comando frontend `python -m build` não
estava disponível porque o extra/ferramenta `build` não está instalado no
ambiente; isso não foi apresentado como validação executada.
