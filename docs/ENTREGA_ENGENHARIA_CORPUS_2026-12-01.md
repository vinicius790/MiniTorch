# Pacote de engenharia MiniTorch — 2026-12-01

## Objetivo e escopo

Esta entrega parte do ZIP `MiniTorch_10.0.1.zip` recebido na conversa e mantém
sua versão de biblioteca (`10.0.1`). O acréscimo de maior porte é um corpus
sintético complementar para exercitar carregamento, `DataLoader`, treino,
checkpoints e rastreabilidade sem incluir dados de terceiros com condições de
redistribuição não verificadas.

O ZIP de engenharia inclui código, testes, documentação, exemplos, projetos de
referência, histórico Git, wheel/sdist e o corpus descrito abaixo. O corpus é
opcional: não é carregado automaticamente na importação do MiniTorch.

## Corpus incluído

**Perfil:** `large` · **seed:** `20261201` · **NumPy gerador:** `2.3.5` ·
**arrays:** 18 arquivos `.npy` · **dados brutos:** `163,678,464` bytes.

| Tarefa | Treino | Validação | Teste | Conteúdo |
|---|---:|---:|---:|---|
| Regressão tabular | 49.152 | 8.192 | 8.192 | 256 variáveis de entrada, 8 alvos; relação sintética linear + `tanh` |
| Previsão temporal | 8.192 | 2.048 | 2.048 | 256 passos de entrada, 32 de horizonte, 4 canais |
| Classificação visual | 8.192 | 2.048 | 2.048 | imagens CHW `uint8` 3×32×32, 10 motivos geométricos |

Todos os exemplos são gerados por código local e são artificiais. Não contêm
registros de pessoas, fotografias reais, medições científicas ou datasets
licenciados de terceiros. Não use o corpus para alegar qualidade preditiva em
problemas reais.

### Integridade e reprodutibilidade

O arquivo `benchmark_data/generated/manifest.json` registra a versão do NumPy,
seed, gerador, perfil, shape, dtype, tamanho e SHA-256 de cada array. Substreams
aleatórios independentes por dataset e split reduzem a dependência da ordem de
geração. A verificação valida caminhos, arquivos, headers NPY, dimensões, tipos,
valores finitos, rótulos e hashes.

```bash
python tools/benchmark_corpus.py verify
python tools/benchmark_corpus.py info
```

Para regenerar em outro diretório vazio:

```bash
python tools/benchmark_corpus.py generate \
  --profile large --seed 20261201 --output /caminho/para/corpus
python tools/benchmark_corpus.py verify --input /caminho/para/corpus
```

O comando se recusa a substituir diretório não vazio sem `--replace`. O corpus
é armazenado como `.npy` e lido via `numpy.load(..., mmap_mode="r")` quando
adequado, evitando carregar todo o conjunto em memória apenas para abrir os
arquivos.

## Ferramentas de uso

### Perfil do pipeline de entrada

```bash
python benchmarks/profile_corpus.py \
  --dataset tabular_regression --split train \
  --batch-size 256 --prefetch 2 --limit-batches 64 \
  --output profile.json
```

O JSON inclui versões, ambiente, tamanho dos lotes, amostras, bytes trazidos
para os lotes, duração e taxa observada. A ferramenta mede o pipeline local de
carregamento; **não** mede acurácia, tempo de treinamento completo ou throughput
de GPU.

### Treino demonstrativo auditável

```bash
python benchmarks/train_corpus.py \
  --dataset tabular_regression --epochs 2 --samples 2048
python benchmarks/train_corpus.py \
  --dataset sequence_forecasting --epochs 2 --samples 2048
python benchmarks/train_corpus.py \
  --dataset vision_classification --epochs 2 --samples 2048
```

Cada execução registra configuração, metadados de ambiente, métricas por época,
checkpoint, pesos e manifesto de artefatos através de `ExperimentRun`. Os
valores padrão limitam o tamanho do treino para um smoke funcional. `--samples
0` usa os splits inteiros e pode exigir mais memória/tempo.

## Separação entre repositório, distribuição e pacote de engenharia

- `benchmark_data/generated/` está no `.gitignore`: não polui histórico e diffs
  com mais de 150 MiB de arrays.
- Wheel e sdist incluem as ferramentas e o README do corpus, mas excluem os
  arrays. A instalação do framework não baixa nem instala o corpus.
- O ZIP de engenharia é o formato que inclui os arrays, conforme a necessidade
  de entregar um conjunto completo de pelo menos 100 MB.
- `tools/check_dist.py` impede que o diretório binário seja incluído por engano
  nas distribuições Python.

Essa separação mantém a instalação do pacote Python pequena e oferece dados
locais prontos para quem deseja executar os perfis. A decisão está registrada
em [ADR 0026](adr/0026-corpus-de-benchmark-separado.md).

## Evidências de validação local

| Verificação | Resultado observado |
|---|---:|
| Testes pytest em shards | 973 aprovados, 3 ignorados |
| Exemplos executáveis | 38/38 aprovados em blocos isolados |
| Projetos de referência | 16 testes aprovados |
| Perfiladores no corpus | 3 tarefas executadas |
| Treino demonstrativo | 3 tarefas executadas no perfil `smoke` |
| Corpus grande | 18/18 arrays validados com SHA-256 |
| API gerada | `tools/gen_api_ref.py --check` aprovado |
| Bytecode | `compileall` aprovado |
| Wheel e sdist | construídos, verificados, instalados em ambientes virtuais separados; CLI `--help` aprovada |

Os 3 testes ignorados requerem Hypothesis, Tokenizers e Gymnasium, ausentes no
ambiente de execução. Ruff, Mypy, pyperf e pip-audit também não foram executados
por indisponibilidade dessas ferramentas e impossibilidade de instalá-las pela
rede nesta sessão. O teste local foi realizado em Linux com Python 3.13.5 e
NumPy 2.3.5; não substitui a matriz remota de plataformas e versões suportadas.

**Não se declara ausência absoluta de bugs.** A evidência acima descreve apenas
as verificações efetivamente executadas e aprovadas nesta entrega.
