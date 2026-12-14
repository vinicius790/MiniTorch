# Ferramentas de desenvolvimento

Scripts para quem desenvolve o MiniTorch. Não fazem parte da API pública (ver [ESTABILIDADE](../docs/ESTABILIDADE.md)).
Rode a partir da raiz do repositório.

| Script | Uso | Para quê |
|---|---|---|
| [`dev.py`](dev.py) | `python tools/dev.py {test,cov,lint,format,examples,bench,build,package,apiref}` | Comandos do dia a dia: testes, cobertura, `ruff`, exemplos, build e referência da API. |
| [`gen_api_ref.py`](gen_api_ref.py) | `python tools/gen_api_ref.py [--check]` | Gera [`docs/referencia/`](../docs/referencia/README.md) a partir das docstrings. `--check` falha se estiver desatualizada (usado pelos testes). |
| [`run_examples.py`](run_examples.py) | `python tools/run_examples.py [--chunk-index N] [--coverage]` | Executa cada um dos 38 exemplos em um interpretador isolado, com console CP1252 estrito e timeout por script. `--coverage` acumula os subprocessos no arquivo `.coverage`. |
| [`bench.py`](bench.py) | `python tools/bench.py [--repeats 10] [--batch 128] [--models mlp cnn gpt]` | Micro-benchmarks. Atalho para `python -m minitorch bench`. |
| [`bench_pyperf.py`](bench_pyperf.py) | `python tools/bench_pyperf.py --smoke` / `--rigorous` | Micro-benchmarks exploratórios e multiprocesso com metadados. |
| [`benchmark_corpus.py`](benchmark_corpus.py) | `python tools/benchmark_corpus.py {generate,verify,info}` | Geração e integridade do corpus de carga sintético. |

Na raiz permanece um atalho de compatibilidade intencional:

- [`train_mnist.py`](../train_mnist.py): atalho para treinar no MNIST sem instalar o pacote (`python train_mnist.py`), documentado no README.

Os utilitários exclusivos dos testes ficam em [`tests/support/`](../tests/support/); fixtures binárias ficam em [`tests/fixtures/`](../tests/fixtures/).


## Corpus de benchmark

- `python tools/benchmark_corpus.py verify`: valida o corpus opcional já distribuído no ZIP.
- `python tools/benchmark_corpus.py generate --profile large --seed 20261201`: gera novamente os dados em `benchmark_data/generated/`.
- `python benchmarks/profile_corpus.py --dataset tabular_regression --prefetch 2`: mede o caminho de leitura memory-mapped e `DataLoader`; não mede acurácia nem desempenho de GPU.
- `python benchmarks/train_corpus.py --dataset tabular_regression --epochs 2`: executa um pequeno treino com `Trainer`, validação, checkpoint e manifesto de experimento.
- Os binários são ignorados pelo Git e não entram em wheel/sdist; consulte [`benchmark_data/README.md`](../benchmark_data/README.md).

## Matriz de testes e benchmarks

- `python tools/test_matrix.py --no-coverage`: executa os módulos de teste em grupos determinísticos e chama `run_examples.py` para os exemplos.
- `python tools/test_matrix.py --coverage --fail-under 95`: acumula cobertura branch-aware de todos os grupos e aplica o limite global.
- `python tools/bench_pyperf.py --smoke --output docs/benchmarks/local-smoke.json`: smoke/medição exploratória sem pyperf.
- `python tools/bench_pyperf.py --rigorous --output pyperf-results.json`: benchmark rigoroso multiprocesso com pyperf (extra `dev`).


## Capacidades de engenharia das versões 5.1.0 e 5.2.0

- `python tools/test_matrix.py --no-coverage`: valida que todo `test_*.py` está
  atribuído a exatamente um grupo e executa a suíte em shards; os 38 exemplos são
  executados por `tools/run_examples.py`, três por chunk, um processo por script.
- `python tools/test_matrix.py --coverage --fail-under 95`: acumula cobertura
  branch-aware nos shards pytest e em cada subprocesso de exemplo, no mesmo
  arquivo `.coverage`, e aplica o limite total ao final.
- `python tools/bench_pyperf.py --smoke`: execução exploratória curta, não publicável
  como comparação de desempenho.
- `python tools/bench_pyperf.py --rigorous`: usa pyperf multiprocesso; arquive o JSON
  junto com CPU, SO, Python, NumPy e BLAS para comparar medições.
- `python tools/gen_api_ref.py`: atualiza também os módulos `model_selection`,
  `batch_augment` e `nn.vision`.


## Workflows de referência 5.2.0

Os cinco programas em `projects/` exercitam a API integrada do pacote. Execute `python projects/<projeto>/train.py --help`; todos oferecem sementes e pasta de saída. `python -m minitorch doctor --json` reporta runtime/extras antes de reproduzir um experimento.


Na versão 5.2.0, `python -m minitorch doctor --json` registra um diagnóstico
local de Python/NumPy/extras; os cinco diretórios de `projects/` demonstram
fluxos de ponta a ponta com configuração, avaliação e manifesto de artefatos.
Consulte `docs/RASTREABILIDADE_5_2_0.md` para separar testes locais de gates
externos ainda pendentes.
