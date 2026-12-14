# MiniTorch Synthetic Benchmark Corpus

Este diretório contém a documentação do corpus grande distribuído no ZIP de
entrega. Os arrays gerados ficam em `generated/` e são **dados de benchmark
opcionais**, não dependências do MiniTorch.

## Conteúdo

- `tabular_regression/`: regressão multivariada com relação geradora conhecida.
- `sequence_forecasting/`: séries periódicas multivariadas com horizonte futuro.
- `vision_classification/`: imagens sintéticas CHW `uint8`, com dez motivos
  geométricos e fundos ruidosos.
- `manifest.json`: perfil, seed, versão do NumPy, shapes, dtypes, bytes e SHA-256.

Cada dataset possui divisões `train`, `validation` e `test`. Os arquivos `.npy`
podem ser abertos com `numpy.load(..., mmap_mode="r", allow_pickle=False)`, sem
precisar carregar todo o corpus para a memória RAM.

## Verificar o corpus incluído

Na raiz do projeto:

```bash
python tools/benchmark_corpus.py verify
python tools/benchmark_corpus.py info
python benchmarks/profile_corpus.py --dataset tabular_regression --prefetch 2
python benchmarks/train_corpus.py --dataset tabular_regression --epochs 2 --samples 2048
```

## Regenerar

```bash
python tools/benchmark_corpus.py generate --profile large --seed 20261201 --replace
```

Perfis disponíveis: `smoke` (pequeno, para CI), `standard` e `large`. O manifesto
registra a versão exata do NumPy usada na geração. O NumPy documenta que o fluxo
aleatório de `Generator` não tem garantia universal de compatibilidade entre
versões; por isso, para dados distribuídos, o SHA-256 do arquivo é a fonte de
integridade e o corpus já gerado deve ser preservado quando a reprodução
bit-a-bit for necessária.

## Escopo e limites

Os dados são **inteiramente sintéticos** e não representam pessoas, medições,
imagens reais ou resultados científicos. Use-os para validar carregamento,
memória, treinamento, checkpoints e benchmarks de pipeline. Não use para
comparar acurácia real entre modelos nem para sustentar afirmações científicas.

Os binários não entram no histórico Git, no wheel nem no sdist Python. A pasta
`generated/` é ignorada pelo Git deliberadamente. O ZIP completo desta entrega
inclui esses dados opcionais como um pacote separado, para que possam ser
usados imediatamente sem tornar a instalação do MiniTorch pesada.
