# Guia de migração para MiniTorch 5.1.0

A versão 5.1.0 é uma release **aditiva** sobre 5.0.0. Nenhum símbolo público
anterior foi removido ou renomeado, e o runtime continua dependendo apenas de NumPy.

## Novas APIs

| Área | API | Resumo |
|---|---|---|
| Otimização | `optim.Adafactor` | Segundo momento fatorado para parâmetros matriciais. |
| Avaliação | `KFold`, `StratifiedKFold`, `GroupKFold`, `TimeSeriesSplit` | Partições com reprodutibilidade, estratos, grupos e gap temporal. |
| Augmentation | `BatchMixup`, `BatchCutMix`, `mixed_loss` | Mistura de amostras/rótulos em arrays NumPy. |
| Visão | `nn.PatchEmbedding`, `nn.StochasticDepth`, `nn.DepthwiseSeparableConv2d`, `nn.InvertedResidual` | Blocos reutilizáveis para CNNs modernas. |
| Modelos | `models.VisionTransformer`, `models.UNet`, `models.MobileNetV2` | Classificação por patches, segmentação e CNN eficiente. |
| Treinamento | `TrainingCheckpoint`, `save_training_checkpoint`, `load_training_checkpoint` | Retomada de estado de treino entre épocas. |
| Observabilidade | `JSONLLogger` | Eventos de experimento em JSON Lines append-only. |
| Interoperabilidade | `HuggingFaceTokenizer` | Adaptador local de tokenizer JSON, com IDs preservados; extra opcional `tokenizers`. |
| Aprendizado por reforço | `GymnasiumAdapter`, `adapt_gymnasium` | Adaptador para API moderna de 5 retornos e espaços `Discrete`/`Box`; extra opcional `gymnasium` para integração real.

## Integrações opcionais

```bash
pip install "minitorch[tokenizers]"  # tokenizers JSON do Hugging Face
pip install "minitorch[gymnasium]"  # ambientes Gymnasium
```

Os adaptadores não importam as bibliotecas externas no carregamento do MiniTorch. `HuggingFaceTokenizer.from_file` abre um `tokenizer.json` local; não baixa modelos ou vocabulários. `GymnasiumAdapter` aceita apenas espaços `Discrete` e `Box` e preserva `terminated`/`truncated`.

## Adafactor

```python
from minitorch import optim

optimizer = optim.Adafactor(
    model.parameters(), lr=1e-2, scale_parameter=True,
    relative_step=False, clip_threshold=1.0,
)
```

Adafactor tem um estado próprio. Ao mudar de outro otimizador, inicialize um novo
estado em vez de reutilizar manualmente os arrays do otimizador anterior.

## Novos modelos de visão

`VisionTransformer` e `UNet` são arquiteturas treináveis iniciadas do zero; não
incluem pesos pré-treinados. ViT exige que `image_size` seja divisível por
`patch_size`. U-Net exige H/W divisíveis por `2 ** depth`. Consulte
[`guias/12-visao-transformers-e-segmentacao.md`](guias/12-visao-transformers-e-segmentacao.md).

## Validação e augmentation

Use `StratifiedKFold` para classes desbalanceadas, `GroupKFold` quando amostras de
um mesmo sujeito/sessão não podem atravessar treino e validação, e `TimeSeriesSplit`
para dados ordenados no tempo. Não utilize folds aleatórios em dados temporais ou
agrupados: isso pode vazar informação entre conjuntos.

`BatchMixup` promove entradas inteiras para ponto flutuante. `BatchCutMix` copia
regiões entre imagens e mantém o dtype de entrada. Ambas operam antes da criação
do `Tensor`.

## Retomada de treinamento

A API `TrainingCheckpoint` restaura época, passo global, pesos, otimizador, loader
e estados de RNG entre épocas. Se o checkpoint foi salvo com scheduler, forneça a
mesma classe de scheduler ao carregar. A versão 5.1.0 usa schema 1 para o formato
de checkpoint completo de treino; guarde uma cópia do checkpoint original antes
de qualquer migração futura.

O arquivo `.npz` não usa pickle, mas isso não torna confiável qualquer arquivo
recebido: verifique a origem e o SHA-256 antes de abrir dados externos.

## Ferramentas e compatibilidade

- Python mínimo permanece 3.11.
- NumPy permanece a única dependência de runtime.
- Hypothesis, Ruff, pyperf, mypy, pip-audit e ferramentas opcionais permanecem em
  extras de desenvolvimento/segurança.
- A linha 5.1.0 não adiciona dependências obrigatórias nem requer migração dos
  modelos existentes.
