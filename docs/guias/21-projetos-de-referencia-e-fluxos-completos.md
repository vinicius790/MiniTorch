# Projetos de referência e fluxos completos

O diretório [`projects/`](../../projects/README.md) fornece aplicações completas que exercitam várias partes do MiniTorch em conjunto. Cada pasta tem `train.py`, README próprio, CLI, função `run(...)`, semente explícita e diretório de experimento com hashes de artefatos.

## Projetos incluídos

| Projeto | Arquitetura / método | Saídas principais |
|---|---|---|
| `tabular_classification` | MLP, divisão estratificada, normalização calculada somente no treino, Trainer, early stopping | métricas, matriz de confusão, pesos e checkpoint |
| `image_classification` | CNN com Conv2d e pooling adaptativo em imagens sintéticas NCHW | métricas por classe, pesos e checkpoint |
| `time_series_forecasting` | LSTM/BPTT, validação e baseline “último valor” | MSE de teste, baseline e checkpoint |
| `char_language_model` | tokenizer de caracteres, janelas causais, GPT pequeno e geração | pesos, vocabulário, amostra e perda |
| `reinforcement_learning_gridworld` | Q-learning tabular, avaliação com sementes não usadas no treino | tabela Q, política, retornos e métricas |

## Executar

Os cinco diretórios podem ser localizados a partir do pacote instalado em modo
editável ou de uma cópia do repositório:

```python
from pathlib import Path
import minitorch

projects = Path(minitorch.__file__).resolve().parents[2] / "projects"
project_names = (
    "tabular_classification",
    "image_classification",
    "time_series_forecasting",
    "char_language_model",
    "reinforcement_learning_gridworld",
)
assert all((projects / name / "train.py").is_file() for name in project_names)
```

A partir da raiz do repositório, confirme que os cinco projetos estão presentes:

```bash
python -m pip install -e .
python projects/tabular_classification/train.py --epochs 40 --seed 42 --output runs
python projects/image_classification/train.py --epochs 18 --seed 7 --output runs
python projects/time_series_forecasting/train.py --epochs 25 --seed 11 --output runs
python projects/char_language_model/train.py --steps 100 --seed 23 --output runs
python projects/reinforcement_learning_gridworld/train.py --episodes 500 --seed 31 --output runs
```

Para validar instalação sem `pip install -e .`, os scripts também adicionam o diretório `src/` quando são executados diretamente a partir do checkout. `--help` mostra opções de cada projeto.

## Adaptar a dados do usuário

A classificação tabular aceita `--csv` para um CSV UTF-8 com cabeçalho, features numéricas sem valores ausentes e coluna-alvo inteira consecutiva iniciada em zero; `--target-column` muda a coluna, com índices negativos permitidos. A normalização usa apenas a parte de treino para evitar vazamento. Os datasets de imagem, sequência e linguagem incluídos são sintéticos ou usam o README do projeto; substitua-os por dados com proveniência, licença e protocolo de avaliação claramente documentados.

## Princípios para transformar o exemplo em pesquisa

1. Defina a pergunta, hipótese e métrica primária antes de ajustar hiperparâmetros.
2. Separe treino, validação e teste uma única vez; use `GroupKFold` quando amostras do mesmo sujeito/objeto forem correlacionadas e `TimeSeriesSplit` para dados temporais.
3. Ajuste normalização, seleção de features e augmentation apenas no treino.
4. Compare com baselines simples e registre múltiplas sementes quando a variância entre execuções importa.
5. Registre fonte/licença/hash dos dados, código, versões, hardware, hiperparâmetros e artefatos.
6. Reserve o teste final para a avaliação reportada; não escolha modelos com base repetida nele.
7. Para implantação crítica, faça validação independente, monitoramento, revisão de segurança e testes no domínio real. O MiniTorch é educacional/experimental e não oferece essa certificação.
