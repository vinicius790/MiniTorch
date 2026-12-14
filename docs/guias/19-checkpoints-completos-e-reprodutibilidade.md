# 19. Checkpoints completos, estado dos dados e reprodutibilidade

O MiniTorch oferece dois níveis de persistência que resolvem problemas diferentes. `DataLoader.state_dict()` e o estado do sampler preservam a posição e os geradores de dados na fronteira de época. `save_training_checkpoint()` registra também o estado de treinamento necessário para continuar o experimento.

## 1. O que o checkpoint completo registra

O schema 1 de `TrainingCheckpoint`/`save_training_checkpoint` reúne:

- parâmetros e buffers do modelo;
- estado interno do otimizador;
- scheduler, quando fornecido;
- época, passo global e quantidade total de épocas;
- estado do RNG global do MiniTorch;
- RNGs encontrados nos módulos do modelo;
- estado do DataLoader, quando passado;
- metadados de execução e campo `extra` fornecido pela aplicação.

O formato é NPZ com metadados JSON e não usa pickle. Isso reduz a superfície de execução arbitrária durante a desserialização, mas não transforma arquivos de origem desconhecida em dados confiáveis.

## 2. Salvar e restaurar

O exemplo completo e executável é [`examples/resumable_training.py`](../../examples/resumable_training.py). O padrão mínimo é:

```python
import tempfile
from pathlib import Path
import numpy as np
import minitorch as mt
from minitorch import data, nn, optim
from minitorch.training import Trainer, save_training_checkpoint, load_training_checkpoint

x = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
y = np.array([0, 1, 1, 0])

def build(seed):
    mt.manual_seed(seed)
    model = nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 2))
    trainer = Trainer(model, optim.Adam(model.parameters(), lr=0.02), nn.CrossEntropyLoss())
    loader = data.DataLoader(data.TensorDataset(x, y), batch_size=2, shuffle=True, seed=17)
    return trainer, loader

with tempfile.TemporaryDirectory() as folder:
    path = Path(folder) / "treino.npz"
    trainer, loader = build(3)
    trainer.fit(loader, epochs=1)
    save_training_checkpoint(path, trainer, train_loader=loader, extra={"experimento": "demo"})

    resumed, resumed_loader = build(999)
    metadata = load_training_checkpoint(path, resumed, train_loader=resumed_loader)
    assert resumed.epoch == 1
    assert metadata["extra"]["experimento"] == "demo"
```

## 3. Limites importantes

- O DataLoader deve estar em uma fronteira de época; não se promete retomar no meio de um batch.
- Se o checkpoint contiver estado de scheduler, forneça o scheduler correspondente ao carregar.
- A estrutura do modelo e o tipo do otimizador precisam corresponder ao checkpoint.
- RNGs próprios de módulos são restaurados somente para geradores que o mecanismo consegue descobrir e validar no modelo.
- O estado do ambiente de sistema operacional, threads BLAS e bibliotecas externas não é congelado pelo arquivo.
- Alterações na implementação do algoritmo, no NumPy ou no hardware podem impedir equivalência bit a bit entre ambientes.

## 4. Verificar uma retomada

Uma demonstração forte não termina em “o arquivo abriu”. Compare duas trajetórias: uma execução contínua e outra interrompida na fronteira de época e restaurada. Use os mesmos dados, estado inicial, scheduler, otimizador e configuração. Compare a próxima ordem do loader, o próximo batch, o passo global, métricas e parâmetros após o passo seguinte.

## 5. Tracking com JSONL

`JSONLLogger` grava eventos `run_start`, `epoch` e `run_end` em formato append-only. Cada execução registra versão, Python, NumPy, plataforma, modelo, quantidade de parâmetros, otimizador, taxa de aprendizado e métricas. Mantenha um arquivo por conjunto de experimentos e inclua identificadores próprios no campo `run_name` ou nos metadados do checkpoint.

## 6. Segurança e retenção

Guarde o SHA-256 dos checkpoints importantes, mantenha cópias imutáveis de resultados de referência e aplique política de retenção para evitar crescimento ilimitado. Verifique o produtor e a origem antes de carregar arquivos externos. Não use pickle para contornar limitações de serialização.
