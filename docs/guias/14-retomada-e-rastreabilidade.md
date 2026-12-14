# Guia 14 — Retomada determinística e rastreabilidade de experimentos

Um checkpoint de inferência guarda pesos; um checkpoint de **treinamento** também
precisa guardar o estado do otimizador, scheduler, época, passo global e fontes de
aleatoriedade. Sem esses estados, “continuar” um treino não é reproduzir a próxima
atualização.

## 1. Salvar retomada completa

```python
import tempfile
from pathlib import Path
import numpy as np
from minitorch import data, nn, optim
from minitorch.training import TrainingCheckpoint, Trainer, JSONLLogger

workdir = Path(tempfile.mkdtemp(prefix="minitorch-run-"))
x = np.array([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
y = np.array([0, 1, 1, 0])
train_loader = data.DataLoader(data.TensorDataset(x, y), batch_size=2, shuffle=True, seed=7)
model = nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 2))
optimizer = optim.Adam(model.parameters(), lr=0.02)
trainer = Trainer(
    model, optimizer, nn.CrossEntropyLoss(),
    callbacks=[
        JSONLLogger(workdir / "experimento.jsonl", run_name="baseline-a"),
        TrainingCheckpoint(workdir / "epoch-{epoch:03d}.npz", every=1),
    ],
)
trainer.fit(train_loader, epochs=2)
```

O callback captura o `DataLoader` ativo durante o treino. O arquivo NPZ inclui
metadados JSON e arrays numéricos, e é lido com `allow_pickle=False`; não use
checkpoints de fontes não confiáveis sem conferir a origem e a integridade.

## 2. Restaurar em processo novo

Crie novamente a mesma arquitetura, otimizador, scheduler e loader com a mesma
configuração. Depois restaure o estado antes de continuar:

```python
from minitorch.training import load_training_checkpoint

# Recrie a mesma arquitetura, otimizador e loader com a mesma configuração.
restored_model = nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 2))
restored_optimizer = optim.Adam(restored_model.parameters(), lr=0.02)
restored_trainer = Trainer(restored_model, restored_optimizer, nn.CrossEntropyLoss())
restored_loader = data.DataLoader(data.TensorDataset(x, y), batch_size=2, shuffle=True, seed=7)
metadata = load_training_checkpoint(
    workdir / "epoch-002.npz", restored_trainer, train_loader=restored_loader,
)
print("retomando após época", metadata["trainer"]["epoch"])
restored_trainer.fit(restored_loader, epochs=5)  # mais cinco épocas
```

`epochs` representa quantas épocas adicionais executar. O `Trainer` retoma a
numeração com base em `trainer.epoch`.

## 3. O que é restaurado

- `model.state_dict()` e `optimizer.state_dict()`;
- estado opcional do scheduler compatível;
- época e `global_step` do Trainer;
- estado serializável do DataLoader/samplers e transforms que implementam o
  protocolo de estado;
- RNG global do MiniTorch e `numpy.random`;
- estados de `numpy.random.Generator` registrados nos módulos e callbacks
  suportados pela implementação.

A restauração valida a compatibilidade antes de aplicar os estados e mantém uma
cópia de rollback para evitar deixar o modelo parcialmente alterado se a carga
falhar. Datasets customizados devem fornecer identidade/fingerprint estável; um
fingerprint genérico por tipo/tamanho não detecta alterações no conteúdo de todos
os datasets arbitrários.

## 4. Log JSON Lines

`JSONLLogger` acrescenta eventos `run_start`, `epoch` e `run_end`, com metadados
do ambiente e métricas por época. O formato é append-only e fácil de processar
com ferramentas externas; não é um servidor de tracking, nem substitui MLflow,
Weights & Biases ou TensorBoard quando houver necessidade de colaboração remota.

## 5. Checkpoint de época não é checkpoint de minibatch

O estado do loader e do Trainer é voltado à retomada entre épocas. Interrupção no
meio de uma época pode exigir reiniciar a época corrente. Para retomada exata a
cada minibatch, seria necessário também persistir gradientes acumulados, cursor
interno do iterador/prefetch e estado de qualquer transformação customizada.

## 6. Segurança e operação

- Não use pickle para checkpoints compartilhados.
- Preserve o arquivo original antes de substituir checkpoints.
- Faça gravação atômica e mantenha cópias versionadas.
- Registre seed, versão do MiniTorch/NumPy, dataset e hiperparâmetros no manifesto
  de cada experimento.
- Não inclua tokens, credenciais, dados pessoais ou amostras sensíveis nos logs.
