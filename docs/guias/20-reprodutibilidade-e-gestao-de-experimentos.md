# Reprodutibilidade e gestão de experimentos

A versão 5.2.0 adiciona duas ferramentas locais: `minitorch.reproducibility` e `minitorch.experiment`. Elas não substituem um sistema de tracking remoto; fornecem um fluxo portátil, sem serviço externo, adequado a aulas, pesquisa exploratória e protótipos.

## 1. Fixar todas as fontes aleatórias

```python
import numpy as np
import minitorch as mt
from minitorch import nn, Tensor
from minitorch.reproducibility import seed_everything

model = nn.Sequential(
    nn.Dropout(0.2, rng=np.random.default_rng(0)),
    nn.Linear(16, 4, rng=np.random.default_rng(1)),
)
report = seed_everything(42, model)
batch = Tensor(np.ones((4, 16)))
print(report)
```

`seed_everything` inicializa `random` da biblioteca padrão, o RNG legado `np.random`, o gerador global do MiniTorch e geradores `numpy.random.Generator` encontrados nos módulos do modelo. Geradores compartilhados são semeados uma vez. Sementes garantem repetibilidade dentro do escopo de versões/ambiente testado, não igualdade binária universal entre plataformas ou versões BLAS.

## 2. Capturar e restaurar estados

```python
from minitorch.reproducibility import capture_rng_state, restore_rng_state

state = capture_rng_state(model)
# operações que consomem aleatoriedade
restore_rng_state(state, model)
```

A restauração valida o schema, os tipos de bit generator e a árvore de geradores do modelo. Com `strict=True`, a estrutura do modelo deve corresponder à capturada. O estado é um objeto Python JSON-safe; checkpoints de treinamento o serializam como metadados JSON dentro do NPZ sem pickle.

## 3. Escopo temporário de sementes

```python
from minitorch.reproducibility import reproducibility_context

with reproducibility_context(7, model):
    output_a = model(batch)
# os estados anteriores são restaurados aqui
```

Use esse contexto para comparar configurações sem deixar o RNG global do chamador alterado. Não o use para executar concorrência que compartilhe os mesmos geradores globais: o contexto é deliberadamente process-local.

## 4. Criar uma execução auditável

```python
from minitorch.experiment import ExperimentRun
from minitorch.training import JSONLLogger

with ExperimentRun("runs", "baseline-mlp", {"lr": 1e-3, "batch": 32}, seed=42) as run:
    log_path = run.path_for("metrics.jsonl")
    # trainer.callbacks.append(JSONLLogger(log_path, "baseline-mlp"))
    # trainer.fit(train_loader, epochs=20, val_loader=val_loader)
    run.write_json("summary.json", {"status": "completed"})
    run.record_artifact("summary.json")
```

A pasta tem `config.json`, `environment.json` e `manifest.json`. Artefatos registrados contêm caminho relativo, tamanho em bytes e SHA-256. O contexto finaliza o manifesto com `completed` ou `failed`; arquivos não registrados não são incluídos automaticamente no manifesto.

## 5. Checkpoint completo

`TrainingCheckpoint`/`save_training_checkpoint` inclui parâmetros, estado do otimizador, scheduler opcional, época, passo global, DataLoader entre épocas e RNGs Python/NumPy/MiniTorch/módulos. O formato é NPZ + JSON e `allow_pickle=False`. Para retomar, forneça o mesmo tipo de modelo/otimizador e os componentes salvos (loader/scheduler quando existentes). Não é checkpoint intra-batch nem snapshot de processo, threads ou estado externo de um dataset customizado.

## 6. Ambiente e limites

`environment_report()` registra versão de Python, NumPy, sistema, plataforma e variáveis de threads BLAS relevantes. `python -m minitorch doctor --json` indica runtime e extras detectados. Um relatório de ambiente melhora a proveniência, mas não congela sistema operacional, compiladores, CPU, BLAS ou dependências. Para resultados científicos, arquive também os dados, o protocolo de split, a licença, hashes, hiperparâmetros, métricas de validação/teste e os comandos exatos.
