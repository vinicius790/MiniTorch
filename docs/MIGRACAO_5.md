# Guia de migração para MiniTorch 5.0.0

A versão 5.0.0 estabelece uma nova linha principal de compatibilidade e eleva o Python mínimo para 3.11. O objetivo é modernizar a matriz de manutenção e acrescentar retomada determinística do `DataLoader`, sem trocar o núcleo NumPy-first nem remover as APIs públicas de tensor, autograd, camadas, otimizadores ou modelos.

## 1. Requisitos de ambiente

- **Python:** 3.11 ou superior. Python 3.10 não faz parte da matriz suportada da versão 5.x.
- **NumPy:** 1.24 ou superior.
- **Runtime:** continua dependendo somente de NumPy. Ferramentas de teste, segurança e benchmark pertencem ao extra `dev` ou `security`.

Atualize o ambiente e reinstale o pacote:

```bash
python -m pip install --upgrade "numpy>=1.24"
python -m pip install --upgrade "minitorch>=5.0,<6"
```

Para desenvolver a partir do repositório:

```bash
python -m pip install -e ".[dev,security]"
```

## 2. Retomada do DataLoader entre épocas

`DataLoader.state_dict()` e `DataLoader.load_state_dict(state)` permitem salvar e restaurar o estado do embaralhamento, dos samplers integrados e dos geradores aleatórios encontrados nos transforms compatíveis. Para salvar em disco, use `save_state(path)` e `load_state(path)`.

```python
from minitorch.data import DataLoader

loader = DataLoader(dataset, batch_size=64, shuffle=True, seed=123)

# Execute uma época completa.
for batch in loader:
    train_step(batch)

# Salve entre épocas; o arquivo usa NPZ + JSON, sem pickle.
loader.save_state("run/loader-state.npz")

# Em uma execução posterior, reconstrua dataset/transforms com a mesma configuração.
resumed = DataLoader(dataset, batch_size=64, shuffle=True, seed=123)
resumed.load_state("run/loader-state.npz")
for batch in resumed:
    train_step(batch)
```

Restrições importantes:

- O estado representa um limite entre épocas. Salvar ou restaurar enquanto um iterador está ativo gera `RuntimeError`.
- O dataset, batch size, `shuffle`, `drop_last`, sampler e pipeline de RNG devem ser compatíveis.
- `TensorDataset`, `Subset`, `TransformDataset` e `ConcatDataset` integrados recebem assinatura/fingerprint dos seus dados/configurações. Para datasets personalizados, a assinatura padrão usa tipo e comprimento; o responsável pelo dataset deve garantir que os dados externos não mudaram.
- Geradores `numpy.random.Generator` em transforms são capturados quando acessíveis pelo atributo público `rng`. Um transform que use aleatoriedade global ou estado oculto próprio não pode prometer retomada bit a bit.
- O estado do loader não substitui o checkpoint do modelo, otimizador, scheduler ou scaler. Salve esses estados separadamente.

## 3. Compatibilidade dos checkpoints

Os arquivos `.npz` simples criados por `minitorch.serialization` continuam legíveis na versão 5.0.0. O formato não usa pickle. Continue preferindo `minitorch.serialization.load` para arquivos do framework e nunca carregue checkpoints desconhecidos com rotinas que executem código.

## 4. API e comportamento numérico

As APIs públicas anteriores de Tensor, autograd, `nn`, `optim`, `functional`, modelos e CLI foram mantidas. A versão 5.0.0 adiciona APIs de estado e ferramentas de engenharia; não exige reescrever modelos existentes.

A correção de acumulação de gradientes em microbatches pode mudar o resultado de treinamento em relação a versões anteriores quando os microbatches tinham tamanhos diferentes: a normalização agora pondera pelo número de amostras, tornando o último microbatch incompleto equivalente ao lote concatenado.

As convenções de subgradientes em pontos não diferenciáveis estão descritas em [SUBGRADIENTS.md](SUBGRADIENTS.md).

## 5. Verificações recomendadas após a migração

```bash
python -m minitorch info
python tools/test_matrix.py --coverage
python tools/gen_api_ref.py --check
python tools/bench_pyperf.py --smoke --output docs/benchmarks/local-smoke.json
```

O benchmark `--smoke` é uma verificação rápida do harness, não um resultado científico comparável. Para medições rigorosas, instale `.[dev]` e execute `python tools/bench_pyperf.py --rigorous` em máquina ociosa, registrando CPU, sistema operacional, Python, NumPy, BLAS, dtype e formas.
