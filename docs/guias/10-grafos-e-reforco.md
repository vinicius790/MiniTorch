# Guia 10 — Redes de grafos e aprendizado por reforço

## 1. Grafos: `edge_index` e scatter

Um grafo é `x` (N, F) mais `edge_index` (2, E): linha 0 = origem, linha 1 =
destino. A agregação de mensagens é um **scatter** diferenciável:

```python
import numpy as np
import minitorch as mt
from minitorch import nn

arestas = np.array([[0, 1, 1, 2], [1, 0, 2, 1]])  # 0 — 1 — 2
x = mt.Tensor(np.array([[1.0], [2.0], [4.0]]), requires_grad=True)
soma_vizinhos = mt.F.scatter_add(x[arestas[0]], arestas[1], 3)
print(soma_vizinhos.data.ravel())  # [2, 5, 2]
soma_vizinhos.sum().backward()
print(x.grad.ravel())  # grau de cada nó
```

`scatter_mean`, `scatter_max` e `segment_softmax` completam o conjunto.

## 2. Camadas GNN

```python
gcn = nn.GCNConv(1, 4)
gat = nn.GATConv(1, 4, heads=2)
sage = nn.SAGEConv(1, 4, aggr="max")
gin = nn.GINConv(nn.Sequential(nn.Linear(1, 4), nn.ReLU()))
for camada in (gcn, gat, sage, gin):
    print(type(camada).__name__, camada(x, arestas).shape)
```

Todas são **equivariantes a permutações**: renumerar os nós só renumera as saídas.

Para classificar grafos inteiros, junte-os com `batch_graphs` e resuma os nós:

```python
from minitorch.nn.graph import batch_graphs, global_mean_pool

grafos, y = mt.datasets.make_graph_classification(6, seed=0)
xs, ei, lote = batch_graphs(grafos)
h = gin(mt.Tensor(xs), ei)
print(global_mean_pool(h, lote).shape)  # (6, 4): um vetor por grafo
```

## 3. Ambientes de RL

API no estilo Gymnasium: `reset(seed) -> (obs, info)` e
`step(a) -> (obs, recompensa, terminated, truncated, info)`.

```python
from minitorch import rl

env = rl.CartPole()
obs, _ = env.reset(seed=0)
total, fim = 0.0, False
while not fim:
    obs, r, terminou, truncou, _ = env.step(int(obs[2] > 0))  # empurra para o lado da queda
    total, fim = total + r, terminou or truncou
print("heurística simples equilibrou por", total, "passos")
```

Também há `GridWorld` (labirinto com buracos), `MultiArmedBandit` e `VectorEnv`
(N ambientes em lote com reinício automático).

## 4. Agentes

```python
grade = rl.GridWorld(size=4, pits=[(1, 1)])
q, retornos = rl.q_learning(grade, episodes=200, seed=0)
print("Q-learning:", rl.evaluate(grade, rl.greedy_policy(q), episodes=3)[0])

rede = lambda n_in, n_out: nn.Sequential(nn.Linear(n_in, 32), nn.Tanh(), nn.Linear(32, n_out))
oh = rl.GridWorld(size=4, obs_type="onehot", max_steps=30)
reinforce = rl.REINFORCE(rede(16, 4), baseline=rede(16, 1), lr=0.02, gamma=0.95)
print("REINFORCE (últimos):", np.mean(reinforce.train(oh, 60, seed=0)[-10:]).round(2))
```

`rl.DQN` (replay, rede-alvo, Double DQN) e `rl.A2C` (ambientes vetorizados + GAE)
seguem a mesma ideia; `rl.compute_gae` e `rl.discounted_returns` estão expostos
para quem quiser montar o próprio algoritmo. Exemplos: `examples/rl_gridworld.py`,
`examples/rl_cartpole.py`, `examples/bandits.py`, `examples/gnn_communities.py`,
`examples/gin_graph_classification.py`.
