# `minitorch.rl` — Aprendizado por reforço e adaptadores de ambiente

Aprendizado por reforço: ambientes em NumPy, buffers, GAE e agentes (Q-learning, REINFORCE, DQN, A2C) construídos sobre ``minitorch.nn``.

| Nome | Tipo | Descrição |
|---|---|---|
| [`Env`](#env) | classe | Base dos ambientes. |
| [`Discrete`](#discrete) | classe | Espaço {0, …, n-1}. |
| [`Box`](#box) | classe | Caixa contínua ``[low, high]`` de shape ``shape``. |
| [`CartPole`](#cartpole) | classe | Pêndulo invertido sobre carrinho; ações 0 (empurra à esquerda) e 1 (direita). |
| [`GridWorld`](#gridworld) | classe | Grade ``size × size``: parte de ``start`` até ``goal`` evitando ``pits``. |
| [`MultiArmedBandit`](#multiarmedbandit) | classe | k braços; puxar o braço ``a`` rende N(μ_a, 1) com μ ~ N(0, 1). |
| [`VectorEnv`](#vectorenv) | classe | N ambientes em lote; ao terminar/truncar, o ambiente é reiniciado sozinho e a observação devolvida já é a do novo episódio (a final vai em ``info["final_obs"]``). |
| [`GymnasiumAdapter`](#gymnasiumadapter) | classe | Adapta um ambiente Gymnasium sem importá-lo como dependência obrigatória. |
| [`adapt_gymnasium`](#adapt_gymnasium) | função | Atalho para construir :class:`GymnasiumAdapter`. |
| [`ReplayBuffer`](#replaybuffer) | classe | Memória circular de transições ``(obs, ação, recompensa, próxima obs, terminou)``. |
| [`discounted_returns`](#discounted_returns) | função | ``G_t = r_t + γ·G_{t+1}`` (de trás para frente), zerando após ``dones[t]``. |
| [`compute_gae`](#compute_gae) | função | Generalized Advantage Estimation (Schulman et al., 2016). |
| [`q_learning`](#q_learning) | função | Q-learning tabular (Watkins, 1989) para observações discretas (índices). |
| [`greedy_policy`](#greedy_policy) | função | Política gulosa a partir de uma tabela Q. |
| [`evaluate`](#evaluate) | função | Retorno médio e desvio de ``episodes`` episódios com a política dada. |
| [`REINFORCE`](#reinforce) | classe | Gradiente de política de Monte Carlo (Williams, 1992). |
| [`DQN`](#dqn) | classe | Deep Q-Network (Mnih et al., 2015) com replay, rede-alvo e Double DQN. |
| [`A2C`](#a2c) | classe | Advantage Actor-Critic síncrono com ambientes vetorizados e GAE. |
| [`PPO`](#ppo) | classe | Proximal Policy Optimization (Schulman et al.) com surrogate recortado e GAE. |
| [`run_bandit`](#run_bandit) | função | Joga ``steps`` rodadas com ``"epsilon"`` (ε-guloso), ``"ucb"`` (UCB1, Auer et al., 2002) ou ``"thompson"`` (amostragem de Thompson gaussiana). |

## Detalhes

### Env

```python
Env() -> 'None'
```

Base dos ambientes.

### Discrete

```python
Discrete(n: 'int') -> 'None'
```

Espaço {0, …, n-1}.

### Box

```python
Box(low: 'Any', high: 'Any', shape: 'Sequence[int]') -> 'None'
```

Caixa contínua ``[low, high]`` de shape ``shape``.

### CartPole

```python
CartPole(max_steps: 'int' = 500) -> 'None'
```

Pêndulo invertido sobre carrinho; ações 0 (empurra à esquerda) e 1 (direita).

### GridWorld

```python
GridWorld(size: 'int' = 4, start: 'Tuple[int, int]' = (0, 0), goal: 'Optional[Tuple[int, int]]' = None, pits: 'Sequence[Tuple[int, int]]' = (), slip: 'float' = 0.0, s...)
```

Grade ``size × size``: parte de ``start`` até ``goal`` evitando ``pits``.

### MultiArmedBandit

```python
MultiArmedBandit(k: 'int' = 10, seed: 'Optional[int]' = None) -> 'None'
```

k braços; puxar o braço ``a`` rende N(μ_a, 1) com μ ~ N(0, 1).

### VectorEnv

```python
VectorEnv(env_fns: 'Sequence[Callable[[], Env]]') -> 'None'
```

N ambientes em lote; ao terminar/truncar, o ambiente é reiniciado sozinho e a observação devolvida já é a do novo episódio (a final vai em ``info["final_obs"]``).

### GymnasiumAdapter

```python
GymnasiumAdapter(env: 'Any') -> 'None'
```

Adapta um ambiente Gymnasium sem importá-lo como dependência obrigatória.

### adapt_gymnasium

```python
adapt_gymnasium(env: 'Any') -> 'GymnasiumAdapter'
```

Atalho para construir :class:`GymnasiumAdapter`.

### ReplayBuffer

```python
ReplayBuffer(capacity: 'int', obs_shape: 'Tuple[int, ...]', rng: 'Optional[np.random.Generator]' = None) -> 'None'
```

Memória circular de transições ``(obs, ação, recompensa, próxima obs, terminou)``.

### discounted_returns

```python
discounted_returns(rewards: 'np.ndarray', gamma: 'float', dones: 'Optional[np.ndarray]' = None, bootstrap: 'float' = 0.0) -> 'np.ndarray'
```

``G_t = r_t + γ·G_{t+1}`` (de trás para frente), zerando após ``dones[t]``.

### compute_gae

```python
compute_gae(rewards: 'np.ndarray', values: 'np.ndarray', dones: 'np.ndarray', last_value: 'np.ndarray', gamma: 'float' = 0.99, lam: 'float' = 0.95) -> 'Tuple[np.ndarray...)
```

Generalized Advantage Estimation (Schulman et al., 2016).

### q_learning

```python
q_learning(env: 'Env', episodes: 'int' = 500, alpha: 'float' = 0.5, gamma: 'float' = 0.99, epsilon: 'float' = 0.1, seed: 'Optional[int]' = None) -> 'Tuple[np.ndarray, ...)
```

Q-learning tabular (Watkins, 1989) para observações discretas (índices).

### greedy_policy

```python
greedy_policy(q: 'np.ndarray') -> 'Callable[[Any], int]'
```

Política gulosa a partir de uma tabela Q.

### evaluate

```python
evaluate(env: 'Env', policy: 'Callable[[Any], int]', episodes: 'int' = 10, seed: 'Optional[int]' = None) -> 'Tuple[float, float]'
```

Retorno médio e desvio de ``episodes`` episódios com a política dada.

### REINFORCE

```python
REINFORCE(policy: 'Module', lr: 'float' = 0.01, gamma: 'float' = 0.99, baseline: 'Union[str, Module]' = 'mean', entropy_coef: 'float' = 0.0, optimizer: 'Optional[Opti...)
```

Gradiente de política de Monte Carlo (Williams, 1992).

### DQN

```python
DQN(q_net: 'Module', n_actions: 'int', obs_shape: 'Tuple[int, ...]', lr: 'float' = 0.001, gamma: 'float' = 0.99, buffer_size: 'int' = 10000, batch_size: 'int' =...)
```

Deep Q-Network (Mnih et al., 2015) com replay, rede-alvo e Double DQN.

### A2C

```python
A2C(actor: 'Module', critic: 'Module', lr: 'float' = 0.003, gamma: 'float' = 0.99, lam: 'float' = 0.95, n_steps: 'int' = 8, entropy_coef: 'float' = 0.01, value_...)
```

Advantage Actor-Critic síncrono com ambientes vetorizados e GAE.

### PPO

```python
PPO(obs_dim: 'int', n_actions: 'int', hidden: 'int' = 64, lr: 'float' = 0.0003, gamma: 'float' = 0.99, gae_lambda: 'float' = 0.95, clip_eps: 'float' = 0.2, ...)
```

Proximal Policy Optimization (Schulman et al.) com surrogate recortado e GAE.

### run_bandit

```python
run_bandit(bandit: 'MultiArmedBandit', steps: 'int' = 1000, strategy: 'str' = 'ucb', epsilon: 'float' = 0.1, c: 'float' = 2.0, seed: 'Optional[int]' = None) -> 'Dict[s...)
```

Joga ``steps`` rodadas com ``"epsilon"`` (ε-guloso), ``"ucb"`` (UCB1, Auer et al., 2002) ou ``"thompson"`` (amostragem de Thompson gaussiana).
