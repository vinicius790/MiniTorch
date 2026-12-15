# `minitorch` — Pacote principal: Tensor e funções de criação

MiniTorch — framework de deep learning do zero (estilo PyTorch), sobre NumPy.

| Nome | Tipo | Descrição |
|---|---|---|
| [`Tensor`](#tensor) | classe | Array denso (NumPy) com rastreamento opcional de gradiente. |
| [`tensor`](#tensor) | função | Cria um tensor **copiando** os dados (como ``torch.tensor``). |
| [`zeros`](#zeros) | função | Tensor de zeros com o shape dado (dtype padrão de ponto flutuante). |
| [`ones`](#ones) | função | Tensor de uns com o shape dado. |
| [`full`](#full) | função | Tensor preenchido com ``fill_value``. |
| [`zeros_like`](#zeros_like) | função | Zeros com o shape (e o dtype) de ``t``. |
| [`ones_like`](#ones_like) | função | Uns com o shape (e o dtype) de ``t``. |
| [`arange`](#arange) | função | Valores espaçados de ``step`` em ``[start, stop)``, como ``np.arange``. |
| [`linspace`](#linspace) | função | ``num`` valores igualmente espaçados em ``[start, stop]``. |
| [`eye`](#eye) | função | Matriz identidade ``n × m`` (``m`` padrão = ``n``). |
| [`randn`](#randn) | função | Normal padrão N(0, 1). |
| [`rand`](#rand) | função | Uniforme em [0, 1). |
| [`randint`](#randint) | função | Inteiros uniformes em [low, high) (tensor int64, sem gradiente). |
| [`cat`](#cat) | função | Concatena ao longo de um eixo existente. |
| [`concatenate`](#concatenate) | função | Concatena ao longo de um eixo existente. |
| [`stack`](#stack) | função | Empilha ao longo de um eixo novo. |
| [`where`](#where) | função | Escolhe ``a`` onde ``condition`` é verdadeira e ``b`` no resto. |
| [`maximum`](#maximum) | função | Máximo elemento a elemento (gradiente vai para o maior; empates dividem). |
| [`minimum`](#minimum) | função | Mínimo elemento a elemento (gradiente vai para o menor; empates dividem). |
| [`einsum`](#einsum) | função | Soma de Einstein diferenciável, ex.: ``einsum("bij,bjk->bik", a, b)``. |
| [`outer`](#outer) | função | Produto externo de dois vetores: (n,) x (m,) → (n, m). |
| [`no_grad`](#no_grad) | classe | Dentro do bloco nenhuma operação entra na fita (inferência/avaliação):: |
| [`enable_grad`](#enable_grad) | classe | Reativa a fita dentro de um bloco ``no_grad``. |
| [`set_grad_enabled`](#set_grad_enabled) | classe | Liga/desliga a fita. ``set_grad_enabled(False)`` vale imediatamente; usado com ``with`` (ou como decorator) o estado anterior é restaurado na saída. |
| [`is_grad_enabled`](#is_grad_enabled) | função | True se novas operações estão sendo registradas na fita. |
| [`manual_seed`](#manual_seed) | função | Reinicia o gerador global (``randn``, inicialização de camadas, Dropout...). |
| [`get_rng`](#get_rng) | função | Gerador global usado quando nenhum ``rng`` explícito é informado. |
| [`set_default_dtype`](#set_default_dtype) | função | Define o dtype de ponto flutuante dos novos tensores (padrão: float64). |
| [`get_default_dtype`](#get_default_dtype) | função | dtype de ponto flutuante usado por novos tensores. |
| [`save`](#save) | função | Grava um mapeamento ``nome → array/Tensor/número`` em ``path`` (.npz). |
| [`load`](#load) | função | Lê um arquivo gravado por :func:`save` e devolve ``nome → np.ndarray``. |
| `autograd` | módulo | Ferramentas de autograd: ``grad`` funcional, gradiente numérico e ``gradcheck``. |
| `data` | módulo | Datasets, samplers e DataLoader (estilo ``torch.utils.data``). |
| `datasets` | módulo | Datasets sintéticos (sem rede) para exemplos e testes, e atalho para o MNIST. |
| `functional` | módulo | Operações funcionais de alto nível (estilo ``torch.nn.functional``). |
| `metrics` | módulo | Métricas de avaliação sobre Tensors ou arrays. |
| `nn` | módulo | Camadas, contêineres, perdas e utilitários de rede neural (estilo ``torch.nn``). |
| `optim` | módulo | Otimizadores (estilo ``torch.optim``) e agendadores de taxa de aprendizado. |
| `model_selection` | módulo | Validadores de partições para avaliação robusta de modelos. |
| `batch_augment` | módulo | Aumentos de lote para classificação: MixUp e CutMix. |
| `models` | módulo | Zoo de modelos prontos: MLP configurável, LeNet-5, ResNet compacta, autoencoder, VAE e GPT (decoder-only) — todos montados só com as camadas do ``minitorch.nn``. |
| `text` | módulo | Texto: tokenizadores (caracteres e BPE), janelas de treino e amostragem de tokens. |
| `training` | módulo | Loop de treino reutilizável com callbacks (no espírito do Keras/Lightning, em pequeno). |
| `transforms` | módulo | Transformações de dados por amostra (estilo ``torchvision.transforms``), em NumPy. |
| `viz` | módulo | Visualização da fita de autograd. |
| `diagnostics` | módulo | Diagnósticos de treino: fluxo de gradientes e estatísticas de ativações. |
| `linalg` | módulo | Álgebra linear diferenciável (traço, solve, inversa, logdet, potência). |
| `distillation` | módulo | Perdas de destilação e contrastivas (InfoNCE) compostas de ops diferenciáveis. |
| `evaluation` | módulo | Métricas de avaliação: ranking, calibração, deriva de dados e justiça. |
| `uncertainty` | módulo | Quantificação de incerteza: temperature scaling e predição conforme. |
| `alignment` | módulo | Perdas de alinhamento por preferência para LLMs (DPO, IPO, SimPO e ORPO). |
| `bayes_opt` | módulo | Otimização bayesiana de hiperparâmetros com Processos Gaussianos em NumPy puro. |
| `flow_matching` | módulo | ODEs neurais diferenciáveis e Conditional Flow Matching (Rectified Flow) sobre NumPy. |
| `pinn` | módulo | Redes neurais informadas por física (PINNs), SIREN e propagação analítica de jatos. |
| `timeseries` | módulo | Arquiteturas modernas, normalização reversível e métricas de séries temporais. |
| `interop_pandas` | módulo | Interoperabilidade opcional com Pandas (DataFrames tabulares, séries e relatórios). |
| `interop_torch` | módulo | Interoperabilidade opcional com PyTorch: ponte de tensores, pesos e paridade. |
| `interop_domains` | módulo | Pontes da tríade NumPy-Pandas-PyTorch nos 15 domínios de Deep Learning do MiniTorch. |
| `interop_hub` | módulo | Orquestrador TriadSession e tradutor estendido para PyTorch. |
| `adversarial` | módulo | Ataques adversariais por gradiente e avaliação de robustez. |
| `diffusion` | módulo | Modelos de difusão (DDPM, Ho et al., 2020) e amostragem DDIM (Song et al., 2021). |
| `distributions` | módulo | Distribuições de probabilidade diferenciáveis (estilo ``torch.distributions``). |
| `experiment` | módulo | Diretórios de experimento offline, com configuração e proveniência auditáveis. |
| `explain` | módulo | Explicabilidade: atribuição de importância às entradas via gradientes. |
| `export` | módulo | Exporta modelos para **inferência em NumPy puro** (sem MiniTorch instalado). |
| `flows` | módulo | Fluxos normalizadores: densidade exata por mudança de variáveis. |
| `plot` | módulo | Gráficos em SVG puro (sem matplotlib) e relatórios HTML. |
| `profiler` | módulo | Profiler de operações: tempo e memória por ``Function`` (forward e backward). |
| `quantization` | módulo | Quantização int8: pós-treino (dinâmica), treino consciente de quantização (QAT) e inferência com aritmética inteira. |
| `reproducibility` | módulo | Controle explícito de sementes e estados aleatórios do MiniTorch. |
| `rl` | módulo | Aprendizado por reforço: ambientes em NumPy, buffers, GAE e agentes (Q-learning, REINFORCE, DQN, A2C) construídos sobre ``minitorch.nn``. |
| `tune` | módulo | Busca de hiperparâmetros: grade, aleatória e *successive halving*. |
| `utils` | módulo | Utilitários gerais (``minitorch.utils.checkpoint``). |
| `F` | módulo | Operações funcionais de alto nível (estilo ``torch.nn.functional``). |
| [`__version__`](#__version__) | constante |  |

## Detalhes

### Tensor

```python
Tensor(data: 'ArrayLike', requires_grad: 'bool' = False, _ctx: 'Optional[Function]' = None, name: 'str' = '', dtype: 'DTypeLike' = None) -> 'None'
```

Array denso (NumPy) com rastreamento opcional de gradiente.

### tensor

```python
tensor(data: 'ArrayLike', requires_grad: 'bool' = False, dtype: 'DTypeLike' = None) -> 'Tensor'
```

Cria um tensor **copiando** os dados (como ``torch.tensor``).

### zeros

```python
zeros(*shape: 'Any', requires_grad: 'bool' = False, dtype: 'DTypeLike' = None) -> 'Tensor'
```

Tensor de zeros com o shape dado (dtype padrão de ponto flutuante).

### ones

```python
ones(*shape: 'Any', requires_grad: 'bool' = False, dtype: 'DTypeLike' = None) -> 'Tensor'
```

Tensor de uns com o shape dado.

### full

```python
full(shape: 'Union[int, Sequence[int]]', fill_value: 'float', requires_grad: 'bool' = False, dtype: 'DTypeLike' = None) -> 'Tensor'
```

Tensor preenchido com ``fill_value``.

### zeros_like

```python
zeros_like(t: 'Tensor', requires_grad: 'bool' = False) -> 'Tensor'
```

Zeros com o shape (e o dtype) de ``t``.

### ones_like

```python
ones_like(t: 'Tensor', requires_grad: 'bool' = False) -> 'Tensor'
```

Uns com o shape (e o dtype) de ``t``.

### arange

```python
arange(start: 'float', stop: 'Optional[float]' = None, step: 'float' = 1, requires_grad: 'bool' = False, dtype: 'DTypeLike' = None) -> 'Tensor'
```

Valores espaçados de ``step`` em ``[start, stop)``, como ``np.arange``.

### linspace

```python
linspace(start: 'float', stop: 'float', num: 'int', requires_grad: 'bool' = False, dtype: 'DTypeLike' = None) -> 'Tensor'
```

``num`` valores igualmente espaçados em ``[start, stop]``.

### eye

```python
eye(n: 'int', m: 'Optional[int]' = None, requires_grad: 'bool' = False, dtype: 'DTypeLike' = None) -> 'Tensor'
```

Matriz identidade ``n × m`` (``m`` padrão = ``n``).

### randn

```python
randn(*shape: 'Any', requires_grad: 'bool' = False, rng: 'Optional[np.random.Generator]' = None, dtype: 'DTypeLike' = None) -> 'Tensor'
```

Normal padrão N(0, 1).

### rand

```python
rand(*shape: 'Any', requires_grad: 'bool' = False, rng: 'Optional[np.random.Generator]' = None, dtype: 'DTypeLike' = None) -> 'Tensor'
```

Uniforme em [0, 1).

### randint

```python
randint(low: 'int', high: 'int', size: 'Union[int, Sequence[int]]', rng: 'Optional[np.random.Generator]' = None) -> 'Tensor'
```

Inteiros uniformes em [low, high) (tensor int64, sem gradiente).

### cat

```python
cat(tensors: 'Sequence[Tensor]', axis: 'int' = 0) -> 'Tensor'
```

Concatena ao longo de um eixo existente.

### concatenate

```python
concatenate(tensors: 'Sequence[Tensor]', axis: 'int' = 0) -> 'Tensor'
```

Concatena ao longo de um eixo existente.

### stack

```python
stack(tensors: 'Sequence[Tensor]', axis: 'int' = 0) -> 'Tensor'
```

Empilha ao longo de um eixo novo.

### where

```python
where(condition: 'ArrayLike', a: 'ArrayLike', b: 'ArrayLike') -> 'Tensor'
```

Escolhe ``a`` onde ``condition`` é verdadeira e ``b`` no resto.

### maximum

```python
maximum(a: 'ArrayLike', b: 'ArrayLike') -> 'Tensor'
```

Máximo elemento a elemento (gradiente vai para o maior; empates dividem).

### minimum

```python
minimum(a: 'ArrayLike', b: 'ArrayLike') -> 'Tensor'
```

Mínimo elemento a elemento (gradiente vai para o menor; empates dividem).

### einsum

```python
einsum(subscripts: 'str', *operands: 'ArrayLike') -> 'Tensor'
```

Soma de Einstein diferenciável, ex.: ``einsum("bij,bjk->bik", a, b)``.

### outer

```python
outer(a: 'Tensor', b: 'Tensor') -> 'Tensor'
```

Produto externo de dois vetores: (n,) x (m,) → (n, m).

### no_grad

```python
no_grad() -> 'None'
```

Dentro do bloco nenhuma operação entra na fita (inferência/avaliação)::

### enable_grad

```python
enable_grad() -> 'None'
```

Reativa a fita dentro de um bloco ``no_grad``.

### set_grad_enabled

```python
set_grad_enabled(mode: 'bool') -> 'None'
```

Liga/desliga a fita. ``set_grad_enabled(False)`` vale imediatamente; usado com ``with`` (ou como decorator) o estado anterior é restaurado na saída.

### is_grad_enabled

```python
is_grad_enabled() -> 'bool'
```

True se novas operações estão sendo registradas na fita.

### manual_seed

```python
manual_seed(seed: 'Optional[int]') -> 'np.random.Generator'
```

Reinicia o gerador global (``randn``, inicialização de camadas, Dropout...).

### get_rng

```python
get_rng() -> 'np.random.Generator'
```

Gerador global usado quando nenhum ``rng`` explícito é informado.

### set_default_dtype

```python
set_default_dtype(dtype: 'DTypeLike') -> 'None'
```

Define o dtype de ponto flutuante dos novos tensores (padrão: float64).

### get_default_dtype

```python
get_default_dtype() -> 'np.dtype'
```

dtype de ponto flutuante usado por novos tensores.

### save

```python
save(state: 'Mapping[str, Any]', path: 'PathLike') -> 'Path'
```

Grava um mapeamento ``nome → array/Tensor/número`` em ``path`` (.npz).

### load

```python
load(path: 'PathLike') -> 'Dict[str, np.ndarray]'
```

Lê um arquivo gravado por :func:`save` e devolve ``nome → np.ndarray``.

### __version__

```python
__version__
```
