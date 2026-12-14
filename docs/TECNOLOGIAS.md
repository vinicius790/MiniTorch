# Tecnologias e decisões de projeto

## Stack

| Tecnologia | Papel |
|---|---|
| **Python ≥ 3.11** | Linguagem (CI em 3.11–3.15; 3.10 encerrou suporte oficial) |
| **NumPy ≥ 1.24** | Arrays, BLAS (matmul), ufuncs — única dependência de execução; 1.24.4 na linha mínima de Python 3.11 e 2.5.5 na linha atual |
| **pytest + pytest-cov + Hypothesis** | Testes unitários, de gradiente, de exemplos, propriedades e cobertura |
| **Ruff 0.17.6** | Lint (pyflakes, pycodestyle, isort, bugbear, pyupgrade) e formatação, versão fixa em CI/pre-commit |
| **urllib + gzip + hashlib** | MNIST / Fashion-MNIST (IDX) com SHA-256 — **só dados** |
| **setuptools / pyproject.toml** | Empacotamento `src/` layout, `py.typed` |
| **GitHub Actions** | Matriz Python 3.11–3.15, NumPy mínimo/atual, build, auditoria e verificação de tipos |

## O que deliberadamente **não** usamos

- PyTorch / TensorFlow / JAX / MLX
- Autograd de terceiros (`autograd`, `jax.grad`, etc.)
- CUDA / kernels customizados / Cython
- `pickle` para salvar pesos

O objetivo pedagógico é **entender** a fita e as regras da cadeia, não competir
em throughput.

## Ferramentas de desenvolvimento e validação

- **Hypothesis 6.170.17**: geração determinística e limitada de casos para broadcasting, reduções e gradientes.
- **pyperf 2.11.0**: medições multiprocesso com metadados de ambiente; não é dependência de runtime.
- **pip-audit 2.10.1**: auditoria das dependências do ambiente de CI.
- **mypy 2.4.1**: verificação gradual do módulo de serialização e transforms.
- **build**: validação dos artefatos wheel e sdist.

## Decisões de design

### float64 por padrão, float32 opcional
float64 deixa a checagem numérica de gradientes confiável. `set_default_dtype`
(ou `--dtype float32` no treino) troca para float32, mais rápido nos modelos medidos
(ver `tools/bench.py`; nesta máquina, 1,4x no GPT e no LM pequenos). Escalares Python herdam o dtype do outro operando para
não promover float32 → float64 sem querer.

### Define-by-run vs define-and-run
Escolhemos define-by-run (como PyTorch) porque o debug é natural (print no meio
do forward), controle de fluxo Python funciona sem traçar grafo estático (laços
das RNNs!) e é ideal para ensino.

### Ordenação topológica iterativa
A versão recursiva estoura o limite de recursão (~1000) em grafos profundos,
como RNNs sobre sequências longas. A DFS com pilha explícita produz a mesma
ordem (e, portanto, resultados numéricos idênticos) sem esse limite.

### Gradientes só nas folhas
Como no PyTorch: intermediários não guardam `.grad` (economiza cópias e
memória); `retain_grad()` reativa quando necessário para depuração.

### Cross-entropy fundida com log-softmax
Evita overflow e simplifica o backward (`softmax − alvo`); suporta
`label_smoothing` e `reduction` sem perder a estabilidade.

### Adam como padrão no MNIST
Converge em poucas épocas (~5) com lr=1e-3 e hidden=256, batendo a meta de 95%
sem tuning agressivo. Esses números são registros da linha 1.x; a reprodução exige
o MNIST real, que não está no ambiente de verificação desta entrega. SGD com Nesterov, AdamW e RMSprop estão a uma flag.

### Inicialização Xavier uniforme por padrão
`Linear`/`Conv2d` usam Xavier (o MLP do MNIST foi calibrado com ela); Kaiming,
ortogonal e outras estão em `nn.init`. Toda camada aceita `rng` para
reprodutibilidade, e `manual_seed` controla o gerador global.

### Conv2d via im2col
Transparente e baseada em matmul: o aluno vê a conexão CNN ↔ álgebra linear. Não
usa Winograd nem FFT. Pooling reaproveita o mesmo im2col.

### Serialização sem pickle
`save`/`load` gravam um ZIP de `.npy` (`allow_pickle=False`): carregar um
checkpoint de terceiros não executa código. A escrita é atômica.

### Dados verificados
Os downloads do MNIST/Fashion-MNIST são atômicos e conferidos por SHA-256; um
arquivo corrompido no cache é apagado e baixado de novo. Os MD5 do Fashion-MNIST
batem com os publicados pela Zalando.

### Grupos de parâmetros e schedulers por grupo
Como no PyTorch, cada grupo tem seus hiperparâmetros (ex.: lr menor no backbone
em *fine-tuning*). Os schedulers usam o `initial_lr` de cada grupo, então vários
schedulers podem ser encadeados (`SequentialLR`) sem perder a referência.

### Composição antes de código novo
Muitas camadas novas (GroupNorm, atenção, GELU-tanh via `tanh`, convolução
agrupada, interpolação bilinear via `einsum`, perdas de ranking...) são
**composições** de operações já verificadas: o gradiente vem de graça e está
certo por construção. Só viram `Function` dedicada quando há ganho real de
estabilidade (cross-entropy, BCE com logits, softplus) ou de desempenho
(convolução, pooling, embedding).

### Convolução transposta como adjunto
Em vez de "inserir zeros e convoluir", a transposta reaproveita `im2col`/`col2im`
trocando os papéis: o forward é o backward da convolução. Isso garante a
identidade `⟨conv(x), y⟩ = ⟨x, convᵀ(y)⟩`, conferida nos testes.

### Hessiana híbrida
O backward é NumPy puro (fora da fita), então não há derivada de segunda ordem
automática. `autograd.hessian` diferencia numericamente o gradiente **analítico**
(erro ~1e-8 em float64), muito mais preciso que diferenças finitas da função.

### Profiler sem tocar no motor (0.4)

O profiler troca temporariamente `apply`/`backward` de todas as subclasses de
`Function` em vez de adicionar ganchos ao motor: fora do bloco `with` o custo é
zero, e operações definidas pelo usuário são medidas sem mudança nenhuma.

### Checkpoint como `Function` (0.4)

O checkpoint é uma `Function` comum cujo backward recalcula o trecho e chama o
próprio motor (`_run_backward` com `capture`). Assim ele compõe com tudo — hooks,
`no_grad`, outros checkpoints — sem caso especial no motor.

### Estimador straight-through na quantização (0.4)

O arredondamento tem derivada zero em quase todo ponto; o STE usa a identidade
no backward (dentro da faixa representável), que é o que torna o QAT treinável.

### Testes por identidade matemática (0.4)

Para algoritmos sem valor de referência simples, o teste afirma uma identidade:
geração com KV-cache = sem cache, LoRA mesclada = não mesclada, log-det do fluxo
= log|det| do Jacobiano numérico, amostrador de difusão + denoiser ótimo =
distribuição dos dados, QAT simulado = inferência inteira.

## Limites conhecidos

- Sem GPU e sem paralelismo de DataLoader.
- Sem `torch.jit`, AMP, treino distribuído ou derivadas de ordem superior
  automáticas (o backward é NumPy puro, fora da fita).
- Sem operações in-place em tensores rastreados (o motor não tem contador de versões).
- Softmax/CE em batches grandes alocam densamente.
- `Pow` com expoente diferenciável: o gradiente em relação ao expoente é NaN para base
  negativa (o log é indefinido), como no PyTorch; em base 0 com expoente ≥ 0 vale 0.
- Subgradientes: `max`/`min` (inclusive com eixo) dividem empates igualmente (o
  `torch.max(dim)` entrega a um único índice); `maximum` também divide; `relu`/`abs` usam 0
  em 0; `clamp`/`hardtanh` passam o gradiente nas bordas.
- RNNs (laço no tempo) e o pooling adaptativo não divisível fazem laços em Python:
  ótimos para estudar, lentos para entradas grandes. A atenção é um matmul em lote,
  sem laço em Python.

## Extensões naturais

1. Backend CuPy para GPU (a API NumPy é quase a mesma)
2. Derivadas de ordem superior completas (hoje: produto Hessiana-vetor e Hessiana híbrida)
3. Destilação de modelos
4. Mais datasets reais (CIFAR-10) com o mesmo esquema de download verificado

## Reprodutibilidade

Scripts e testes fixam `numpy.random.Generator` com seed; `train_mnist.py` com
os padrões reproduz exatamente o mesmo resultado em execuções repetidas na mesma
máquina. Resultados podem variar levemente entre bibliotecas BLAS.


## Extensões 5.1.0

- **Adafactor**: implementado internamente sobre NumPy; não adiciona dependências.
- **Visão**: ViT e U-Net implementados usando módulos MiniTorch já existentes.
- **Validação cruzada**: algoritmos próprios inspirados nos contratos documentados do
  scikit-learn; a dependência não é instalada.
- **MixUp/CutMix**: augmentations NumPy pré-Tensor, sem pacote de visão obrigatório.
- **Checkpoints de treino**: NPZ/JSON sem pickle; os RNGs seguem a semântica documentada
  de `numpy.random.Generator` e são restaurados entre épocas.

- **MobileNetV2**: arquitetura implementada com inverted residuals/depthwise
  convolutions e testada em forward/backward; sem pretensão de throughput mobile.


## Extras opcionais da versão 5.1.0

| Extra | Dependência | Uso | Importação no core |
|---|---|---|---|
| `tokenizers` | Hugging Face Tokenizers | Ler tokenizer JSON local e preservar IDs externos | Lazy; somente `HuggingFaceTokenizer.from_file()` |
| `gymnasium` | Gymnasium 1.x | Adaptar ambientes modernos com espaços Discrete/Box | Nenhuma importação da biblioteca no core; o adaptador é estrutural |

Instale apenas quando necessário com `pip install 'minitorch[tokenizers]'` ou
`pip install 'minitorch[gymnasium]'`. O runtime essencial continua com NumPy.
O job `optional-integrations` instala ambos e executa testes reais; o resultado
desse job deve ser consultado no pipeline remoto antes de declarar suporte
verificado para uma nova versão dessas bibliotecas.

## Novas capacidades de experimentação — 5.2.0

| Componente | Tecnologia/base | Dependência de runtime | Limite conhecido |
|---|---|---|---|
| Semeadura coordenada | `random`, `numpy.random`, `numpy.random.Generator` e RNG MiniTorch | Apenas NumPy (Python padrão para `random`) | Não controla bibliotecas externas, BLAS, processos filhos ou dispositivos não suportados. |
| Estado RNG | Snapshots JSON-safe e validação transacional | Apenas NumPy | O strict mode exige a mesma árvore de geradores encontrada nos módulos. |
| Registro de experimentos | JSON, filesystem local, SHA-256 | Biblioteca padrão + NumPy para relatório do ambiente | Não oferece tracking remoto, banco, concorrência multiwriter ou backup. |
| Diagnóstico | `python -m minitorch doctor` | Biblioteca padrão e NumPy | Verifica ambiente detectável; não valida todos os caminhos de execução. |
| Projetos de referência | APIs nativas MiniTorch | NumPy obrigatório | Os datasets sintéticos verificam pipeline e integração; não substituem dados reais de pesquisa. |

O novo módulo de gestão de experimentos mantém o posicionamento NumPy-first.
MLflow, W&B, TensorBoard, scikit-learn, PyTorch e bibliotecas de dataset não
foram adicionados como dependências obrigatórias. Integrações futuras devem ser
extras opcionais e só entrar quando um requisito concreto justificar a
superfície operacional adicional.
