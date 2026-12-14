# Contribuindo

Obrigado pelo interesse! O MiniTorch é um projeto **educacional**: clareza vale
mais que desempenho, e cada operação precisa ter o gradiente verificado.

## Ambiente

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

## Comandos

| Tarefa | Comando |
|---|---|
| Testes | `python tools/dev.py test` (ou `pytest -q`) |
| Cobertura | `python tools/dev.py cov` |
| Lint | `python tools/dev.py lint` |
| Formatar | `python tools/dev.py format` |
| Rodar os exemplos | `python tools/dev.py examples` |
| Benchmark | `python tools/dev.py bench` (ou `python -m minitorch bench`) |
| Inventário da biblioteca | `python -m minitorch info` |
| Regenerar a referência da API | `python tools/dev.py apiref` |
| Hooks de pre-commit | `pip install pre-commit && pre-commit install` |
| Wheel / zip do projeto | `python tools/dev.py build` / `python tools/dev.py package` |

## Regras para mudanças

1. **Toda operação diferenciável nova** precisa de um teste com
   `minitorch.autograd.gradcheck` (veja `tests/test_gradcheck_ops.py`).
2. **Todo bug corrigido** ganha um teste de regressão que falhava antes.
3. Otimizadores e schedulers são testados contra fórmulas escritas à mão.
4. `ruff check .` e `ruff format --check .` precisam passar (a CI confere).
5. A suíte trata `RuntimeWarning` do NumPy como erro: trate overflow/divisão
   por zero de propósito (`np.errstate`) em vez de ignorar.
6. Mantenha docstrings e mensagens de erro em português, como o resto do projeto.
7. Toda função/classe pública precisa de docstring (um teste confere); depois de
   mudar a API, rode `python tools/dev.py apiref` e atualize `docs/API.md` e o
   `CHANGELOG.md`.
8. Prefira **compor** operações existentes; crie uma `Function` só quando houver
   ganho real de estabilidade numérica ou de desempenho.
9. Saídas impressas (exemplos, CLI) devem caber no cp1252: evite `→`, `∂`, `β`...
   (`tests/test_examples.py` confere).
10. Trechos ```python``` da documentação são executados pelos testes: mantenha-os
    rápidos e autocontidos.
11. Algoritmos novos precisam de um teste **da matemática**, não só de execução:
    valor conhecido, identidade (ex.: KV-cache = sem cache) ou comparação com
    fórmula fechada/Monte Carlo.

## Estrutura

- `src/minitorch/tensor.py` — núcleo (Tensor, Function, motor do backward)
- `src/minitorch/autograd.py`, `viz.py` — derivadas de funções, gradcheck, grafo
- `src/minitorch/functional/` — operações de alto nível, por tema
- `src/minitorch/nn/`, `src/minitorch/optim/` — camadas e otimizadores
- `src/minitorch/training.py`, `models.py`, `text.py` — treino, zoo de modelos, texto
- `tests/` — um arquivo por área; `test_examples.py` e `test_docs.py` rodam
  exemplos e documentação
- `docs/` — tutorial, guias, API, arquitetura e decisões

## Pull requests

- Descreva **o que** mudou e **por quê**; inclua números quando mexer em
  desempenho (`tools/bench.py`) ou em resultados de treino.
- Commits pequenos e focados; mensagens no imperativo
  ("Adiciona dilation ao conv2d", "Corrige gradiente do max com NaN").
