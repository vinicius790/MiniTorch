# Release 5.2.0 — estado e verificação

**Versão:** 5.2.0  
**Data:** 26/11/2026  
**Compatibilidade:** aditiva em relação à 5.1.0; Python mínimo 3.11; NumPy mínimo 1.24.  
**Classificação:** Beta — não anunciar como Production/Stable enquanto os gates externos não forem observados.

## Entregas

- Reprodutibilidade coordenada de Python, NumPy legado, RNG global MiniTorch e geradores associados aos módulos.
- Captura/restauração atômica de estado RNG e contexto com semente temporária.
- Registro local de execuções offline com configuração, ambiente, status e manifesto SHA-256 dos artefatos.
- Checkpoints com estado adicional dos RNGs Python/NumPy, mantendo leitura do formato 5.1.x.
- Validação estrita de parâmetros do Trainer, callbacks, SGD, Adafactor e LBFGS; restauração validada de estado de otimizadores.
- CLI `doctor` para verificar runtime Python/NumPy e extras detectáveis.
- Cinco projetos executáveis: classificação tabular (CSV local numérico ou dataset sintético), classificação de imagens sintéticas com CNN, previsão de séries temporais sintéticas com LSTM, GPT de caracteres de demonstração e Q-learning em GridWorld.
- Guias 20–21, migração, model card, ADRs, rastreabilidade M6 e runbook de release.

## Comandos de verificação

```bash
python -m minitorch doctor --json
python -m minitorch info
python tools/test_matrix.py --no-coverage
python tools/gen_api_ref.py --check
python -m compileall -q src tests tools examples projects
python -m pip wheel --no-build-isolation --no-deps . -w dist
```

## Evidências locais observadas — 26/11/2026

- **750 testes distintos aprovados e 3 skips** na matriz segmentada. Os skips são o teste Hypothesis e os dois testes que necessitam das integrações reais Tokenizers e Gymnasium, não instaladas no ambiente local.
- **38/38 exemplos** passaram em 13 chunks/processos isolados.
- Os cinco projetos, parser CSV, cinco comandos `--help` e cinco testes de parâmetros inválidos totalizam 16 testes no grupo de referência.
- Cobertura acumulada por grupos e exemplos: **95,02% combinada**, **96,62% de linhas** e **89,40% de branches**. Não confundir a cobertura combinada com a taxa de branches isolada. Detalhes por arquivo em `COVERAGE_BRANCH_5_2_0_2026-11-26.md`.
- A ferramenta local foi coverage.py 7.13.3 e pytest 9.0.2, abaixo dos mínimos declarados no extra `dev` (`coverage>=7.17.5` e `pytest>=9.2`). A cobertura é evidência diagnóstica até ser repetida no ambiente completo declarado.
- Ambiente local: CPython 3.13.5, NumPy 2.3.5, Linux x86_64. O diagnóstico do runtime está reproduzível por `python -m minitorch doctor --json`.
- Não há remote Git configurado na cópia; nenhuma execução do GitHub Actions foi observada. Ruff, mypy, pip-audit, Hypothesis, pyperf formal, matrizes Python/NumPy completas e integrações upstream reais continuam pendentes de ambiente externo.

## Critério de uso

A versão melhora a usabilidade para ensino, pesquisa exploratória e prototipagem CPU NumPy. Não é certificação para produção crítica nem promessa de desempenho comparável a PyTorch/JAX/TensorFlow. Os projetos de visão, série temporal e linguagem usam dados sintéticos ou demonstrativos; os resultados de smoke test não provam validade em datasets de domínio real. Antes de usar em pesquisa, valide domínio, split, licença, proveniência, métricas, baselines, sementes múltiplas e limitações do dataset.

## Limites que permanecem por decisão

GPU/CuPy, treino distribuído, JIT/IR, ONNX e autodiff de ordem superior completo continuam condicionais conforme M4 do Plano Mestre. Não foram implementados nesta release e não são necessários para completar M6.

## Artefatos construídos e instalados — 26/11/2026

- `dist/minitorch-5.2.0-py3-none-any.whl`: construído com setuptools 82.0.1/wheel 0.46.3; instalação isolada passou.
- `dist/minitorch-5.2.0.tar.gz`: construído; instalação isolada passou; conteúdo inspecionado e inclui os planos 5.1/5.2, `projects/`, testes e rastreabilidade.
- Em ambos os alvos isolados: `minitorch.__version__ == "5.2.0"`, `py.typed` presente, `python -m minitorch info` e `python -m minitorch doctor --json` concluíram com código zero.
- SHA-256 dos artefatos: registrado em `SHA256SUMS_MINITORCH_5.2.0.txt` (arquivo não incluído nesta versão do repositório).
- Distribuições históricas 5.1.0 mantidas em `dist/` para preservar a entrega anterior.
