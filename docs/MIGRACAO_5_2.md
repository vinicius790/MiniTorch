# Guia de migração para MiniTorch 5.2.0

A versão 5.2.0 é aditiva em relação à 5.1.0. As APIs anteriores permanecem disponíveis.

## Novidades públicas

- `minitorch.reproducibility`: `seed_everything`, `capture_rng_state`, `restore_rng_state`, `reproducibility_context` e `environment_report`.
- `minitorch.experiment.ExperimentRun`: pastas de execução offline, metadados, finalização de status e manifesto SHA-256 dos artefatos registrados.
- Checkpoint de treinamento agora captura/restaura também Python `random` e `numpy.random` legado, além do RNG MiniTorch e geradores do modelo. Checkpoints 5.1.x com schema antigo continuam sendo lidos pelo caminho de compatibilidade.
- Validações mais estritas no `Trainer`, `EarlyStopping`, `ProgressPrinter` e `SVGReport`: contagens devem ser inteiras, bool não é aceito como inteiro e limites numéricos precisam ser finitos.
- Restauração do estado de otimizador é validada antes de aplicar a alteração; `Adafactor` mantém compatibilidade com a serialização segura de `None`; validações adicionais foram aplicadas a SGD e LBFGS.
- CLI `python -m minitorch doctor [--json]` diagnostica runtime NumPy/Python e extras opcionais.
- Cinco projetos de referência completos em `projects/`.

## Atualização

```bash
python -m pip install --upgrade minitorch==5.2.0
python -m minitorch doctor
python -m minitorch info
```

## Compatibilidade e limites

O runtime continua NumPy-first e sem dependências extras obrigatórias. O novo estado de RNG usa um campo `rng_state` dentro do schema de checkpoint 1; o leitor mantém fallback para checkpoints 5.1.x sem esse campo. Os checkpoints devem continuar sendo carregados somente de fontes confiáveis quanto à integridade/origem do arquivo, embora o formato não use pickle. As sementes ajudam a repetir o experimento no mesmo ambiente, mas não prometem resultados bit a bit entre versões de Python/NumPy/BLAS ou arquiteturas diferentes.

O projeto continua classificado como Beta/educacional. A release 5.2.0 não introduz GPU, treinamento distribuído, JIT, ONNX, backend alternativo ou higher-order autodiff completo. Os guias `20` e `21` descrevem as APIs novas e cinco fluxos de ponta a ponta.
