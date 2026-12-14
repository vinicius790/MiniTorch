## O que muda

<!-- Resumo da mudança e motivação. -->

## Como foi verificado

- [ ] `python tools/dev.py test` passa
- [ ] `python tools/dev.py lint` passa
- [ ] Operações novas têm `gradcheck`; algoritmos novos têm um teste da matemática (valor conhecido, propriedade ou comparação com fórmula fechada)
- [ ] API pública nova tem docstring e a referência foi regenerada (`python tools/gen_api_ref.py`)
- [ ] `CHANGELOG.md` atualizado
