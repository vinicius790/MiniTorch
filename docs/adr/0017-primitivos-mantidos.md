# ADR-0017 — Primitivos mantidos

- Estado: Aprovado
- Contexto: Não há evidência de problema, e reduzir o conjunto exige reescrever operações já verificadas.
- Alternativas: decisões anteriores registradas no histórico da linha 1.x.
- Decisão: O conjunto de primitivos de Tensor (42 subclasses de Function em `tensor.py`) é mantido. Não haverá spike de redução.
- Impactos: Nenhuma mudança no núcleo sem medição que aponte gargalo ou defeito.
- Aceitação: tests/test_gradcheck_sweep.py e docs/benchmarks.
- Rollback: Reavaliar só com medição de um problema real, em ADR próprio.
