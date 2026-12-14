# ADR-0005 — Otimização somente com benchmark reproduzível

- Estado: Aprovado
- Contexto: tempos variam por CPU, sistema, BLAS, threads, dtype e shapes. Um
  smoke local não permite afirmar speedup nem justificar kernel mais complexo.
- Alternativas: otimizar por intuição; usar apenas profiler; exigir baseline
  comparável antes/depois e validação numérica.
- Decisão: M3-03 só começa após hotspot medido e hipótese técnica documentada.
  Usar pyperf em runner estável, guardar JSON/metadados e comparar a mesma carga.
- Impactos: otimizações podem ser adiadas até existir runner e dependência
  disponíveis. O baseline smoke é exploratório, não gate.
- Aceitação: melhoria maior que o ruído, sem regressão funcional/numérica; efeitos
  de memória e trade-offs documentados; gradchecks reexecutados.
- Rollback: reverter a otimização se o ganho não for reproduzível ou a
  complexidade/regressão superar o benefício.
