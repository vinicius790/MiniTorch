# ADR-0018 — Piso numpy python

- Estado: Aprovado
- Contexto: O piso de NumPy não é quebrado pelo código; subir o piso sem motivo técnico seria mudança incompatível.
- Alternativas: decisões anteriores registradas no histórico da linha 1.x.
- Decisão: Python mínimo 3.11 (3.10 sem suporte desde 1º/10/2026). NumPy mínimo mantido em 1.24, testado por um job de piso.
- Impactos: CI testa Python 3.11 e NumPy 1.24.
- Aceitação: pyproject.toml e .github/workflows/ci.yml.
- Rollback: Subir o piso de NumPy só em MAJOR, com ADR próprio.
