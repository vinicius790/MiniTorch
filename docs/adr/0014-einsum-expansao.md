# ADR-0014 — Einsum expansao

- Estado: Aprovado
- Contexto: Subscritos eram rejeitados com NotImplementedError.
- Alternativas: decisões anteriores registradas no histórico da linha 1.x.
- Decisão: einsum aceita reticências (...), traço (ii->) e diagonal (ii->i), com gradiente.
- Impactos: Os subscritos são normalizados antes da operação; ... vira letras alinhadas à direita, com broadcasting via expand que passa pelo grafo.
- Aceitação: Gradcheck em todos os casos; subscritos seguem a convenção do NumPy (tests/test_correcoes_1_1_0.py).
- Rollback: Restringir o parser em PATCH se surgir ambiguidade.
