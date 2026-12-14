# ADR-0024 — Backend array api adiado

- Estado: Aprovado
- Contexto: Sem demanda medida; exige trocar o Tensor por uma camada de abstração.
- Alternativas: decisões anteriores registradas no histórico da linha 1.x.
- Decisão: Backend alternativo via Array API não será implementado nesta linha. Mantém-se o adiamento do ADR-0004.
- Impactos: NumPy continua como único backend.
- Aceitação: ADR-0001 e ADR-0004.
- Rollback: Reavaliar só com demanda real e ADR próprio.
