# ADR-0015 — Pow gradiente expoente nan

- Estado: Aprovado
- Contexto: O logaritmo de base negativa é indefinido; o 0 silencioso era um valor falso.
- Alternativas: decisões anteriores registradas no histórico da linha 1.x.
- Decisão: O gradiente em relação ao expoente de pow é NaN para base negativa e 0 para base 0 com expoente maior ou igual a 0.
- Impactos: Como no PyTorch: erro visível em vez de valor falso.
- Aceitação: tests/test_correcoes_1_1_0.py (test_pow_exponent_gradient_*).
- Rollback: Nenhum; a mudança é de correção.
