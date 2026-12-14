# Fixtures dos testes

Esta pasta contém entradas estáticas e determinísticas usadas pela suíte.

- `vectors.bin`: fixture binária com assinatura `VEC1`, cabeçalho de 36 bytes
  e 200 registros de 560 bytes. O teste de contrato verifica assinatura e
  tamanho; não interpreta esses dados como prova criptográfica dos valores
  listados em `docs/SPEC.md`.

Para validar a fixture, execute:

```bash
python -m pytest -q tests/test_fixtures.py
```

Não coloque datasets grandes, dados pessoais, credenciais ou resultados de
experimentos nesta pasta. Dados sintéticos de benchmark ficam em
`benchmark_data/generated/`.
