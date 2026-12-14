# Workflows

- `ci.yml`: lint/format, matriz de testes Python 3.11–3.15, cobertura por shards, NumPy mínimo e atual, auditoria pip-audit, mypy, build/install isolado de wheel/sdist e referência da API e smoke tests de integrações opcionais Hugging Face Tokenizers/Gymnasium.
- `benchmarks.yml`: benchmark manual, não bloqueante, com `pyperf`; resultados são publicados como artifact da execução.

As actions de checkout/setup-python são fixadas por SHA completo e anotadas com suas versões. O Dependabot verifica semanalmente atualizações de Actions e dependências Python.
