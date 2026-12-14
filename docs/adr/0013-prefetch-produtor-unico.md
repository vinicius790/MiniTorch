# ADR-0013 — Prefetch produtor unico

- Estado: Aprovado
- Contexto: Sobrepor preparo e treino sem perder reprodutibilidade.
- Alternativas: decisões anteriores registradas no histórico da linha 1.x.
- Decisão: DataLoader(prefetch=k) constrói até k lotes em uma thread de fundo, sempre com um único produtor e na mesma ordem.
- Impactos: A sequência de sorteios é idêntica ao modo sem prefetch; erros do produtor são repassados ao consumidor.
- Aceitação: tests/test_correcoes_1_1_0.py e tests/test_cobertura_definitiva.py.
- Rollback: Padrão prefetch=0 mantém o comportamento anterior.
