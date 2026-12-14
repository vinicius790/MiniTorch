# ADR-0012 — Dataloader sem workers

- Estado: Aprovado
- Contexto: Transformações aleatórias com geradores de estado tornariam a ordem dos sorteios dependente do escalonamento.
- Alternativas: decisões anteriores registradas no histórico da linha 1.x.
- Decisão: DataLoader não usa múltiplos workers de processo ou thread.
- Impactos: Sem paralelismo de CPU no preparo de dados. Para I/O mais rápido, use prefetch (ADR-0013).
- Aceitação: Documentado em data.py e docs/ARQUITETURA.md.
- Rollback: Reavaliar só com um modelo de RNG independente por worker, aprovado em ADR próprio.
