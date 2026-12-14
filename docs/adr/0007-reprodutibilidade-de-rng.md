# ADR-007 — Reprodutibilidade explícita de fontes aleatórias

- Estado: Aprovado
- Data: 2026-11-26
- Responsável: manutenção do MiniTorch

## Contexto e problema verificável

Um treinamento pode consumir aleatoriedade através de `random`, `np.random`, RNG global do MiniTorch e `numpy.random.Generator` guardados em módulos. Salvar só os últimos dois não reproduz pipelines que usem augmentation ou lógica de dataset baseada nos geradores globais.

## Alternativas consideradas

1. Exigir que toda aplicação injete `Generator` explicitamente em todos os pontos.
2. Capturar apenas o RNG do MiniTorch.
3. Oferecer uma ferramenta explícita que capture/semeie fontes globais e geradores presentes no modelo, documentando limites de concorrência.

## Decisão

Adotar `seed_everything`, `capture_rng_state`, `restore_rng_state` e `reproducibility_context`. O checkpoint do Trainer armazena o estado abrangente, mantendo fallback para arquivos 5.1.x.

## Impactos e limites

A alteração é aditiva, não introduz dependências e facilita repetição local. RNG global é process-local e não pode ser usado como isolamento de tarefas concorrentes. Sementes não prometem igualdade bit a bit entre plataformas/BLAS/versões diferentes.

## Testes e rollback

Testes repetem sequências de Python, NumPy, MiniTorch e geradores dos módulos; estado inválido não pode deixar mutação parcial. O campo pode ser removido em futura major apenas com migração documentada.
