# ADR-009 — Projetos de referência completos

- Estado: Aprovado
- Data: 2026-11-26
- Responsável: manutenção do MiniTorch

## Contexto

Exemplos curtos demonstram operações isoladas, mas usuários precisam de pipelines que conectem dados, modelo, treino, avaliação, checkpoint e proveniência.

## Alternativas

- Aumentar exemplos curtos sem estrutura operacional.
- Adotar frameworks externos para orquestração.
- Manter projetos pequenos, offline e completos, com CLI, sementes, avaliação e arquivos de execução.

## Decisão

Adicionar cinco projetos de referência: tabular, visão, séries temporais, GPT de caracteres e Q-learning tabular.

## Limites

Os dados são sintéticos/offline ou corpus local. As métricas são demonstrações do pipeline e não estimativas de validade externa. Os projetos não são aplicações setoriais certificadas.

## Critérios

Cada projeto oferece função `run`, CLI, documentação, registra os artefatos e é coberto por smoke tests com diretório temporário.
