# ADR-0003 — Hypothesis complementa os gradchecks determinísticos

- Estado: Aprovado
- Contexto: gradchecks com entradas selecionadas verificam derivadas em regiões
  suaves, mas não enumeram sozinhos casos extremos de shapes, broadcasting,
  índices, reduções ou estado.
- Alternativas: manter somente exemplos fixos; substituir testes fixos por
  geração aleatória; combinar testes fixos, gradchecks e geração limitada.
- Decisão: Hypothesis é extra de desenvolvimento e complementa os testes
  determinísticos. Não é dependência de runtime nem substituto dos gradchecks.
- Impactos: CI deve fixar versão e orçamento; as estratégias devem limitar shapes
  e tamanhos, permitir replay e evitar deadlines arbitrários sensíveis ao BLAS.
- Aceitação: falhas guardam seed/exemplo mínimo; regressões relevantes viram
  testes determinísticos; ausência do extra é skip explícito, nunca aprovação.
- Rollback: desabilitar apenas a família property-based problemática, mantendo
  os testes determinísticos e registrando a decisão.
