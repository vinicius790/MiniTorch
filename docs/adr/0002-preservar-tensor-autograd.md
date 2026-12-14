# ADR-0002 — Preservar o núcleo Tensor/autograd

- Estado: Aprovado
- Contexto: Tensor, Function e a fita reverse-mode são o principal ativo
  pedagógico do MiniTorch e já possuem gradchecks, testes de contrato e
  funcionalidades consumidoras.
- Alternativas: reescrever o motor; trocar para autograd de terceiro; corrigir
  contratos pontuais mantendo a arquitetura existente.
- Decisão: não reescrever `tensor.py`, `autograd.py` ou `nn` como parte de uma
  expansão ordinária. Correções pequenas são permitidas com teste reproduzível,
  gradcheck e análise de compatibilidade. Mudança de representação ou estratégia
  do backward exige ADR separado.
- Impactos: preserva a identidade didática e reduz risco de regressões amplas.
  Refactors maiores podem ocorrer apenas como projeto de pesquisa explicitamente
  aprovado, com comparação e migração documentadas.
- Aceitação: broadcasting, acumulação em DAG, folhas/intermediários, subgradientes,
  dtype e estado global continuam protegidos por testes.
- Rollback: reverter apenas o patch que alterou o contrato e reconstruir a cópia
  a partir do artefato original preservado, nunca sobrescrevendo-o.
