# ADR-0004 — Manter expansões M4 condicionais

- Estado: Aprovado como adiamento
- Contexto: backend abstrato, GPU/CuPy, higher-order autodiff, ONNX e IR/JIT
  são investimentos arquiteturais independentes. O projeto atual não demonstrou
  requisito que justifique sua complexidade.
- Alternativas: iniciar todos em paralelo; criar abstrações vazias; manter as
  capacidades atuais e abrir propostas isoladas quando surgir caso de uso.
- Decisão: M4-01 a M4-05 não são implementados por padrão nem tratados como
  tarefas atrasadas. Cada iniciativa exige problema real, usuário/caso de uso,
  ambiente, contrato mínimo, testes, custos e critério de abandono registrados
  em ADR aprovado antes da mudança.
- Impactos: não anunciar suporte GPU, ONNX genérico, JIT ou autodiff de ordem
  superior; documentar os limites atuais de forma explícita.
- Aceitação: nenhum módulo ou dependência M4 aparece como concluído sem evidência
  funcional e testes no backend/runtime real.
- Rollback: protótipos ficam isolados e podem ser removidos sem afetar o núcleo.
