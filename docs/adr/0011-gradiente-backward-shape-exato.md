# ADR-0011 — Gradiente backward shape exato

- Estado: Aprovado
- Contexto: O broadcast silencioso de gradiente com shape errado escondia erros do usuário.
- Alternativas: decisões anteriores registradas no histórico da linha 1.x.
- Decisão: backward(grad) e autograd.grad(..., grad_outputs) exigem o shape da saída. Escalar é aceito para saída de um elemento.
- Impactos: Código que dependia do broadcast silencioso recebe ValueError, registrado no CHANGELOG 1.1.0.
- Aceitação: tests/test_correcoes_1_1_0.py (test_backward_rejects_* e test_grad_outputs_shape_is_strict).
- Rollback: Reintroduzir broadcast explícito por flag, em MINOR, se houver demanda comprovada.
