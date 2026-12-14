# ADR-0016 — Cross entropy soft labels

- Estado: Aprovado
- Contexto: Paridade com o PyTorch; rótulos inteiros continuam funcionando.
- Alternativas: decisões anteriores registradas no histórico da linha 1.x.
- Decisão: cross_entropy aceita alvo de probabilidades com shape (N, C), com label smoothing e gradiente em logits e alvo.
- Impactos: Rótulos inteiros continuam sendo o caminho padrão.
- Aceitação: Backward softmax·Σq − q verificado por gradcheck (tests/test_correcoes_1_0_1.py).
- Rollback: Manter rótulos inteiros como caminho padrão.
