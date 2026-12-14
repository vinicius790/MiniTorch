# ADR 0028 — Expansão modular avançada (v11) preservando o núcleo NumPy

- **Status:** Aceito
- **Data:** 2026-12-14

## Contexto

O MiniTorch cobre o núcleo de autograd, camadas clássicas, LLMs básicos, grafos, quantização e RL, mas faltavam frentes modernas de pesquisa e engenharia (álgebra linear diferenciável, SSM/MoE, ConvNeXt/FPN, otimizadores Muon/Sophia, PEFT além de LoRA, Flow Matching/ODEs, PPO/DPO, calibração/conforme, PINNs, séries temporais modernas, geometria 3D equivariante, otimização bayesiana, avaliação de drift/equidade e diagnóstico).

## Decisão

Implementar todas as novas capacidades como submódulos independentes sobre o mesmo núcleo `Tensor` + NumPy, sem introduzir dependências externas nem alterar o contrato de estabilidade dos módulos existentes, mantendo:

1. `gradcheck` e invariantes matemáticos explícitos (causalidade SSM, equivariância E(3) do EGNN, jato analítico em PINNs, cobertura finita conforme, integridade SHA-256 nos projetos de referência).
2. Registro integral na matriz de testes (`tools/test_matrix.py`) e na referência gerada da API (`tools/gen_api_ref.py`).

## Consequências

- A superfície funcional cresce de forma modular sem aumentar o acoplamento do motor de autograd.
- Todos os módulos permanecem 100% offline, determinísticos e executáveis apenas com NumPy.
