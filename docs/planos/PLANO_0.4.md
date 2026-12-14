# Plano 0.4.0 — de biblioteca didática a framework completo

Linha de base (0.3.0): 402 testes, 96% de cobertura, ~10,8 mil linhas em `src/`,
15 exemplos e 5 guias. O plano abaixo adiciona **12 frentes**, cada uma com
critérios de aceitação verificáveis por testes automáticos. Nada depende de
pacotes além do NumPy.

## Princípios

1. **Composição antes de código novo.** Toda funcionalidade nova é escrita com
   as operações de `Tensor` já verificadas por `gradcheck`, exceto onde uma
   `Function` dedicada é necessária (scatter, STE de quantização, checkpoint).
2. **Cada recurso traz um teste que prova a matemática**, não só que "roda":
   integridade do Integrated Gradients, KL analítica contra Monte Carlo,
   KV-cache idêntico à geração sem cache, LoRA mesclada igual à não mesclada,
   equivariância a permutação nas GNNs, erro de quantização ≤ escala/2.
3. **Nenhuma mudança incompatível na API 0.3.0.** Os ganchos novos no motor de
   autograd são inativos por padrão e custam um `if` quando desligados.
4. **Exemplos rápidos** (< 5 s cada), executados pela suíte em console cp1252.
5. **Documentação executável:** todo bloco ```python dos guias roda no CI.

## Frentes

| # | Frente | Entregas | Aceitação |
|---|--------|----------|-----------|
| 1 | Autograd avançado | `utils.checkpoint` (recomputação no backward, inclusive estado do RNG), `checkpoint_sequential`, `autograd.detect_anomaly` (rastreia a op que gerou NaN/Inf e mostra a pilha do forward), `profiler.profile` (tempo/memória por op, tabela, trace do Chrome) | gradientes com checkpoint == sem checkpoint (com Dropout); anomalia aponta a op certa; profiler conta chamadas exatas |
| 2 | Probabilidade | `distributions`: Normal, LogNormal, Uniform, Bernoulli, Categorical, OneHotCategorical, Exponential, Laplace, Gumbel, Independent; `rsample`, `log_prob`, `entropy`, `cdf`; `kl_divergence` com registro; `F.gumbel_softmax` | momentos amostrais; KL analítica ≈ Monte Carlo; gradcheck do `log_prob`; gradiente via reparametrização |
| 3 | Generativos | `models.RealNVP` (fluxo normalizador), `diffusion.GaussianDiffusion` (DDPM, agendas linear/cosseno), `models.TimeMLP` | NLL do fluxo cai; `log_prob` do fluxo integra o Jacobiano exato; amostras da difusão se aproximam dos dados |
| 4 | LLM moderno | `nn.RMSNorm`, `nn.RotaryEmbedding` (RoPE), `nn.SwiGLU`, `nn.GroupedQueryAttention` com KV-cache, `models.TransformerLM`; `nn.lora` (LoRALinear, `apply_lora`, merge/unmerge, `lora_state_dict`) | geração com cache == sem cache; RoPE preserva normas e é relativa; LoRA inicial == modelo base; mesclada == não mesclada |
| 5 | Otimização | `LBFGS` (busca de Armijo), `Rprop`, `SAM`, `Lookahead`, `swa_utils` (`AveragedModel` SWA/EMA, `SWALR`, `update_bn`) | Rosenbrock converge com LBFGS; SAM/Lookahead treinam; EMA confere com a fórmula |
| 6 | Quantização | afim int8/uint8 por tensor e por canal, observers, `FakeQuantize` com STE, `quantize_dynamic`, `prepare_qat`/`convert` | erro ≤ escala/2; MLP quantizada mantém acurácia; QAT treina; modelo ~4x menor |
| 7 | Grafos | `F.scatter_add/mean/max`, `segment_softmax`; `nn.GCNConv`, `SAGEConv`, `GATConv`, `GINConv`, `global_*_pool`; `datasets.make_sbm` | equivariância a permutação; gradcheck do scatter; GCN ≥ 90% no SBM |
| 8 | Reforço | `rl.envs` (CartPole, GridWorld, Bandit, vetorização), `ReplayBuffer`, retornos descontados e GAE, agentes REINFORCE, DQN (alvo + Double), A2C, Q-learning tabular | física do CartPole confere; DQN resolve o GridWorld; GAE confere com a fórmula |
| 9 | Explicabilidade e robustez | `explain` (saliência, gradiente×entrada, Integrated Gradients, SmoothGrad, Grad-CAM, oclusão), `adversarial` (FGSM, PGD L∞/L2) | IG satisfaz integridade; ataques derrubam a acurácia respeitando ε |
| 10 | Métricas | ROC/AUC, curva PR e AP, log-loss, MCC, kappa, acurácia balanceada, ECE, relatório de classificação, BLEU, distância de edição, perplexidade, MAPE | valores calculados à mão |
| 11 | Ferramentas | `plot` (gráficos SVG sem dependências e relatório HTML), callback `SVGReport`, `tune` (grid/random search, successive halving), `export.export_numpy` (inferência em NumPy puro) | SVG é XML válido; busca é determinística; export reproduz as saídas |
| 12 | Projeto | guias 06–11, ~15 exemplos novos, referência da API gerada automaticamente (com teste de atualização), CITATION, SECURITY, código de conduta, templates de issue/PR, pre-commit, dependabot, CLI ampliada, CHANGELOG | suíte inteira verde, lint limpo, cobertura ≥ 95% |

## Ordem de execução

1 → 2 → 3 → 4 → 5 → 6 → 7 → 8 → 9 → 10 → 11 → 12. As frentes 2–3 dependem de 1
apenas nos testes; a 3 usa a 2 (fluxos usam `Normal`); a 12 fecha tudo.

## Riscos e mitigação

- **Tempo da suíte:** exemplos e testes de treino usam dados pequenos e sementes
  fixas; o alvo é a suíte inteira abaixo de 2 minutos.
- **Ganchos no motor:** anomalia e profiler são desligados por padrão; um teste
  garante que o grafo e os gradientes não mudam com eles ligados.
- **Precisão numérica:** testes de gradiente rodam em float64; quantização e
  difusão usam tolerâncias justificadas no próprio teste.

## Resultado da execução (2026-11-07)

Todas as 12 frentes foram entregues. Números verificados ao final:

| Item | 0.3.0 | 0.4.0 |
|---|---|---|
| Testes | 402 | ~600 (todos passando) |
| Cobertura | 96% | 97% |
| Arquivos .py em `src/minitorch` | 51 | 75 |
| Exemplos | 15 | 31 |
| Guias | 5 | 11 |
| Funções/classes públicas sem docstring | 81 | 0 (conferido por teste) |

Ajustes feitos durante a execução, com motivo:

- **Difusão**: a agenda linear passou a escalar β por 1000/T (como em *improved
  diffusion*); sem isso ᾱ_T ficava em 0,13 com T = 200 e o amostrador partia de
  uma distribuição errada. O DDIM ganhou `clip_denoised`, necessário com redes
  imperfeitas (o erro de ε é amplificado por 1/√ᾱ_t nos primeiros passos).
- **Checkpoint**: o estado do RNG é restaurado no gerador **corrente**, porque
  `manual_seed` troca o objeto do gerador global.
- **REINFORCE**: os testes usam baseline aprendido ou bônus de entropia;
  padronizar os retornos de um único episódio fazia a política colapsar em
  algumas sementes do GridWorld 4×4.
- **Gráficos**: escala log com menos de uma década agora usa marcas lineares
  positivas (antes podia calcular `log10(0)`).
