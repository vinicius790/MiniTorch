# Registros de decisões arquiteturais (ADR)

Os ADRs registram decisões que limitam a evolução do MiniTorch. Uma decisão só
pode ser substituída por outro ADR que explique contexto, alternativas, impacto,
critérios de aceitação e plano de migração/rollback.

| ID | Estado | Decisão |
|---|---|---|
| [ADR-001](0001-numpy-runtime.md) | Aprovado | NumPy permanece a única dependência obrigatória de runtime. |
| [ADR-002](0002-preservar-tensor-autograd.md) | Aprovado | Preservar o núcleo próprio Tensor/autograd; não reescrever incidentalmente. |
| [ADR-003](0003-hypothesis-complementa-gradcheck.md) | Aprovado | Hypothesis complementa, não substitui, testes determinísticos e gradchecks. |
| [ADR-004](0004-expansoes-m4-condicionais.md) | Aprovado como adiamento | Backend alternativo, GPU, higher-order autodiff, ONNX e IR/JIT dependem de requisito e ADR próprios. |
| [ADR-005](0005-otimizacao-guiada-por-benchmark.md) | Aprovado | Não otimizar kernels sem baseline reproduzível e evidência antes/depois. |
| [ADR-006](0006-release-e-proveniencia.md) | Aprovado | Toda entrega deve ter wheel/sdist instaláveis, manifesto próprio e hashes pós-congelamento. |
| [ADR-007](0007-reprodutibilidade-de-rng.md) | Aprovado | Capturar fontes aleatórias usadas por treino/dados sem esconder limites de concorrência. |
| [ADR-008](0008-experimentos-offline-e-proveniencia.md) | Aprovado | Registrar config, ambiente, status e hashes localmente sem serviço obrigatório. |
| [ADR-009](0009-projetos-de-referencia.md) | Aprovado | Projetos completos conectam dados, treino, avaliação e artefatos, sem inflar dados artificiais. |
| [ADR-0010](0010-semver-politica-versao.md) | Aprovado | Versionamento SemVer conforme docs/ESTABILIDADE.md: PATCH corrige, MINOR adiciona com parâmetros opcionais, MAJOR remove ou renomeia nomes públicos |
| [ADR-0011](0011-gradiente-backward-shape-exato.md) | Aprovado | backward(grad) e autograd.grad(..., grad_outputs) exigem o shape da saída. Escalar é aceito para saída de um elemento. |
| [ADR-0012](0012-dataloader-sem-workers.md) | Aprovado | DataLoader não usa múltiplos workers de processo ou thread. |
| [ADR-0013](0013-prefetch-produtor-unico.md) | Aprovado | DataLoader(prefetch=k) constrói até k lotes em uma thread de fundo, sempre com um único produtor e na mesma ordem. |
| [ADR-0014](0014-einsum-expansao.md) | Aprovado | einsum aceita reticências (...), traço (ii->) e diagonal (ii->i), com gradiente. |
| [ADR-0015](0015-pow-gradiente-expoente-nan.md) | Aprovado | O gradiente em relação ao expoente de pow é NaN para base negativa e 0 para base 0 com expoente maior ou igual a 0. |
| [ADR-0016](0016-cross-entropy-soft-labels.md) | Aprovado | cross_entropy aceita alvo de probabilidades com shape (N, C), com label smoothing e gradiente em logits e alvo. |
| [ADR-0017](0017-primitivos-mantidos.md) | Aprovado | O conjunto de primitivos de Tensor (44 subclasses de Function) é mantido. Não haverá spike de redução. |
| [ADR-0018](0018-piso-numpy-python.md) | Aprovado | Python mínimo 3.11 (3.10 sem suporte desde 1º/10/2026). NumPy mínimo mantido em 1.24, testado por um job de piso. |
| [ADR-0019](0019-tensor-nao-dividido.md) | Substituído | Coberto por ADR-0002 (preservar o núcleo Tensor/autograd). |
| [ADR-0020](0020-nome-mantido.md) | Aprovado | O projeto mantém o nome MiniTorch e o pacote minitorch. |
| [ADR-0021](0021-politica-suporte-versoes.md) | Substituído | Coberto pela política de suporte em SECURITY.md da linha 5.x. |
| [ADR-0022](0022-ferramentas-alinhadas-ci.md) | Substituído | Coberto por tools/ e tools/test_matrix.py da linha 5.x, que replicam a CI. |
| [ADR-0023](0023-autoria-commits-1x.md) | Aprovado | A autoria dos commits da linha 1.x é mantida, sem reescrita de histórico. |
| [ADR-0024](0024-backend-array-api-adiado.md) | Aprovado | Backend alternativo via Array API não será implementado nesta linha. Mantém-se o adiamento do ADR-0004. |
| [ADR-0025](0025-actions-por-sha-dependabot.md) | Substituído | Coberto pelo pin de Actions por SHA completo e pelo Dependabot semanal da linha 5.x. |
| [ADR-0026](0026-corpus-de-benchmark-separado.md) | Aprovado | Dados sintéticos grandes separados do Git e do pacote Python, mas disponíveis no ZIP de engenharia. |
| [ADR-0027](0027-organizacao-da-arvore.md) | Aprovado | Separar runtime, testes, documentação histórica e artefatos gerados sem alterar a API pública. |
| [ADR-0028](0028-expansao-v11.md) | Aprovado | Expansão modular avançada (v11) preservando o núcleo NumPy, sem novas dependências obrigatórias. |
| [ADR-0029](0029-interoperabilidade-opcional-pandas-pytorch.md) | Aprovado | Adaptadores opcionais com importação tardia para Pandas e PyTorch (`interop_pandas` e `interop_torch`). |
| [ADR-0030](0030-triade-unificada-numpy-pandas-pytorch.md) | Aprovado | Tríade unificada NumPy-Pandas-PyTorch nos 15 domínios de Deep Learning (`interop_domains` e `interop_hub`). |

## Como propor uma nova decisão

Copie o template abaixo para `docs/adr/NNNN-titulo.md` e mantenha o estado
`Proposto` até que a revisão seja aceita.

```markdown
# ADR-NNNN — Título

- Estado: Proposto | Aprovado | Rejeitado | Substituído
- Data:
- Responsável:

## Contexto e problema verificável
## Alternativas consideradas (incluindo não alterar)
## Decisão e justificativa
## Impactos (API, dependências, desempenho, memória e segurança)
## Testes e critérios mensuráveis de aceitação
## Migração, rollback e riscos remanescentes
```
