# PLANO MESTRE — DESENVOLVIMENTO E EVOLUÇÃO DO MINITORCH

**Projeto analisado:** `04-01-minitorch`  
**Versão original no RAR:** `1.1.0`  
**Versão da cópia no snapshot do plano original:** `5.0.0`
**Versão vigente após expansão complementar:** `5.1.0`  
**Data desta análise:** 24/11/2026  
**Base:** arquivo original `04-01-minitorch.rar`, extração verificada e cópia de trabalho isolada  
**Regra de preservação:** o RAR original não foi alterado; nenhuma implementação deve ser feita nele.
**Acompanhamento da execução:** este plano conserva o histórico da revisão 5.0.0. Para o estado vigente 5.1.0, consulte a atualização complementar no fim deste arquivo, [docs/historico/relatorios/RELATORIO_IMPLEMENTACAO_ROADMAP.md](../relatorios/RELATORIO_IMPLEMENTACAO_ROADMAP.md), [docs/historico/relatorios/RELATORIO_TESTES_E_COBERTURA_5.1.0.md](../relatorios/RELATORIO_TESTES_E_COBERTURA_5.1.0.md) e [docs/historico/relatorios/LEIA-ME-ENTREGA.md](../relatorios/LEIA-ME-ENTREGA.md).

> **Objetivo do plano:** evoluir o MiniTorch sem descaracterizar sua finalidade educacional, sem transformar seu núcleo em uma cópia de PyTorch/JAX/TensorFlow e sem introduzir complexidade ou dependências que não tragam valor verificável.

---

## 1. Resumo executivo

O MiniTorch já é um framework educacional de deep learning substancial, com um núcleo Tensor/autograd próprio e uma camada extensa de redes neurais, treinamento, otimização e recursos especializados. A evolução correta não é uma reescrita: é uma sequência controlada de correções de confiança documental, reforço da validação, melhoria de reprodutibilidade e, somente quando houver evidência, otimizações arquiteturais.

A principal recomendação é **preservar a arquitetura NumPy-first e a API pública 1.x**, mantendo NumPy como única dependência de execução. Ferramentas como Hypothesis, pyperf, pip-audit e Ruff devem permanecer no ambiente de desenvolvimento/CI, não no pacote de runtime. PyTorch, JAX, tinygrad e micrograd são referências comparativas, não dependências a instalar no MiniTorch.

### Decisões centrais

1. **Não reescrever `Tensor`, `autograd` ou `nn`.** São o fundamento pedagógico e já possuem uma suíte de testes ampla.
2. **Não adicionar GPU, compilação JIT, distribuído ou ONNX agora.** O custo arquitetural supera o benefício demonstrado para o escopo atual.
3. **Corrigir primeiro inconsistências verificáveis** em `SECURITY.md`, documentação da tabela de hashes, matriz de Python e ferramentas de desenvolvimento.
4. **Tornar as verificações reproduzíveis:** execução da suíte por grupos quando necessário, medição de cobertura válida e benchmark com metadados de ambiente.
5. **Ampliar os testes de propriedades e casos-limite**, sem substituir os gradchecks existentes.
6. **Manter cada extensão avançada opt-in e justificada**, com critérios de aceitação e rollback.

### Resultado do baseline

- 723 entradas identificadas no RAR; extração concluída em ambiente separado.
- 526 arquivos regulares e 197 diretórios extraídos.
- 75 arquivos Python em `src/minitorch`, 37 módulos de teste, 31 scripts de exemplo e 11 guias temáticos.
- **Baseline original do RAR:** 669 casos aprovados em grupos, antes de qualquer alteração.
- **Versão evoluída:** pacote, `__version__`, metadados de build, CFF e documentação identificam `5.0.0`.
- **Validação atual:** 683 testes coletados e aprovados em grupos; um módulo adicional de Hypothesis foi ignorado na coleta porque o extra `dev` não está instalado localmente. Os 31 scripts de exemplo e os dois testes auxiliares passaram.
- **Cobertura branch-aware:** 97% no relatório acumulado, acima do gate configurado de 95%.
- A execução monolítica da matriz excedeu o limite de 120 s deste ambiente em execuções ocasionais; os grupos, arquivos de integração e exemplos foram executados separadamente. Não se declara que uma execução única de `pytest` terminou.

---

## 1.1 Atualização após a aplicação inicial do roadmap

O diagnóstico abaixo preserva o snapshot do RAR original (`1.1.0`). A cópia evoluída está na branch local `work/minitorch-roadmap-implementation` e declara `5.0.0`; contém as alterações de código, testes, documentação e CI descritas no relatório de implementação. O arquivo vazio `tests/__init__.py` foi restaurado apenas na cópia após conferência do HEAD. A validação desta revisão coletou 683 testes, todos aprovados em grupos; o módulo opcional Hypothesis foi ignorado porque a dependência não está instalada no ambiente local. Os 31 exemplos também passaram em execuções separadas. A cobertura acumulada com branches ficou em 97%. A execução monolítica excedeu o limite de 120 s deste ambiente e não é declarada concluída.

## 2. Escopo, método e confiabilidade das evidências

### 2.1 Material efetivamente inspecionado

O RAR foi aberto em modo de leitura e extraído por `libarchive` para uma pasta de análise. O arquivo original permaneceu intacto. Foram inventariados diretórios, arquivos, extensões, tamanhos e hashes SHA-256 dos arquivos extraídos. A estrutura contém, entre outros:

| Área | Conteúdo identificado |
|---|---|
| `.git/` | Histórico Git, objetos, refs e tags incluídos no arquivo |
| `src/minitorch/` | Código-fonte do pacote e módulos especializados |
| `tests/` | Testes unitários, de gradiente, regressão, CLI, docs e exemplos |
| `examples/` | 31 demonstrações Python |
| `docs/` | Documentação principal, 11 guias e referência da API |
| `.github/` | Workflow de CI, modelos e configurações do GitHub |
| `tools/` | Utilitários de desenvolvimento, benchmark e geração de API reference |
| `fixtures/` | Fixture binária `vectors.bin` |

**Estado do Git encontrado no conteúdo do RAR:** HEAD `bd58aa918f64b29c92d265df3d25c50d72c5fc7c`, branch `master`, tag de versão `v1.1.0` incluída no histórico. Não há remote configurado no repositório extraído. O RAR omitia `tests/__init__.py`, embora o HEAD o rastreie como arquivo vazio (`e69de29…`). Na cópia final, o arquivo vazio foi restaurado somente após essa confirmação; o RAR original permaneceu intacto e a discrepância de origem está registrada.

O conteúdo extraído apresentou 526 arquivos regulares e 197 diretórios. Não foram observados caminhos de extração com `..`, caminhos absolutos ou links simbólicos no inventário verificado. Isso reduz o risco de extração, mas não equivale a uma auditoria de segurança de todo o conteúdo.

### 2.2 Classificação de evidências

- `[EXISTENTE]` — implementação ou documentação encontrada diretamente.
- `[PARCIAL]` — existe, mas a cobertura ou o comportamento não está completo.
- `[PROBLEMA]` — inconsistência, risco ou defeito comprovado.
- `[LEGADO]` — tecnologia, referência ou regra desatualizada.
- `[PROPOSTA]` — melhoria recomendada, ainda não implementada.
- `[CONDICIONAL]` — só deve avançar se um objetivo ou requisito futuro justificar.
- `[NÃO VERIFICADO]` — depende de ambiente, origem dos dados, credenciais ou evidência indisponível.

Não foram atribuídas funcionalidades com base somente em nomes de arquivos. As descrições abaixo foram cruzadas com implementação, testes e documentação quando disponíveis.

---

## 3. Diagnóstico técnico do projeto

### 3.1 Finalidade e posicionamento

[EXISTENTE] O MiniTorch é um framework de deep learning educacional escrito em Python, baseado em NumPy, com motor próprio de tensores e diferenciação automática reverse-mode. O objetivo declarado é permitir estudar e experimentar os mecanismos internos do treinamento de redes neurais, não competir em desempenho com frameworks de produção.

[EXISTENTE] O projeto adota `define-by-run`, fita dinâmica de operações, ordenação topológica iterativa no backward, gradientes guardados principalmente nas folhas, inicialização reprodutível por geradores aleatórios, serialização NPZ sem pickle e operações de convolução por `im2col`/`col2im`.

### 3.2 Mapa dos componentes reais

| Componente | Responsabilidade encontrada | Situação |
|---|---|---|
| `tensor.py` | Tensor, operações, contextos, funções diferenciáveis e backward | [EXISTENTE] núcleo central |
| `autograd.py` | `grad`, `jacobian`, `hessian`, `hvp`, `vjp`, `gradcheck` e diagnóstico | [EXISTENTE] |
| `functional/` | Operações matemáticas, perdas, convolução, atenção, normalização e grafos | [EXISTENTE] |
| `nn/` | `Module`, parâmetros, containers, camadas densas/convolucionais/recorrentes, Transformer, LoRA, grafos e poda | [EXISTENTE] |
| `optim/` | Otimizadores e schedulers | [EXISTENTE] |
| `training.py` | Loop de treinamento, validação, callbacks e checkpoints | [EXISTENTE] |
| `data.py`, `datasets.py`, `transforms.py` | Dataset, DataLoader, splits, transforms e downloads | [EXISTENTE] |
| `models.py`, `text.py` | Modelos de referência, texto, Transformer e modelos de linguagem | [EXISTENTE] |
| `distributions.py`, `flows.py`, `diffusion.py` | Distribuições, fluxos normalizantes e difusão | [EXISTENTE] |
| `quantization.py` | Quantização, fake quantization e QAT | [EXISTENTE] |
| `rl/` | Componentes e algoritmos de aprendizado por reforço | [EXISTENTE] |
| `graph.py` e funções em `functional/graph.py` | Operações e utilitários de grafos | [EXISTENTE] |
| `metrics.py`, `explain.py`, `adversarial.py` | Métricas, explicabilidade e ataques adversariais | [EXISTENTE] |
| `hpo.py`/`tune.py`, `profiler.py`, `bench.py` | Busca de hiperparâmetros, profiling e benchmark | [EXISTENTE] |
| `export.py` | Exportação de subconjunto de modelos para módulo Python/NumPy | [EXISTENTE] com limite de confiança importante |
| `serialization.py` | Persistência de parâmetros em NPZ sem pickle | [EXISTENTE] |
| `cli.py`, `__main__.py` | Interface de linha de comando | [EXISTENTE] |

### 3.3 Recursos avançados já existentes

A análise identificou recursos de: MLP, CNN, RNN/LSTM/GRU, atenção, Transformer, RoPE, GQA/MQA, KV cache, SwiGLU, LoRA, VAE, GAN, RealNVP, DDPM/DDIM, GCN/GraphSAGE/GAT/GIN, REINFORCE, DQN, A2C, Q-learning, quantização INT8/QAT, Grad-CAM, Integrated Gradients, SmoothGrad, saliency, ataques adversariais, schedulers, checkpoints e profiler.

Isso significa que a maior oportunidade imediata não é adicionar mais nomes de algoritmos, e sim **comprovar a correção, delimitar as capacidades, documentar limites e melhorar a consistência dos módulos existentes**.

### 3.4 Limitações técnicas reconhecidas pela própria documentação

[EXISTENTE] O projeto documenta que ainda não possui GPU, treino distribuído, AMP, `torch.jit`/JIT, paralelismo de DataLoader ou diferenciação automática completa de ordens superiores. Também registra laços Python em atenção, RNNs e pooling adaptativo, além de alocações densas em softmax/cross-entropy para batches grandes.

[EXISTENTE] O cálculo de Hessiana é híbrido/numericamente aproximado sobre gradientes analíticos; não deve ser apresentado como higher-order autodiff integralmente diferenciável.

[PROPOSTA] Manter essas limitações explicitamente documentadas. Nenhuma delas, isoladamente, justifica uma reescrita.

---

## 4. Achados prioritários e diagnóstico de qualidade

### 4.1 Achados confirmados

| ID | Classificação | Evidência | Consequência | Tratamento |
|---|---|---|---|---|
| F-01 | [PROBLEMA] | `SECURITY.md` declara `0.4.x` como suportada e `<0.4` como não suportada, mas o pacote é `1.1.0` e a política SemVer documentada começa em `1.0.0`. | Política de segurança contradiz versão e estabilidade atuais. | Corrigir a tabela para a linha estável 1.x e documentar que releases anteriores não têm suporte prometido. |
| F-02 | [PROBLEMA] | `docs/README.md` diz que os 200 hashes de `SPEC.md` são conferidos pelos testes. `README.md` é mais preciso: a derivação não está documentada e os testes verificam somente formato da tabela/fixture. | Índice da documentação exagera a garantia de integridade. | Corrigir a descrição; não declarar a fixture íntegra até definir a derivação e validar cada registro. |
| F-03 | [NÃO VERIFICADO] | `docs/SPEC.md` tem 200 valores FNV-1a 64; testes verificam contagem/formato e cabeçalho da fixture, não a relação entre cada hash e o conteúdo correspondente. A interpretação direta como hash de cada registro binário não foi confirmada. | Não é possível assegurar a proveniência ou função dos valores. | Descobrir o gerador/origem do catálogo. Depois especificar canonicalização, ordem, tamanho, encoding e teste de correspondência; caso não haja fonte, reclassificar a tabela como dados legados não verificáveis ou removê-la mediante decisão. |
| F-04 | [LEGADO] | `.pre-commit-config.yaml` fixa Ruff `v0.6.9`; o PyPI/GitHub apresenta `0.17.6` em 19/11/2026. CI instala `ruff` sem pin e `pyproject.toml` aceita `ruff>=0.5`. | Os ambientes de lint não são reproduzíveis entre local, pre-commit e CI. | Padronizar uma versão aprovada em CI, pre-commit e documentação; `0.17.6` é candidata atual, mas requer executar lint/format e revisar diferenças antes de fixar. |
| F-05 | [PROBLEMA] | CI e docs verificam Python 3.10–3.13. Python 3.10 atingiu EOL em 01/10/2026; Python 3.14 e 3.15 estão em ciclo de bugfix. | A matriz não representa as linhas Python atuais suportadas e omite versões recentes. | Testar 3.14 e 3.15; decidir política de compatibilidade para 3.10 e atualizar `requires-python`, classifiers e docs apenas com evidência de teste. |
| F-06 | [PARCIAL] | `py.typed` está empacotado, mas não foi identificado gate de verificação estática de tipos no CI. | A distribuição sinaliza suporte a tipos sem um nível de garantia automatizado claramente declarado. | Adotar verificação gradual (mypy ou Pyright) primeiro nos módulos públicos/core, sem impor strict global na primeira etapa. |
| F-07 | [PARCIAL] | Workflow executa lint, testes/cobertura e referência da API, mas não foi encontrado job explícito de auditoria de vulnerabilidades/dependências nem construção/instalação de wheel em matriz. | Riscos de cadeia de suprimentos e falhas de empacotamento podem passar sem gate dedicado. | Adicionar `pip-audit` e teste de build/instalação isolada; manter ferramentas fora das dependências de runtime. |
| F-08 | [NÃO VERIFICADO] | Uma execução integral com cobertura excedeu 120 s; execução integral padrão/importlib também excedeu 120 s. Testes em grupos independentes passaram. | A cobertura global e o tempo real da suíte em um único processo não foram confirmados neste ambiente. | Reproduzir em CI/host de referência, medir tempos por módulo e investigar estado global/acúmulo de custos antes de alterar timeouts. |
| F-09 | [PROBLEMA — RESOLVIDO NA CÓPIA] | No RAR, `tests/__init__.py` estava ausente, apesar de existir como arquivo vazio rastreado no HEAD incluído. | A árvore extraída não correspondia integralmente ao commit; modo de importação poderia variar. | O arquivo vazio foi restaurado somente na cópia após confirmação no Git; o RAR original foi preservado e a divergência permanece documentada como característica do artefato recebido. |
| F-10 | [PARCIAL] | `export.load_exported` importa e executa um módulo `.py`; a própria SECURITY alerta para carregar apenas módulos exportados pelo próprio usuário. | Carregar um arquivo exportado por terceiros equivale a executar código Python. | Reforçar aviso explícito na API, tutorial e SECURITY; não tentar “sandbox” parcial sem um desenho de segurança sério. |
| F-11 | [LEGADO] | CI usa `actions/checkout@v4` e `actions/setup-python@v5`; a documentação oficial atual apresenta v7 para ambas. As referências são major tags mutáveis e não há pin por SHA. | Actions podem ficar atrás de correções/recursos e tags mutáveis reduzem reprodutibilidade. | Migrar para os majors atuais após validar compatibilidade dos runners; fixar SHAs e manter Dependabot para atualização revisada. |
| F-12 | [NÃO VERIFICADO] | Repositório extraído não possui Git remote configurado. | Não foi possível verificar issues, PRs, tags remotas, branch default, release publicada ou alinhamento do arquivo com um upstream. | Solicitar/fazer clone do remoto apenas quando a URL for fornecida ou estiver configurada; não inferir identidade do projeto a partir do conteúdo. |

### 4.2 Resultados de testes executados

Ambiente de análise: Python 3.13.5, NumPy 2.3.5, pytest 9.0.2. O pacote e os testes foram executados na cópia extraída, sem alterações no código-fonte.

| Grupo de execução | Resultado observado |
|---|---:|
| API, Tensor, operações e autograd | 80 aprovados |
| Módulos NN, atenção, RNN e LLMs | 109 aprovados |
| Distribuições, generativos, grafos, RL, quantização, explicabilidade e métricas | 112 aprovados |
| Otimização, schedulers, treinamento, dados, regressões e metadados | 157 aprovados |
| Núcleo extra, regressões, CLI, ferramentas, documentação e exemplos | 124 aprovados |
| Gradchecks restantes (`test_gradcheck_ops.py`) | 87 aprovados |
| **Baseline original do RAR 1.1.0** | **669 aprovados em grupos** |
| **Revisão intermediária 1.x** | **671 aprovados em grupos** |
| **Validação da cópia 5.0.0** | **683 testes coletados/aprovados em grupos; um módulo opcional não coletado sem Hypothesis** |
| **Cobertura branch-aware 5.0.0** | **97% (gate de 95% aprovado)** |

Os 124 casos do grupo de exemplos/documentação incluem os 31 exemplos Python executados pelos testes, além dos casos de documentação, CLI e ferramentas. A contagem de 33 aprovações em `tests/test_examples.py` compreende 31 scripts, a existência dos exemplos e a ajuda do script de treinamento.

**Ressalvas:** os resultados foram obtidos em grupos separados; a execução monolítica da matriz excedeu o limite de 120 s deste ambiente. A cobertura acumulada por branches foi calculada após os shards e atingiu 97%, passando o limite de 95%. O grupo de testes Hypothesis não foi executado localmente, pois `hypothesis` não está instalado; o extra e o job de CI estão configurados.

### 4.3 O que o baseline não prova

- Não prova que os 200 hashes `SPEC.md` representam o conteúdo da fixture.
- Não prova que a versão instalada/publicada em PyPI corresponde ao RAR.
- Não prova compatibilidade com Python 3.14/3.15 nem com as versões mais recentes do NumPy.
- Não prova ausência de vulnerabilidades transitivas.
- Não prova desempenho relativo a PyTorch, JAX ou tinygrad.
- A cobertura medida localmente é 97% com branches; isso não substitui a execução remota da CI.
- Não prova funcionamento em macOS, GPU, ambientes distribuídos ou datasets externos além das verificações locais realizadas.

---

## 5. Pesquisa tecnológica e avaliação de candidatos

A pesquisa foi direcionada à natureza real do MiniTorch: motor educacional de tensores/autograd, operações NumPy, modelos didáticos, testes de gradientes, empacotamento e segurança de uma biblioteca Python.

### 5.1 Candidatos avaliados

| Candidato | Classe | Benefício potencial | Custo/risco | Decisão |
|---|---|---|---|---|
| NumPy | Dependência runtime atual | Base de arrays, álgebra linear e operações numéricas; alinhado à proposta. | Compatibilidade entre versões precisa ser testada. | **Preservar/adotar**. Não trocar o backend base. |
| Hypothesis | Testes/dev | Gera casos de borda para broadcast, shapes, strides, índices, dtype e operações; reduz dependência de casos manuais. | Requer estratégias e limites cuidadosos para não tornar CI aleatória/lenta. | **Adoção recomendada** como extra dev, de forma incremental. |
| pyperf | Bench/dev | Microbenchmarks repetíveis, múltiplos processos, estatísticas, comparação e metadados. | Benchmarks variam conforme hardware/BLAS; não se devem estabelecer metas absolutas entre máquinas. | **Adoção recomendada** para complementar `tools/bench.py`. |
| Ruff | Lint/format dev | Ferramenta única de lint/formatação. | A versão precisa ser igual em pre-commit e CI. | **Adoção recomendada**; alinhar para versão fixa após validar `0.17.6`. |
| pip-audit | Segurança/dev | Analisa ambientes e requirements contra advisories; pode emitir SBOM CycloneDX. | Como não existe lockfile de produção, auditar ambiente instalado e extras de dev requer interpretação. | **Adoção recomendada** em job de CI, como ferramenta externa/dev. |
| OSV-Scanner | Segurança/CI | Busca vulnerabilidades em manifestos/lockfiles e artefatos Python. | Sobrepõe parte da função de pip-audit; sem lockfile, algumas extrações são best-effort. | **Referência/alternativa**; não rodar dois scanners redundantes no primeiro ciclo. |
| OpenSSF Scorecard | Segurança de repositório | Avalia práticas de segurança do repositório e workflow. | Depende do repositório GitHub real e permissões; remote não está configurado nesta cópia. | **Uso futuro/condicional**, após confirmar repositório público e acesso administrativo. |
| NIST SSDF SP 800-218 v1.1 | Referência/processo | Vocabulário e práticas de desenvolvimento seguro, gestão de vulnerabilidades e supply chain. | É um framework de processo, não uma biblioteca ou checklist a aplicar integralmente a um projeto didático. | **Referência técnica** proporcional ao risco. |
| Python 3.14 e 3.15 | Runtime/CI | Validar a compatibilidade nas linhas atuais de Python. | Exige CI; 3.15 é nova e pode expor diferenças em dependências. | **Adoção recomendada na matriz de testes**, após validação. |
| NumPy 2.5.5 | Runtime test target | Representa release atual disponível em 15/11/2026; suporta Python 3.12–3.15. | O ambiente atual só tem 2.3.5; não foi instalado nem testado localmente. | **Testar em CI**, sem aumentar o mínimo automaticamente. |
| `array-api-strict` | Testes/portabilidade | Confere uso de operações aderentes ao Array API standard. | O MiniTorch envolve seu próprio Tensor e não pretende ser backend neutro; pode induzir abstração prematura. | **Condicional** apenas se backend portability virar requisito explícito. |
| PyTorch autograd | Referência comparativa | Referência pública para convenções de gradientes e comportamento de autograd. | Dependência pesada e conflita com o objetivo de implementar o motor próprio se usada em runtime. | **Referência/test oracle opcional**, nunca runtime. |
| JAX (`grad`, `vmap`, `jit`) | Referência arquitetural | Ajuda a estudar transformações funcionais, vetorização e compilação. | Mudaria o foco e não se integra diretamente à fita NumPy existente. | **Referência técnica**, não adotar agora. |
| tinygrad | Repositório de referência | Mostra stack Tensor/autograd + IR/compiler/JIT + múltiplos aceleradores. | Escopo e arquitetura muito diferentes; copiá-lo seria reescrever o MiniTorch e ampliar muito a complexidade. | **Referência técnica** para estudo, sem copiar subsistemas. |
| micrograd | Repositório didático de referência | Explica reverse-mode AD em DAG escalar e visualização de grafo. | Muito menor e escalar; não substitui tensores, broadcasting e operações vetorizadas. | **Referência pedagógica**, sem integração. |
| ONNX | Formato de intercâmbio | Interoperabilidade de modelos entre frameworks. | Exportador atual cobre um subconjunto para NumPy; ONNX não é simples extensão desse emitter e adiciona superfície de dependências. | **Adiar/condicional** a uma demanda real por interoperabilidade. |
| CuPy | Backend GPU potencial | API inspirada em NumPy, pode abrir caminho a aceleração. | A implementação atual usa detalhes e semânticas NumPy em múltiplos módulos; simples substituição de `np` não basta. | **Uso futuro**, somente após desenho de backend e benchmarks. |
| Microserviços/cloud/DB/agents | Infraestrutura | Sem benefício para uma biblioteca didática local e NumPy-first. | Complexidade e custos não relacionados aos requisitos. | **Descartar para o escopo atual**. |

### 5.2 Repositórios de referência examinados

- **tinygrad/tinygrad** — README descreve stack end-to-end com Tensor/autograd, IR/compiler, JIT/graph execution e aceleradores. Usar para estudar fronteiras entre front-end Tensor, IR e backend, sem incorporar código ou arquitetura de forma automática. [GitHub](https://github.com/tinygrad/tinygrad).
- **karpathy/micrograd** — README descreve engine de autograd reverse-mode em DAG dinâmico com valores escalares e uma pequena biblioteca de redes. Usar como material didático para explicação de cadeia e visualização, não como alternativa ao motor vetorizado. [GitHub](https://github.com/karpathy/micrograd).
- **Kryptonions/minitorch** — README o descreve como framework educacional com AD, Tensor e módulos básicos, alegando CPU/GPU. A inspeção realizada foi apenas do README; maturidade, código, testes, licença e manutenção **não foram auditados**. Classificação: `[NÃO VERIFICADO]`/referência exploratória, sem recomendação de adoção. [GitHub](https://github.com/Kryptonions/minitorch).

### 5.3 Critérios de seleção

Tecnologia só passa para adoção quando: (a) resolve achado ou requisito concreto; (b) preserva a proposta educacional; (c) possui licença compatível; (d) está ativa e documentada; (e) é testável no CI; (f) seu custo de dependência é inferior ao benefício; e (g) existe critério mensurável de sucesso.

Estrelas, downloads, novidade ou popularidade não são critérios suficientes. Não foi realizada auditoria completa de licenças e histórico de todos os projetos acima; onde isso não foi inspecionado, a decisão é referência, não dependência.

---

## 6. Arquitetura-alvo recomendada

### 6.1 Princípio arquitetural

**Preservar a arquitetura atual, reforçando suas fronteiras e contratos.** A arquitetura de destino é evolutiva, não uma substituição.

```text
Usuário / exemplos / CLI
          │
          ▼
Modelos, texto e aplicações didáticas
          │
          ▼
nn.Module ── training ── optim/schedulers
     │            │          │
     └────────────┴──────────┘
                  │
                  ▼
           functional ops
                  │
                  ▼
        Tensor + autograd engine
                  │
                  ▼
              NumPy

Dados, transforms, métricas, export, quantização,
grafos, RL, generativos e explicabilidade:
componentes adjacentes que consomem contratos do núcleo.
```

### 6.2 Contratos a preservar

1. `Tensor` continua sendo o objeto público de computação e diferenciação.
2. `Function`/fita continuam responsáveis pelo contexto e pela propagação reversa.
3. `functional/` deve preferir composição de operações já testadas; nova primitive só quando houver motivo comprovado de estabilidade ou desempenho.
4. `nn.Module` continua separando parâmetros, buffers e composição de camadas.
5. `optim` atualiza parâmetros sem conhecer detalhes internos das operações.
6. `training` orquestra modelos, dados e otimizadores sem acoplar-se a uma biblioteca externa de autograd.
7. `serialization` mantém formato NPZ sem pickle e compatibilidade 1.x documentada.
8. Funcionalidades avançadas devem depender dos contratos públicos do núcleo, sem abrir atalhos não testados.

### 6.3 Mudanças arquiteturais propostas

| Mudança | Momento | Justificativa | Não fazer |
|---|---|---|---|
| Formalizar testes de contrato do Tensor/autograd | Curto prazo | Protege a base das funcionalidades. | Não reescrever o motor. |
| Separar testes de propriedades dos gradchecks determinísticos | Curto prazo | Mais casos de borda e diagnóstico reproduzível. | Não trocar todos os testes por testes aleatórios. |
| Formalizar interface e documentação do export NumPy | Curto prazo | Explicitar subset e risco de executar `.py`. | Não prometer sandbox. |
| Criar protocolo interno de benchmarks | Curto prazo | Evitar otimização por intuição. | Não definir performance gate sem hardware fixo. |
| Considerar backend array namespace | Futuro/condicional | Só necessário se CPU/GPU ou múltiplos arrays virarem objetivo real. | Não introduzir abstração backend sem segundo backend funcionando. |
| Tornar backward diferenciável para higher-order AD | Futuro/condicional | Requer reestruturar backward em operações Tensor. | Não apresentar `hessian` numérico atual como solução automática. |
| IR/JIT/compiler | Descartado por ora | Não é requisito; altera radicalmente o desenho. | Não importar compilador inteiro de outro projeto. |

---

## 7. Plano de trabalho: fases, tarefas e dependências

Estimativas são **esforço de engenharia**, não prazo garantido. Consideram uma pessoa que conhece Python e o código; incerteza alta para tarefas que dependem de ambiente ou da origem da fixture.

### Fase 0 — Baseline e integridade do pacote

| ID | Tarefa / objetivo | Arquivos/áreas | Prioridade | Esforço | Dependências | Critério de conclusão |
|---|---|---|---|---:|---|---|
| M0-01 | Preservar artefato original, registrar SHA-256 e criar cópia de trabalho. | RAR, manifesto, Git | Crítica | 0,25–0,5 d | Nenhuma | Original intacto; manifesto conferível; alterações restritas à cópia. |
| M0-02 | Resolver discrepância de `tests/__init__.py` entre RAR e commit HEAD. | `tests/`, Git | Alta | 0,25 d | M0-01 | Evidência do HEAD confirmada; arquivo vazio restaurado apenas na cópia; RAR original intacto e divergência registrada. **Executado.** |
| M0-03 | Formalizar baseline de testes por módulo e por ambiente. | `tests/`, `tools/dev.py`, CI | Crítica | 0,5–1 d | M0-01 | Baseline original de 669; 683 testes coletados na cópia 5.0.0 e aprovados por partições; um módulo de Hypothesis foi ignorado por dependência ausente. **Concluído com ressalva de execução monolítica.** |
| M0-04 | Reproduzir cobertura ≥95% e explicar timeout integral. | pytest-cov, CI | Alta | 0,5–2 d | M0-03 | Cobertura branch-aware acumulada em shards: 97%, acima do gate de 95%. A execução monolítica excede o limite de 120 s do ambiente usado. **Concluído com ressalva operacional.** |
| M0-05 | Corrigir a descrição dos hashes SPEC. | `docs/README.md`, `README.md`, `docs/SPEC.md`, testes | Crítica | 0,5–2 d | M0-01 | Documentação não afirma validação que os testes não fazem; origem/algoritmo/canonicalização identificados ou tabela explicitamente não verificável. |
| M0-06 | Alinhar política de versões de segurança com SemVer 1.x. | `SECURITY.md`, `docs/ESTABILIDADE.md` | Alta | 0,25 d | M0-01 | Não há contradição entre versões suportadas, release atual e estabilidade. |
| M0-07 | Explicitar risco de `load_exported` executar código Python. | `SECURITY.md`, docs de API/export | Alta | 0,25–0,5 d | M0-01 | Aviso visível antes de exemplos de carregamento; teste/documentação reforçam apenas módulos confiáveis. |
| M0-08 | Corrigir ponderação da acumulação de gradientes em microbatches de tamanhos diferentes. | `src/minitorch/training.py`, `tests/test_training_data.py`, `docs/ARQUITETURA.md` | Alta | 0,5 d | M0-03 | Um lote concatenado e a mesma janela dividida em microbatches, inclusive último lote incompleto, produzem os mesmos parâmetros após SGD. **Implementado e validado nesta revisão.** |

### Fase 1 — Compatibilidade, toolchain e supply chain

| ID | Tarefa / objetivo | Arquivos/áreas | Prioridade | Esforço | Dependências | Critério de conclusão |
|---|---|---|---|---:|---|---|
| M1-01 | Validar Python 3.14 e 3.15. | `.github/workflows/ci.yml`, `pyproject.toml`, docs | Alta | 0,5–1 d | M0-03 | Testes e build passam nas duas linhas; diferenças registradas. |
| M1-02 | Definir destino do suporte Python 3.10 EOL. | `pyproject.toml`, `docs/TECNOLOGIAS.md`, `docs/ESTABILIDADE.md` | Alta | 0,25–0,5 d | M1-01 | Política documenta a decisão; `requires-python` e classifiers coerentes. |
| M1-03 | Testar NumPy mínimo e atual. | CI matrix | Alta | 0,5–1 d | M1-01 | NumPy 1.24 testado em versão Python compatível e NumPy atual testado em 3.12–3.15; sem regressões. |
| M1-04 | Fixar versão de Ruff igual em CI e pre-commit. | `pyproject.toml`, `.pre-commit-config.yaml`, workflow | Média | 0,25–0,5 d | M0-03 | `ruff check` e `ruff format --check` passam com a mesma versão em todos os locais. |
| M1-05 | Adicionar auditoria automatizada de dependências. | CI / dev extras | Alta | 0,5 d | M1-03 | `pip-audit` reporta ambiente de runtime e ambiente dev; exceções justificadas e com prazo. |
| M1-06 | Testar build e instalação isolada do wheel. | CI, packaging | Média | 0,5–1 d | M1-01 | Wheel instala em ambiente limpo; import, CLI e arquivos `py.typed`/metadata conferidos. |
| M1-07 | Atualizar GitHub Actions e fixar SHAs com renovação automatizada. | `.github/workflows/`, Dependabot | Média | 0,5–1 d | M1-04 | Migrar checkout/setup-python para majors atuais documentados (v7 na consulta); fixar SHAs, testar o workflow e manter Dependabot para atualização revisada. |
| M1-08 | Adicionar verificação de tipos gradual. | `py.typed`, mypy ou Pyright | Média | 1–3 d | M1-03 | Escopo inicial dos módulos centrais passa sem desativar verificações de modo global. |

### Fase 2 — Robustez matemática e cobertura dos casos-limite

| ID | Tarefa / objetivo | Arquivos/áreas | Prioridade | Esforço | Dependências | Critério de conclusão |
|---|---|---|---|---:|---|---|
| M2-01 | Introduzir Hypothesis como extra dev. | `pyproject.toml`, `tests/` | Alta | 0,25 d | M0-03 | Dependência opcional; runtime continua apenas NumPy. |
| M2-02 | Criar propriedades de broadcast, redução e shapes. | Tensor/functional tests | Alta | 1–2 d | M2-01 | Casos aleatórios reproduzíveis; estratégias limitadas; contraexemplos mínimos registrados. |
| M2-03 | Criar propriedades de consistência de gradientes. | autograd/gradcheck tests | Alta | 1–3 d | M2-01 | Gradientes analíticos comparados com diferenças finitas em amostras limitadas e não singulares. |
| M2-04 | Testar invariantes de serialização e exportação. | `serialization.py`, `export.py` | Alta | 0,5–1 d | M0-07 | Round-trip de parâmetros, shape/dtype, falhas de arquivo e export subset cobertos. |
| M2-05 | Testar determinismo de RNG e DataLoader. | `data.py`, transforms, training | Média | 0,5–1 d | M2-01 | Mesmo seed produz ordem/transformações esperadas em cenários documentados. |
| M2-06 | Documentar convenções de subgradiente e pontos não diferenciáveis. | API, guias, testes | Média | 0,5 d | M0-03 | `max/min`, ReLU, abs, clamp, índices e empates possuem convenção explicitada e teste correspondente. |

### Fase 3 — Desempenho guiado por medições

| ID | Tarefa / objetivo | Arquivos/áreas | Prioridade | Esforço | Dependências | Critério de conclusão |
|---|---|---|---|---:|---|---|
| M3-01 | Definir protocolo de benchmark com pyperf. | `tools/bench.py`, `pyproject.toml`, docs | Média | 0,5–1 d | M0-03 | Benchmarks registram versão, CPU, OS, NumPy, BLAS, shape, dtype, warmup e distribuição. |
| M3-02 | Estabelecer perfis de referência para operações críticas. | Tensor, matmul, conv, pooling, attention, RNN | Média | 1–2 d | M3-01 | Baseline publicado sem meta absoluta portátil. |
| M3-03 | Reduzir hotspots medidos sem alterar semântica. | módulos identificados pelo profiler | Média | 1–5 d | M3-02 | Ganho estatisticamente relevante, regressão funcional zero e comparação antes/depois. |
| M3-04 | Rever memória em softmax/cross-entropy grandes. | `functional/`, `tensor.py` | Média | 1–3 d | M3-02 | Pico de memória e tempo medidos; solução preserva estabilidade numérica. |

### Fase 4 — Expansões condicionais de arquitetura

| ID | Tarefa / objetivo | Prioridade | Esforço | Condição para iniciar | Critério de conclusão |
|---|---|---|---:|---|---|
| M4-01 | Projeto de backend abstrato (`array namespace`) | Baixa/condicional | 3–8 d | Existe segundo backend funcional demonstrável e objetivo de portabilidade. | Protocolo mínimo validado em NumPy e backend alternativo; sem duplicar semânticas. |
| M4-02 | Protótipo de backend CuPy/GPU | Baixa/condicional | 5–15 d | M4-01 aprovado e hardware/CI GPU disponíveis. | Mesmo subconjunto de operações, gradientes e testes passa; desempenho comprovado. |
| M4-03 | Higher-order autodiff real | Baixa/condicional | 5–20 d | Requisito pedagógico explícito e desenho de backward diferenciável aprovado. | Gradientes de 2ª ordem automáticos conferidos por referência numérica e composição. |
| M4-04 | Interoperabilidade ONNX | Baixa/condicional | 3–10 d | Usuário precisa exportar modelos para outro runtime/framework. | Cobertura de operadores e compatibilidade documentadas; export round-trip/inferência validado. |
| M4-05 | IR/JIT/compiler | Descartada no roadmap imediato | 20+ d | Novo objetivo de pesquisa justificar mudança fundamental. | Projeto separado/ADR; nunca iniciar como refactor incidental. |

---

## 8. Segurança, confiabilidade e qualidade

### 8.1 Controles adequados ao escopo

- **Dependências:** auditar NumPy e extras de desenvolvimento; relatório de vulnerabilidades com política de triagem.
- **Arquivos de checkpoint:** preservar `allow_pickle=False`, validação de forma/dtype e escrita atômica; testar arquivos truncados/corrompidos.
- **Downloads:** manter SHA-256 e validação antes de carregar qualquer dataset; não desabilitar verificação para “facilitar” execução.
- **Export:** tratar módulo `.py` como código executável; não carregar export de fonte desconhecida.
- **CI:** lint, format, testes, cobertura, build, verificação da API pública e auditoria de dependências.
- **Licenças:** registrar licença e proveniência de novas dependências e código incorporado. Não copiar código de terceiros sem verificar licença e obrigações.
- **Releases:** validar artefatos, metadados e hashes do wheel/sdist antes de distribuição pública.

### 8.2 Portões de qualidade

| Portão | Exigência mínima | Bloqueia avanço quando |
|---|---|---|
| G0 — Integridade | Origem preservada, cópia verificada, inventário e estado Git registrados. | Original alterado ou diferença entre arquivo e commit não documentada. |
| G1 — Baseline | Testes segmentados/integral documentados, cobertura medida em CI de referência. | Falha sem causa; cobertura alegada sem relatório. |
| G2 — API | Mudanças compatíveis com `docs/ESTABILIDADE.md` e `__all__`. | Quebra não declarada ou falta de migração. |
| G3 — Segurança | Dependências auditadas, risco de execução de export explicado. | Vulnerabilidade crítica/alta sem decisão documentada. |
| G4 — Desempenho | Benchmark antes/depois com ambiente identificado. | “Otimização” sem medição ou regressão numérica. |
| G5 — Release | Wheel/sdist instaláveis, changelog, documentação, testes e rollback/restore. | Artefato não reproduzível ou teste bloqueador pendente. |

Referência de processo: NIST SSDF SP 800-218 v1.1; aplicar proporcionalmente, não como burocracia integral. OpenSSF Scorecard só será útil após confirmar o repositório remoto real.

---

## 9. Cronograma indicativo e dependências

Ordem recomendada, não promessa de data:

| Ordem | Fase | Faixa de esforço | Saída |
|---:|---|---:|---|
| 1 | Fase 0 — baseline/integridade/documentação | 2–5 dias | Base confiável e inconsistências documentais tratadas. |
| 2 | Fase 1 — Python, toolchain, CI e supply chain | 3–7 dias | Matriz atual, build, lint e auditoria consistentes. |
| 3 | Fase 2 — testes de propriedades e invariantes | 4–8 dias | Cobertura mais robusta dos casos-limite. |
| 4 | Fase 3 — benchmark e otimização | 2–10 dias + ajustes | Otimizações demonstráveis, sem sacrificar clareza. |
| 5 | Fase 4 — extensões condicionais | Variável | Somente protótipos autorizados por requisitos reais. |

**Dependências críticas:** M0-03 antes de otimizações; M0-05 antes de tratar hashes como integridade; M1-01 antes de mudar faixa Python; M2-01 antes dos testes baseados em propriedades; M3-01 antes de mexer em desempenho; M4-01 antes de GPU.

---

## 10. Riscos e mitigação

| Risco | Probabilidade / impacto | Mitigação |
|---|---|---|
| Regressão no núcleo Tensor/autograd | Média / muito alto | Mudanças pequenas, gradchecks, testes de contrato e API congelada. |
| Adicionar abstração prematura | Alta / alto | Exigir segundo backend real ou necessidade mensurável antes de introduzir interface. |
| Falsas garantias sobre hashes | Alta / alto | Documentar incerteza, recuperar gerador/origem, criar teste da relação real. |
| Python/NumPy recentes quebrarem compatibilidade | Média / alto | Matriz CI explícita e testes de versões atuais/mínimas compatíveis. |
| Toolchain inconsistente | Alta / médio | Fixar Ruff e atualizar pre-commit/CI juntos. |
| Vulnerabilidade transitiva passar despercebida | Média / alto | `pip-audit`, atualizações periódicas e triagem com evidência. |
| Benchmark enganoso por hardware/BLAS | Alta / médio | Metadados, repetição, distribuição, runner estável e sem limites absolutos universais. |
| Export `.py` de terceiros ser executado | Média / alto | Avisos claros, API explícita e não carregar fonte não confiável. |
| RAR não representar precisamente HEAD | Confirmada / médio | Preservar discrepância, manifestar working tree e comparar com clone upstream quando disponível. |
| Escopo crescer indefinidamente | Alta / alto | Toda nova tarefa exige benefício, custo, risco e critério de conclusão. |

---

## 11. Estratégia de validação e aceitação

### Antes de cada alteração

1. Identificar o comportamento atual e o teste que o protege.
2. Definir se a alteração afeta API pública, resultado numérico, serialização ou CLI.
3. Criar teste reproduzível para a nova regra ou correção.
4. Atualizar documentação e changelog conforme o tipo de mudança.

### Depois de cada alteração

1. Rodar os testes direcionados.
2. Rodar a suíte por grupos e, em runner adequado, de forma integral.
3. Rodar gradchecks para operações matemáticas afetadas.
4. Rodar Ruff check e format com a versão única aprovada.
5. Verificar `tools/gen_api_ref.py --check`.
6. Construir e instalar wheel em ambiente limpo quando afetar empacotamento.
7. Medir cobertura e desempenho quando o escopo exigir.

### Critérios para declarar uma fase concluída

A fase só é concluída quando todos os critérios de aceitação da sua tabela estiverem satisfeitos, resultados forem registrados e os riscos residuais forem descritos. Teste não executado deve ser marcado como não verificado, nunca como aprovado.

---

## 12. Registro de decisões arquiteturais (ADR resumidos)

### ADR-001 — Preservar NumPy como único runtime dependency

**Status:** aprovado para o roadmap atual.  
**Contexto:** o MiniTorch é didático e deliberadamente implementa o autograd próprio; trocar o motor ou incluir frameworks de runtime esvaziaria seu propósito.  
**Decisão:** manter NumPy como dependência base e bibliotecas adicionais apenas em dev/CI ou extras opt-in.  
**Consequência:** GPU/array backend não é prometido sem segunda implementação e testes de contrato.

### ADR-002 — Não reescrever o núcleo

**Status:** aprovado.  
**Contexto:** o baseline original do RAR 1.1.0 teve 669 testes aprovados segmentadamente; a cópia 5.0.0 coleta 683 itens de teste e registra 97% de cobertura branch-aware. O núcleo é o ativo pedagógico central.  
**Decisão:** priorizar correções pontuais e testes adicionais, preservando contratos públicos.  
**Consequência:** refactors de `tensor.py` requerem benchmark, testes de gradiente e migração clara.

### ADR-003 — Propriedades complementam, não substituem, gradchecks

**Status:** proposto para adoção na próxima fase.  
**Contexto:** gradchecks cobrem derivadas em entradas selecionadas; geração de casos encontra bordas de shapes, broadcasting e valores extremos.  
**Decisão:** adicionar Hypothesis gradualmente com seeds/reprodução e limites de execução.  
**Consequência:** CI precisa manter teste determinístico e orçamento de tempo.

### ADR-004 — GPU/ONNX/higher-order autodiff ficam condicionais

**Status:** aprovado como adiamento.  
**Contexto:** são investimentos arquiteturais distintos e não necessidades comprovadas nesta versão.  
**Decisão:** protótipos isolados somente com requisito e ambiente explícitos.  
**Consequência:** não adicionar abstrações, dependências ou promessas prematuramente.

---

## 13. Plano de implementação autorizado por este documento

O plano orientou a evolução da cópia de trabalho para a versão `5.0.0`. Foram implementadas mudanças funcionais no `Trainer` e no estado de `DataLoader`/samplers, testes de regressão e subgradientes, proteção de serialização, ferramentas de matriz/cobertura e benchmarks, CI, dependabot, metadados de pacote e documentação de migração. Itens que exigem ferramentas/runtimes externos não instalados foram configurados como gates de CI, mas não podem ser declarados executados localmente. Backends GPU, ONNX, JIT/IR e higher-order autodiff permanecem condicionais conforme a própria arquitetura do plano. Não houve publicação, push, uso de credenciais ou implantação.

### Implementações aplicadas na versão 5.0.0

1. Corrigida a ponderação da acumulação de gradientes para microbatches de tamanhos diferentes, incluindo o último lote incompleto (`2 + 2 + 1`).
2. Implementado estado serializável de samplers e `DataLoader`, com `state_dict`/`load_state_dict` e `save_state`/`load_state`, NPZ+JSON sem pickle, escrita atômica e validação antes da mutação.
3. Restaurada a reprodutibilidade entre épocas, incluindo RNGs de transforms compatíveis e fingerprints dos datasets integrados; o contrato limita-se a fronteiras de época.
4. Documentadas e testadas convenções de subgradiente em pontos não diferenciáveis.
5. Adicionados testes opcionais baseados em propriedades com Hypothesis e invariantes de serialização.
6. Criada matriz de testes em shards e acumulador de cobertura branch-aware, com gate de 95%.
7. Criado harness pyperf e baseline local de smoke, explicitamente não comparável como benchmark formal.
8. Atualizados `pyproject.toml`, versão para 5.0.0, suporte declarado Python ≥3.11, Ruff, extras de desenvolvimento/segurança, CI, Dependabot e workflow manual de benchmarks.
9. CI configurada para Python 3.11–3.15, NumPy mínimo/atual, lint, segurança, tipos, build/instalação, docs e cobertura.
10. Atualizados changelog, README, API, estabilidade, tecnologia, arquitetura, guia de migração, referência API e relatórios.

### Itens que permanecem condicionais ou dependentes de validação externa

- A derivação e correspondência dos 200 hashes da SPEC permanecem não verificadas; não substituir valores sem fonte/canonicalização.
- A CI foi configurada, mas não executada remotamente: o Git incluído no RAR não possui remote; Python 3.14/3.15 e NumPy 1.24.4/2.5.5 não estão instalados localmente.
- Ruff, mypy, pip-audit, Hypothesis e pyperf não estão instalados no ambiente local. Hypothesis é o único módulo de teste ignorado na coleta local; os demais são gates configurados em CI.
- O benchmark smoke fornece apenas uma referência exploratória; sem pyperf rigoroso, não se aplicaram otimizações de kernel por números não controlados.
- GPU/CuPy, backend alternativo, ONNX, JIT/IR e autodiff de segunda ordem continuam condicionais por ausência de requisito, hardware e necessidade arquitetural.
- A discrepância de `tests/__init__.py` foi reconciliada apenas na cópia; o RAR original permanece intacto.

---

## 14. Checklist de conclusão do planejamento

- [x] Arquivo original preservado.
- [x] RAR inventariado e extraído em cópia separada.
- [x] Estrutura, módulos, documentação, testes e histórico Git inspecionados.
- [x] Baseline inicial segmentado de 669 testes registrado.
- [x] Cópia de trabalho elevada para `5.0.0` com metadados, política Python e guia de migração coerentes.
- [x] 683 testes coletados e aprovados em shards; um módulo de Hypothesis foi ignorado localmente por dependência ausente.
- [x] 31 scripts de exemplo e dois testes auxiliares aprovados.
- [x] Cobertura branch-aware acumulada em 97%; gate local de 95% aprovado.
- [x] Limite de execução monolítica registrado sem mascarar a aprovação segmentada.
- [x] Achados classificados por evidência.
- [x] Pesquisa tecnológica direcionada realizada.
- [x] Candidatos classificados por adoção, referência, futuro ou descarte.
- [x] Arquitetura-alvo e contratos a preservar definidos.
- [x] Roadmap com dependências, prioridades, esforço e critérios de aceitação definido.
- [x] Segurança, riscos, portões de qualidade e rollback abordados.
- [x] Itens não verificáveis e decisões externas documentados.
- [x] Implementações não condicionais do roadmap aplicadas ou configuradas com gate técnico.

**Estado do planejamento:** o núcleo 5.0.0 está implementado conforme as tarefas não condicionais, com pendências externas descritas na seção 18. Os itens M4 continuam condicionais e não foram simulados como concluídos.

---

## 15. Fontes e referências externas consultadas

Fontes consultadas em 24/11/2026. A disponibilidade e as versões de ferramentas devem ser rechecadas antes de cada adoção.

### Python, NumPy e empacotamento

- [Status oficial das versões Python](https://devguide.python.org/versions/) — Python 3.10 EOL em 01/10/2026; 3.11–3.15 em estados de manutenção diferentes.
- [Python 3.10.22: aviso oficial de EOL](https://www.python.org/downloads/release/python-31022/) — release final e fim de atualizações de segurança da série.
- [Python 3.15.2 / 3.14.10 downloads](https://www.python.org/downloads/) — versões de manutenção publicadas em outubro de 2026.
- [NumPy 2.5.5 release notes](https://numpy.org/devdocs/release/2.5.5-notes.html) — release de 15/11/2026 e faixa Python 3.12–3.15.
- [NumPy Array API compatibility](https://numpy.org/doc/stable/reference/array_api.html) — limites e objetivo do padrão Array API.
- [Python Packaging User Guide — Dependency Groups](https://packaging.python.org/en/latest/specifications/dependency-groups/) — grupos de dependências exclusivamente de desenvolvimento.

### Testes, desempenho e supply chain

- [Hypothesis](https://hypothesis.readthedocs.io/) e [página do projeto](https://pypi.org/project/hypothesis/) — testes baseados em propriedades e geração de casos extremos.
- [pytest parametrization](https://docs.pytest.org/en/stable/how-to/parametrize.html) e [fixtures](https://docs.pytest.org/en/stable/how-to/fixtures.html) — manter estrutura declarativa dos testes.
- [pyperf documentation](https://pyperf.readthedocs.io/en/latest/) — benchmark multiprocesso, estatísticas, comparação e metadados.
- [pip-audit](https://github.com/pypa/pip-audit) — auditoria de ambientes e requirements; suporte a advisories e saída CycloneDX.
- [OSV-Scanner supported artifacts](https://google.github.io/osv-scanner/supported-languages-and-lockfiles/) — fontes e limites para manifests/lockfiles Python.
- [OpenSSF Scorecard](https://scorecard.dev/) — verificação de práticas de segurança de repositórios.
- [actions/checkout](https://github.com/actions/checkout) e [actions/setup-python](https://github.com/actions/setup-python) — documentação atual consultada com exemplos de uso da major v7.
- [NIST SP 800-218 SSDF v1.1](https://csrc.nist.gov/pubs/sp/800/218/final) — referência final de desenvolvimento seguro.
- [Ruff 0.17.6 release](https://github.com/astral-sh/ruff/releases) e [PyPI](https://pypi.org/project/ruff/) — versão publicada em 19/11/2026.

### Referências de arquitetura de aprendizado profundo

- [PyTorch — Autograd mechanics](https://docs.pytorch.org/docs/stable/notes/autograd.html) — referência de funcionamento de autograd, não dependência.
- [JAX — Automatic differentiation](https://docs.jax.dev/en/latest/automatic-differentiation.html) — referência para grad transforms e composição funcional.
- [tinygrad](https://github.com/tinygrad/tinygrad) — stack completo de Tensor, autograd, IR/compiler e JIT.
- [micrograd](https://github.com/karpathy/micrograd) — engine de autograd escalar em DAG, útil para pedagogia.
- [Kryptonions/minitorch](https://github.com/Kryptonions/minitorch) — referência superficial, README somente; não recomendado como dependência.

---

## 16. Atualização de implementação — acumulação de gradientes em microbatches

Na revisão de 24/11/2026 foi reproduzida uma divergência no `Trainer`: dividir a perda por `accumulation_steps` atribui peso igual a microbatches de tamanhos diferentes. Isso produz atualização incorreta quando o último lote é menor (por exemplo, `2 + 2 + 1`).

**Correção aplicada:** para perdas escalares com redução média (padrão das perdas integradas), cada perda é multiplicada pelo número de amostras antes de `backward()`. No passo efetivo, os gradientes são divididos pelo total de amostras acumuladas e só então passam por clipping e pelo otimizador. Assim, a normalização permanece correta tanto em janelas completas como na janela final parcial.

**Evidência:** `test_gradient_accumulation_equals_bigger_batch` preserva o caso de lotes iguais; `test_gradient_accumulation_weights_uneven_final_batch` compara o lote de cinco exemplos com microbatches `2 + 2 + 1`, validando pesos e bias. O módulo de treinamento passou em 11/11 testes.

**Limite do contrato:** a acumulação pressupõe que `loss_fn` devolve uma perda escalar média por amostra, tal como as perdas integradas do MiniTorch. Perdas customizadas com redução por soma devem normalizar a própria saída antes de fornecê-la ao `Trainer`.

### Pesquisa complementar de referências externas

Os repositórios abaixo foram inspecionados por suas páginas principais/READMEs na pesquisa complementar. São referências de engenharia e ecossistema; apenas itens compatíveis foram transformados em ferramentas/testes próprios. Isso não equivale a auditoria integral de cada linha de código, licença transitiva ou segurança dos projetos externos.

| Projeto | Área relevante | Classificação para o MiniTorch |
|---|---|---|
| [tinygrad](https://github.com/tinygrad/tinygrad) | Tensor, autograd, IR, compiler/JIT e múltiplos dispositivos | Referência de arquitetura futura; não copiar backend/compiler sem projeto separado. |
| [micrograd](https://github.com/karpathy/micrograd) | Autograd escalar e DAG pedagógico | Referência pedagógica; o MiniTorch já possui tensor/autograd mais amplo. |
| [Hypothesis](https://github.com/HypothesisWorks/hypothesis) | Testes baseados em propriedades | Extra `dev` e módulo opcional de propriedades adicionados; execução local ignorada por ausência da biblioteca, CI instala o extra. |
| [pip-audit](https://github.com/pypa/pip-audit) e [OSV-Scanner](https://github.com/google/osv-scanner) | Auditoria de vulnerabilidades e supply chain | `pip-audit` está no extra `security` e no job CI; OSV-Scanner permanece referência alternativa. A auditoria remota ainda não foi executada. |
| [ONNX](https://github.com/onnx/onnx) | Intercâmbio de modelos | Uso futuro condicionado a demanda de interoperabilidade e mapa de operadores suportados. |
| [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) e [CleanRL](https://github.com/vwxyzjn/cleanrl) | Implementações de RL e protocolos de experimento | Referências técnicas; dependem de PyTorch e não são dependências adequadas ao núcleo NumPy-first. |
| [PyTorch Geometric](https://github.com/pyg-team/pytorch_geometric) | GNN e geometric deep learning | Referência de algoritmos, não dependência do módulo GNN nativo. |
| [Hugging Face Tokenizers](https://github.com/huggingface/tokenizers), [tiktoken](https://github.com/openai/tiktoken) e [SentencePiece](https://github.com/google/sentencepiece) | Tokenização de subpalavras e BPE | Referências para futura interoperabilidade; não incorporados por falta de requisitos de modelos/vocabulários externos e para manter runtime NumPy-only. |
| [MLflow](https://github.com/mlflow/mlflow) e [Weights & Biases](https://github.com/wandb/wandb) | Tracking de experimentos | Referências opcionais; não integrados porque exigem serviços/credenciais e não são necessários ao objetivo atual. |
| [Diffusers](https://github.com/huggingface/diffusers) e [PEFT](https://github.com/huggingface/peft) | Difusão e adaptação eficiente de LLMs | Referências de pesquisa; não transplantar implementações dependentes de PyTorch para o core. |

A pesquisa não pode ser literalmente exaustiva sobre “toda a Internet”: repositórios, forks, artigos, serviços e versões mudam continuamente. O procedimento verificável é uma varredura por domínios e termos relevantes, com fontes, critérios de inclusão/exclusão e data de consulta; não se declara que todos os recursos existentes foram encontrados.

---

## 17. Limitações e pendências da validação local

1. Não há remote Git no material recebido; não foi possível disparar ou observar os workflows no GitHub Actions.
2. A ausência original de `tests/__init__.py` foi reconciliada na cópia; o RAR continua intacto e com o conteúdo original.
3. Os 200 hashes de `SPEC.md` continuam sem derivação/canonicalização verificável.
4. A matriz de testes monolítica excede ocasionalmente 120 s neste ambiente; os módulos e exemplos foram validados em shards.
5. Python 3.14/3.15 e NumPy 1.24.4/2.5.5 estão configurados na CI, mas não executados localmente.
6. Ruff, mypy, pip-audit, Hypothesis e pyperf estão especificados nos extras/workflows, mas não instalados neste ambiente; o módulo Hypothesis foi o único item de teste ignorado.
7. `pip check` no ambiente global reportou conflito pré-existente `moviepy 2.2.1` versus `Pillow 12.3.0`; isso não é dependência do MiniTorch e será excluído do teste de instalação isolada.
8. O baseline pyperf local é smoke, não comparativo rigoroso; não foram feitas otimizações de kernels sem evidência controlada.
9. Os projetos externos foram pesquisados como fontes e referências; não foi copiado código de terceiros em bloco nem feita auditoria jurídica/segurança linha a linha de cada repositório.

## 18. Estado de execução do roadmap na versão 5.0.0

| ID(s) | Estado na cópia 5.0.0 | Evidência / ressalva |
|---|---|---|
| M0-01–02 | **Concluído** | SHA original preservado; cópia separada; discrepância `tests/__init__.py` resolvida na cópia. |
| M0-03 | **Concluído com ressalva** | 683 casos coletados e aprovados em shards; um módulo Hypothesis foi ignorado por dependência ausente; execução monolítica com timeout local. |
| M0-04 | **Concluído** | Cobertura branch-aware acumulada de 97%; gate 95% aprovado. |
| M0-05–08 | **Concluído** | Proveniência dos hashes sinalizada sem falsificação; SECURITY 5.x; aviso de código executável; acumulação de gradientes corrigida. |
| M1-01 | **Configurado / validação externa pendente** | Matriz 3.11–3.15; apenas Python 3.13.5 disponível localmente. |
| M1-02 | **Concluído** | `requires-python >=3.11`, classifiers, documentação e migração; Python 3.10 retirado do suporte 5.x. |
| M1-03 | **Configurado / validação externa pendente** | Jobs para NumPy 1.24.4 e 2.5.5; versão local 2.3.5. |
| M1-04 | **Configurado / lint remoto pendente** | Ruff 0.17.6 fixado em pyproject/pre-commit/CI; não instalado localmente. |
| M1-05 | **Configurado / auditoria pendente** | `pip-audit==2.10.1` em extra `security` e job CI; sem execução local. |
| M1-06 | **Concluído** | Wheel e sdist 5.0.0 construídos; wheel testado em ambiente isolado; metadados, `py.typed` e CLI verificados. |
| M1-07 | **Configurado / CI remota pendente** | Actions fixadas por SHA completo e Dependabot semanal; sem runner remoto nesta sessão. |
| M1-08 | **Configurado / type-check pendente** | mypy 2.4.0 e escopo inicial configurados; ferramenta não instalada localmente. |
| M2-01–03 | **Parcial / execução externa pendente** | Hypothesis fixado no extra dev; propriedades de broadcast, sum/mean e gradientes adicionadas; módulo não executado sem a dependência. |
| M2-04 | **Concluído** | Testes de round-trip, NPZ sem pickle, arquivo corrompido e escrita atômica. |
| M2-05 | **Concluído** | Estado serializável dos samplers/DataLoader, RNGs de transforms, fingerprints e restauração entre épocas; persistência NPZ+JSON. |
| M2-06 | **Concluído** | Convenções de subgradiente documentadas e protegidas por testes. |
| M3-01 | **Implementado / execução rigorosa pendente** | Harness pyperf, workflow manual e metadata prontos; pyperf ausente localmente. |
| M3-02 | **Parcial** | Baseline smoke local em JSON, explicitamente exploratório; não substitui medição pyperf. |
| M3-03 | **Adiado por critério técnico** | Nenhuma otimização especulativa foi aplicada sem benchmark antes/depois. |
| M3-04 | **Parcial** | Casos de softmax/cross-entropy e medição smoke incluídos; `tracemalloc` não captura toda a memória nativa NumPy/BLAS. |
| M4-01–05 | **Condicional / não implementado** | Backend extra, GPU/CuPy, higher-order autodiff, ONNX e JIT/IR dependem de requisito, hardware e contrato futuro; o plano proíbe adicioná-los sem benefício comprovado. |

**Definição honesta de conclusão:** o projeto 5.0.0 contém as implementações não condicionais e os gates de validação previstos. Os gates dependentes de ferramentas, versões e runners externos estão configurados, mas só poderão ser marcados como validados após execução remota. M4 não é pendência acidental: é explicitamente condicional na arquitetura aprovada.


---

## 19. Expansão complementar implementada — MiniTorch 5.1.0

**Estado vigente:** 24/11/2026 · release local `5.1.0` · branch `work/minitorch-roadmap-implementation`. Esta seção complementa as fases anteriores sem apagar seu histórico. Nenhum caminho presente no ZIP recebido foi removido. A conferência de preservação comparou os 547 caminhos de arquivo do ZIP de entrada com a árvore de trabalho: 547/547 continuam presentes.

### 19.1 Capacidades novas no código

| Área | API/arquivo | Benefício | Estado e validação |
|---|---|---|---|
| Otimização adaptativa | `optim.Adafactor` em `src/minitorch/optim/adafactor.py` | Segundo momento fatorado em tensores matriciais, reduzindo armazenamento de estado; clipping RMS, beta1 e escala de taxa opcionais. | Implementado; testes para fatoração, vetores, atualização, estado e validação. |
| Validação de modelos | `src/minitorch/model_selection.py`: `KFold`, `StratifiedKFold`, `GroupKFold`, `TimeSeriesSplit` | Evita vazamento por classe, grupo e tempo, incluindo `gap` e janela de treino limitada. | Implementado; cobertura de classes raras, grupos, ordem temporal e entradas inválidas. |
| Aumento de dados | `src/minitorch/batch_augment.py`: `BatchMixup`, `BatchCutMix`, `mixed_loss` | Mistura de imagens/rótulos antes de construir Tensor; estado do RNG serializável. | Implementado; testes de dtype inteiro promovido, regiões, lambda real, reprodutibilidade e gradientes. |
| Visão computacional | `src/minitorch/nn/vision.py`: `PatchEmbedding`, `StochasticDepth`, `DepthwiseSeparableConv2d`, `InvertedResidual` | Blocos para ViT e CNNs eficientes. | Implementado; shapes, caminhos residuais, validações e gradientes. |
| Modelos de visão | `models.VisionTransformer`, `models.UNet`, `models.MobileNetV2` em `src/minitorch/models.py` | Classificação por patches, segmentação e classificação eficiente por convolução separável/inverted residual. | Implementado sem pesos pré-treinados; forward/backward e validação de entrada testados. |
| Interoperabilidade NLP | `src/minitorch/tokenizers.py`: `HuggingFaceTokenizer` | Lê tokenizer JSON local e preserva IDs do vocabulário externo. | Adaptador estrutural implementado; contrato local testado; round-trip real depende do extra `tokenizers` e é verificado no job CI específico. |
| Interoperabilidade RL | `src/minitorch/rl/gymnasium_adapter.py`: `GymnasiumAdapter`, `adapt_gymnasium` | Adapta a API de cinco retornos e espaços Discrete/Box mantendo `terminated`/`truncated`. | Contrato local testado com doubles; ambiente real CartPole depende do extra `gymnasium` e é verificado no job CI específico. |
| Retomada de treino | `TrainingCheckpoint`, `save_training_checkpoint`, `load_training_checkpoint`, `JSONLLogger` | Restaura modelo, otimizador, scheduler, época, loader e RNG sem pickle no formato de checkpoint. | Implementado e testado em round-trip/reprodução de próximo passo. |

### 19.2 Material educacional e pesquisa

- Guias expandidos: `docs/guias/12` a `docs/guias/16` (visão/transformers, validação/augmentation, retomada/tracking, Adafactor, integrações opcionais). Os guias anteriores permanecem intactos.
- Exemplos executáveis: cinco demos da primeira tranche 5.1.0 e dois exemplos novos de integração opcional, totalizando 38 scripts.
- `docs/REFERENCIAS_E_ECOSSISTEMA.md` inclui referências arquiteturais, ferramentas e artigos; contém decisões sobre adaptar/reimplementar, manter opcional ou não integrar.
- `docs/MIGRACAO_5_1.md` registra APIs, extras e contratos de compatibilidade.
- `tools/gen_api_ref.py` documenta também `minitorch.tokenizers` e o adaptador no módulo `minitorch.rl`.
- CI ganha um job isolado que instala `[dev,tokenizers,gymnasium]` e executa round-trip real de tokenizer JSON e smoke test CartPole.

### 19.3 Validação observada nesta revisão

| Partição | Aprovados | Ignorados |
|---|---:|---:|
| `core-autograd` | 250 | 0 |
| `nn-language` | 132 | 0 |
| `training-data-optim` | 126 | 0 |
| `specialized` | 108 | 1 (Hypothesis não instalado localmente) |
| `integration-docs` | 81 | 2 (Tokenizers e Gymnasium reais não instalados localmente) |
| `examples` | 40 (38 scripts + 2 verificações auxiliares) | 0 |
| **Total segmentado** | **737** | **3** |

Os grupos e exemplos devem ser executados em subprocessos/partições menores quando o limite temporal de ambiente impedir uma única chamada longa. O total acima corresponde aos resultados registrados por partição, não a um único processo monolítico. Os testes simulados de contratos não substituem o job real com as bibliotecas opcionais.

**Cobertura da release 5.1.0:** não declarar o percentual 97% medido na release 5.0.0 como se fosse cobertura desta revisão. A cobertura 5.1.0 deve ser gerada pela matriz branch-aware depois de instalar o extra `dev`; o ambiente local atual não possui Hypothesis, Ruff, mypy, pyperf ou pip-audit.

### 19.4 Estados atualizados do roadmap

| ID | Estado em 5.1.0 | Evidência/limite |
|---|---|---|
| M0-01–08 | Concluídos no escopo local | Integridade e baseline preservados; ponderação de microbatches corrigida. |
| M1-01–03 | Configurado / validação externa pendente | Matriz Python 3.11–3.15 e NumPy mínimo/atual; somente Python 3.13 e NumPy 2.3.5 disponíveis localmente. |
| M1-04 | Configurado / lint local pendente | Ruff fixado; pacote Ruff não está instalado neste ambiente. |
| M1-05 | Configurado / auditoria pendente | pip-audit no extra `security` e job CI; sem resultado externo observado. |
| M1-06 | Construído e instalado isoladamente | Wheel 5.1.0, import, metadados e CLI a revalidar no build final desta entrega. |
| M1-07 | Configurado / CI remota não observada | Actions fixadas por SHA; sem remote Git nem execução de runner disponível. |
| M1-08 | Configurado / type-check pendente | Escopo mypy configurado, ferramenta não disponível localmente. |
| M2-01–03 | Parcial, ampliado | Hypothesis extra e propriedades adicionadas; módulo é skip local por dependência ausente. Gradchecks numéricos tradicionais permanecem. |
| M2-04–06 | Implementados | Round-trips, estado de DataLoader/RNG, convenções de subgradiente e testes correspondentes. |
| M3-01 | Harness implementado | `tools/bench_pyperf.py` e workflow manual; pyperf real não instalado localmente. |
| M3-02 | Baseline exploratório | Há perfil smoke, não um baseline científico para comparar máquinas. |
| M3-03 | Adiado por critério técnico | Nenhum kernel alterado sem resultado pyperf reproduzível antes/depois. |
| M3-04 | Parcial | Medições smoke para operações de alto custo; alocação nativa NumPy/BLAS não é inteiramente visível em `tracemalloc`. |
| M4-01–05 | Condicional, não implementado | Backend múltiplo, GPU/CuPy, higher-order autodiff, ONNX e JIT/IR exigem requisito/infraestrutura/ADR próprios. |
| M5-01–07 | Implementados em 5.1.0 | Adafactor; validação cruzada; MixUp/CutMix; blocos e modelos visão; retomada; adaptadores opcionais; documentação, exemplos, API reference e CI de integração. |

### 19.5 Critério de conclusão

A versão 5.1.0 adiciona implementações nativas e exemplos de uso; não converte dependências opcionais em runtime obrigatório e não copia repositórios inteiros. `GymnasiumAdapter` e `HuggingFaceTokenizer` fazem integração real por adaptadores, mas a execução com dependências upstream só será considerada validada depois que o job `optional-integrations` passar num runner com acesso aos pacotes. Os itens M4 continuam condicionais conforme o próprio plano; não são marcados como feitos.
