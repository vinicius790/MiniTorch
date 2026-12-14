# Referências técnicas e mapa do ecossistema

Este catálogo registra projetos e publicações usados como referências de desenho.
**Referenciar não significa copiar código nem declarar compatibilidade.** O MiniTorch
mantém o runtime básico NumPy-first. Código de terceiros só deve ser incorporado
quando a licença, proveniência, dependências, segurança e benefício forem avaliados.

## Verificação do ecossistema — 2026-12-01

A consulta de upstream foi atualizada em 1º de dezembro de 2026. Os repositórios abaixo
foram conferidos em suas páginas oficiais; a decisão de integração considera o escopo
real do MiniTorch, não popularidade ou número de estrelas.

| Projeto verificado | Situação/versão observada | Decisão prática nesta revisão |
|---|---|---|
| [NumPy](https://github.com/numpy/numpy) | NumPy 2.5.5, publicado em 15/11/2026; Python 3.12–3.15 | Manter como única dependência runtime. Não forçar NumPy 2.5.5 no Python 3.11: a CI deve selecionar a última versão compatível para cada interpretador. |
| [Hypothesis](https://github.com/HypothesisWorks/hypothesis) | 6.170.17, publicado em 20/11/2026 | Manter em `dev`; gerar propriedades para operações tensoriais e gradientes. O teste opcional continua sem execução local quando o extra não está instalado. |
| [Ruff](https://github.com/astral-sh/ruff) | 0.17.6, publicado em 19/11/2026 | Manter fixado no extra de desenvolvimento e executar lint/format na CI. |
| [pyperf](https://github.com/psf/pyperf) | 2.11.0, publicado em 08/11/2026 | Manter como ferramenta de benchmark reproduzível, sem promovê-la a dependência runtime. |
| [mypy](https://github.com/python/mypy) | 2.4.1, publicado em 28/10/2026 | Pin atualizado no extra `dev` e no job `typing` de 2.4.0 para 2.4.1. O projeto ainda precisa executar o gate local/CI para quantificar o estado da tipagem. |
| [pip-audit](https://github.com/pypa/pip-audit) | 2.10.1, publicado em 10/06/2026 | Manter como auditoria de dependências em CI; a avaliação de advisories depende de acesso atualizado ao serviço de vulnerabilidades. |
| [Gymnasium](https://github.com/Farama-Foundation/Gymnasium) | Repositório upstream ativo; API de ambientes single-agent | Manter `GymnasiumAdapter` no extra opcional. Não importar Gymnasium no núcleo nem declarar integração real aprovada sem executar o teste com o pacote instalado. |
| [Hugging Face Tokenizers](https://github.com/huggingface/tokenizers) | Repositório upstream ativo; série estável 0.23.x | Manter `HuggingFaceTokenizer` opcional e o limite `<1`; validar round-trip real com a dependência instalada. |
| [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) e [CleanRL](https://github.com/vwxyzjn/cleanrl) | Implementações de RL baseadas em PyTorch | Usar apenas como comparação de algoritmos, avaliação e experimentos. Não adicionar PyTorch ao runtime NumPy-first. |
| [ONNX](https://github.com/onnx/onnx) | Projeto upstream ativo de interoperabilidade | Continuar condicionado a um contrato de operadores, casos de uso e round-trip demonstrável; não prometer export genérico nesta versão. |
| [MLflow](https://github.com/mlflow/mlflow) | Plataforma upstream ativa de rastreamento/gestão de ML | Não adicionar ao núcleo: a camada local `minitorch.experiment` atende o escopo offline sem serviço externo ou credenciais. Reavaliar somente mediante requisito concreto. |

**Resultado da pesquisa:** nenhum framework externo foi copiado para dentro do repositório e nenhuma dependência de runtime foi adicionada. As ferramentas/testes opcionais permanecem isolados. A escolha preserva a finalidade educacional e evita introduzir dependências transitivas, licenças e superfícies operacionais sem ganho medido.

## Referências arquiteturais diretas

| Projeto | O que estudar | Decisão para o MiniTorch | Fonte |
|---|---|---|---|
| tinygrad | Tensor/autograd, lowering, runtime e design hackable | Referência para possíveis camadas futuras de execução; não substituir o núcleo NumPy sem projeto próprio | https://github.com/tinygrad/tinygrad |
| micrograd | Grafo define-by-run e retropropagação escalar | Referência pedagógica para explicações e testes conceituais | https://github.com/karpathy/micrograd |
| minitorch coursework | Decomposição didática de tensor, autograd e módulos | Referência curricular, não dependência de runtime | https://github.com/minitorch/minitorch |
| PyTorch | Contratos de módulos, otimizadores, treino e serialização | Compatibilidade conceitual seletiva; MiniTorch não pretende reproduzir toda a API | https://github.com/pytorch/pytorch |
| JAX | Transformações funcionais, PRNG explícito e compilação | Inspiração para RNG explícito e backend experimental; não é dependência | https://github.com/jax-ml/jax |

## Testes, qualidade e supply chain

| Projeto/ferramenta | Aplicação | Decisão |
|---|---|---|
| Hypothesis | Testes de propriedades e geração de casos extremos | Extra `dev`; executar em CI e localmente quando instalado | https://github.com/HypothesisWorks/hypothesis |
| Ruff | Lint e formatação rápidos | Ferramenta de desenvolvimento fixada em configuração | https://github.com/astral-sh/ruff |
| mypy | Verificação gradual de tipos | Aplicar a módulos com anotação estável, ampliar gradualmente | https://github.com/python/mypy |
| pyperf | Benchmarks replicáveis, metadados e comparação | Harness opcional; não comparar smoke test com resultado oficial | https://github.com/psf/pyperf |
| pip-audit | Vulnerabilidades conhecidas nas dependências Python | Gate de CI; o resultado depende do índice de advisories no momento da execução | https://github.com/pypa/pip-audit |
| OSV-Scanner | Auditoria multi-ecossistema baseada em OSV | Referência adicional de supply chain; não é runtime | https://github.com/google/osv-scanner |

## Modelagem, dados e aplicações especializadas

| Projeto | Área de referência | Uso recomendado |
|---|---|---|
| scikit-learn | Cross-validation, estratificação, pipelines e leakage | Comparar contratos e validar divisores locais; não copiar dependência para o núcleo | https://github.com/scikit-learn/scikit-learn |
| Hugging Face Tokenizers | BPE, tokenização rápida e vocabulários interoperáveis | Adaptador opcional, mantendo tokenizadores didáticos nativos | https://github.com/huggingface/tokenizers |
| tiktoken | BPE por bytes | Referência para tokenização byte-level; não presumir que IDs são interoperáveis entre vocabulários | https://github.com/openai/tiktoken |
| SentencePiece | Subword tokenization sem depender de pré-tokenizador em espaço | Integração opcional futura para modelos compatíveis | https://github.com/google/sentencepiece |
| Stable-Baselines3 | Algoritmos RL e protocolos de avaliação | Referência de algoritmos e benchmarks; depende de PyTorch e não é embutido | https://github.com/DLR-RM/stable-baselines3 |
| CleanRL | Implementações RL autocontidas e reprodutíveis | Referência de clareza algorítmica e scripts de benchmark | https://github.com/vwxyzjn/cleanrl |
| PyTorch Geometric | GNNs, batching e datasets de grafos | Referência técnica; MiniTorch mantém implementação própria sem dependência | https://github.com/pyg-team/pytorch_geometric |
| MobileNetV2 | Blocos depthwise/inverted residual para visão eficiente | Referência de arquitetura para `DepthwiseSeparableConv2d`, `InvertedResidual` e `models.MobileNetV2`; implementação nativa, sem pesos pré-treinados | https://arxiv.org/abs/1801.04381 |
| Hugging Face Diffusers | Arquiteturas e pipelines de difusão | Referência de modelos, scheduler e avaliação; não é importado no núcleo | https://github.com/huggingface/diffusers |
| Hugging Face PEFT | LoRA e ajuste eficiente de parâmetros | Referência para testes de equivalência merge/unmerge e treinamento seletivo | https://github.com/huggingface/peft |
| ONNX | Intercâmbio de grafo e operadores | Integração só após mapear cobertura dos operadores e sem prometer export genérico | https://github.com/onnx/onnx |
| ONNX Runtime | Execução de modelos exportados | Backend opcional futuro, não dependência de treino NumPy | https://github.com/microsoft/onnxruntime |

## Artigos e fundamentos adicionados ao framework

- Adafactor: https://arxiv.org/abs/1804.04235
- MobileNetV2: https://arxiv.org/abs/1801.04381
- Vision Transformer: https://arxiv.org/abs/2010.11929
- U-Net: https://arxiv.org/abs/1505.04597
- MixUp: https://arxiv.org/abs/1710.09412
- CutMix: https://arxiv.org/abs/1905.04899
- NumPy Generator: https://numpy.org/doc/stable/reference/random/generator.html
- Scikit-learn cross-validation: https://scikit-learn.org/stable/modules/cross_validation.html
- Gymnasium environment API: https://gymnasium.farama.org/api/env/
- Hugging Face Tokenizers: https://huggingface.co/docs/tokenizers/python/latest/

## Política para novas integrações

1. Identificar a necessidade e o contrato público do recurso.
2. Verificar licença na origem, dependências transitivas, manutenção, release e
   advisories; registrar data e versão consultadas.
3. Preferir implementação própria pequena quando a finalidade é didática e a
   licença de terceiros não permitir incorporação simples.
4. Manter integrações de terceiros em extras opcionais e adaptadores isolados.
5. Testar com dependência real instalada e também sem ela; a CI tem um job específico para Gymnasium e Tokenizers.
6. Não importar pesos, datasets ou código gerado sem registrar origem, licença e
   checksum.
7. Nunca transformar uma referência ou README em evidência de performance.
