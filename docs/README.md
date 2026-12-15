# Documentação do MiniTorch

Índice de tudo que está em `docs/`. Para começar, leia o [Tutorial](TUTORIAL.md).

## Aprender

| Documento | Conteúdo |
|---|---|
| [TUTORIAL.md](TUTORIAL.md) | Do tensor com memória ao loop de treino. |
| [guias/](guias/) | 21 guias temáticos, em ordem de leitura (lista abaixo). |

### Guias

1. [Autograd por dentro](guias/01-autograd.md)
2. [Redes, otimização e treino](guias/02-redes-e-treino.md)
3. [Visão computacional](guias/03-visao.md)
4. [Sequências, atenção e texto](guias/04-sequencias-e-texto.md)
5. [Modelos generativos](guias/05-modelos-generativos.md)
6. [Autograd avançado](guias/06-autograd-avancado.md)
7. [Probabilidade, fluxos e difusão](guias/07-probabilidade-fluxos-difusao.md)
8. [LLMs modernos](guias/08-llms-modernos.md)
9. [Otimização e quantização](guias/09-otimizacao-e-quantizacao.md)
10. [Grafos e reforço](guias/10-grafos-e-reforco.md)
11. [Explicabilidade e ferramentas](guias/11-explicabilidade-e-ferramentas.md)
12. [Visão moderna: ViT e U-Net](guias/12-visao-transformers-e-segmentacao.md)
13. [Validação cruzada, MixUp e CutMix](guias/13-validacao-cruzada-e-augmentacao.md)
14. [Retomada determinística e tracking](guias/14-retomada-e-rastreabilidade.md)
15. [Adafactor e eficiência de memória](guias/15-adafactor-e-memoria.md)
16. [Integrações opcionais](guias/16-integracoes-opcionais.md)
17. [Testes de propriedades e gradcheck](guias/17-testes-de-propriedades-e-gradcheck.md)
18. [Benchmarking e profiling](guias/18-benchmarking-e-profiling.md)
19. [Checkpoints completos e reprodutibilidade](guias/19-checkpoints-completos-e-reprodutibilidade.md)
20. [Reprodutibilidade e gestão de experimentos](guias/20-reprodutibilidade-e-gestao-de-experimentos.md)
21. [Projetos de referência e fluxos completos](guias/21-projetos-de-referencia-e-fluxos-completos.md)
22. [Expansões avançadas (v11)](guias/22-novos-modulos-v11.md)
23. [Interoperabilidade com Pandas e PyTorch](guias/23-interoperabilidade-pandas-e-pytorch.md)
24. [Tríade NumPy, Pandas e PyTorch em todos os domínios](guias/24-triade-numpy-pandas-pytorch-todos-dominios.md)

## Consultar

| Documento | Conteúdo |
|---|---|
| [Corpus sintético de benchmark](../benchmark_data/README.md) | Regressão, séries temporais e imagens sintéticas; hashes e uso memory-mapped. |
| [Benchmarks](benchmarks/README.md) | Protocolos de smoke, pyperf e perfilamento do DataLoader. |
| [API.md](API.md) | Visão geral da API: opções e convenções por módulo. |
| [VALIDACAO_5_1_0.md](VALIDACAO_5_1_0.md) | Matriz executada localmente, limitações e comandos de reprodução. |
| [referencia/](referencia/README.md) | Referência gerada (`tools/gen_api_ref.py`): cada nome público, com assinatura. |
| [ESTABILIDADE.md](ESTABILIDADE.md) | O que é API pública, SemVer e política de obsolescência. |
| [MODEL_CARD.md](../MODEL_CARD.md) | Finalidade, não-finalidades, riscos e limites de uso. |
| [RELEASE_5_2_0.md](RELEASE_5_2_0.md) | Escopo e evidências da release 5.2.0. |
| [RASTREABILIDADE_5_2_0.md](RASTREABILIDADE_5_2_0.md) | Requisitos M6 ligados a módulos, testes e evidências da release. |
| [COVERAGE_BRANCH_5_2_0_2026-11-26.md](COVERAGE_BRANCH_5_2_0_2026-11-26.md) | Cobertura local por linhas/branches e limitações da ferramenta instalada. |
| [MIGRACAO_5_2.md](MIGRACAO_5_2.md) | Mudanças aditivas e migração 5.1→5.2. |
| PLANO_MESTRE_5.2.0_ADENDO.md *(documento não incluído nesta versão do repositório)* | Plano aditivo de engenharia da 5.2.0. |

## Entender o projeto

| Documento | Conteúdo |
|---|---|
| [ARQUITETURA.md](ARQUITETURA.md) | Fita, motor do backward, `Module` e otimizadores. |
| [TECNOLOGIAS.md](TECNOLOGIAS.md) | Stack, escolhas de projeto e limites. |
| [SPEC.md](SPEC.md) | Tabela de 200 valores no formato FNV-1a 64; derivação e correspondência com a fixture ainda não verificadas pelos testes. |
| [planos/](planos/) | Planos técnicos mantidos no fluxo de desenvolvimento (inclui [0.4](planos/PLANO_0.4.md)). |
| [historico/](historico/README.md) | Snapshot de versões anteriores, relatórios de baseline e manifestos preservados como registros históricos. |
| [PROJECT_STRUCTURE.md](PROJECT_STRUCTURE.md) | Convenções de organização, localização de arquivos e regras para manter a árvore consistente. |
| [ADR-0027](adr/0027-organizacao-da-arvore.md) | Decisão de organização da árvore atual sem alteração da API/runtime. |
| [Plano mestre histórico](historico/planos/PLANO_MESTRE_DESENVOLVIMENTO_EVOLUCAO.md) | Diagnóstico e roadmap da revisão inicial. |
| Plano mestre expandido 5.1.0 *(documento não incluído nesta versão do repositório)* | Especificações operacionais, critérios de aceitação, runbooks M0–M5, matriz de rastreabilidade, segurança, benchmark e release. |
| Adendo de desenvolvimento 5.2.0 *(documento não incluído nesta versão do repositório)* | Entregas M6, decisões, critérios de aceitação e pendências externas da 5.2.0. |
| [Rastreabilidade da aplicação](RASTREABILIDADE_PLANO_5_1_0.md) | Relação entre requisitos, código, testes, documentação, evidências e pendências. |
| [Decisões arquiteturais (ADR)](adr/README.md) | Decisões aprovadas e gatilhos para decisões futuras. |
| [Operação de release](RELEASE_E_PROVENIENCIA.md) | Procedimento de congelamento, build, instalação isolada, manifesto, hashes e rollback. |
| [MiniTorch 10.0.1](RELEASE_10_0_1.md) | Correções, empacotamento, evidências locais e pendências de validação externa. |
| [Pacote de engenharia e corpus grande](ENTREGA_ENGENHARIA_CORPUS_2026-12-01.md) | Conteúdo, uso, integridade e validações do ZIP de engenharia de 100 MB+. |
| [Estado da implementação](historico/relatorios/RELATORIO_IMPLEMENTACAO_ROADMAP.md) | O que já foi aplicado, validações e tarefas ainda pendentes. |
| [Relatório de baseline](historico/relatorios/RELATORIO_BASELINE_MINITORCH.md) | Proveniência da cópia, inventário, estado Git e validações realizadas. |

Fora desta pasta: [projetos completos](../projects/README.md), [model card](../MODEL_CARD.md), [CHANGELOG](../CHANGELOG.md), [CONTRIBUTING](../CONTRIBUTING.md), [SECURITY](../SECURITY.md)
e [exemplos executáveis](../examples/README.md).

## Versão 5.2.0

- [Migração 5.2.0](MIGRACAO_5_2.md), [migração 5.1.0](MIGRACAO_5_1.md) e [migração 5.0.0](MIGRACAO_5.md)
- [Release 5.2.0](RELEASE_5_2_0.md) · [Projetos completos](../projects/README.md)
- [Convenções de subgradientes](SUBGRADIENTS.md)
- [Benchmarks e baseline](benchmarks/)
- [Contratos e limitações de validação](VALIDACAO_5_1_0.md)

- [Referências técnicas e mapa do ecossistema](REFERENCIAS_E_ECOSSISTEMA.md)
