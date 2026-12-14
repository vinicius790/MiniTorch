# Estrutura e organização do MiniTorch

Este documento define a organização canônica da árvore do MiniTorch 10.0.1.
A regra geral é manter o pacote instalável pequeno e independente, separar
código de teste e ferramentas de desenvolvimento, preservar os registros
históricos sem reescrevê-los e manter datasets grandes fora das distribuições
Python.

## Mapa da árvore

| Caminho | Responsabilidade | Política de conteúdo |
|---|---|---|
| `.github/` | Workflows, templates e automações do GitHub. | Arquivos de configuração e automação; sem artefatos de execução. |
| `src/minitorch/` | Implementação do framework e API instalável. | Código de runtime, stubs de tipagem e recursos necessários ao pacote. |
| `tests/` | Testes automatizados organizados pela matriz em `tools/test_matrix.py`. | Manter `test_*.py` diretamente nesta pasta; a matriz atribui cada módulo pelo nome do arquivo. |
| `tests/support/` | Helpers usados exclusivamente pelos testes. | Não importar esses helpers pelo pacote de runtime. |
| `tests/fixtures/` | Dados determinísticos usados pelos testes. | Fixtures pequenas, necessárias à validação e sem dados privados. |
| `docs/` | Documentação ativa, guias, referência e registros históricos. | Markdown, JSON e arquivos textuais de documentação. |
| `docs/adr/` | Registros de decisões arquiteturais. | Novas decisões recebem identificador sequencial e contexto/alternativas/consequências. |
| `docs/guias/` | Guias didáticos numerados. | Conteúdo voltado a ensinar funcionalidades existentes e verificadas. |
| `docs/referencia/` | Referência de API gerada a partir das docstrings. | Regenerar com `python tools/gen_api_ref.py`; não editar manualmente sem atualizar o gerador/fonte. |
| `docs/planos/` | Planos técnicos não classificados como snapshots históricos. | Preservar escopo, critérios de aceite e status de cada item. |
| `docs/historico/` | Registros de versões anteriores e proveniência. | Preservar conteúdo; não reescrever números, hashes ou caminhos que descrevem a árvore histórica de origem. |
| `examples/` | Exemplos pequenos, autocontidos e executáveis. | Cada script deve ter execução isolada e timeout adequado no runner. |
| `projects/` | Projetos de referência ponta a ponta. | Cada projeto possui README, script executável, seed e descrição dos artefatos gerados. |
| `tools/` | Automação de teste, build, documentação, benchmark e empacotamento. | Ferramentas de desenvolvimento; não fazem parte da API pública. |
| `benchmarks/` | Harnesses e protocolos de medição. | Diferenciar smoke, perfilamento e benchmark rigoroso. Não declarar resultados sem metadados de ambiente. |
| `benchmark_data/` | Documentação e datasets sintéticos opcionais. | `generated/` é um conjunto de dados de benchmark, não código-fonte nem dependência de runtime. |
| `dist/` | Wheel, sdist e checksums da entrega. | Artefatos gerados; reconstruir a partir da árvore-fonte, nunca editar manualmente. |

## Organização do código de runtime

- `tensor.py` e `autograd.py` formam o núcleo Tensor/gradiente.
- `functional/` reúne operações funcionais diferenciáveis.
- `nn/` reúne módulos, camadas, arquiteturas e extensões (`vision`, `attention_vision`,
  `llm`, `lora`, `peft`, `ssm_moe`, `ssm`, `tabular`, `geometric`, `graph`, `prune`, `utils`).
- `optim/` contém otimizadores clássicos, `modern` (`Muon`, `SophiaG`, `SignSGD`),
  `lr_scheduler` e `swa_utils`.
- `rl/` isola ambientes, agentes (`REINFORCE`, `DQN`, `A2C`, `PPO`) e adaptadores de RL.
- Os demais módulos de `minitorch/` implementam dados, treinamento, serialização, métricas,
  avaliação (`evaluation`), modelos generativos (`flows`, `diffusion`, `flow_matching`),
  texto, quantização, explicabilidade, alinhamento (`alignment`), destilação (`distillation`),
  incerteza (`uncertainty`), álgebra linear (`linalg`), física (`pinn`), séries temporais
  (`timeseries`), otimização bayesiana (`bayes_opt`), diagnóstico (`diagnostics`) e experimentos.
- `utils/` contém utilitários internos reutilizáveis, como checkpoint helpers.

Não mova módulos públicos entre pacotes sem atualizar os imports, a referência
API gerada, os testes de compatibilidade, a documentação e a superfície de API.

## Registros históricos e manifestos

A pasta `docs/historico/` possui três áreas:

- `planos/`: plano mestre recebido com a linha histórica do projeto.
- `relatorios/`: baseline, relatórios de implementação/testes e nota de entrega.
- `manifests/`: inventário e manifestos de hashes/releases anteriores.

Os JSONs e checksums nessa pasta descrevem snapshots antigos. Seus campos `path`
continuam apontando para a estrutura da versão de origem e **não devem ser
alterados para refletir a reorganização atual**. Mover esses documentos para a
pasta histórica organiza o repositório atual sem adulterar a proveniência.

## Regras para adicionar ou mover arquivos

1. Código importável de runtime pertence a `src/minitorch/`; não crie módulos
   soltos na raiz.
2. Testes novos devem ser `tests/test_*.py` e precisam ser atribuídos exatamente
   a um grupo em `tools/test_matrix.py`.
3. Helpers de testes ficam em `tests/support/`; fixtures ficam em
   `tests/fixtures/`.
4. Exemplos curtos ficam em `examples/`. Um fluxo completo e configurável fica
   em um subdiretório próprio de `projects/`.
5. Documentação ativa entra no local temático correspondente de `docs/`. Não
   misture relatórios de releases antigas com a documentação da versão atual.
6. Dados grandes e sintéticos ficam em `benchmark_data/generated/`, são
   verificados pelo manifesto e permanecem fora do Git, wheel e sdist.
7. Resultados gerados ficam em `dist/`, `runs/`, `experiments/` ou `outputs/`,
   conforme o tipo. Não os coloque junto do código de runtime.
8. Não inclua `*.egg-info`, caches, bytecode, ambientes virtuais, `.coverage`,
   `build/` ou `__pycache__/` na entrega.
9. Mantenha na raiz somente arquivos reconhecidos por ferramentas/ecossistema
   (`pyproject.toml`, `MANIFEST.in`, `README.md`, licença e políticas) e os
   atalhos de compatibilidade documentados, como `train_mnist.py`.
10. Ao mover um arquivo, atualize links Markdown, `MANIFEST.in`, checks do
    empacotamento, índice de documentação e qualquer caminho consumido por CI.

## Verificações recomendadas após reorganização

Na raiz do repositório, com o extra `dev` instalado:

```bash
python tools/gen_api_ref.py --check
python tools/test_matrix.py --group training-data-optim --no-coverage
python tools/test_matrix.py --group integration-docs --no-coverage
python tools/benchmark_corpus.py verify
python -m build --sdist --wheel --outdir dist
python tools/check_dist.py
```

Para verificar a matriz inteira e os exemplos, use `python tools/test_matrix.py
--no-coverage`. Para cobertura acumulada branch-aware, use `python tools/test_matrix.py
--coverage --fail-under 95`.
