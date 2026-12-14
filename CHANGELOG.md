# Changelog

## [10.0.1] — 2026-12-01

Release de correção, compatível com a API 10.0.0.

### Corrigido

- `nn.utils.clip_grad_norm_`: iteradores de parâmetros agora são materializados uma única vez; a norma usa escala estável para reduzir overflow intermediário; `norm_type`, limites e o sinalizador de não finitos são validados. Gradientes não finitos são preservados quando `error_if_nonfinite=False`, sem multiplicação destrutiva por zero.
- `nn.utils.clip_grad_value_`: limites NaN/infinito e tipos inválidos são rejeitados explicitamente.
- `nn.utils.summary`: os modos `training` individuais de cada submódulo são restaurados exatamente após o forward de inspeção, inclusive quando a árvore mistura módulos em treino e avaliação.

### Corpus de benchmark e ferramentas

- Adicionado `tools/benchmark_corpus.py`: geração em chunks, arquivos `.npy`
  memory-mapped, substreams independentes por dataset/split com
  `SeedSequence`, manifesto versionado e validação de shape, dtype, tamanho e SHA-256.
- Incluído corpus sintético opcional para regressão tabular, previsão temporal
  multivariada e classificação visual de dez classes; os dados são explicitamente
  identificados como sintéticos e não como evidência de qualidade preditiva.
- Adicionado `benchmarks/profile_corpus.py` para medir o caminho de leitura do
  corpus pelo `DataLoader`, com metadados de ambiente em JSON.
- Os dados binários grandes ficam fora do Git e das distribuições wheel/sdist;
  o ZIP de entrega os inclui como pacote complementar separado.

### Empacotamento e integração contínua

- O workflow de build passou a obter a versão diretamente de `pyproject.toml`, eliminando a referência obsoleta a 5.2.0.
- O comando `python tools/dev.py build` agora produz wheel e sdist pelo frontend padrão `python -m build` e executa uma verificação estrutural dos artefatos.
- Adicionado `tools/check_dist.py` para validar metadados, versão, arquivos essenciais, entry points e caminhos seguros nos arquivos wheel/sdist.
- O manifesto de distribuição preserva também os relatórios e checksums históricos da linha 5.x.
- O metadata de licença adota a expressão SPDX `MIT`, com Setuptools mínimo `77.0.3`, compatível com PEP 639.
- O pin de Mypy foi atualizado de `2.4.0` para `2.4.1`, versão mais recente verificada nesta revisão.
- O executor de exemplos usa timeout padrão de 120 segundos por script para acomodar demonstrações numéricas mais pesadas sem remover o limite de segurança.

### Organização da árvore do projeto

- Planos, relatórios, inventários e checksums de versões anteriores foram agrupados em `docs/historico/`, sem alterar o conteúdo dos manifestos nem seus hashes históricos.
- A fixture binária foi movida para `tests/fixtures/` e o helper FNV foi movido para `tests/support/`; não pertencem ao runtime.
- A raiz do README agora apresenta a estrutura efetiva, com índice próprio e regras de manutenção em `docs/PROJECT_STRUCTURE.md`.
- O verificador de release e o `MANIFEST.in` foram atualizados para manter testes/fixtures no sdist e excluí-los do wheel.
- Foi acrescentado `tests/test_project_structure.py`, cobrindo links locais, caminhos canônicos, resíduos de build e preservação do checksum histórico.
- A pasta `src/minitorch.egg-info` gerada durante builds foi removida da árvore de entrega.

### Validação desta cópia

Os resultados locais, incluindo limitações do ambiente, estão em `docs/RELEASE_10_0_1.md`. A execução integral da matriz e os extras opcionais devem ser confirmados em CI antes de uma publicação externa.

---

## [10.0.0] — 2026-11-27

Versão 10.0.0: fusão da linha 5.2.0 com a linha de correções 1.2.0. A numeração salta de 5.2.0 para 10.0.0 por decisão do autor do projeto. A fusão não remove nem renomeia nenhum nome público da 5.2.0, o que vale como registro de compatibilidade. A seção abaixo descreve o que a fusão acrescentou.


Nada da linha 5.2.0 foi removido; as diferenças estão listadas abaixo.

### Adicionado

- `tests/test_gradcheck_sweep.py`: varredura de gradiente com 68 métodos de `Tensor`, com sementes determinísticas.
- `tests/test_cobertura_definitiva.py` e `tests/test_cobertura_final.py`: caminhos de validação, representação e leitura que não tinham teste (sem rede).
- `tests/test_documentacao_contagens.py`: as contagens citadas na documentação devem bater com `minitorch info`.
- `tests/test_dev_package.py`: o empacotamento não inclui ambientes virtuais de qualquer nome.
- `docs/adr/0010` a `0025`: decisões das linhas 1.x no mesmo formato de ADR. Os ADRs 0019, 0021, 0022 e 0025 estão marcados como substituídos pelos ADRs equivalentes da linha 5.x.

### Corrigido

- `plot.scatter_chart`: `class_names` que não cobre os rótulos (ou rótulo negativo) levanta `ValueError` claro, em vez de `IndexError` ou nome trocado.

- `viz.to_dot`: nomes de tensor com aspas ou barras invertidas são escapados; antes geravam DOT inválido.
- `batch_augment`: removido código morto (`probe`) em `load_state_dict`.

- `functional.scaled_dot_product_attention`: linha totalmente mascarada levanta `ValueError` (antes NaN), na mesma regra de `MultiheadAttention` e `GroupedQueryAttention`.

- `nn.lora`: `merge()`/`unmerge()` e os adaptadores `lora_A`/`lora_B` mantêm o dtype do modelo; antes um modelo float32 virava float64 ao mesclar.

- `optim.RMSprop(centered=True)`: com gradiente constante, `v − ḡ²` podia sair ligeiramente negativo e a raiz gerava `NaN`; agora é truncado em zero.

- `model_selection.TimeSeriesSplit`: com poucas amostras gerava janelas de teste vazias sem erro; agora falha com `ValueError` pedindo `test_size`.

- `text.BPETokenizer`: construtor recusa vocabulário com tokens repetidos (ex.: `from_dict` com merges inconsistentes).

- `functional._utils._pair` (kernel_size, stride, padding, dilation): valor fracionário como `(2.7, 3)` é recusado em vez de truncado para `2`.

- `cross_entropy` / `nn.CrossEntropyLoss`: novos parâmetros `weight` (pesos por classe) e `ignore_index` (padrão -100). A documentação já os descrevia sem que existissem.
- `nn.ModuleDict`: apagar chave ausente levanta `KeyError`, como um dicionário (antes levantava `AttributeError`).
- `metrics.top_k_accuracy`: `k < 1` é recusado com `ValueError` (antes retornava 0.0 em silêncio).
- `functional.interpolate` com `scale_factor` não inteiro: usa `1/scale_factor` como razão, como no PyTorch (com `size` ou `scale_factor` inteiro o resultado não muda).
- `nn.GINConv`: valida `edge_index` como as demais camadas de grafo; índice inexistente gera mensagem clara em vez de erro interno do NumPy.
- `nn.GroupedQueryAttention`: sequência totalmente mascarada por `key_padding_mask` produzia `NaN` silencioso. Agora falha com `ValueError` que indica amostra e consulta, igual ao `MultiheadAttention`.

- `models.GPT` e `models.TransformerLM` (forward e generate): índices de tokens fracionários (ex.: `2.7`) eram truncados em silêncio para `2`. Agora são recusados com `ValueError`; inteiros e floats integrais (`2.0`) funcionam como antes.
- `models.MobileNetV2`: arredondamento de canais segue a regra do torchvision (soma 8 quando o arredondamento cai abaixo de 90%); o último canal só cresce com `width_mult > 1`. Com `width_mult < 1` a cabeça passa de `int(1280·w)` para 1280, como no torchvision.
- `nn.AdaptiveMaxPool2d` deixa de herdar de `nn.AdaptiveAvgPool2d`: as duas passam a ter uma base comum. `isinstance` não confunde mais as duas camadas; o comportamento não muda.

- `nn.MultiheadAttention`: uma consulta sem nenhuma chave permitida (ex.: sequência inteira de padding) produzia `NaN` silencioso na saída. Agora falha com `ValueError` que indica amostra e consulta. Máscaras parciais e causais não mudam.
- `data.DataLoader`: rótulos e índices inteiros mantêm `int64` (antes viravam `float64` sem aviso), no caminho vetorizado e no `default_collate`.
- `functional.loss` / `nn.CrossEntropyLoss`: o docstring afirmava pesos por classe e `ignore_index`, que não existem. Corrigido; a referência da API foi regenerada.

- `Trainer`: a acumulação de gradiente assumia perda média. Com `MSELoss(reduction="sum")` o passo ficava proporcional ao tamanho do lote, sem aviso. Novo parâmetro `loss_reduction="mean"|"sum"` (padrão `mean`, comportamento inalterado). Com `"sum"` declarado, o resultado bate com o da perda média.
- `training.py`: imports em ordem alfabética (regra I do ruff) e linhas longas quebradas (formato).

- `pyproject.toml`: a licença passa a usar `license = {text = "MIT"}`, compatível com o piso declarado `setuptools>=68`. A forma anterior (PEP 639 com `license-files`) exigia `setuptools>=77`, e builds com 68 a 76 falhavam. O conteúdo da licença não mudou.

- `tools/dev.py package`: ambientes virtuais são reconhecidos pelo arquivo `pyvenv.cfg`, em qualquer nome.
- Nove arquivos de planejamento e relatório que estavam removidos da árvore de trabalho foram restaurados do histórico.
- Dois links para documentos nunca commitados foram removidos e substituídos por nota explícita.
- Dois caminhos inalcançáveis ganharam `# pragma: no cover` com a justificativa no código: `checkpoint_sequential` (chunk vazio) e `export.load_exported` (spec nulo).
- `MANIFEST.in` listava quatro arquivos de planejamento que nunca foram commitados (`PLANO_MESTRE_ORIGINAL_5.1.0.md`, `AUDITORIA_APLICACAO_PLANO_MINITORCH_5.1.0_COMPLETA.md`, `PLANO_MESTRE_MINITORCH_5.1.0_EXPANDIDO.md` e `PLANO_MESTRE_MINITORCH_5.2.0_ADENDO.md`). Essas linhas foram removidas, porque quebram o build do sdist.
- `tests/test_release_metadata.py`: a checagem de existência desses planos saiu. No lugar, um teste verifica que nenhum link interno da documentação está quebrado.
- `tests/test_doctor_cli.py` lê a versão de `minitorch.__version__` em vez de fixar `5.2.0`.

### Mantido

- CI, pre-commit, pyproject, `SECURITY.md`, `CONTRIBUTING.md`, `tools/` e a política de Python 3.11 da linha 5.2.0.

## [5.2.0] — 2026-11-26

Release aditiva sobre a 5.1.0, com foco em confiabilidade de treino, reprodutibilidade e fluxos de uso completos.

### Adicionado

- `minitorch.reproducibility`: semeadura coordenada, captura/restauração de estados RNG e relatório de ambiente.
- `minitorch.experiment.ExperimentRun`: diretórios offline de execução, configuração, ambiente, status e manifesto SHA-256 de artefatos.
- CLI `python -m minitorch doctor` para diagnosticar Python, NumPy e extras de desenvolvimento/opcionais.
- Cinco projetos de referência completos em `projects/`: classificação tabular, classificação de imagens com CNN, previsão temporal com LSTM, GPT de caracteres e Q-learning.
- Guias 20 e 21 para reprodutibilidade/gestão de experimentos e projetos de referência.

### Corrigido e reforçado

- Checkpoints de treinamento capturam e restauram também os RNGs globais de Python e NumPy legado; o leitor mantém compatibilidade com checkpoints 5.1.x sem o campo novo.
- Restauração de `state_dict` dos otimizadores valida os parâmetros e os estados antes do commit, evitando estado parcial diante de arquivo incompatível.
- `Adafactor` codifica campos `None` em forma compatível com NPZ seguro sem pickle.
- SGD e LBFGS validam mais rigorosamente hiperparâmetros; a busca Armijo do LBFGS restaura os parâmetros originais quando nenhum passo é aceito.
- `Trainer`, `EarlyStopping`, `ProgressPrinter` e `SVGReport` rejeitam contagens não inteiras, booleanos usados como inteiros e limites não finitos.
- Classificação tabular de referência realiza split estratificado e calcula normalização apenas sobre o conjunto de treino.

### Compatibilidade e limites

- Nenhuma API da linha 5.1.x foi removida ou renomeada.
- NumPy continua sendo a única dependência obrigatória de runtime.
- O pacote passa a ser classificado como Beta (não Production/Stable), refletindo seu escopo educacional/experimental e a ausência de validação remota completa de todos os gates.
- GPU/CuPy, JIT/IR, ONNX, treino distribuído e higher-order autodiff completo permanecem fora do escopo da release.

## [5.1.0] — 2026-11-24

Release aditiva sobre a linha 5.0.0. Nenhuma API anterior foi removida ou renomeada.

### Adicionado

- `optim.Adafactor`: segundo momento fatorado para matrizes, atualização com clipping RMS,
  escala relativa opcional, momentum beta1 opcional e weight decay desacoplado.
- `minitorch.model_selection`: `KFold`, `StratifiedKFold`, `GroupKFold` e `TimeSeriesSplit`,
  incluindo `gap` e limite de tamanho de treino em séries temporais.
- `minitorch.batch_augment`: `BatchMixup`, `BatchCutMix` e `mixed_loss`; geradores aleatórios
  podem ser salvos/restaurados.
- `nn.PatchEmbedding`, `nn.StochasticDepth`, `nn.DepthwiseSeparableConv2d`, `nn.InvertedResidual`, `models.VisionTransformer`, `models.UNet` e `models.MobileNetV2`.
- Checkpoint de retomada do Trainer com estado de modelo, otimizador, scheduler opcional,
  época/global step, loader, RNG global e geradores associados a módulos; NPZ/JSON sem pickle.
- `JSONLLogger` append-only com metadados de execução, métricas por época e estado final.
- Cinco guias técnicos adicionais, sete exemplos executáveis e catálogo de referências.
- Adaptadores opcionais para tokenizer JSON do Hugging Face e API moderna Gymnasium; extras isolados e job CI dedicado.
- Guia 16 e dois exemplos adicionais de integração opcional.

### Testes e qualidade

- Testes novos para os divisores, augmentations, Adafactor, visão e retomada transacional.
- A suíte de exemplos descobre automaticamente os novos scripts.
- A referência da API inclui os módulos públicos adicionados.

### Compatibilidade

- A versão mínima de Python e a dependência de runtime NumPy permanecem as mesmas da 5.0.0.
- Os recursos novos não adicionam dependências obrigatórias de runtime.
- GPU/CUDA, ONNX Runtime, JIT e tracking remoto continuam integrações futuras/condicionais;
  não são anunciados como implementados nesta release.

### Revisão operacional e documental — 2026-11-26

- Índice principal e interno ampliados e sincronizados para 19 guias; adicionados os guias de testes de propriedades/gradcheck, benchmarking/profiling e checkpoints/reprodutibilidade.
- `tools/test_matrix.py` mantém IDs estáveis ao selecionar um chunk de exemplos e rejeita seletores ou tamanhos de chunk inválidos; `tests/test_matrix_tool.py` cobre esses contratos.
- `tools/run_examples.py` executa cada uma das 38 demonstrações em um subprocesso independente, com console CP1252 estrito, timeout por script e suporte de cobertura acumulada; `tests/test_examples_runner.py` protege a seleção de chunks.
- O workflow de build passou a instalar e verificar separadamente wheel e sdist em ambientes isolados.
- Adicionado relatório de validação reproduzível, relatório de cobertura branch-aware e baseline smoke com sete cenários, explicitamente exploratório.
- Wheel e sdist 5.1.0 reconstruídos pelo backend setuptools disponível e instalados em alvos isolados; versão e `py.typed` confirmados.
- Revisão local registrou 710 aprovações pytest e 3 skips opcionais; além disso, os 38 scripts executáveis e dois testes auxiliares passaram. Cobertura branch-aware observada: 96% com coverage 7.13.3. Repetir com as versões completas do extra `dev` e em CI remota continua pendente.
- Ruff, mypy, pip-audit, Hypothesis, pyperf e integrações reais Tokenizers/Gymnasium continuam dependentes de pacotes e runners não disponíveis na sessão; não são declarados aprovados.


## [5.0.0] — 2026-11-24

A versão 5.0.0 atualiza a linha de suporte e acrescenta retomada de dados, gates de qualidade e ferramentas reproduzíveis. As APIs públicas de Tensor/autograd/nn/optim existentes foram preservadas; Python 3.10 deixa de ser suportado.

### Adicionado

- `Sampler`, samplers integrados e `BatchSampler` agora expõem `state_dict()`/`load_state_dict()`; `DataLoader` expõe `state_dict()`, `load_state_dict()`, `save_state()` e `load_state()` para retomar entre épocas.
- Estado do DataLoader salvo em NPZ + JSON, com `allow_pickle=False`, escrita atômica, fingerprint de datasets integrados e restauração de RNGs públicos dos transforms compatíveis.
- Matriz determinística de testes em shards (`tools/test_matrix.py`), com acumulação de cobertura de branches e gate global de 95%.
- Testes property-based opcionais com Hypothesis para broadcasting, reduções e gradientes; testes explícitos das convenções de subgradiente.
- Harness de benchmarks `pyperf` (`tools/bench_pyperf.py`) para matmul, convolução, pooling, atenção, softmax, cross-entropy e um passo de treino MLP; baseline smoke local incluído e identificado como exploratório.
- CI ampliada para Python 3.11–3.15, NumPy mínimo/atual, lint/format, cobertura, pip-audit, mypy, build/instalação isolada e referência da API. Actions de checkout/setup-python/upload-artifact fixadas por SHA completo; Dependabot semanal.
- Guia de migração e documentação de retomada, subgradientes, testes e benchmarks.

### Corrigido

- Acumulação de gradientes do `Trainer`: microbatches são ponderados pelo número de amostras, preservando equivalência com o lote concatenado mesmo quando o último microbatch é incompleto.
- Validação de estado de sampler/DataLoader para rejeitar configuração incompatível antes de retomar.
- Avisos de segurança de `load_exported`: importar o arquivo `.py` executa código no processo atual.

### Alterado

- Python mínimo passa a ser 3.11; Python 3.10 encerrou suporte upstream e não integra a matriz 5.x.
- A versão publicada do pacote, `__version__`, CFF, documentação da API e metadados é `5.0.0`.
- Ruff é fixado em 0.17.6 no desenvolvimento/pre-commit; dependências de ferramentas não entram no runtime.

### Limitações conhecidas

- Os 200 hashes de `docs/SPEC.md` continuam sem gerador/canonicalização documentados; não são tratados como prova de integridade.
- O estado de DataLoader é entre épocas, não checkpoint de minibatch. Datasets customizados têm fingerprint padrão por tipo/tamanho, salvo se adaptarem explicitamente sua identificação.
- Python 3.14/3.15, NumPy 1.24.4/2.5.5, Ruff, mypy, pip-audit e pyperf dependem de execução CI ou instalação externa; o ambiente local não possui todos esses runtimes/ferramentas.
- GPU/CuPy, ONNX, JIT/IR e autodiff de segunda ordem continuam condicionais e não são adicionados como dependências nem anunciados como implementados.

Formato baseado em [Keep a Changelog](https://keepachangelog.com/pt-BR/1.1.0/);
o projeto segue [versionamento semântico](https://semver.org/lang/pt-BR/).

## [1.2.0] — 2026-11-27

Mudança de suporte de Python e melhorias de ferramentas e de testes. Nenhum nome público foi removido ou renomeado.

### Alterado

- **Python mínimo: 3.11** (antes 3.10). O Python 3.10 chegou ao fim do suporte em 1º de outubro de 2026 (versão final 3.10.22, PEP 619). Usuários em 3.10 precisam atualizar. Ver ADR-010.
- `tools/dev.py test` roda `pytest -q`, o mesmo comando da CI. Antes usava `--import-mode=importlib`.
- `tools/dev.py cov` aplica o gate de cobertura de 95%, igual à CI. Antes só mostrava a cobertura.
- `SECURITY.md`: a linha suportada passa a ser 1.2.x. As versões 1.1.x e anteriores deixam de receber correções de segurança.
- CI: a matriz de testes passa a usar Python 3.11, 3.12 e 3.13. O job `oldest-numpy` roda em Python 3.11 com NumPy 1.24.

### Adicionado

- Job `audit` no CI, com `pip-audit==2.6.3`, auditando o ambiente instalado.
- `docs/decisoes/`: registro de decisões de arquitetura (ADR-001 a ADR-016), todas decididas.
- `docs/FERRAMENTAS.md`, `docs/RELEASE.md` e `docs/desempenho.md`.
- `tools/dev.py package` não inclui mais ambientes virtuais, em qualquer nome, detectados pelo `pyvenv.cfg`.
- Testes: varredura de gradiente com 68 métodos (`test_gradcheck_sweep.py`), caminhos antes não cobertos (`test_cobertura_definitiva.py`, `test_cobertura_final.py`), consistência das contagens da documentação (`test_documentacao_contagens.py`) e o empacotamento (`test_dev_package.py`).

### Corrigido

- Dois caminhos inalcançáveis foram marcados com `# pragma: no cover`, com a justificativa no código: o ramo de chunk vazio em `checkpoint_sequential` e a checagem de `spec` em `export.load_exported`.

## [1.1.0] — 2026-11-23

Adições compatíveis e correções. Nenhum nome público foi removido ou renomeado.

### Adicionado

- `mt.einsum` aceita reticências `...` (com broadcasting), traço `ii->` e diagonal `ii->i`,
  com gradiente. Antes levantava `NotImplementedError`.
- `DataLoader(prefetch=k)`: prepara até k lotes numa thread de fundo, na mesma ordem e com os
  mesmos resultados do modo sem prefetch. Não há múltiplos workers, por design: transforms
  aleatórios compartilham geradores com estado.
- `tests/test_correcoes_1_1_0.py`: 29 regressões cobrindo os itens desta versão.
- `tests/test_cobertura_1_1_0.py`: 27 testes de caminhos que ainda não rodavam (validações,
  `reprs`, `calculate_gain`, `orthogonal_` nos dois formatos, `AdaptiveMaxPool2d`, fila cheia
  do `prefetch`, erro de recomputação do `checkpoint`).

### Corrigido

- Índices e rótulos não inteiros eram truncados em silêncio (`0.7` virava `0`) em `t[idx]`,
  em índices de grafos, em `metrics` (acurácia e demais) e em `Categorical.log_prob`. Agora
  são recusados com `IndexError` ou `ValueError`.
- `pow` com expoente diferenciável: o gradiente em relação ao expoente é NaN para base
  negativa (antes era 0 silenciosamente), como no PyTorch. Base 0 com expoente ≥ 0 segue 0.
- `PositionalEncoding` valida o shape da entrada (antes vazava um erro de broadcast do NumPy).

### Alterado (pode afetar código que dependia do comportamento antigo)

- `Tensor.backward(grad)` e `autograd.grad(..., grad_outputs=...)` exigem o shape da saída.
  Antes, um gradiente de shape diferente era broadcastado em silêncio. Escalar continua
  aceito para saída escalar.
- Os casos de "Corrigido" acima trocam resultados silenciosamente errados por exceção ou NaN.
  Quem dependia do valor antigo precisa tratar a exceção ou o NaN.

## [1.0.1] — 2026-11-23

Correções. Nenhuma mudança de API: código que funcionava na 1.0.0 continua funcionando.

### Corrigido

- `F.kl_div`: o gradiente em relação ao **alvo** (`target` com `requires_grad=True`) estava
  errado, porque o termo `t·log t` era calculado como constante. Agora entra no grafo; em
  entradas com `t = 0` o termo vale 0 (convenção do PyTorch), sem NaN.
- Rótulos não inteiros eram **truncados em silêncio** (`0.7` virava `0`) em `cross_entropy`,
  `nll_loss` e nos índices de `basic`. Agora valores não inteiros ou não finitos geram
  `ValueError`.
- Contagens desatualizadas na documentação e no `__init__`: 86 camadas `nn`, 14 otimizadores,
  13 schedulers (valores reais, conferidos por `minitorch info`).

### Adicionado

- `F.cross_entropy` aceita **probabilidades como alvo** (*soft labels*), shape `(N, C)`, com
  label smoothing e gradiente em relação aos logits e ao alvo. Antes só aceitava rótulos
  inteiros.
- `tests/test_correcoes_1_0_1.py`: 7 regressões. Cinco delas falham na 1.0.0.

## [1.0.0] — 2026-11-09

Primeira versão estável. **Nenhuma mudança incompatível em relação à 0.4.0**: a 1.0.0 congela a API
pública sob o [versionamento semântico](docs/ESTABILIDADE.md).

### Adicionado

- [`docs/ESTABILIDADE.md`](docs/ESTABILIDADE.md): define a API pública, o que cada tipo de versão pode mudar,
  a política de obsolescência (`DeprecationWarning`, pelo menos um MINOR) e o formato `.npz` de `serialization`.
- `tests/test_release_metadata.py`: garante que a versão é a mesma em `pyproject.toml`, `__version__`,
  `CITATION.cff`, `docs/API.md` e no CHANGELOG, e que todo nome de `__all__` existe.

### Alterado

- Classificador do pacote: `Development Status :: 5 - Production/Stable`.
- `MANIFEST.in`: o sdist passa a incluir CHANGELOG, documentação, exemplos, ferramentas e fixtures (usados pelos testes).

### Verificação

- `pytest`: 606 testes (602 existentes + 4 novos), 0 falhas, em Python 3.12 e NumPy 2.5 no Windows.
- `ruff check` e `ruff format --check`: limpos. `tools/gen_api_ref.py --check`: referência em dia.
- Não verificados localmente: cobertura (a CI exige 95%), Python 3.10/3.11/3.13, NumPy 1.24, Linux e macOS.
  A matriz da CI cobre essas combinações.

## [0.4.0] — 2026-11-07

Executa o [plano 0.4](docs/planos/PLANO_0.4.md): 12 frentes, cada uma com testes que
verificam a matemática (não só que o código roda).

### Adicionado

- **Autograd avançado**: `utils.checkpoint.checkpoint`/`checkpoint_sequential`
  (recomputação no backward, restaurando o estado do RNG — gradientes idênticos
  mesmo com Dropout); `autograd.detect_anomaly` (indica a operação que gerou
  NaN/Inf e a pilha do forward); `profiler.profile` (tempo próprio e total,
  memória de saída, `record_function`, trace do Chrome); `autograd.hvp`.
- **`distributions`**: `Normal`, `LogNormal`, `Uniform`, `Exponential`,
  `Laplace`, `Gumbel`, `Bernoulli`, `Categorical`, `OneHotCategorical`,
  `Independent`; `rsample`, `log_prob`, `entropy`, `cdf`, momentos;
  `kl_divergence` com `register_kl`; `F.gumbel_softmax` (com straight-through).
- **Generativos**: `flows.RealNVP` (acoplamentos afins, log-det exato) e
  `diffusion.GaussianDiffusion` (DDPM e DDIM, agendas linear/cosseno,
  `clip_denoised`), `TimeMLP`, `sinusoidal_embedding`.
- **LLMs modernos**: `nn.RMSNorm`/`F.rms_norm`, `nn.RotaryEmbedding`,
  `nn.SwiGLU`, `nn.GroupedQueryAttention` com `nn.KVCache`,
  `models.TransformerLM` (pesos compartilhados, geração com cache e janela
  deslizante); `nn.lora` (`LoRALinear`, `apply_lora`, merge/unmerge,
  `lora_state_dict`, `mark_only_lora_as_trainable`).
- **Otimização**: `LBFGS` (busca de Armijo), `Rprop`, `SAM` (e ASAM),
  `Lookahead`; `optim.swa_utils` (`AveragedModel` SWA/EMA, `SWALR`, `update_bn`).
- **`quantization`**: int8/uint8 afim e simétrica, por tensor e por canal,
  observers, `FakeQuantize` com STE, `quantize_dynamic`, `prepare_qat` +
  `convert` (inferência com acumulação inteira), `model_size_bytes`.
- **Grafos**: `F.scatter_add/mean/max`, `F.segment_softmax`, utilitários
  (`degree`, `add_self_loops`, `gcn_norm`, `to_dense_adj`), `nn.GCNConv`,
  `nn.SAGEConv`, `nn.GATConv`, `nn.GINConv`, pooling global, `batch_graphs`;
  `datasets.make_sbm` e `datasets.make_graph_classification`.
- **`rl`**: `CartPole`, `GridWorld`, `MultiArmedBandit`, `VectorEnv`,
  `ReplayBuffer`, `discounted_returns`, `compute_gae`, `q_learning`,
  `REINFORCE`, `DQN` (Double DQN, rede-alvo), `A2C`, `run_bandit`
  (ε-guloso, UCB1, Thompson).
- **`explain`** (saliência, gradiente×entrada, Integrated Gradients, SmoothGrad,
  Grad-CAM, oclusão) e **`adversarial`** (FGSM, PGD L∞/L2, ataques
  direcionados, `adversarial_accuracy`).
- **`metrics`**: 15 métricas novas — ROC/AUC (com empates), curva PR e AP,
  MCC, kappa, acurácia balanceada, log-loss, ECE, relatório de classificação,
  MAPE, variância explicada, perplexidade, distância de edição e BLEU.
- **Ferramentas**: `plot` (linhas, dispersão, barras, histograma, mapa de calor
  em SVG puro; relatório HTML), callback `training.SVGReport`, `tune`
  (grade, aleatória, successive halving), `export.export_numpy` (inferência
  em NumPy puro, testada num interpretador isolado).
- **CLI**: `python -m minitorch profile`; `bench` aceita o modelo `lm`; `info`
  mostra o inventário completo.
- **Projeto**: 16 exemplos novos (31 no total), guias 6–11, referência da API
  gerada das docstrings (`tools/gen_api_ref.py`, conferida por teste), docstring
  em toda a API pública, `CITATION.cff`, `SECURITY.md`, `CODE_OF_CONDUCT.md`,
  templates de issue/PR, dependabot, pre-commit, CI com cobertura mínima de 95%,
  NumPy mínimo e checagem da referência.

### Corrigido

- Os testes que usavam `np.trapezoid` agora funcionam também no NumPy 1.x
  (o `pyproject` aceita `numpy>=1.24`).

## [0.3.0] — 2026-11-06

### Adicionado

- **Núcleo**: `sin`, `cos`, `tan`, `log1p`, `expm1`, `flip`, `roll`, `repeat`,
  `gather`, `index_select`, `topk`, `sort`, `diagonal`, `trace`,
  `sign`/`floor`/`ceil`/`round`, `prod` (gradiente exato com zeros), `cumsum`,
  `norm`, `split`, `chunk`, `tril`, `triu`, `masked_fill`; `einsum`
  diferenciável e `outer`.
- **autograd**: `jacobian` (exato), `hessian` (híbrida), `vjp`;
  **`minitorch.viz`**: grafo da fita em Graphviz DOT e `graph_stats`.
- **functional** virou pacote (`activation`, `loss`, `basic`, `conv`,
  `normalization`, `attention`) e ganhou: `conv1d`, `conv_transpose2d`,
  dilation, groups e padding `"same"` na `conv2d`, pooling 1D/retangular/
  adaptativo, `interpolate` (nearest/bilinear), `pixel_shuffle`, `group_norm`,
  `instance_norm`, 10 ativações (`prelu`, `selu`, `mish`, `glu`...), 8 perdas
  (focal, Gaussian/Poisson NLL, triplet, ranking, cosine/hinge embedding,
  multi-margin), `bilinear`, `normalize`, `pairwise_distance`,
  `scaled_dot_product_attention`.
- **nn**: `Conv1d`, `ConvTranspose2d`, `MaxPool1d`, `AvgPool1d`,
  `AdaptiveAvg/MaxPool2d`, `Upsample`, `PixelShuffle/Unshuffle`, `GroupNorm`,
  `InstanceNorm2d`, `Bilinear`, `MultiheadAttention`,
  `TransformerEncoder(Layer)`, `TransformerDecoder(Layer)`, `Transformer`,
  `PositionalEncoding`, RNNs multicamada e bidirecionais, 10 ativações e 8
  perdas novas; `nn.prune` (poda L1/aleatória/global) e `nn.utils.summary`.
- **optim**: grupos de parâmetros (`param_groups`, `add_param_group`),
  `Adamax`, `NAdam`, `RAdam`, `Adadelta`, `Lion`; schedulers `ConstantLR`,
  `PolynomialLR`, `CosineAnnealingWarmRestarts`, `CyclicLR`, `OneCycleLR`,
  `SequentialLR`.
- **data**: samplers (`Sequential`, `Random`, `SubsetRandom`, `WeightedRandom`,
  `Batch`), `TransformDataset` e o módulo **`transforms`** (crop, flips,
  rotação, ruído, cutout, normalização).
- **`training`**: `Trainer` (métricas, clipping, acumulação de gradiente) e
  callbacks `EarlyStopping`, `ModelCheckpoint`, `LRSchedulerCallback`,
  `CSVLogger`, `ProgressPrinter`, `LambdaCallback`, `History`.
- **`models`**: `MLP`, `LeNet5`, `BasicBlock`, `ResNet`, `Autoencoder`, `VAE`,
  `GPT` (com `generate`); **`text`**: `CharTokenizer`, `BPETokenizer`,
  `make_lm_dataset`, `sample_next` (temperatura, top-k, top-p).
- `datasets.make_shapes` (imagens sintéticas para CNNs).
- **CLI** `python -m minitorch` / `minitorch`: `info`, `train-mnist`,
  `train-lm`, `bench`; módulo `minitorch.bench`.
- 7 exemplos novos (GPT de caracteres, GAN, VAE, ResNet, poda, Trainer,
  Transformer), 5 guias em `docs/guias/` (com trechos testados) e ~110 testes.

### Alterado

- RNN/LSTM/GRU devolvem estados no formato do PyTorch, `(num_layers·dirs, N, H)`,
  e aceitam `num_layers`, `bidirectional` e `dropout`.
- `get_last_lr()` dos schedulers devolve uma lista (um valor por grupo), como no
  PyTorch; os schedulers partem do `initial_lr` de cada grupo.
- O `state_dict` dos otimizadores é por grupo (`group.<i>.*`); o formato antigo
  continua sendo aceito por `load_state_dict`.

### Corrigido

- `examples/custom_function.py` e `examples/transformer_max_token.py` imprimiam
  caracteres que quebram consoles cp1252; os testes agora rodam todos os
  exemplos com stdout cp1252 estrito.

## [0.2.0] — 2026-11-06

### Adicionado

- **Tensor**: `tanh`, `sigmoid`, `sqrt`, `abs`, `square`, `clamp`, `log_softmax`,
  `logsumexp`, `min`, `var`, `std`, `argmax`/`argmin`, `maximum`/`minimum`,
  `flatten`, `squeeze`, `unsqueeze`, `permute`, `swapaxes`, `expand`, `view`,
  comparações (`<`, `>`, `eq`, `ne`), indexação por máscara/Tensor, `astype`,
  `float`/`double`, `retain_grad`, `register_hook`, `requires_grad_`, `is_leaf`,
  `grad_fn`, protocolos Python (`len`, iteração, `bool`, `float`, `format`) e
  interoperabilidade com NumPy (`__array__`, `__array_ufunc__ = None`).
- Funções de criação: `tensor`, `zeros`, `ones`, `full`, `*_like`, `arange`,
  `linspace`, `eye`, `randn`, `rand`, `randint`, `cat`, `stack`, `where`,
  `maximum`, `minimum`.
- Estado global: `set_default_dtype` (float32 opcional), `manual_seed`,
  `enable_grad`, `set_grad_enabled` (context manager e decorator).
- `minitorch.autograd`: `grad()` funcional, `numerical_grad`, `gradcheck`.
- `functional`: `leaky_relu`, `elu`, `gelu` (exata e tanh), `silu`, `softplus`,
  `linear`, `nll_loss`, `binary_cross_entropy(_with_logits)`, `l1_loss`,
  `smooth_l1_loss`, `huber_loss`, `kl_div`, `cosine_similarity`, `one_hot`,
  `dropout`, `pad`, `max_pool2d`, `avg_pool2d`, `embedding`, `batch_norm`,
  `layer_norm`; `reduction` e `label_smoothing` na cross-entropy.
- `nn` virou pacote: `Identity`, `Unflatten`, `MaxPool2d`, `AvgPool2d`,
  `Dropout`, `BatchNorm1d/2d`, `LayerNorm`, `Embedding`, `RNNCell`, `LSTMCell`,
  `GRUCell`, `RNN`, `LSTM`, `GRU` (multicamada, bidirecionais, dropout entre
  camadas, estados no formato do PyTorch), `ModuleList`, `ModuleDict`, 10
  ativações e 9 perdas como módulos; `nn.init` (Xavier, Kaiming, ortogonal...) e
  `nn.utils` (`clip_grad_norm_`, `clip_grad_value_`, conversão parâmetros ↔ vetor).
- Atenção: `F.scaled_dot_product_attention` (máscaras causal, booleana e
  aditiva), `nn.MultiheadAttention` (padding e cross-attention),
  `nn.TransformerEncoderLayer` (pós/pré-norm, ReLU/GELU), `nn.TransformerEncoder`
  e `nn.PositionalEncoding`.
- Tensor: `prod` (gradiente exato com zeros), `cumsum`, `norm`, `split`,
  `chunk`, `tril`, `triu`, `masked_fill`.
- `Module`: buffers, `state_dict`/`load_state_dict`, hooks de forward,
  `named_modules`/`children`, `apply`, `to(dtype)`, `requires_grad_`,
  `num_parameters`, `repr` no estilo PyTorch.
- `optim` virou pacote: `AdamW`, `RMSprop`, `Adagrad`, Nesterov/dampening no SGD,
  AMSGrad no Adam, `state_dict`/`load_state_dict`; `optim.lr_scheduler` com
  `StepLR`, `MultiStepLR`, `ExponentialLR`, `CosineAnnealingLR`, `LinearLR`,
  `LambdaLR` e `ReduceLROnPlateau`.
- `data`: `Subset`, `ConcatDataset`, `random_split`, `default_collate`,
  `collate_fn` no `DataLoader`.
- Novos módulos: `datasets` (moons, circles, spirals, blobs, regressão, senoides),
  `metrics` (acurácia, top-k, matriz de confusão, P/R/F1, MSE, MAE, R²) e
  `save`/`load` em `.npz` sem pickle.
- MNIST: verificação SHA-256 dos downloads e suporte a **Fashion-MNIST**.
- `train_mnist.py`: `--model cnn`, `--optimizer`, `--scheduler`, `--dtype`,
  `--dataset`, `--save`, `--label-smoothing`, `--weight-decay`, `--no-verify`.
- 7 exemplos novos (inclusive um Transformer), `tools/bench.py`, `docs/API.md`, `docs/TUTORIAL.md`,
  `CONTRIBUTING.md`, CI com lint, `py.typed`, configuração de ruff/coverage.

### Alterado

- Ordenação topológica do backward agora é **iterativa** (sem limite de recursão);
  a ordem é idêntica à anterior, preservando os resultados numéricos.
- Apenas folhas (e tensores com `retain_grad()`) guardam `.grad`.
- `MatMul` aceita vetores 1-D e não calcula gradientes desnecessários.
- `Optimizer` cria o estado sob demanda e ignora parâmetros repetidos com aviso.
- Inicializações das camadas usam o gerador global (`manual_seed`) quando não há `rng`.

### Corrigido

- `DataLoader` com dataset que devolve amostras simples (não tupla) transpunha o lote.
- Grafos com mais de ~1000 nós encadeados geravam `RecursionError`.

## [0.1.1] — 2026-11-06

### Corrigido

- `Slice.backward` com índices repetidos (`x[[0, 0]]`) perdia gradiente.
- `sum`/`mean` com eixos negativos em tupla, `max()` global com shape `(1, 1)`,
  warnings do `pow` em zero, `clone()` fora do grafo, `item()` em não-escalar,
  `no_grad()` que não fazia nada, módulos com parâmetros obsoletos/duplicados,
  download do MNIST não atômico, exemplos quebrando em consoles cp1252.

## [0.1.0]

- Versão inicial: `Tensor` com autograd define-by-run, `Linear`, `Conv2d`,
  `Sequential`, SGD, Adam, `DataLoader` e MLP no MNIST (>95%).
