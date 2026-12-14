# Política de estabilidade da API (MiniTorch 10.0.1)

O MiniTorch segue o [versionamento semântico](https://semver.org/lang/pt-BR/). A versão corrente é 10.0.1 (Beta). O classificador Beta evita sugerir que todos os gates de release e ambientes-alvo foram auditados remotamente. A versão 5.0.0 estabelece Python 3.11 como mínimo suportado e adiciona APIs de reprodutibilidade do DataLoader.

## O que é API pública

É público, e portanto coberto por esta política:

- Todo nome listado em `minitorch.__all__`.
- Todo nome público (sem `_` inicial) dos módulos e pacotes documentados na [referência gerada](referencia/README.md):
  assinatura, nomes de parâmetros, tipos de retorno e comportamento descrito na docstring.
- O formato de arquivo de `minitorch.serialization`: um `.npz` simples, de nome para array, sem pickle.
  O `load` continua lendo arquivos `.npz` gravados pelas versões 1.x–4.x, desde que usem o formato público documentado.
- A linha de comando `python -m minitorch` (subcomandos e opções existentes).

Não é público e pode mudar em qualquer versão: nomes com `_` inicial, módulos de teste, o conteúdo de `examples/`
e `tools/`, e a saída impressa (texto de `print`, `repr` e logs).

## O que cada versão pode mudar

| Versão | Pode | Não pode |
|---|---|---|
| **PATCH** (5.0.x) | Corrigir bugs, melhorar desempenho, corrigir documentação. | Mudar assinatura ou remover nomes públicos. |
| **MINOR** (5.x.0) | Adicionar módulos, funções, classes e parâmetros opcionais (com valor padrão). Marcar nomes como obsoletos. | Remover ou renomear nomes públicos; mudar o significado de um parâmetro existente. |
| **MAJOR** (x.0.0) | Remover nomes obsoletos e fazer mudanças incompatíveis. | — |

## Obsolescência

Um nome público só é removido depois de ser marcado como obsoleto:

1. Na versão MINOR em que for marcado, passa a emitir `DeprecationWarning` indicando o substituto, e o CHANGELOG registra isso em "Obsoleto".
2. Permanece funcionando por **pelo menos uma versão MINOR** inteira.
3. É removido somente em uma versão MAJOR.

## Resultados numéricos

- Operações e gradientes continuam corretos dentro da tolerância dos testes (os gradientes são conferidos por diferenças finitas).
- Uma correção que altere resultados numéricos em ponto flutuante (ordem de somas, por exemplo) pode entrar em PATCH ou MINOR e será registrada no CHANGELOG.
  Sequências geradas a partir de uma semente fixa **não** são garantidas bit a bit entre versões.

## Versões suportadas

- Python 3.11 a 3.15 e NumPy 1.24 ou mais novo são a matriz declarada de suporte. Python 3.13/NumPy 2.3.5 é o ambiente local de referência desta entrega; Python 3.14/3.15 e NumPy 2.5.5 são validados pelo CI, não por esta máquina local.
- Correções de segurança seguem a [política de segurança](../SECURITY.md).

## Mudanças da versão 5.0.0

- Python 3.10 deixou de ser suportado após o fim oficial de vida; use Python 3.11 ou superior.
- `DataLoader` ganhou métodos de estado para retomada entre épocas; não é permitido salvar/restaurar durante uma iteração ativa.
- A serialização pública de modelos (`.npz`) permanece compatível; a API Tensor/nn existente foi preservada.
- Veja [MIGRACAO_5.md](MIGRACAO_5.md) para os passos de atualização.


## Mudanças aditivas da versão 5.1.0

A versão 5.1.0 acrescenta `optim.Adafactor`, divisores de validação cruzada em
`minitorch.model_selection`, augmentations `BatchMixup`/`BatchCutMix`, blocos
`nn.PatchEmbedding`/`nn.StochasticDepth`, modelos `UNet`/`VisionTransformer` e
retomada completa do `Trainer` por checkpoint NPZ sem pickle. Nenhuma API anterior
é removida ou renomeada. O formato de checkpoint de treino tem schema próprio e
deve ser tratado como formato versionado, distinto do `state_dict` de inferência.


## Mudanças aditivas da versão 5.2.0

A versão 5.2.0 acrescenta os módulos públicos `minitorch.reproducibility` e `minitorch.experiment`, o comando `doctor`, projetos de referência e validações mais estritas de treinamento/otimizadores. A estrutura de checkpoint continua no schema 1 e passa a armazenar o campo adicional `rng_state`; checkpoints 5.1.x sem esse campo seguem o caminho de compatibilidade legado. Não há remoção ou renomeação de API.
