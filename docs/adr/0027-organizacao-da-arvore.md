# ADR-0027 — Organização canônica da árvore do projeto

- Estado: Aprovado
- Data: 2026-12-01
- Responsável: Manutenção do projeto

## Contexto e problema verificável

A raiz misturava arquivos de governança, planos/relatórios de versões antigas,
manifestos de proveniência, helper exclusivo dos testes e uma fixture binária.
Além disso, a extração continha `src/minitorch.egg-info`, que é metadado gerado
de build, não fonte. Essa mistura dificultava localizar documentos atuais,
identificar artefatos de teste e distinguir conteúdo-fonte de snapshots antigos.

## Alternativas consideradas

1. Manter todos os itens na raiz e apenas acrescentar um índice: menor mudança,
   mas preserva a mistura que motivou a decisão.
2. Reorganizar também os módulos de runtime e todos os módulos de teste: risco
   desnecessário de alterar imports públicos e o contrato de shards da matriz.
3. Separar documentos históricos, helpers/fixtures de teste e resíduos gerados,
   preservando os caminhos públicos e os atalhos documentados: escolhida.

## Decisão

- Planos, relatórios, inventários e manifestos de versões anteriores passam a
  ficar sob `docs/historico/`, separados em `planos/`, `relatorios/` e
  `manifests/`.
- `golden.py` passa a `tests/support/golden.py`; a fixture `vectors.bin` passa a
  `tests/fixtures/vectors.bin`.
- `train_mnist.py` permanece na raiz por ser um atalho de compatibilidade
  documentado e incluído no manifesto do source distribution.
- A estrutura do runtime em `src/minitorch/` e os nomes/locais dos módulos
  `tests/test_*.py` permanecem estáveis. A matriz atribui os testes por nome.
- Os conteúdos dos manifestos históricos não são alterados: seus caminhos
  internos descrevem snapshots anteriores.
- Metadados `*.egg-info`, caches e pastas de build não fazem parte da entrega.
- `MANIFEST.in`, o verificador de distribuição, os índices e os links foram
  alinhados com os novos caminhos; testes automatizados protegem essa estrutura.

## Consequências

- A raiz fica restrita a configuração, governança, documentação principal e
  atalhos de compatibilidade.
- A navegação histórica passa por `docs/historico/README.md`.
- Helpers e fixtures deixam explícito que pertencem à suíte, não ao runtime.
- O source distribution continua incluindo os testes e suas fixtures; o wheel
  continua contendo apenas o pacote instalável.
- Não há mudança de API pública, dependências de runtime ou comportamento
  matemático do MiniTorch.

## Critérios de aceitação

- Todos os links Markdown locais resolvem.
- O checksum do manifesto de release 5.1.0 permanece válido.
- `tools/check_dist.py` aceita wheel e sdist reconstruídos.
- O wheel e o sdist podem ser instalados e a CLI `minitorch --help` funciona.
- Os grupos da matriz de testes passam; os skips opcionais permanecem explícitos.
- A árvore entregue não contém `egg-info`, caches, bytecode ou diretório `build/`.

## Rollback

Reverter os movimentos de `docs/historico/` e `tests/support`/`tests/fixtures`,
restaurar os caminhos da raiz e atualizar novamente os links e o `MANIFEST.in`.
Não é necessário alterar nem reverter módulos de runtime.
