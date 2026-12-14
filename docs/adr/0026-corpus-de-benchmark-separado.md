# ADR-0026 — Corpus grande separado do pacote e do histórico Git

- Estado: Aprovado
- Data: 2026-12-01
- Responsável: manutenção do MiniTorch

## Contexto e problema verificável

O projeto precisa de dados volumosos para estressar carregamento, `DataLoader`,
memória, checkpoints e fluxos de treino. Incluir os binários no Git ou no wheel
transformaria uma ferramenta opcional de engenharia em custo obrigatório de
clone, instalação e atualização.

## Alternativas consideradas

1. Versionar dezenas/centenas de megabytes em commits Git: rejeitado, pois os
   binários permanecem no histórico mesmo quando removidos da árvore atual.
2. Embutir os dados no wheel/sdist: rejeitado, pois usuários que só importam o
   pacote pagariam o custo de instalação sem precisar dos benchmarks.
3. Baixar dados externos de terceiros: adiado, pois exige governança de licença,
   disponibilidade, checksum e política de atualização por dataset.
4. Gerar um corpus sintético e distribuí-lo separadamente no ZIP de engenharia:
   escolhido para fornecer dados prontos, sem licença de terceiros nem PII.

## Decisão e justificativa

O corpus fica em `benchmark_data/generated/`, é ignorado pelo Git e excluído das
distribuições wheel/sdist. O ZIP completo de engenharia pode carregá-lo como
pacote complementar. Os arrays usam formato `.npy` e memory mapping. O manifesto
registra seed, versão do NumPy, shapes, dtypes, tamanhos e SHA-256.

O corpus contém três tarefas sintéticas: regressão multivariada, previsão de
séries periódicas multivariadas e classificação de imagens com motivos
geométricos artificiais. Os dados não são reais e não podem fundamentar métricas
de qualidade científica ou alegações de desempenho preditivo.

## Impactos

- Runtime obrigatório: nenhum; NumPy já é dependência central.
- Wheel/sdist: sem crescimento por causa dos dados grandes.
- ZIP de engenharia: maior, mas já pronto para uso offline.
- Reprodutibilidade: seed e substreams `SeedSequence` registrados; hash dos
  arquivos distribuídos é a verificação bit-a-bit autoritativa.
- Segurança: o verificador rejeita caminhos fora do corpus, links simbólicos,
  arquivos não declarados, shapes/dtypes divergentes, NaN/Inf e hashes inválidos.

## Testes e critérios de aceitação

- Perfil smoke reproduzível em teste automatizado.
- Verificação de todos os arquivos `.npy` por tamanho e SHA-256.
- Smoke de perfilamento do `DataLoader`.
- Treinos de uma época nas três tarefas, produzindo `ExperimentRun` auditável.
- Confirmar que wheel, sdist e ZIP genérico de fontes não incluem arrays grandes.

## Migração, rollback e riscos remanescentes

Remover `benchmark_data/generated/` não afeta o pacote nem os testes de unidade;
regenerar com `python tools/benchmark_corpus.py generate --profile large`. Os
bytes exatos de uma regeneração podem depender da versão do NumPy, que fica
registrada no manifesto. O corpus incluído nesta entrega deve ser preservado
quando comparações bit-a-bit forem necessárias.
