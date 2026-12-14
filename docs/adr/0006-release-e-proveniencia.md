# ADR-0006 — Release reproduzível e manifesto próprio por entrega

- Estado: Aprovado
- Contexto: manifestos históricos representam snapshots anteriores e não podem
  descrever arquivos acrescentados depois. Build da árvore de trabalho não
  prova que wheel e sdist são instaláveis.
- Alternativas: reutilizar hashes históricos; distribuir somente ZIP; construir
  wheel/sdist, instalar ambos e gerar manifesto final após congelamento.
- Decisão: cada entrega deve validar versão e metadata, construir wheel e sdist
  da mesma árvore, instalar cada artefato em ambiente limpo, verificar import,
  `py.typed` e CLI e gerar manifesto próprio com tamanho/SHA-256. O hash do ZIP
  final é publicado externamente ao próprio ZIP.
- Impactos: acrescenta gates de release e exige que caches/venvs/temporários
  sejam excluídos. A `.git` só é incluída quando o objetivo e a revisão de dados
  permitem.
- Aceitação: wheel e sdist instaláveis, manifesto confere, arquivos originais
  preservados e rollback documentado.
- Rollback: manter a origem imutável e reconstruir uma nova cópia; nunca substituir
  um artefato já publicado sem política de versão corretiva.
