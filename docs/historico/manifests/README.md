# Manifestos históricos e checksums

| Arquivo | O que registra |
|---|---|
| `INVENTARIO_ARQUIVO_MINITORCH.json` | Inventário da árvore de origem. |
| `MANIFESTO_SHA256_EXTRACAO.json` | Hashes da extração original. |
| `MANIFESTO_RELEASE_5.0.0.json` | Manifesto de release histórico 5.0.0. |
| `MANIFESTO_RELEASE_5.1.0.json` | Manifesto de release histórico 5.1.0. |
| `SHA256SUMS_MINITORCH_5.1.0.txt` | Checksum do manifesto de release 5.1.0. |

Os caminhos internos dos JSONs e as entradas dos checksums descrevem os
snapshots em que foram gerados. Não os altere para acompanhar a organização
atual. A reorganização atual é documentada em
[`docs/PROJECT_STRUCTURE.md`](../../PROJECT_STRUCTURE.md).


O checksum 5.1.0 também registra os hashes de um wheel e de um sdist antigos.
Esses dois binários não estão incluídos nesta entrega 10.0.1; o teste de
estrutura verifica a entrada do manifesto que permanece presente e documenta
explicitamente as duas referências históricas ausentes.
