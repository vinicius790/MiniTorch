# Política de segurança

## Versões suportadas

| Versão | Suporte |
|---|---|
| 10.x (linha corrente) | sim — priorizar a versão patch mais recente |
| 5.x | sem suporte de segurança garantido; atualizar para 10.x |
| 1.x–4.x | sem suporte de segurança garantido; atualizar para 10.x |
| < 1.0 | não há suporte de segurança prometido |

## Superfície de risco

O MiniTorch é uma biblioteca didática que roda localmente. Os pontos sensíveis são:

- **Carregamento de arquivos** (`minitorch.load`): usa `.npz` com
  `allow_pickle=False`, então carregar um checkpoint não executa código.
- **Downloads** (`load_mnist`, `load_fashion_mnist`): conferidos por SHA-256
  antes do uso; um arquivo adulterado é rejeitado.
- **Export para NumPy** (`export.export_numpy`): gera um `.py` que é importado e
  executado no processo atual por `load_exported`. O arquivo `.py` deve ser tratado
  como código executável, não como um checkpoint passivo. Nunca carregue módulos
  exportados por terceiros ou cuja origem e conteúdo você não tenha revisado.

## Como relatar uma vulnerabilidade

Não abra uma issue pública. Envie um relato privado pela aba **Security →
Report a vulnerability** do repositório, com passos para reproduzir e o impacto
esperado. A resposta inicial sai em até 7 dias.

## Modelo de ameaças operacional (5.1.0)

### Ativos e fronteiras

Os ativos são código, parâmetros, checkpoints, datasets baixados, arquivos de
vocabulário/tokenizer, módulos exportados, dependências e artefatos de release.
As fronteiras sensíveis são entrada de arquivos externos, downloads, importação
de módulos Python, instalação de dependências, workflows CI e distribuição de
wheel/sdist.

### Riscos e controles

| Risco | Controle | Limite conhecido |
|---|---|---|
| NPZ malformado/truncado | `allow_pickle=False`, validação de metadados/shapes, testes e escrita atômica | Não autentica a origem do arquivo. |
| Export `.py` malicioso | Tratar como código executável; carregar somente origem revisada/confiável | Não é sandbox. |
| Dataset adulterado | Validar SHA-256 esperado antes de carregar | Só há garantia quando existe hash de referência confiável. |
| Dependência vulnerável | Job `pip-audit` e triagem de advisories | Precisa ser executado no ambiente correto; configuração não é resultado. |
| Workflow comprometido | Actions pinadas por SHA, permissões mínimas e `persist-credentials: false` | Revisar cada atualização proposta. |
| Tokenizer JSON externo | Arquivo local e biblioteca opcional; revisar origem/vocabulário | O adaptador não audita a semântica ou procedência do vocabulário. |

### Regra para dependências novas

Toda dependência nova precisa registrar propósito, versão, licença, compatibilidade
Python/NumPy, superfície de import, política de atualização, testes de CI,
impacto na instalação base e classificação como runtime/dev/extra. A instalação
base continua limitada a NumPy. Consulte os ADRs em `docs/adr/`.
