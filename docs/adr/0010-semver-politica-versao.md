# ADR-0010 — Semver politica versao

- Estado: Aprovado
- Contexto: Usuários precisam saber quando uma atualização pode quebrar o código deles.
- Alternativas: decisões anteriores registradas no histórico da linha 1.x.
- Decisão: Versionamento SemVer conforme docs/ESTABILIDADE.md: PATCH corrige, MINOR adiciona com parâmetros opcionais, MAJOR remove ou renomeia nomes públicos.
- Impactos: Correções em PATCH ou MINOR; mudanças de comportamento aparecem na seção Alterado do CHANGELOG.
- Aceitação: Teste de consistência de versão em todos os arquivos de metadados.
- Rollback: Reverter a versão nos metadados e no CHANGELOG.
