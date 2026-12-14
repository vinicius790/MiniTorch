# ADR-008 — Registro offline de experimentos e proveniência

- Estado: Aprovado
- Data: 2026-11-26
- Responsável: manutenção do MiniTorch

## Contexto

O pacote fornece Trainer, logs e checkpoints, mas faltava um contrato mínimo para reunir parâmetros, ambiente, status e hashes dos resultados sem depender de serviço remoto.

## Alternativas

- Integrar MLflow/W&B como dependência ou serviço obrigatório.
- Não oferecer tracking e delegar cada usuário a uma solução externa.
- Fornecer um diretório simples, local, com JSON e SHA-256, deixando conectores externos opt-in.

## Decisão

Adicionar `ExperimentRun`, com config/environment/manifest, caminhos relativos confinados à pasta de execução, escrita atômica e registro explícito de artefatos.

## Consequências

Experimentos são portáveis e auditáveis sem credenciais. O módulo não implementa lock distribuído, tracking remoto, comparação avançada nem captura de stdout. O usuário deve chamar `record_artifact` para cada arquivo que deseja incluir no manifesto.

## Critérios

Testar path traversal, status de falha, escrita JSON e hashes de artefatos em `tests/test_reproducibility_experiment.py`.
