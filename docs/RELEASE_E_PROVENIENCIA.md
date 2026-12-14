# Operação de release e proveniência

Este procedimento operacionaliza as seções 28 e 36 do Plano Mestre. Os comandos
são executados na cópia de trabalho, nunca no ZIP/RAR original.

## 1. Congelar e verificar a árvore

1. Conferir `pyproject.toml`, `src/minitorch/__init__.py`, `CITATION.cff`,
   `docs/API.md` e `CHANGELOG.md` para a mesma versão.
2. Revisar `git status`, `git diff --check` e `tools/gen_api_ref.py --check`.
3. Executar todos os grupos da matriz e todos os chunks de exemplos; registrar
   testes aprovados, falhos e ignorados separadamente.
4. Executar Ruff, mypy e pip-audit em ambiente com os extras correspondentes.
5. Consultar a CI remota e arquivar os resultados de cada matriz. Configuração
   de workflow não equivale a execução observada.

## 2. Construir wheel e sdist

```bash
python -m pip install -e ".[dev,security]"
python -m build
```

Os dois artefatos devem ser gerados a partir da mesma árvore congelada.

## 3. Instalar artefatos isoladamente

```bash
python -m venv .release-wheel
.release-wheel/bin/python -m pip install numpy
.release-wheel/bin/python -m pip install --no-deps dist/minitorch-<versão>-py3-none-any.whl
.release-wheel/bin/python -c "import minitorch; print(minitorch.__version__)"
.release-wheel/bin/python -m minitorch info

python -m venv .release-sdist
.release-sdist/bin/python -m pip install --no-deps dist/minitorch-<versão>.tar.gz
.release-sdist/bin/python -c "import minitorch; print(minitorch.__version__)"
.release-sdist/bin/python -m minitorch info
```

No Windows, substitua os executáveis por `.release-wheel\\Scripts\\python.exe`
e `.release-sdist\\Scripts\\python.exe`. Use ambientes limpos, sem `src/` no
`PYTHONPATH`. O instalador do sdist precisa ter acesso às dependências do backend
PEP 517 (`setuptools` e `wheel`) ou usar um ambiente previamente provisionado.

## 4. Manifesto e hashes

Depois de fechar o conteúdo do pacote, gere um manifesto novo contendo caminho
relativo, tamanho e SHA-256 de cada arquivo incluído. Exclua caches, bytecode,
`.coverage`, ambientes virtuais, logs transitórios e diretórios de build. Registre
explicitamente se `.git` foi incluído e por quê. Calcule o SHA-256 do ZIP final e
publique-o em arquivo externo; não tente incluir o próprio hash do ZIP dentro
 dele mesmo.

## 5. Preservação e rollback

- Mantenha a origem imutável e compare todos os caminhos originais com a cópia.
- Explique cada caminho ausente ou alterado; caminhos não relacionados não devem
  ser reformatados em massa.
- Em caso de falha, reverta o caminho específico ou reconstrua outra cópia da
  origem. Nunca sobrescreva o ZIP/RAR de entrada.
- Não faça push, publicação ou release remota sem autorização explícita.

## 6. Estado desta cópia

A auditoria da entrega acompanha as evidências observadas para esta revisão. Os
itens que dependem de runners externos, extras não instalados ou serviços
remotos devem continuar marcados como pendentes até que a execução seja
observada. Consulte `VALIDACAO_5_1_0.md` e `RASTREABILIDADE_PLANO_5_1_0.md`.

## Proveniência dos arquivos RAR de origem

- O RAR de 1.x atualmente em `uploads` (SHA-256 `3e4833c940ea27094bda42f491fd59f08e1a07cc1bf9ee324864f30904e42814`) contém um repositório cujo `master` está no commit `3441f406546a116b49919b5bd26f65153396810c` (tag `v1.0.0` apenas). Nomes de arquivo e conteúdo (blobs) são idênticos a esse commit no repositório desta entrega, e o worktree está limpo.
- Os relatórios de baseline descrevem outro RAR, com `HEAD` em `bd58aa918f64b29c92d265df3d25c50d72c5fc7c` (1.1.0) e SHA-256 `32a95679459310774561f2253a44f68d8ddcafc30a1ba4f432bd2023720dd41a`. Esse arquivo não está disponível para reverificação. O commit `3441f40` é ancestral de `bd58aa9` no histórico desta entrega.
- O RAR de 5.2.0 (`04-01-minitorch_1.rar`, SHA-256 `e7dab71f5ef39d193608d97b683286b6d1d33e878a2e6653b0fb7b9d8f1d20da`) não foi reverificado nesta etapa.
- O ZIP de 5.0.0 citado como entrada do manifesto 5.1.0 (SHA-256 `8cb2f4dcc0f367b1f45419a0063a1059ab5827b2fba203f3c19eb8ebd3e8ae2f`) não está em `uploads`.
