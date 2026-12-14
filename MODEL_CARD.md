# Cartão do projeto MiniTorch

## Finalidade pretendida

MiniTorch é um framework educacional NumPy-first para estudar tensores, autodiff reverse-mode, redes neurais, otimização, treino e algoritmos especializados. É útil para ensino, prototipagem local, experiências controladas e pesquisa metodológica de pequena escala.

## Não-finalidades

Não é uma implementação acelerada por GPU, framework distribuído, sistema de serving, runtime ONNX, nem substituto de PyTorch/JAX/TensorFlow em carga de produção. Não há garantias de latência, throughput, disponibilidade, compatibilidade bit a bit ou segurança certificada para setores regulados. Modelos GPT, difusão, GNN e RL incluídos são implementações didáticas e não modelos pré-treinados de uso geral.

## Dados e exemplos

Os projetos de referência usam conjuntos sintéticos offline ou o README local para que sejam reproduzíveis sem download. Os resultados demonstram o fluxo técnico e não são evidência de desempenho em dados de produção. Para dados do usuário, verifique licenças, consentimento, privacidade, vieses, split sem vazamento e representatividade.

## Avaliação

O repositório inclui testes unitários, gradchecks, testes de regressão, projetos de referência e verificações de empacotamento. As validações de dependências opcionais, ferramentas dev e matrizes remotas devem ser conferidas nos relatórios da release; testes não executados não são considerados aprovados.

## Riscos conhecidos

- Tempo de execução e memória podem ser inadequados para modelos/datasets grandes devido a loops Python e backend NumPy CPU.
- Algumas integrações exigem extras opcionais e não funcionam sem eles.
- Exportações `.py` executam código ao serem importadas; não carregue arquivos de origem desconhecida.
- `npz` sem pickle reduz o risco de desserialização de código, mas não valida autenticidade, integridade externa, nem semântica dos pesos.
- Reprodutibilidade depende também de versões, BLAS, SO, hardware e protocolo de dados.

## Uso responsável

Não use resultados sintéticos como evidência de validade externa. Em domínios de alto impacto, conduza validação independente, revisão especializada e controles de implantação antes de qualquer decisão real.
