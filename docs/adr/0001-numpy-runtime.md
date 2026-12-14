# ADR-0001 — Preservar NumPy como única dependência obrigatória de runtime

- Estado: Aprovado
- Contexto: MiniTorch é um framework educacional cujo objetivo é implementar e
  tornar observáveis seu Tensor, suas operações e seu motor de autograd. Trocar
  o motor por PyTorch/JAX ou exigir uma stack de aceleradores no import básico
  esvaziaria esse objetivo e aumentaria o custo de instalação.
- Alternativas: substituir o backend; suportar vários namespaces já na API base;
  manter NumPy e isolar integrações como extras opcionais.
- Decisão: NumPy permanece a única dependência obrigatória de runtime. Ferramentas
  de teste, lint, tipos, build e auditoria pertencem aos extras de desenvolvimento
  ou segurança. Tokenizers e Gymnasium permanecem extras opcionais.
- Impactos: o caminho base continua leve e CPU/NumPy-first. GPU ou outro backend
  só pode ser introduzido após um segundo backend funcional e contrato comum
  testado, conforme ADR-004.
- Aceitação: instalação base, import e CLI não exigem pacotes opcionais; CI testa
  os adaptadores com extras e também preserva a instalação mínima.
- Rollback: remover uma integração opcional específica sem alterar o runtime
  base nem a API de Tensor.
