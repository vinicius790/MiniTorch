# 16. Integrações opcionais: tokenizers e ambientes Gymnasium

O MiniTorch mantém NumPy como única dependência obrigatória de execução. Integrações
com ecossistemas externos são carregadas sob demanda e permanecem em extras separados.
Isso evita que usuários interessados apenas em Tensor, autograd e modelos NumPy precisem
instalar bibliotecas de NLP ou RL.

## API sem dependências extras

A importação dos adaptadores não importa os pacotes externos:

```python
from minitorch.rl import GymnasiumAdapter
from minitorch.tokenizers import HuggingFaceTokenizer

print(GymnasiumAdapter.__name__, HuggingFaceTokenizer.__name__)
```

## Hugging Face Tokenizers

O adaptador `minitorch.tokenizers.HuggingFaceTokenizer` lê arquivos `tokenizer.json`
locais. Ele preserva os IDs atribuídos pelo vocabulário externo, fornece `encode`,
`decode`, `get_vocab`, `vocab_size` e `save` e não baixa modelos nem consulta a rede.

Instalação opcional:

```sh
python -m pip install 'minitorch[tokenizers]'
```

Use apenas arquivos de tokenizer obtidos de uma origem confiável. Embora o formato JSON
não seja um arquivo pickle, um tokenizer externo ainda pode conter regras, vocabulários
e configurações que alteram a segmentação. IDs de token nunca devem ser combinados entre
vocabulários diferentes sem um mapeamento explícito.

O adaptador devolve IDs como `numpy.int64`, que podem ser passados aos datasets de
linguagem do MiniTorch. A decodificação recebe uma sequência de IDs inteiros e respeita
`skip_special_tokens` do backend.

## Gymnasium

`minitorch.rl.GymnasiumAdapter` aceita a API moderna de cinco retornos:

- `reset(seed=...) -> (observation, info)`;
- `step(action) -> (observation, reward, terminated, truncated, info)`.

A separação entre `terminated` e `truncated` é preservada. Um término natural pode
encerrar o bootstrap; uma truncagem por limite de tempo normalmente exige avaliar o
estado seguinte. Não una os dois flags em um único `done` sem considerar o algoritmo.

Instalação opcional:

```sh
python -m pip install 'minitorch[gymnasium]'
```

O adaptador converte espaços `Discrete` e `Box` para os contratos nativos do MiniTorch.
Espaços compostos (`Dict`, `Tuple`, `MultiDiscrete`, `Text` e outros) são recusados com
erro explícito; não há achatamento implícito nem perda silenciosa de estrutura. O
ambiente continua pertencendo ao chamador, que deve fechá-lo com `close()`.

## Testes e exemplos

`examples/huggingface_tokenizer.py` e `examples/gymnasium_adapter.py` executam um fluxo
mínimo quando os extras estão instalados e exibem o comando de instalação quando não
estão. A CI tem um job separado que instala os dois extras e executa os testes reais de
round-trip e CartPole. A suíte local sem esses extras valida contratos e erros por meio
de doubles, e marca os testes de integração real como opcionais.

Referências oficiais:

- <https://huggingface.co/docs/tokenizers/python/latest/>
- <https://gymnasium.farama.org/api/env/>
