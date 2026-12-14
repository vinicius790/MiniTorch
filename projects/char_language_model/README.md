# Modelo de linguagem autoregressivo por caracteres

Treina um GPT pequeno diretamente em um corpus local (ou no README do MiniTorch como fallback), gera texto e salva pesos, vocabulário, amostra e histórico de treino. Não baixa dados nem pesos pré-treinados.

```bash
python projects/char_language_model/train.py --steps 100 --seed 23 --output runs
python projects/char_language_model/train.py --corpus caminho/para/corpus.txt --steps 300
```

É um estudo de modelagem autoregressiva em escala pequena, não um LLM de uso geral. A qualidade depende do tamanho/qualidade do corpus, contexto, vocabulário, parâmetros e compute.
