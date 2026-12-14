# Q-learning no GridWorld

Treina uma política tabular num ambiente de grade discreto, avalia em episódios com sementes separadas e salva a tabela Q e a política textual. É inteiramente offline.

```bash
python projects/reinforcement_learning_gridworld/train.py --episodes 500 --seed 31 --output runs
```

O retorno depende da configuração de recompensas, epsilon, taxa de aprendizado, desconto e número de episódios. O exemplo registra esses parâmetros para tornar comparações reproduzíveis.
