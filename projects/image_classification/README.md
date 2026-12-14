# Classificação de imagens com CNN

Treina uma CNN pequena em `make_shapes`, um conjunto sintético offline de imagens NCHW com três classes. Demonstra convolução, pooling global, `DataLoader`, validação e avaliação separada.

```bash
python projects/image_classification/train.py --epochs 18 --seed 7 --output runs
```

O conjunto é intencionalmente sintético para reproduzir o experimento sem download. Para um projeto aplicado, substitua o dataset por imagens reais, documente a origem/licença, preserve a divisão por paciente/objeto quando houver correlação e avalie com dados externos.
