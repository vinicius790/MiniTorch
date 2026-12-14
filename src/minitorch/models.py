"""Zoo de modelos prontos: MLP configurável, LeNet-5, ResNet compacta, autoencoder,
VAE e GPT (decoder-only) — todos montados só com as camadas do ``minitorch.nn``."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Type, Union

import numpy as np

from minitorch import functional as F
from minitorch.diffusion import TimeMLP  # reexportado (definido em diffusion)
from minitorch.flows import RealNVP  # reexportado (definido em flows)
from minitorch.nn import init
from minitorch.nn.activation import ELU, GELU, LeakyReLU, ReLU, ReLU6, Sigmoid, SiLU, Tanh
from minitorch.nn.container import ModuleList, Sequential
from minitorch.nn.conv import (
    AdaptiveAvgPool2d,
    Conv2d,
    ConvTranspose2d,
    MaxPool2d,
)
from minitorch.nn.dropout import Dropout
from minitorch.nn.linear import Flatten, Identity, Linear
from minitorch.nn.llm import GroupedQueryAttention, KVCache, SwiGLU
from minitorch.nn.module import Module
from minitorch.nn.normalization import BatchNorm1d, BatchNorm2d, LayerNorm, RMSNorm
from minitorch.nn.parameter import Parameter
from minitorch.nn.sparse import Embedding
from minitorch.nn.transformer import TransformerEncoderLayer
from minitorch.nn.vision import InvertedResidual, PatchEmbedding
from minitorch.tensor import Tensor, cat, get_rng, no_grad

__all__ = [
    "MLP",
    "LeNet5",
    "BasicBlock",
    "ResNet",
    "Autoencoder",
    "VAE",
    "GPT",
    "LMBlock",
    "TransformerLM",
    "RealNVP",
    "TimeMLP",
    "UNet",
    "VisionTransformer",
    "MobileNetV2",
]

_ACTIVATIONS: Dict[str, Type[Module]] = {
    "relu": ReLU,
    "tanh": Tanh,
    "gelu": GELU,
    "silu": SiLU,
    "elu": ELU,
    "leaky_relu": LeakyReLU,
    "sigmoid": Sigmoid,
}

Generator = Optional[np.random.Generator]


class MLP(Module):
    """Perceptron multicamadas: Linear → [BatchNorm] → ativação → [Dropout] → ... → Linear."""

    def __init__(
        self,
        in_features: int,
        hidden_sizes: Sequence[int],
        out_features: int,
        activation: str = "relu",
        dropout: float = 0.0,
        batch_norm: bool = False,
        rng: Generator = None,
    ) -> None:
        super().__init__()
        if activation not in _ACTIVATIONS:
            raise ValueError(f"activation deve ser uma de {sorted(_ACTIVATIONS)}")
        layers = []
        prev = in_features
        for h in hidden_sizes:
            layers.append(Linear(prev, h, rng=rng))
            if batch_norm:
                layers.append(BatchNorm1d(h))
            layers.append(_ACTIVATIONS[activation]())
            if dropout:
                layers.append(Dropout(dropout, rng))
            prev = h
        layers.append(Linear(prev, out_features, rng=rng))
        self.net = Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


def _token_ids(idx: Any) -> np.ndarray:
    """Índices de tokens como int64. Um valor fracionário é erro, não é truncado."""
    arr = idx.data if isinstance(idx, Tensor) else np.asarray(idx)
    if arr.dtype.kind == "f":
        if not np.all(np.isfinite(arr)) or not np.all(arr == np.floor(arr)):
            raise ValueError(
                "índices de tokens devem ser inteiros (valores fracionários não são aceitos)"
            )
    elif arr.dtype.kind not in "iub":
        raise TypeError(f"índices de tokens devem ser inteiros; recebeu dtype {arr.dtype}")
    return arr.astype(np.int64)


def _as_images(x: Tensor, channels: int) -> Tensor:
    """(N, C·H·W) com imagem quadrada → (N, C, H, W); 4D passa direto."""
    if x.ndim == 4:
        return x
    side = int(round(math.sqrt(x.shape[1] / channels)))
    if channels * side * side != x.shape[1]:
        raise ValueError(f"não dá para interpretar {x.shape} como imagens quadradas")
    return x.reshape(x.shape[0], channels, side, side)


class LeNet5(Module):
    """LeNet-5 (LeCun et al., 1998) com ReLU e max-pool, para imagens 28x28."""

    def __init__(self, num_classes: int = 10, in_channels: int = 1, rng: Generator = None) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.features = Sequential(
            Conv2d(in_channels, 6, 5, padding=2, rng=rng),
            ReLU(),
            MaxPool2d(2),  # 28 → 14
            Conv2d(6, 16, 5, rng=rng),
            ReLU(),
            MaxPool2d(2),  # 10 → 5
        )
        self.classifier = Sequential(
            Flatten(),
            Linear(16 * 5 * 5, 120, rng=rng),
            ReLU(),
            Linear(120, 84, rng=rng),
            ReLU(),
            Linear(84, num_classes, rng=rng),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.classifier(self.features(_as_images(x, self.in_channels)))


class BasicBlock(Module):
    """Bloco residual (He et al., 2016): conv3-BN-ReLU-conv3-BN + atalho, depois ReLU."""

    def __init__(
        self, in_channels: int, out_channels: int, stride: int = 1, rng: Generator = None
    ) -> None:
        super().__init__()
        self.conv1 = Conv2d(in_channels, out_channels, 3, stride, 1, bias=False, rng=rng)
        self.bn1 = BatchNorm2d(out_channels)
        self.conv2 = Conv2d(out_channels, out_channels, 3, 1, 1, bias=False, rng=rng)
        self.bn2 = BatchNorm2d(out_channels)
        if stride != 1 or in_channels != out_channels:
            self.shortcut: Module = Sequential(
                Conv2d(in_channels, out_channels, 1, stride, bias=False, rng=rng),
                BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = Identity()

    def forward(self, x: Tensor) -> Tensor:
        out = self.bn1(self.conv1(x)).relu()
        out = self.bn2(self.conv2(out))
        return (out + self.shortcut(x)).relu()


class ResNet(Module):
    """ResNet compacta: stem conv3 → estágios de BasicBlocks (stride 2 entre estágios)
    → average pooling global → Linear."""

    def __init__(
        self,
        blocks: Sequence[int] = (2, 2),
        channels: Sequence[int] = (16, 32),
        num_classes: int = 10,
        in_channels: int = 1,
        rng: Generator = None,
    ) -> None:
        super().__init__()
        if len(blocks) != len(channels) or not blocks:
            raise ValueError("blocks e channels devem ter o mesmo tamanho (>= 1)")
        self.in_channels = in_channels
        self.stem = Sequential(
            Conv2d(in_channels, channels[0], 3, padding=1, bias=False, rng=rng),
            BatchNorm2d(channels[0]),
            ReLU(),
        )
        layers = []
        prev = channels[0]
        for stage, (n, ch) in enumerate(zip(blocks, channels)):
            for j in range(n):
                stride = 2 if (j == 0 and stage > 0) else 1
                layers.append(BasicBlock(prev, ch, stride, rng))
                prev = ch
        self.layers = Sequential(*layers)
        self.pool = AdaptiveAvgPool2d(1)
        self.fc = Linear(prev, num_classes, rng=rng)

    def forward(self, x: Tensor) -> Tensor:
        h = self.layers(self.stem(_as_images(x, self.in_channels)))
        return self.fc(self.pool(h).flatten(1))


class Autoencoder(Module):
    """Autoencoder MLP: comprime a entrada em ``latent`` dimensões e reconstrói em [0, 1]."""

    def __init__(self, in_features: int, hidden: int, latent: int, rng: Generator = None) -> None:
        super().__init__()
        self.encoder = Sequential(Linear(in_features, hidden, rng=rng), ReLU(),
                                  Linear(hidden, latent, rng=rng))  # fmt: skip
        self.decoder = Sequential(Linear(latent, hidden, rng=rng), ReLU(),
                                  Linear(hidden, in_features, rng=rng), Sigmoid())  # fmt: skip

    def encode(self, x: Tensor) -> Tensor:
        return self.encoder(x)

    def decode(self, z: Tensor) -> Tensor:
        return self.decoder(z)

    def forward(self, x: Tensor) -> Tensor:
        return self.decode(self.encode(x))


class VAE(Module):
    """Autoencoder variacional (Kingma & Welling, 2014) com o truque da reparametrização.

    ``forward`` devolve ``(logits da reconstrução, μ, log σ²)``; use ``VAE.loss``
    (BCE por amostra + β·KL) para treinar e ``sample`` para gerar.
    """

    def __init__(self, in_features: int, hidden: int, latent: int, rng: Generator = None) -> None:
        super().__init__()
        self.latent = latent
        self.rng = rng
        self.encoder = Sequential(Linear(in_features, hidden, rng=rng), ReLU())
        self.fc_mu = Linear(hidden, latent, rng=rng)
        self.fc_logvar = Linear(hidden, latent, rng=rng)
        self.decoder = Sequential(Linear(latent, hidden, rng=rng), ReLU(),
                                  Linear(hidden, in_features, rng=rng))  # fmt: skip

    def encode(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu: Tensor, logvar: Tensor) -> Tensor:
        """z = μ + σ·ε com ε ~ N(0, I) em treino; z = μ em avaliação."""
        if not self.training:
            return mu
        g = self.rng if self.rng is not None else get_rng()
        eps = Tensor(g.standard_normal(mu.shape), dtype=mu.dtype)
        return mu + (logvar * 0.5).exp() * eps

    def decode(self, z: Tensor, logits: bool = False) -> Tensor:
        out = self.decoder(z)
        return out if logits else out.sigmoid()

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        mu, logvar = self.encode(x)
        return self.decode(self.reparameterize(mu, logvar), logits=True), mu, logvar

    @staticmethod
    def loss(
        recon_logits: Tensor, x: Union[Tensor, np.ndarray], mu: Tensor, logvar: Tensor,
        beta: float = 1.0,
    ) -> Tensor:  # fmt: skip
        """ELBO negativo médio por amostra: BCE(reconstrução) + β·KL(q(z|x) ‖ N(0, I))."""
        n = recon_logits.shape[0]
        rec = F.binary_cross_entropy_with_logits(recon_logits, x, reduction="sum") / n
        kl = (logvar.exp() + mu * mu - logvar - 1.0).sum() * 0.5 / n
        return rec + kl * beta

    def sample(self, n: int, rng: Generator = None) -> np.ndarray:
        """Gera ``n`` amostras decodificando z ~ N(0, I)."""
        g = rng if rng is not None else get_rng()
        with no_grad():
            return self.decode(Tensor(g.standard_normal((n, self.latent)))).data


class GPT(Module):
    """Modelo de linguagem decoder-only (Radford et al., 2018/2019) em miniatura.

    Embedding de tokens + embedding de posições aprendido → ``n_layers`` blocos
    Transformer pré-norm com atenção **causal** → LayerNorm → projeção no vocabulário.
    """

    def __init__(
        self,
        vocab_size: int,
        block_size: int,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        dim_feedforward: Optional[int] = None,
        dropout: float = 0.0,
        rng: Generator = None,
    ) -> None:
        super().__init__()
        if min(vocab_size, block_size, n_layers) < 1:
            raise ValueError("vocab_size, block_size e n_layers devem ser >= 1")
        self.vocab_size, self.block_size = vocab_size, block_size
        self.tok_emb = Embedding(vocab_size, d_model, rng=rng)
        self.pos_emb = Embedding(block_size, d_model, rng=rng)
        init.normal_(self.tok_emb.weight, 0.0, 0.02, rng=rng)  # escala do GPT-2
        init.normal_(self.pos_emb.weight, 0.0, 0.02, rng=rng)
        ff = dim_feedforward if dim_feedforward is not None else 4 * d_model
        self.blocks = ModuleList(
            [
                TransformerEncoderLayer(
                    d_model,
                    n_heads,
                    ff,
                    dropout,
                    "gelu",
                    batch_first=True,
                    norm_first=True,
                    rng=rng,
                )  # fmt: skip
                for _ in range(n_layers)
            ]
        )
        self.ln_f = LayerNorm(d_model)
        self.head = Linear(d_model, vocab_size, rng=rng)
        # cabeça pequena (GPT-2): previsões iniciais ~uniformes, perda inicial ≈ log(vocab)
        init.normal_(self.head.weight, 0.0, 0.02, rng=rng)

    def forward(self, idx: Union[Tensor, np.ndarray]) -> Tensor:
        """``idx`` (N, T) inteiros → logits (N, T, vocab)."""
        tokens = Tensor(_token_ids(idx), dtype=np.int64)
        if tokens.ndim != 2:
            raise ValueError(f"GPT espera índices (N, T); recebeu shape={tokens.shape}")
        t = tokens.shape[1]
        if t > self.block_size:
            raise ValueError(f"sequência de {t} tokens excede block_size={self.block_size}")
        x = self.tok_emb(tokens) + self.pos_emb(np.arange(t))
        for block in self.blocks:
            x = block(x, is_causal=True)
        return self.head(self.ln_f(x))

    def loss(self, idx: Union[Tensor, np.ndarray], targets: Union[Tensor, np.ndarray]) -> Tensor:
        """Cross-entropy do próximo token, média sobre todas as posições."""
        logits = self(idx)
        y = targets.data if isinstance(targets, Tensor) else np.asarray(targets)
        return F.cross_entropy(logits.reshape(-1, self.vocab_size), y.reshape(-1))

    def generate(
        self,
        idx: Union[Tensor, np.ndarray, Sequence[int]],
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        rng: Generator = None,
    ) -> np.ndarray:
        """Continua as sequências ``idx`` token a token (autorregressivo)."""
        from minitorch.text import sample_next

        seq = _token_ids(idx)
        if seq.ndim == 1:
            seq = seq[None, :]
        was_training = self.training
        self.eval()
        try:
            for _ in range(max_new_tokens):
                with no_grad():
                    logits = self(seq[:, -self.block_size :]).data[:, -1, :]
                nxt = sample_next(logits, temperature, top_k, top_p, rng)
                seq = np.concatenate([seq, nxt[:, None]], axis=1)
        finally:
            self.train(was_training)
        return seq


class LMBlock(Module):
    """Bloco decoder "estilo LLaMA": pré-norm RMSNorm → GQA (RoPE) → RMSNorm → SwiGLU."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: Optional[int] = None,
        hidden: Optional[int] = None,
        dropout: float = 0.0,
        norm_eps: float = 1e-6,
        rope_base: float = 10_000.0,
        rng: Generator = None,
    ) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(d_model, norm_eps)
        self.attn = GroupedQueryAttention(
            d_model, n_heads, n_kv_heads, rope=True, rope_base=rope_base, dropout=dropout, rng=rng
        )
        self.mlp_norm = RMSNorm(d_model, norm_eps)
        self.mlp = SwiGLU(d_model, hidden, rng=rng)
        self.drop = Dropout(dropout, rng)

    def forward(self, x: Tensor, cache: Optional[KVCache] = None) -> Tensor:
        x = x + self.drop(self.attn(self.attn_norm(x), cache=cache))
        return x + self.drop(self.mlp(self.mlp_norm(x)))


class TransformerLM(Module):
    """Modelo de linguagem decoder-only com a receita dos LLMs atuais.

    RMSNorm, RoPE (sem embedding de posição aprendido), SwiGLU, atenção com
    grupos de K/V (``n_kv_heads``), pesos de entrada/saída compartilhados
    (``tie_weights``) e **KV-cache** na geração. ``max_seq_len`` é a janela de
    contexto usada em ``generate`` (o RoPE em si não tem limite).
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        n_kv_heads: Optional[int] = None,
        hidden: Optional[int] = None,
        max_seq_len: int = 256,
        dropout: float = 0.0,
        tie_weights: bool = True,
        rope_base: float = 10_000.0,
        rng: Generator = None,
    ) -> None:
        super().__init__()
        if min(vocab_size, n_layers, max_seq_len) < 1:
            raise ValueError("vocab_size, n_layers e max_seq_len devem ser >= 1")
        self.vocab_size, self.max_seq_len, self.tie_weights = vocab_size, max_seq_len, tie_weights
        self.tok_emb = Embedding(vocab_size, d_model, rng=rng)
        init.normal_(self.tok_emb.weight, 0.0, 0.02, rng=rng)
        self.blocks = ModuleList(
            [
                LMBlock(d_model, n_heads, n_kv_heads, hidden, dropout, rope_base=rope_base, rng=rng)
                for _ in range(n_layers)
            ]
        )
        self.norm = RMSNorm(d_model)
        if tie_weights:
            self.head = None  # type: ignore[assignment]
        else:
            self.head = Linear(d_model, vocab_size, bias=False, rng=rng)
            init.normal_(self.head.weight, 0.0, 0.02, rng=rng)

    def new_caches(self) -> List[KVCache]:
        """Um ``KVCache`` vazio por camada."""
        return [KVCache() for _ in self.blocks]

    def forward(
        self, idx: Union[Tensor, np.ndarray], caches: Optional[Sequence[KVCache]] = None
    ) -> Tensor:
        """``idx`` (N, T) → logits (N, T, vocab). Com ``caches``, T são só os tokens novos."""
        tokens = Tensor(_token_ids(idx), dtype=np.int64)
        if tokens.ndim != 2:
            raise ValueError(f"TransformerLM espera índices (N, T); recebeu shape={tokens.shape}")
        if caches is not None and len(caches) != len(self.blocks):
            raise ValueError(f"esperado {len(self.blocks)} caches; recebeu {len(caches)}")
        x = self.tok_emb(tokens)
        for i, block in enumerate(self.blocks):
            x = block(x, cache=None if caches is None else caches[i])
        x = self.norm(x)
        if self.tie_weights:
            return F.linear(x, self.tok_emb.weight)
        return self.head(x)

    def loss(self, idx: Union[Tensor, np.ndarray], targets: Union[Tensor, np.ndarray]) -> Tensor:
        logits = self(idx)
        y = targets.data if isinstance(targets, Tensor) else np.asarray(targets)
        return F.cross_entropy(logits.reshape(-1, self.vocab_size), y.reshape(-1))

    def generate(
        self,
        idx: Union[Tensor, np.ndarray, Sequence[int]],
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        rng: Generator = None,
        use_cache: bool = True,
    ) -> np.ndarray:
        """Geração autorregressiva. Com ``use_cache`` cada passo processa só o token
        novo; quando a sequência passa de ``max_seq_len`` o contexto desliza e o cache
        é refeito a partir da janela (resultado idêntico ao da geração sem cache)."""
        from minitorch.text import sample_next

        seq = _token_ids(idx)
        if seq.ndim == 1:
            seq = seq[None, :]
        was_training = self.training
        self.eval()
        caches: Optional[List[KVCache]] = None
        try:
            with no_grad():
                for _ in range(max_new_tokens):
                    window = seq[:, -self.max_seq_len :]
                    if not use_cache:
                        logits = self(window).data[:, -1, :]
                    elif (
                        caches is None
                        or window.shape[1] < seq.shape[1]
                        or caches[0].length >= self.max_seq_len
                    ):
                        caches = self.new_caches()
                        logits = self(window, caches).data[:, -1, :]
                    else:
                        logits = self(window[:, -1:], caches).data[:, -1, :]
                    nxt = sample_next(logits, temperature, top_k, top_p, rng)
                    seq = np.concatenate([seq, nxt[:, None]], axis=1)
        finally:
            self.train(was_training)
        return seq


class _UNetConvBlock(Module):
    """Duas convoluções 3x3 com BatchNorm e GELU (bloco U-Net)."""

    def __init__(self, in_channels: int, out_channels: int, rng: Generator = None) -> None:
        super().__init__()
        self.layers = Sequential(
            Conv2d(in_channels, out_channels, 3, padding="same", rng=rng),
            BatchNorm2d(out_channels),
            GELU(),
            Conv2d(out_channels, out_channels, 3, padding="same", rng=rng),
            BatchNorm2d(out_channels),
            GELU(),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.layers(x)


class UNet(Module):
    """U-Net compacto para segmentação semântica em imagens NCHW.

    Implementa caminho contrativo e expansivo com conexões de salto. Para manter
    o alinhamento espacial exato, altura e largura precisam ser divisíveis por
    ``2 ** depth``. O modelo devolve logits (não aplica sigmoid/softmax), para
    combinar diretamente com ``BCEWithLogitsLoss`` ou ``CrossEntropyLoss``.
    """

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 1,
        base_channels: int = 32,
        depth: int = 3,
        rng: Generator = None,
    ) -> None:
        super().__init__()
        if min(in_channels, num_classes, base_channels, depth) < 1:
            raise ValueError("in_channels, num_classes, base_channels e depth devem ser >= 1")
        self.in_channels, self.num_classes = in_channels, num_classes
        self.base_channels, self.depth = base_channels, depth
        channels = [base_channels * (2**i) for i in range(depth)]
        self.down_blocks = ModuleList()
        self.pools = ModuleList()
        previous = in_channels
        for width in channels:
            self.down_blocks.append(_UNetConvBlock(previous, width, rng))
            self.pools.append(MaxPool2d(2))
            previous = width
        self.bottleneck = _UNetConvBlock(channels[-1], channels[-1] * 2, rng)
        self.upconvs = ModuleList()
        self.up_blocks = ModuleList()
        previous = channels[-1] * 2
        for width in reversed(channels):
            self.upconvs.append(ConvTranspose2d(previous, width, 2, stride=2, rng=rng))
            self.up_blocks.append(_UNetConvBlock(width * 2, width, rng))
            previous = width
        self.head = Conv2d(base_channels, num_classes, 1, rng=rng)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 4 or x.shape[1] != self.in_channels:
            raise ValueError(
                f"UNet espera (N, {self.in_channels}, H, W); recebeu {x.shape}"
            )
        divisor = 2**self.depth
        if x.shape[-2] % divisor or x.shape[-1] % divisor:
            raise ValueError(
                f"UNet depth={self.depth} exige H/W divisíveis por {divisor}; recebeu {x.shape[-2:]}"
            )
        skips = []
        for block, pool in zip(self.down_blocks, self.pools):
            x = block(x)
            skips.append(x)
            x = pool(x)
        x = self.bottleneck(x)
        for upconv, block, skip in zip(self.upconvs, self.up_blocks, reversed(skips)):
            x = upconv(x)
            if x.shape[-2:] != skip.shape[-2:]:
                raise RuntimeError(
                    f"UNet desalinhou skip {skip.shape[-2:]} e decoder {x.shape[-2:]}"
                )
            x = block(cat([skip, x], axis=1))
        return self.head(x)

    def extra_repr(self) -> str:
        return (
            f"in_channels={self.in_channels}, num_classes={self.num_classes}, "
            f"base_channels={self.base_channels}, depth={self.depth}"
        )


class VisionTransformer(Module):
    """Vision Transformer para classificação de imagens pequenas/médias.

    Projeta patches por convolução, adiciona token de classe e embeddings de
    posição aprendidos, aplica blocos Transformer pré-norm e classifica o token
    ``[CLS]``. Não inclui pesos pré-treinados; é um modelo didático treinável do zero.
    """

    def __init__(
        self,
        image_size: Union[int, Tuple[int, int]] = 32,
        patch_size: Union[int, Tuple[int, int]] = 4,
        in_channels: int = 3,
        num_classes: int = 10,
        embed_dim: int = 192,
        depth: int = 6,
        num_heads: int = 3,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        rng: Generator = None,
    ) -> None:
        super().__init__()
        if isinstance(image_size, int):
            image_size = (image_size, image_size)
        if isinstance(patch_size, int):
            patch_size = (patch_size, patch_size)
        if len(image_size) != 2 or len(patch_size) != 2:
            raise ValueError("image_size e patch_size devem ter duas dimensões")
        if min(image_size) < 1 or min(patch_size) < 1:
            raise ValueError("image_size e patch_size devem ser positivos")
        if any(i % p for i, p in zip(image_size, patch_size)):
            raise ValueError("image_size deve ser divisível por patch_size")
        if min(in_channels, num_classes, embed_dim, depth, num_heads) < 1:
            raise ValueError("dimensões do VisionTransformer devem ser >= 1")
        if embed_dim % num_heads:
            raise ValueError("embed_dim deve ser divisível por num_heads")
        if not np.isfinite(mlp_ratio) or mlp_ratio <= 0:
            raise ValueError("mlp_ratio deve ser finito e > 0")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout deve estar em [0, 1)")
        self.image_size, self.patch_size = tuple(image_size), tuple(patch_size)
        self.in_channels, self.num_classes = in_channels, num_classes
        self.embed_dim, self.depth, self.num_heads = embed_dim, depth, num_heads
        rng = rng if rng is not None else get_rng()
        self.patch_embed = PatchEmbedding(in_channels, embed_dim, patch_size, rng=rng)
        n_patches = (image_size[0] // patch_size[0]) * (image_size[1] // patch_size[1])
        self.class_token = Parameter(rng.normal(0.0, 0.02, size=(1, 1, embed_dim)), "class_token")
        self.position_embedding = Parameter(
            rng.normal(0.0, 0.02, size=(1, n_patches + 1, embed_dim)), "position_embedding"
        )
        self.embedding_dropout = Dropout(dropout, rng)
        hidden = max(1, int(round(embed_dim * mlp_ratio)))
        self.blocks = ModuleList(
            [
                TransformerEncoderLayer(
                    embed_dim, num_heads, hidden, dropout, activation="gelu",
                    batch_first=True, norm_first=True, rng=rng
                )
                for _ in range(depth)
            ]
        )
        self.norm = LayerNorm(embed_dim)
        self.head = Linear(embed_dim, num_classes, rng=rng)

    def forward(self, images: Tensor) -> Tensor:
        if images.shape[-2:] != self.image_size:
            raise ValueError(
                f"VisionTransformer espera imagem {self.image_size}; recebeu {images.shape[-2:]}"
            )
        patches = self.patch_embed(images)
        cls = self.class_token.expand(images.shape[0], 1, self.embed_dim)
        tokens = cat([cls, patches], axis=1) + self.position_embedding
        tokens = self.embedding_dropout(tokens)
        for block in self.blocks:
            tokens = block(tokens)
        return self.head(self.norm(tokens[:, 0]))

    def extra_repr(self) -> str:
        return (
            f"image_size={self.image_size}, patch_size={self.patch_size}, "
            f"embed_dim={self.embed_dim}, depth={self.depth}, num_heads={self.num_heads}"
        )


class MobileNetV2(Module):
    """MobileNetV2 para classificação NCHW com blocos inverted-residual.

    A arquitetura usa convolução depthwise e projeção pointwise para reduzir
    operações em relação a convoluções densas. ``width_mult`` reduz/aumenta os
    canais; a implementação é didática em NumPy e não inclui pesos pré-treinados.
    """

    def __init__(
        self,
        num_classes: int = 1000,
        in_channels: int = 3,
        width_mult: float = 0.5,
        dropout: float = 0.2,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        super().__init__()
        if num_classes < 1 or in_channels < 1:
            raise ValueError("num_classes e in_channels devem ser >= 1")
        if not np.isfinite(width_mult) or width_mult <= 0:
            raise ValueError("width_mult deve ser finito e > 0")
        if not np.isfinite(dropout) or not 0.0 <= dropout < 1.0:
            raise ValueError("dropout deve estar em [0, 1)")
        rng = rng if rng is not None else get_rng()

        def make_divisible(v: float) -> int:
            # regra do torchvision _make_divisible: arredonda a 8 e, se cair abaixo de
            # 90% do valor original, soma 8
            new_v = max(8, int(v + 4) // 8 * 8)
            return new_v + 8 if new_v < 0.9 * v else new_v

        def channels(value: int) -> int:
            return make_divisible(value * width_mult)

        stem = channels(32)
        self.stem = Sequential(
            Conv2d(in_channels, stem, 3, stride=2, padding=1, bias=False, rng=rng),
            BatchNorm2d(stem),
            ReLU6(),
        )
        # (expansion, canais de saída base, repetições, stride inicial)
        settings = (
            (1, 16, 1, 1),
            (6, 24, 2, 2),
            (6, 32, 3, 2),
            (6, 64, 4, 2),
            (6, 96, 3, 1),
            (6, 160, 3, 2),
            (6, 320, 1, 1),
        )
        blocks = []
        current = stem
        for expansion, base_out, repeats, first_stride in settings:
            output = channels(base_out)
            for repeat in range(repeats):
                stride = first_stride if repeat == 0 else 1
                blocks.append(InvertedResidual(current, output, stride, expansion, rng))
                current = output
        self.blocks = Sequential(*blocks)
        # como no torchvision: o último canal só cresce com width_mult > 1 (sem escalar de novo)
        final_channels = make_divisible(1280 * max(1.0, width_mult))
        self.head = Sequential(
            Conv2d(current, final_channels, 1, bias=False, rng=rng),
            BatchNorm2d(final_channels),
            ReLU6(),
            AdaptiveAvgPool2d(1),
        )
        self.dropout = Dropout(dropout, rng)
        self.classifier = Linear(final_channels, num_classes, rng=rng)
        self.in_channels, self.num_classes, self.width_mult = in_channels, num_classes, width_mult

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 4 or x.shape[1] != self.in_channels:
            raise ValueError(
                f"MobileNetV2 espera (N, {self.in_channels}, H, W); recebeu {x.shape}"
            )
        x = self.head(self.blocks(self.stem(x)))
        x = x.reshape(x.shape[0], -1)
        return self.classifier(self.dropout(x))

    def extra_repr(self) -> str:
        return (
            f"in_channels={self.in_channels}, num_classes={self.num_classes}, "
            f"width_mult={self.width_mult}"
        )
