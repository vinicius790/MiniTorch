"""Arquiteturas modernas, normalização reversível e métricas de séries temporais."""

from __future__ import annotations

import math
from typing import Any, Optional, Sequence, Tuple, Union

import numpy as np

from minitorch import functional as F
from minitorch.nn.container import ModuleList
from minitorch.nn.linear import Linear
from minitorch.nn.module import Module
from minitorch.nn.parameter import Parameter
from minitorch.nn.transformer import TransformerEncoder, TransformerEncoderLayer
from minitorch.tensor import Tensor, cat, get_default_dtype, get_rng

__all__ = [
    "RevIN",
    "MovingAvgDecomposition",
    "NLinear",
    "DLinear",
    "PatchTST",
    "pinball_loss",
    "smape",
    "mase",
]


class RevIN(Module):
    """Reversible Instance Normalization (Kim et al.) para séries ``(B, L, C)``."""

    def __init__(self, num_features: int, eps: float = 1e-5, affine: bool = True) -> None:
        super().__init__()
        if isinstance(num_features, bool) or not isinstance(num_features, int) or num_features < 1:
            raise ValueError("num_features deve ser um inteiro >= 1")
        if eps <= 0 or not math.isfinite(eps):
            raise ValueError("eps deve ser positivo e finito")
        self.num_features = num_features
        self.eps = float(eps)
        self.affine = bool(affine)
        dtype = get_default_dtype()
        if self.affine:
            self.affine_weight = Parameter(np.ones(num_features, dtype=dtype))
            self.affine_bias = Parameter(np.zeros(num_features, dtype=dtype))
        else:
            self.affine_weight = None
            self.affine_bias = None
        self._last_mean: Optional[Tensor] = None
        self._last_stdev: Optional[Tensor] = None

    def forward(
        self,
        x: Tensor,
        mode: str = "norm",
        stats: Optional[Tuple[Tensor, Tensor]] = None,
    ) -> Tensor:
        """Normaliza (``mode='norm'``) ou desnormaliza (``mode='denorm'``) ``x`` ``(B, L, C)``."""
        if x.ndim != 3 or x.shape[2] != self.num_features:
            raise ValueError(f"esperado shape (B, L, {self.num_features}); recebeu {x.shape}")
        if mode == "norm":
            mean = x.mean(axis=1, keepdims=True)
            centered = x - mean
            var = (centered * centered).mean(axis=1, keepdims=True)
            stdev = (var + self.eps).sqrt()
            self._last_mean = mean
            self._last_stdev = stdev
            y = centered / stdev
            if self.affine:
                y = y * self.affine_weight + self.affine_bias
            return y
        if mode == "denorm":
            if stats is not None:
                mean, stdev = stats
            else:
                if self._last_mean is None or self._last_stdev is None:
                    raise RuntimeError("chame mode='norm' antes de mode='denorm' ou informe stats")
                mean, stdev = self._last_mean, self._last_stdev
            y = x
            if self.affine:
                w = self.affine_weight
                safe_w = w + (w.data == 0).astype(w.data.dtype) * self.eps
                y = (y - self.affine_bias) / safe_w
            return y * stdev + mean
        raise ValueError(f"mode inválido: {mode!r}; use 'norm' ou 'denorm'")


class MovingAvgDecomposition(Module):
    """Decompõe série ``(B, L, C)`` em ``(seasonal, trend)`` via média móvel replicada."""

    def __init__(self, kernel_size: int = 5) -> None:
        super().__init__()
        if (
            isinstance(kernel_size, bool)
            or not isinstance(kernel_size, int)
            or kernel_size < 1
            or kernel_size % 2 == 0
        ):
            raise ValueError("kernel_size deve ser um inteiro ímpar >= 1")
        self.kernel_size = kernel_size

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        """Devolve ``(seasonal, trend)`` com ``seasonal + trend == x``."""
        if x.ndim != 3:
            raise ValueError(f"esperado tensor 3D (B, L, C); recebeu shape {x.shape}")
        if self.kernel_size == 1:
            trend = x
            return x - trend, trend
        pad = self.kernel_size // 2
        front = x[:, :1, :].expand(x.shape[0], pad, x.shape[2])
        back = x[:, -1:, :].expand(x.shape[0], pad, x.shape[2])
        padded = cat([front, x, back], axis=1)
        trend = F.avg_pool1d(
            padded.permute(0, 2, 1), kernel_size=self.kernel_size, stride=1
        ).permute(0, 2, 1)
        return x - trend, trend


class NLinear(Module):
    """Modelo NLinear (Zeng et al.): subtrai o último valor, projeta no tempo e soma de volta."""

    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        channels: int = 1,
        individual: bool = False,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        super().__init__()
        if seq_len < 1 or pred_len < 1 or channels < 1:
            raise ValueError("seq_len, pred_len e channels devem ser >= 1")
        g = get_rng() if rng is None else rng
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.channels = channels
        self.individual = bool(individual)
        if self.individual:
            self.linears = ModuleList([Linear(seq_len, pred_len, rng=g) for _ in range(channels)])
            self.linear = None
        else:
            self.linear = Linear(seq_len, pred_len, rng=g)
            self.linears = None

    def forward(self, x: Tensor) -> Tensor:
        """Prevê ``(B, pred_len, C)`` a partir de ``x`` ``(B, seq_len, C)``."""
        if x.ndim != 3 or x.shape[1] != self.seq_len or x.shape[2] != self.channels:
            raise ValueError(
                f"esperado shape (B, {self.seq_len}, {self.channels}); recebeu {x.shape}"
            )
        seq_last = x[:, -1:, :]
        shifted = x - seq_last
        if self.individual:
            parts = [
                self.linears[c](shifted[:, :, c]).unsqueeze(-1) for c in range(self.channels)
            ]
            out = cat(parts, axis=-1)
        else:
            out = self.linear(shifted.permute(0, 2, 1)).permute(0, 2, 1)
        return out + seq_last


class DLinear(Module):
    """Modelo DLinear: aplica projeções lineares separadas às componentes sazonal e de tendência."""

    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        kernel_size: int = 5,
        channels: int = 1,
        individual: bool = False,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        super().__init__()
        if seq_len < 1 or pred_len < 1 or channels < 1:
            raise ValueError("seq_len, pred_len e channels devem ser >= 1")
        g = get_rng() if rng is None else rng
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.channels = channels
        self.individual = bool(individual)
        self.decomposition = MovingAvgDecomposition(kernel_size)
        if self.individual:
            self.seasonal_linears = ModuleList(
                [Linear(seq_len, pred_len, rng=g) for _ in range(channels)]
            )
            self.trend_linears = ModuleList(
                [Linear(seq_len, pred_len, rng=g) for _ in range(channels)]
            )
            self.seasonal_linear = None
            self.trend_linear = None
        else:
            self.seasonal_linear = Linear(seq_len, pred_len, rng=g)
            self.trend_linear = Linear(seq_len, pred_len, rng=g)
            self.seasonal_linears = None
            self.trend_linears = None

    def forward(self, x: Tensor) -> Tensor:
        """Prevê ``(B, pred_len, C)`` somando as projeções sazonal e de tendência."""
        if x.ndim != 3 or x.shape[1] != self.seq_len or x.shape[2] != self.channels:
            raise ValueError(
                f"esperado shape (B, {self.seq_len}, {self.channels}); recebeu {x.shape}"
            )
        seasonal, trend = self.decomposition(x)
        if self.individual:
            s_parts = [
                self.seasonal_linears[c](seasonal[:, :, c]).unsqueeze(-1)
                for c in range(self.channels)
            ]
            t_parts = [
                self.trend_linears[c](trend[:, :, c]).unsqueeze(-1)
                for c in range(self.channels)
            ]
            return cat(s_parts, axis=-1) + cat(t_parts, axis=-1)
        s_out = self.seasonal_linear(seasonal.permute(0, 2, 1)).permute(0, 2, 1)
        t_out = self.trend_linear(trend.permute(0, 2, 1)).permute(0, 2, 1)
        return s_out + t_out


class PatchTST(Module):
    """Patch Time-Series Transformer independente por canal (Nie et al., ICLR 2023)."""

    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        channels: int = 1,
        patch_len: int = 8,
        stride: int = 4,
        d_model: int = 32,
        n_heads: int = 4,
        n_layers: int = 2,
        use_revin: bool = True,
        dropout: float = 0.0,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        super().__init__()
        if seq_len < patch_len or patch_len < 1 or stride < 1 or pred_len < 1 or channels < 1:
            raise ValueError("dimensões de série/patch inválidas para PatchTST")
        g = get_rng() if rng is None else rng
        dtype = get_default_dtype()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.channels = channels
        self.patch_len = patch_len
        self.stride = stride
        self.num_patches = (seq_len - patch_len) // stride + 1
        patch_idx = (
            np.arange(self.num_patches, dtype=np.int64)[:, None] * stride
            + np.arange(patch_len, dtype=np.int64)[None, :]
        )
        self.register_buffer("patch_idx", patch_idx)
        self.revin = RevIN(channels) if use_revin else None
        self.patch_proj = Linear(patch_len, d_model, rng=g)
        self.pos_emb = Parameter(
            (g.standard_normal((1, self.num_patches, d_model)) * 0.02).astype(dtype)
        )
        enc_layer = TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
            rng=g,
        )
        self.encoder = TransformerEncoder(enc_layer, num_layers=n_layers)
        self.head = Linear(self.num_patches * d_model, pred_len, rng=g)

    def forward(self, x: Tensor) -> Tensor:
        """Processa ``(B, seq_len, C)`` em patches temporais e prevê ``(B, pred_len, C)``."""
        if x.ndim != 3 or x.shape[1] != self.seq_len or x.shape[2] != self.channels:
            raise ValueError(
                f"esperado shape (B, {self.seq_len}, {self.channels}); recebeu {x.shape}"
            )
        h = self.revin(x, mode="norm") if self.revin is not None else x
        batch = h.shape[0]
        # (B, C, L) -> (B*C, num_patches, patch_len) em um único passo vetorizado
        hc = h.permute(0, 2, 1).reshape(batch * self.channels, self.seq_len)
        p_tensor = hc[:, self.patch_idx]
        tokens = self.patch_proj(p_tensor) + self.pos_emb
        encoded = self.encoder(tokens)
        flat = encoded.reshape(batch * self.channels, self.num_patches * tokens.shape[-1])
        pred = self.head(flat).reshape(batch, self.channels, self.pred_len).permute(0, 2, 1)
        return self.revin(pred, mode="denorm") if self.revin is not None else pred


def pinball_loss(
    pred: Tensor, target: Tensor, quantiles: Union[float, Sequence[float]] = 0.5
) -> Tensor:
    """Perda pinball (regressão quantílica) diferenciável para um ou múltiplos quantis."""
    if not isinstance(pred, Tensor):
        pred = Tensor(pred)
    if not isinstance(target, Tensor):
        target = Tensor(target, dtype=pred.data.dtype)
    if isinstance(quantiles, (int, float)) and not isinstance(quantiles, bool):
        q_val = float(quantiles)
        if not (0.0 < q_val < 1.0):
            raise ValueError("quantile deve estar estritamente em (0, 1)")
        diff = target - pred
        return (F.relu(diff) * q_val + F.relu(pred - target) * (1.0 - q_val)).mean()
    qs = [float(q) for q in quantiles]
    if not qs or any(not (0.0 < q < 1.0) for q in qs):
        raise ValueError("todos os quantis devem estar estritamente em (0, 1)")
    if pred.shape[-1] != len(qs):
        raise ValueError(
            f"última dimensão de pred ({pred.shape[-1]}) difere de len(quantiles) ({len(qs)})"
        )
    q_arr = Tensor(np.asarray(qs, dtype=pred.data.dtype), dtype=pred.data.dtype)
    tgt = target.unsqueeze(-1) if target.ndim == pred.ndim - 1 else target
    diff = tgt - pred
    return (F.relu(diff) * q_arr + F.relu(pred - tgt) * (1.0 - q_arr)).mean()


def smape(pred: Any, target: Any, eps: float = 1e-8) -> float:
    """Symmetric Mean Absolute Percentage Error em escala percentual ``[0, 200]``."""
    p = pred.data if isinstance(pred, Tensor) else np.asarray(pred, dtype=np.float64)
    y = target.data if isinstance(target, Tensor) else np.asarray(target, dtype=np.float64)
    if p.shape != y.shape:
        raise ValueError(f"shapes incompatíveis: {p.shape} vs {y.shape}")
    denom = np.abs(y) + np.abs(p) + eps
    return float(200.0 * np.mean(np.abs(y - p) / denom))


def mase(pred: Any, target: Any, insample: Any, seasonality: int = 1, eps: float = 1e-8) -> float:
    """Mean Absolute Scaled Error (Hyndman) relativo ao baseline ingênuo sazonal."""
    if isinstance(seasonality, bool) or not isinstance(seasonality, int) or seasonality < 1:
        raise ValueError("seasonality deve ser um inteiro >= 1")
    p = pred.data if isinstance(pred, Tensor) else np.asarray(pred, dtype=np.float64)
    y = target.data if isinstance(target, Tensor) else np.asarray(target, dtype=np.float64)
    ins = insample.data if isinstance(insample, Tensor) else np.asarray(insample, dtype=np.float64)
    if p.shape != y.shape:
        raise ValueError(f"shapes incompatíveis: {p.shape} vs {y.shape}")
    if ins.shape[0] <= seasonality:
        raise ValueError("insample precisa ter comprimento maior que seasonality")
    scale = float(np.mean(np.abs(ins[seasonality:] - ins[:-seasonality])))
    mae = float(np.mean(np.abs(y - p)))
    return float(mae / max(scale, eps))
