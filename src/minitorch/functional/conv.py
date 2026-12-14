"""Convolução (1D/2D, dilatada, agrupada, transposta), pooling e interpolação.

Tudo é baseado em **im2col**: as janelas da entrada viram linhas de uma matriz e a
convolução vira um único ``matmul``; o backward usa o adjunto (``col2im``).
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np

from minitorch.functional._utils import IntPair, _pair
from minitorch.tensor import Function, Tensor, _wrap, cat, einsum, stack

__all__ = [
    "conv1d",
    "conv2d",
    "conv_transpose2d",
    "max_pool1d",
    "avg_pool1d",
    "max_pool2d",
    "avg_pool2d",
    "adaptive_avg_pool2d",
    "adaptive_max_pool2d",
    "interpolate",
    "pixel_shuffle",
    "pixel_unshuffle",
]

Padding = Union[IntPair, str]


def _im2col(
    x: np.ndarray,
    kh: int,
    kw: int,
    stride: IntPair,
    out_h: int,
    out_w: int,
    dilation: IntPair = 1,
) -> np.ndarray:
    """Janelas (N, C, H, W) → matriz (N·out_h·out_w, C·kh·kw)."""
    sh, sw = _pair(stride)
    dh, dw = _pair(dilation)
    n, c = x.shape[0], x.shape[1]
    cols = np.zeros((n, out_h, out_w, c, kh, kw), dtype=x.dtype)
    for i in range(kh):
        hi = i * dh
        for j in range(kw):
            wj = j * dw
            cols[:, :, :, :, i, j] = x[
                :, :, hi : hi + sh * out_h : sh, wj : wj + sw * out_w : sw
            ].transpose(0, 2, 3, 1)
    return cols.reshape(n * out_h * out_w, -1)


def _col2im(
    cols: np.ndarray,
    n: int,
    c: int,
    h: int,
    w: int,
    kh: int,
    kw: int,
    stride: IntPair,
    out_h: int,
    out_w: int,
    dilation: IntPair = 1,
) -> np.ndarray:
    """Adjunto de ``_im2col``: soma as janelas de volta em (N, C, H, W)."""
    sh, sw = _pair(stride)
    dh, dw = _pair(dilation)
    cols_r = cols.reshape(n, out_h, out_w, c, kh, kw)
    x = np.zeros((n, c, h, w), dtype=cols.dtype)
    for i in range(kh):
        hi = i * dh
        for j in range(kw):
            wj = j * dw
            x[:, :, hi : hi + sh * out_h : sh, wj : wj + sw * out_w : sw] += cols_r[
                :, :, :, :, i, j
            ].transpose(0, 3, 1, 2)
    return x


def _check_nchw(x: Tensor, name: str) -> None:
    if x.data.ndim != 4:
        raise ValueError(f"{name} espera entrada NCHW (4D); recebeu shape={x.data.shape}")


# ------------------------------------------------------------- convolução
class Conv2d(Function):
    """Convolução 2D (stride, padding e dilation por eixo) via im2col + matmul."""

    @classmethod
    def apply(
        cls,
        x: Tensor,
        weight: Tensor,
        bias: Optional[Tensor],
        stride: Tuple[int, int],
        padding: Tuple[int, int],
        dilation: Tuple[int, int] = (1, 1),
    ) -> Tensor:
        parents = (x, weight) if bias is None else (x, weight, bias)
        ctx = cls(*parents)
        _check_nchw(x, "conv2d")
        n, c_in, h, w = x.data.shape
        c_out, c_in_w, kh, kw = weight.data.shape
        if c_in != c_in_w:
            raise ValueError(f"canais incompatíveis: entrada={c_in}, pesos={c_in_w}")
        (sh, sw), (ph, pw), (dh, dw) = stride, padding, dilation
        if min(sh, sw, dh, dw) < 1 or min(ph, pw) < 0:
            raise ValueError(
                f"stride/dilation devem ser >= 1 e padding >= 0 "
                f"(stride={stride}, padding={padding}, dilation={dilation})"
            )
        xp = np.pad(x.data, ((0, 0), (0, 0), (ph, ph), (pw, pw))) if (ph or pw) else x.data
        eff_h, eff_w = dh * (kh - 1) + 1, dw * (kw - 1) + 1
        if xp.shape[2] < eff_h or xp.shape[3] < eff_w:
            raise ValueError(
                f"kernel {eff_h}x{eff_w} maior que a entrada {xp.shape[2]}x{xp.shape[3]}"
            )
        out_h = (xp.shape[2] - eff_h) // sh + 1
        out_w = (xp.shape[3] - eff_w) // sw + 1
        cols = _im2col(xp, kh, kw, stride, out_h, out_w, dilation)  # (N*oh*ow, C*kh*kw)
        out = cols @ weight.data.reshape(c_out, -1).T  # (N*oh*ow, C_out)
        if bias is not None:
            out = out + bias.data.reshape(1, -1)
        out = out.reshape(n, out_h, out_w, c_out).transpose(0, 3, 1, 2)
        ctx.save_for_backward(
            x.data.shape,
            weight.data,
            bias is not None,
            stride,
            padding,
            dilation,
            cols,
            out_h,
            out_w,
        )
        return _wrap(out, ctx, parents)

    def backward(self, grad: np.ndarray) -> Tuple[Optional[np.ndarray], ...]:
        (x_shape, weight, has_bias, stride, padding, dilation, cols, out_h, out_w) = self.saved
        n, c_in, h, w = x_shape
        c_out, _, kh, kw = weight.shape
        ph, pw = padding
        g = grad.transpose(0, 2, 3, 1).reshape(-1, c_out)  # (N*oh*ow, C_out)
        need = self.needs_input_grad
        dw = (g.T @ cols).reshape(weight.shape) if need[1] else None
        dx = None
        if need[0]:
            dcols = g @ weight.reshape(c_out, -1)  # (N*oh*ow, C*kh*kw)
            dx_pad = _col2im(
                dcols, n, c_in, h + 2 * ph, w + 2 * pw, kh, kw, stride, out_h, out_w, dilation
            )
            dx = dx_pad[:, :, ph : ph + h, pw : pw + w]
        if has_bias:
            return dx, dw, (g.sum(axis=0) if need[2] else None)
        return dx, dw


def _resolve_padding(
    padding: Padding, weight_hw: Tuple[int, int], stride: Tuple[int, int], dilation: Tuple[int, int]
) -> Tuple[int, int]:
    if isinstance(padding, str):
        if padding == "valid":
            return (0, 0)
        if padding == "same":
            if stride != (1, 1):
                raise ValueError("padding='same' exige stride=1")
            eff = (dilation[0] * (weight_hw[0] - 1), dilation[1] * (weight_hw[1] - 1))
            if eff[0] % 2 or eff[1] % 2:
                raise ValueError("padding='same' exige kernel efetivo de tamanho ímpar")
            return (eff[0] // 2, eff[1] // 2)
        raise ValueError(f"padding deve ser int, par, 'same' ou 'valid'; recebeu {padding!r}")
    return _pair(padding, "padding")


def conv2d(
    x: Tensor,
    weight: Tensor,
    bias: Optional[Tensor] = None,
    stride: IntPair = 1,
    padding: Padding = 0,
    dilation: IntPair = 1,
    groups: int = 1,
) -> Tensor:
    """Convolução 2D NCHW. ``weight``: (C_out, C_in/groups, kH, kW).

    ``padding`` aceita int, par, ``"same"`` (stride 1) ou ``"valid"``; ``groups``
    divide canais em grupos independentes (``groups = C_in`` = convolução depthwise).
    """
    s, d = _pair(stride, "stride"), _pair(dilation, "dilation")
    if weight.ndim != 4:
        raise ValueError(f"conv2d espera pesos 4D; recebeu shape={weight.shape}")
    p = _resolve_padding(padding, (weight.shape[2], weight.shape[3]), s, d)
    if groups == 1:
        return Conv2d.apply(x, weight, bias, s, p, d)
    _check_nchw(x, "conv2d")
    c_in, c_out = x.shape[1], weight.shape[0]
    if groups < 1 or c_in % groups or c_out % groups:
        raise ValueError(f"C_in={c_in} e C_out={c_out} devem ser divisíveis por groups={groups}")
    if weight.shape[1] != c_in // groups:
        raise ValueError(f"pesos devem ter {c_in // groups} canais de entrada por grupo")
    xs = x.split(c_in // groups, axis=1)
    ws = weight.split(c_out // groups, axis=0)
    bs: List[Optional[Tensor]] = (
        list(bias.split(c_out // groups, axis=0)) if bias is not None else [None] * groups
    )
    return cat([Conv2d.apply(xi, wi, bi, s, p, d) for xi, wi, bi in zip(xs, ws, bs)], axis=1)


def conv1d(
    x: Tensor,
    weight: Tensor,
    bias: Optional[Tensor] = None,
    stride: int = 1,
    padding: Union[int, str] = 0,
    dilation: int = 1,
    groups: int = 1,
) -> Tensor:
    """Convolução 1D (N, C, L) com ``weight`` (C_out, C_in/groups, k): conv2d com altura 1."""
    if x.ndim != 3 or weight.ndim != 3:
        raise ValueError(
            f"conv1d espera entrada (N, C, L) e pesos 3D; recebeu {x.shape} e {weight.shape}"
        )
    pad = padding if isinstance(padding, str) else (0, int(padding))
    out = conv2d(x.unsqueeze(2), weight.unsqueeze(2), bias, (1, stride), pad, (1, dilation), groups)
    return out.squeeze(2)


class ConvTranspose2d(Function):
    """Convolução transposta (o adjunto da convolução): ``col2im(x · W)``."""

    @classmethod
    def apply(
        cls,
        x: Tensor,
        weight: Tensor,
        bias: Optional[Tensor],
        stride: Tuple[int, int],
        padding: Tuple[int, int],
        output_padding: Tuple[int, int],
    ) -> Tensor:
        parents = (x, weight) if bias is None else (x, weight, bias)
        ctx = cls(*parents)
        _check_nchw(x, "conv_transpose2d")
        n, c_in, h, w = x.data.shape
        c_in_w, c_out, kh, kw = weight.data.shape
        if c_in != c_in_w:
            raise ValueError(f"canais incompatíveis: entrada={c_in}, pesos={c_in_w}")
        (sh, sw), (ph, pw), (oph, opw) = stride, padding, output_padding
        if min(sh, sw) < 1 or min(ph, pw, oph, opw) < 0:
            raise ValueError("stride deve ser >= 1; padding e output_padding >= 0")
        if oph >= sh or opw >= sw:
            raise ValueError("output_padding deve ser menor que o stride")
        full_h, full_w = (h - 1) * sh + kh + oph, (w - 1) * sw + kw + opw
        out_h, out_w = full_h - 2 * ph, full_w - 2 * pw
        if out_h < 1 or out_w < 1:
            raise ValueError(f"padding grande demais: saída {out_h}x{out_w}")
        x_cols = x.data.transpose(0, 2, 3, 1).reshape(n * h * w, c_in)
        cols = x_cols @ weight.data.reshape(c_in, -1)  # (N*H*W, C_out*kh*kw)
        full = _col2im(cols, n, c_out, full_h, full_w, kh, kw, stride, h, w)
        out = full[:, :, ph : ph + out_h, pw : pw + out_w]
        if bias is not None:
            out = out + bias.data.reshape(1, -1, 1, 1)
        ctx.save_for_backward(
            x_cols, weight.data, bias is not None, stride, padding, (h, w), (full_h, full_w), n
        )
        return _wrap(np.ascontiguousarray(out), ctx, parents)

    def backward(self, grad: np.ndarray) -> Tuple[Optional[np.ndarray], ...]:
        x_cols, weight, has_bias, stride, (ph, pw), (h, w), (full_h, full_w), n = self.saved
        c_in, c_out, kh, kw = weight.shape
        g_full = np.zeros((n, c_out, full_h, full_w), dtype=grad.dtype)
        g_full[:, :, ph : ph + grad.shape[2], pw : pw + grad.shape[3]] = grad
        g_cols = _im2col(g_full, kh, kw, stride, h, w)  # (N*H*W, C_out*kh*kw)
        need = self.needs_input_grad
        dx = None
        if need[0]:
            dx = (g_cols @ weight.reshape(c_in, -1).T).reshape(n, h, w, c_in).transpose(0, 3, 1, 2)
        dw = (x_cols.T @ g_cols).reshape(weight.shape) if need[1] else None
        if has_bias:
            return dx, dw, (grad.sum(axis=(0, 2, 3)) if need[2] else None)
        return dx, dw


def conv_transpose2d(
    x: Tensor,
    weight: Tensor,
    bias: Optional[Tensor] = None,
    stride: IntPair = 1,
    padding: IntPair = 0,
    output_padding: IntPair = 0,
) -> Tensor:
    """Convolução transposta 2D ("deconvolução"); ``weight``: (C_in, C_out, kH, kW).

    Saída: (H-1)·stride - 2·padding + kernel + output_padding — aumenta a resolução.
    """
    return ConvTranspose2d.apply(
        x,
        weight,
        bias,
        _pair(stride, "stride"),
        _pair(padding, "padding"),
        _pair(output_padding, "output_padding"),
    )


# ---------------------------------------------------------------- pooling
def _pool_geometry(
    x: Tensor, kernel_size: IntPair, stride: Optional[IntPair], padding: IntPair, name: str
) -> Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int], int, int]:
    _check_nchw(x, name)
    kh, kw = _pair(kernel_size, "kernel_size")
    sh, sw = (kh, kw) if stride is None else _pair(stride, "stride")
    ph, pw = _pair(padding, "padding")
    if min(kh, kw, sh, sw) < 1 or min(ph, pw) < 0:
        raise ValueError(f"{name}: kernel_size/stride >= 1 e padding >= 0")
    if ph > kh // 2 or pw > kw // 2:
        raise ValueError(f"{name}: padding deve ser <= kernel_size // 2")
    hp, wp = x.shape[2] + 2 * ph, x.shape[3] + 2 * pw
    if hp < kh or wp < kw:
        raise ValueError(f"{name}: kernel {kh}x{kw} maior que a entrada {hp}x{wp}")
    return (kh, kw), (sh, sw), (ph, pw), (hp - kh) // sh + 1, (wp - kw) // sw + 1


class MaxPool2d(Function):
    @classmethod
    def apply(cls, x: Tensor, k: Tuple[int, int], s: Tuple[int, int], p: Tuple[int, int],
              out_h: int, out_w: int) -> Tensor:  # fmt: skip
        ctx = cls(x)
        n, c, h, w = x.data.shape
        (kh, kw), (ph, pw) = k, p
        xp = x.data
        if ph or pw:
            xp = np.pad(xp, ((0, 0), (0, 0), (ph, ph), (pw, pw)), constant_values=-np.inf)
        cols = _im2col(xp.reshape(n * c, 1, h + 2 * ph, w + 2 * pw), kh, kw, s, out_h, out_w)
        idx = cols.argmax(axis=1)
        out = cols[np.arange(cols.shape[0]), idx].reshape(n, c, out_h, out_w)
        ctx.save_for_backward(x.data.shape, idx, k, s, p, out_h, out_w)
        return _wrap(out, ctx, (x,))

    def backward(self, grad: np.ndarray) -> Tuple[np.ndarray]:
        (n, c, h, w), idx, (kh, kw), s, (ph, pw), out_h, out_w = self.saved
        dcols = np.zeros((idx.size, kh * kw), dtype=grad.dtype)
        dcols[np.arange(idx.size), idx] = grad.reshape(-1)
        hp, wp = h + 2 * ph, w + 2 * pw
        dx = _col2im(dcols, n * c, 1, hp, wp, kh, kw, s, out_h, out_w).reshape(n, c, hp, wp)
        return (dx[:, :, ph : ph + h, pw : pw + w],)


class AvgPool2d(Function):
    @classmethod
    def apply(cls, x: Tensor, k: Tuple[int, int], s: Tuple[int, int], p: Tuple[int, int],
              out_h: int, out_w: int) -> Tensor:  # fmt: skip
        ctx = cls(x)
        n, c, h, w = x.data.shape
        (kh, kw), (ph, pw) = k, p
        xp = np.pad(x.data, ((0, 0), (0, 0), (ph, ph), (pw, pw))) if (ph or pw) else x.data
        cols = _im2col(xp.reshape(n * c, 1, h + 2 * ph, w + 2 * pw), kh, kw, s, out_h, out_w)
        out = cols.mean(axis=1).reshape(n, c, out_h, out_w)
        ctx.save_for_backward(x.data.shape, k, s, p, out_h, out_w)
        return _wrap(out, ctx, (x,))

    def backward(self, grad: np.ndarray) -> Tuple[np.ndarray]:
        (n, c, h, w), (kh, kw), s, (ph, pw), out_h, out_w = self.saved
        dcols = np.repeat(grad.reshape(-1, 1) / (kh * kw), kh * kw, axis=1)
        hp, wp = h + 2 * ph, w + 2 * pw
        dx = _col2im(dcols, n * c, 1, hp, wp, kh, kw, s, out_h, out_w).reshape(n, c, hp, wp)
        return (dx[:, :, ph : ph + h, pw : pw + w],)


def max_pool2d(
    x: Tensor, kernel_size: IntPair, stride: Optional[IntPair] = None, padding: IntPair = 0
) -> Tensor:
    """Max pooling 2D (NCHW). ``stride`` padrão = ``kernel_size``."""
    k, s, p, oh, ow = _pool_geometry(x, kernel_size, stride, padding, "max_pool2d")
    return MaxPool2d.apply(x, k, s, p, oh, ow)


def avg_pool2d(
    x: Tensor, kernel_size: IntPair, stride: Optional[IntPair] = None, padding: IntPair = 0
) -> Tensor:
    """Average pooling 2D (NCHW); o padding conta como zero na média."""
    k, s, p, oh, ow = _pool_geometry(x, kernel_size, stride, padding, "avg_pool2d")
    return AvgPool2d.apply(x, k, s, p, oh, ow)


def _check_ncl(x: Tensor, name: str) -> None:
    if x.ndim != 3:
        raise ValueError(f"{name} espera entrada (N, C, L); recebeu shape={x.shape}")


def max_pool1d(
    x: Tensor, kernel_size: int, stride: Optional[int] = None, padding: int = 0
) -> Tensor:
    """Max pooling 1D sobre (N, C, L)."""
    _check_ncl(x, "max_pool1d")
    s = kernel_size if stride is None else stride
    return max_pool2d(x.unsqueeze(2), (1, kernel_size), (1, s), (0, padding)).squeeze(2)


def avg_pool1d(
    x: Tensor, kernel_size: int, stride: Optional[int] = None, padding: int = 0
) -> Tensor:
    """Average pooling 1D sobre (N, C, L)."""
    _check_ncl(x, "avg_pool1d")
    s = kernel_size if stride is None else stride
    return avg_pool2d(x.unsqueeze(2), (1, kernel_size), (1, s), (0, padding)).squeeze(2)


def _adaptive_bins(size_in: int, size_out: int) -> List[Tuple[int, int]]:
    """Intervalos [início, fim) de cada célula (mesma regra do PyTorch)."""
    return [
        ((i * size_in) // size_out, -(-((i + 1) * size_in) // size_out)) for i in range(size_out)
    ]


def _adaptive_pool2d(x: Tensor, output_size: IntPair, reduce: str) -> Tensor:
    _check_nchw(x, f"adaptive_{reduce}_pool2d")
    oh, ow = _pair(output_size, "output_size")
    n, c, h, w = x.shape
    if min(oh, ow) < 1:
        raise ValueError("output_size deve ser >= 1")
    if h % oh == 0 and w % ow == 0:  # caminho rápido: janelas exatas
        blocks = x.reshape(n, c, oh, h // oh, ow, w // ow)
        return blocks.mean(axis=(3, 5)) if reduce == "avg" else blocks.max(axis=(3, 5))
    cells = []
    for hs, he in _adaptive_bins(h, oh):
        for ws, we in _adaptive_bins(w, ow):
            win = x[:, :, hs:he, ws:we]
            cells.append(win.mean(axis=(2, 3)) if reduce == "avg" else win.max(axis=(2, 3)))
    return stack(cells, axis=-1).reshape(n, c, oh, ow)


def adaptive_avg_pool2d(x: Tensor, output_size: IntPair) -> Tensor:
    """Average pooling com saída de tamanho fixo (``1`` = pooling global)."""
    return _adaptive_pool2d(x, output_size, "avg")


def adaptive_max_pool2d(x: Tensor, output_size: IntPair) -> Tensor:
    """Max pooling com saída de tamanho fixo."""
    return _adaptive_pool2d(x, output_size, "max")


# ----------------------------------------------------------- interpolação
def _linear_weights(
    size_in: int, size_out: int, align_corners: bool, ratio: Optional[float] = None
) -> np.ndarray:
    """Matriz (saída, entrada) da interpolação linear 1D (fórmula do PyTorch)."""
    mat = np.zeros((size_out, size_in))
    for dst in range(size_out):
        if align_corners:
            src = dst * (size_in - 1) / (size_out - 1) if size_out > 1 else 0.0
        else:
            r = ratio if ratio is not None else size_in / size_out
            src = max((dst + 0.5) * r - 0.5, 0.0)
        i0 = min(int(math.floor(src)), size_in - 1)
        i1 = min(i0 + 1, size_in - 1)
        lam = src - i0
        mat[dst, i0] += 1.0 - lam
        mat[dst, i1] += lam
    return mat


def interpolate(
    x: Tensor,
    size: Optional[IntPair] = None,
    scale_factor: Optional[Union[float, Sequence[float]]] = None,
    mode: str = "nearest",
    align_corners: bool = False,
) -> Tensor:
    """Redimensiona (N, C, H, W) por ``size`` ou ``scale_factor`` ('nearest' ou 'bilinear').

    O bilinear é um produto por matrizes de interpolação (``einsum``), então é
    diferenciável de graça.
    """
    _check_nchw(x, "interpolate")
    if (size is None) == (scale_factor is None):
        raise ValueError("interpolate: informe exatamente um entre size e scale_factor")
    h, w = x.shape[2], x.shape[3]
    rh = rw = None  # com scale_factor, a razão é 1/scale_factor (como no PyTorch)
    if size is not None:
        oh, ow = _pair(size, "size")
    else:
        sf = (scale_factor, scale_factor) if np.isscalar(scale_factor) else tuple(scale_factor)
        oh, ow = int(math.floor(h * sf[0])), int(math.floor(w * sf[1]))
        rh, rw = 1.0 / sf[0], 1.0 / sf[1]
    if min(oh, ow) < 1:
        raise ValueError("interpolate: tamanho de saída deve ser >= 1")
    if mode == "nearest":
        ratio_h = rh if rh is not None else h / oh
        ratio_w = rw if rw is not None else w / ow
        rows = np.minimum(np.floor(np.arange(oh) * ratio_h), h - 1).astype(np.int64)
        cols = np.minimum(np.floor(np.arange(ow) * ratio_w), w - 1).astype(np.int64)
        return x.index_select(2, rows).index_select(3, cols)
    if mode == "bilinear":
        ah = Tensor(_linear_weights(h, oh, align_corners, rh), dtype=x.dtype)
        aw = Tensor(_linear_weights(w, ow, align_corners, rw), dtype=x.dtype)
        return einsum("ih,nchw,jw->ncij", ah, x, aw)
    raise ValueError(f"mode deve ser 'nearest' ou 'bilinear'; recebeu {mode!r}")


def pixel_shuffle(x: Tensor, upscale_factor: int) -> Tensor:
    """(N, C·r², H, W) → (N, C, H·r, W·r) (sub-pixel convolution, Shi et al., 2016)."""
    _check_nchw(x, "pixel_shuffle")
    r = upscale_factor
    n, c2, h, w = x.shape
    if c2 % (r * r):
        raise ValueError(f"pixel_shuffle: {c2} canais não é múltiplo de {r}²")
    c = c2 // (r * r)
    return x.reshape(n, c, r, r, h, w).permute(0, 1, 4, 2, 5, 3).reshape(n, c, h * r, w * r)


def pixel_unshuffle(x: Tensor, downscale_factor: int) -> Tensor:
    """Inverso do ``pixel_shuffle``: (N, C, H·r, W·r) → (N, C·r², H, W)."""
    _check_nchw(x, "pixel_unshuffle")
    r = downscale_factor
    n, c, hr, wr = x.shape
    if hr % r or wr % r:
        raise ValueError(f"pixel_unshuffle: {hr}x{wr} não é divisível por {r}")
    h, w = hr // r, wr // r
    return x.reshape(n, c, h, r, w, r).permute(0, 1, 3, 5, 2, 4).reshape(n, c * r * r, h, w)
