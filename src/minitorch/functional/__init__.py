"""Operações funcionais de alto nível (estilo ``torch.nn.functional``).

Tudo aqui é diferenciável pela fita do MiniTorch. Parte das operações é
composição de primitivas do ``Tensor`` (o autograd deriva sozinho); outra parte
é ``Function`` dedicada, numericamente mais estável ou mais rápida
(cross-entropy, BCE, convolução, pooling, GELU, embedding...).

Organização: ``activation``, ``loss``, ``basic`` (álgebra, distâncias, dropout,
padding, embedding), ``conv`` (convolução, pooling, interpolação),
``normalization`` e ``attention``.
"""

from minitorch.functional._utils import _check_reduction, _reduce
from minitorch.functional.activation import (
    _erf,
    elu,
    gelu,
    glu,
    gumbel_softmax,
    hardsigmoid,
    hardswish,
    hardtanh,
    leaky_relu,
    log_softmax,
    logsigmoid,
    mish,
    prelu,
    relu,
    relu6,
    selu,
    sigmoid,
    silu,
    softmax,
    softplus,
    softsign,
    tanh,
)
from minitorch.functional.attention import _attention, scaled_dot_product_attention
from minitorch.functional.basic import (
    bilinear,
    cosine_similarity,
    dropout,
    embedding,
    linear,
    matmul,
    normalize,
    one_hot,
    pad,
    pairwise_distance,
)
from minitorch.functional.conv import (
    adaptive_avg_pool2d,
    adaptive_max_pool2d,
    avg_pool1d,
    avg_pool2d,
    conv1d,
    conv2d,
    conv_transpose2d,
    interpolate,
    max_pool1d,
    max_pool2d,
    pixel_shuffle,
    pixel_unshuffle,
)
from minitorch.functional.graph import (
    scatter_add,
    scatter_max,
    scatter_mean,
    segment_softmax,
)
from minitorch.functional.loss import (
    binary_cross_entropy,
    binary_cross_entropy_with_logits,
    cosine_embedding_loss,
    cross_entropy,
    gaussian_nll_loss,
    hinge_embedding_loss,
    huber_loss,
    kl_div,
    l1_loss,
    margin_ranking_loss,
    mse_loss,
    multi_margin_loss,
    nll_loss,
    poisson_nll_loss,
    sigmoid_focal_loss,
    smooth_l1_loss,
    triplet_margin_loss,
)
from minitorch.functional.normalization import (
    batch_norm,
    group_norm,
    instance_norm,
    layer_norm,
    rms_norm,
)

__all__ = [
    # ativações
    "relu",
    "relu6",
    "leaky_relu",
    "prelu",
    "elu",
    "selu",
    "gelu",
    "silu",
    "mish",
    "sigmoid",
    "hardsigmoid",
    "hardswish",
    "hardtanh",
    "tanh",
    "softsign",
    "softplus",
    "logsigmoid",
    "glu",
    "gumbel_softmax",
    "softmax",
    "log_softmax",
    # básicas
    "matmul",
    "linear",
    "bilinear",
    "cosine_similarity",
    "pairwise_distance",
    "normalize",
    "one_hot",
    "dropout",
    "pad",
    "embedding",
    # perdas
    "cross_entropy",
    "nll_loss",
    "binary_cross_entropy",
    "binary_cross_entropy_with_logits",
    "sigmoid_focal_loss",
    "mse_loss",
    "l1_loss",
    "smooth_l1_loss",
    "huber_loss",
    "kl_div",
    "gaussian_nll_loss",
    "poisson_nll_loss",
    "margin_ranking_loss",
    "hinge_embedding_loss",
    "cosine_embedding_loss",
    "triplet_margin_loss",
    "multi_margin_loss",
    # convolução / pooling / interpolação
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
    # normalização
    "batch_norm",
    "layer_norm",
    "rms_norm",
    "group_norm",
    "instance_norm",
    # atenção
    "scaled_dot_product_attention",
    # grafos
    "scatter_add",
    "scatter_mean",
    "scatter_max",
    "segment_softmax",
]

# utilitários internos usados por nn (não fazem parte da API pública)
_internal = (_check_reduction, _reduce, _erf, _attention)
