"""Otimizadores (estilo ``torch.optim``) e agendadores de taxa de aprendizado."""

from minitorch.optim import lr_scheduler, modern, swa_utils
from minitorch.optim.adagrad import Adagrad, Lion
from minitorch.optim.adafactor import Adafactor
from minitorch.optim.adam import Adam, Adamax, AdamW, NAdam, RAdam
from minitorch.optim.lbfgs import LBFGS
from minitorch.optim.optimizer import Optimizer
from minitorch.optim.rmsprop import Adadelta, RMSprop
from minitorch.optim.rprop import Rprop
from minitorch.optim.sgd import SGD
from minitorch.optim.wrappers import SAM, Lookahead

__all__ = [
    "Optimizer",
    "SGD",
    "Adam",
    "AdamW",
    "Adamax",
    "NAdam",
    "RAdam",
    "RMSprop",
    "Adadelta",
    "Adagrad",
    "Adafactor",
    "Lion",
    "Rprop",
    "LBFGS",
    "SAM",
    "Lookahead",
    "lr_scheduler",
    "modern",
    "swa_utils",
]
