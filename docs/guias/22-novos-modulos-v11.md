# Guia 22 — Expansões avançadas (v11)

Este guia demonstra de forma autocontida os módulos avançados adicionados ao MiniTorch: álgebra linear diferenciável, otimizadores modernos, PEFT, diagnóstico, calibração/conforme, destilação, SSM/MoE, ConvNeXt, Flow Matching, PINNs, séries temporais, redes geométricas, alinhamento e otimização bayesiana.

## Álgebra linear, otimizadores modernos, PEFT e diagnóstico

```python
import numpy as np
import minitorch as mt
from minitorch import linalg, diagnostics
from minitorch.optim.modern import Muon
from minitorch.nn.peft import IA3Linear, trainable_parameter_summary

mt.manual_seed(0)
A = mt.Tensor(np.array([[4.0, 1.0], [1.0, 3.0]]), requires_grad=True)
b = mt.Tensor(np.array([1.0, 2.0]), requires_grad=True)
sol = linalg.solve(A, b)
(sol.sum() + linalg.logdet(A)).backward()
assert A.grad is not None and b.grad is not None

base = mt.nn.Linear(4, 3)
adapted = IA3Linear(base)
opt = Muon(adapted.parameters(), lr=1e-2)
x = mt.Tensor(np.ones((2, 4)))
adapted(x).sum().backward()
opt.step()
summary = trainable_parameter_summary(adapted)
report = diagnostics.gradient_flow_report(adapted)
assert summary["trainable_params"] == 3 and len(report) >= 1
```

## Calibração, predição conforme, avaliação e destilação

```python
from minitorch.uncertainty import TemperatureScaler, SplitConformalClassifier
from minitorch.evaluation import ndcg_score, psi_score, wasserstein_1d
from minitorch.distillation import distillation_loss

logits_s = mt.Tensor(np.array([[2.0, -1.0], [-0.5, 1.5]]), requires_grad=True)
logits_t = mt.Tensor(np.array([[2.5, -0.5], [-0.2, 1.8]]))
kd = distillation_loss(logits_s, logits_t, targets=np.array([0, 1]))
kd.backward()
assert kd.item() >= 0.0

scaler = TemperatureScaler()
probs = np.array([[0.8, 0.2], [0.1, 0.9], [0.7, 0.3], [0.2, 0.8]])
y = np.array([0, 1, 0, 1])
conf = SplitConformalClassifier(alpha=0.2)
conf.calibrate(probs, y)
assert len(conf.predict_sets(probs)) == 4
assert ndcg_score([3, 2, 0], [0.9, 0.8, 0.1]) > 0.99
assert psi_score([1, 2, 3, 4], [1, 2, 3, 4]) < 1e-6
assert abs(wasserstein_1d([0.0, 1.0], [2.0, 3.0]) - 2.0) < 1e-9
```

## SSM, MoE, ConvNeXt, Flow Matching, Alinhamento, PINNs, Séries, Geometria e BayesOpt

```python
from minitorch.nn.ssm import SelectiveSSM, SparseMoE
from minitorch.nn.attention_vision import ConvNeXtTiny, FeaturePyramidNeck
from minitorch.flow_matching import ConditionalFlowMatching, VelocityMLP
from minitorch.alignment import dpo_loss
from minitorch.pinn import PINNNet
from minitorch.nn.tabular import FTTransformer
from minitorch.timeseries import RevIN, PatchTST
from minitorch.nn.geometric import EGNNLayer, chamfer_distance
from minitorch.bayes_opt import BayesianOptimizer

ssm = SelectiveSSM(d_model=4, d_state=2)
moe = SparseMoE(d_model=4, d_ff=8, num_experts=2, top_k=1)
assert moe(ssm(mt.Tensor(np.ones((2, 3, 4))))).shape == (2, 3, 4)

cn = ConvNeXtTiny(in_channels=1, num_classes=2, dims=(4, 8), depths=(1, 1), patch_size=2, kernel_size=3)
fpn = FeaturePyramidNeck([4, 8], out_channels=4)
assert len(fpn(cn.extract_stages(mt.Tensor(np.ones((1, 1, 8, 8)))))) == 2

cfm = ConditionalFlowMatching()
v_net = VelocityMLP(dim=2, hidden_dim=8, depth=2)
assert cfm.loss(v_net, mt.Tensor(np.ones((4, 2)))).item() >= 0.0

loss_dpo, _, _ = dpo_loss(mt.Tensor([-1.0]), mt.Tensor([-2.0]), mt.Tensor([-1.5]), mt.Tensor([-1.5]))
assert loss_dpo.item() >= 0.0

u, du, d2u = PINNNet(1, 8, 1).forward_jet(mt.Tensor(np.array([[0.5]])))
assert u.shape == (1, 1) and d2u.shape == (1, 1, 1)
assert FTTransformer(2, d_token=8, n_heads=2, n_layers=1, n_classes=2)(mt.Tensor(np.ones((2, 2)))).shape == (2, 2)

ts = PatchTST(seq_len=8, pred_len=4, channels=1, patch_len=4, stride=2, d_model=8, n_heads=2, n_layers=1)
assert ts(mt.Tensor(np.ones((2, 8, 1)))).shape == (2, 4, 1)

h_out, x_out = EGNNLayer(3, 6)(mt.Tensor(np.ones((3, 3))), mt.Tensor(np.eye(3)), np.array([[0, 1], [1, 2]]))
assert h_out.shape == (3, 3) and x_out.shape == (3, 3)
assert chamfer_distance(mt.Tensor(np.zeros((1, 2, 3))), mt.Tensor(np.zeros((1, 2, 3)))).item() == 0.0

bo = BayesianOptimizer({"x": (-1.0, 1.0)}, mode="min", n_initial=3, n_candidates=32, seed=0)
assert bo.optimize(lambda p: p["x"] ** 2, n_trials=5)["best_score"] >= 0.0
```
