# `minitorch.alignment` — Alinhamento por preferência (DPO, IPO, SimPO, ORPO)

Perdas de alinhamento por preferência para LLMs (DPO, IPO, SimPO e ORPO).

| Nome | Tipo | Descrição |
|---|---|---|
| [`sequence_log_probs`](#sequence_log_probs) | função | Log-probabilidade somada ou média por sequência ``(B, T, V) -> (B,)``. |
| [`dpo_loss`](#dpo_loss) | função | Direct Preference Optimization: devolve ``(loss, chosen_rewards, rejected_rewards)``. |
| [`ipo_loss`](#ipo_loss) | função | Identity Preference Optimization (Azar et al.) com regularização quadrática. |
| [`simpo_loss`](#simpo_loss) | função | Simple Preference Optimization sem modelo de referência (Meng et al.). |
| [`orpo_loss`](#orpo_loss) | função | Odds Ratio Preference Optimization (Hong et al.) combinando SFT e razão de chances. |

## Detalhes

### sequence_log_probs

```python
sequence_log_probs(logits: Tensor, labels: Any, mask: Optional[Any] = None, average_log_prob: bool = False) -> Tensor
```

Log-probabilidade somada ou média por sequência ``(B, T, V) -> (B,)``.

### dpo_loss

```python
dpo_loss(policy_chosen_logps: Tensor, policy_rejected_logps: Tensor, ref_chosen_logps: Tensor, ref_rejected_logps: Tensor, beta: float = 0.1, label_smoothing: float ...)
```

Direct Preference Optimization: devolve ``(loss, chosen_rewards, rejected_rewards)``.

### ipo_loss

```python
ipo_loss(policy_chosen_logps: Tensor, policy_rejected_logps: Tensor, ref_chosen_logps: Tensor, ref_rejected_logps: Tensor, tau: float = 0.1) -> Tensor
```

Identity Preference Optimization (Azar et al.) com regularização quadrática.

### simpo_loss

```python
simpo_loss(policy_chosen_avg_logps: Tensor, policy_rejected_avg_logps: Tensor, beta: float = 2.0, gamma: float = 0.5) -> Tensor
```

Simple Preference Optimization sem modelo de referência (Meng et al.).

### orpo_loss

```python
orpo_loss(sft_loss: Tensor, policy_chosen_avg_logps: Tensor, policy_rejected_avg_logps: Tensor, lambd: float = 0.1, eps: float = 1e-07) -> Tensor
```

Odds Ratio Preference Optimization (Hong et al.) combinando SFT e razão de chances.
