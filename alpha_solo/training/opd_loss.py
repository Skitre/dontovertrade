"""`opd_loss.py`: Joint `GRPO + K3-KL + Token-Gated On-Policy Distillation (OPD)` Objective.

Provides **dual execution backends**:
1. **PyTorch Autograd Backend (`torch.Tensor`)**: Runs natively on `1 × NVIDIA H20 (141GB HBM3e)` with
   full `bf16`/`fp32` gradient propagation into `Qwen3-8B` actor logits.
2. **Pure-Python Reference Backend (`pure_*`)**: Zero-dependency Python 3.14 stdlib tensor math for
   exact CPU mathematical verification and CI unit testing without `torch`.

Mathematical Formulation:
  1. Group-Relative Advantage (`GRPO`, group size $G$):
     $$A_i = \\frac{r_i - \\mu_r}{\\sigma_r + \\varepsilon}, \\quad \\varepsilon = 10^{-6}$$
  2. Schulman K3 Unbiased Low-Variance KL Estimator:
     $$\\mathrm{KL}_{K3}(\\pi_\\theta \\| \\pi_{\\mathrm{ref}}) = \\exp(\\log \\pi_{\\mathrm{ref}} - \\log \\pi_\\theta) - 1 - (\\log \\pi_{\\mathrm{ref}} - \\log \\pi_\\theta) \\ge 0$$
  3. Token-Level Hindsight-Gated OPD Auxiliary Loss (`gate_scale = 5.0`):
     $$\\Delta_{i,t} = \\mathrm{sg}\\big(\\log \\pi_{\\mathrm{teacher}}(o_{i,t} \\mid q, h_i, o_{i,<t}) - \\log \\pi_\\theta(o_{i,t} \\mid q, o_{i,<t})\\big)$$
     $$g_{i,t} = \\sigma(\\alpha_{\\mathrm{gate}} \\cdot \\Delta_{i,t}) \\in (0, 1)$$
     $$\\mathcal{L}_{\\mathrm{OPD}} = \\mathrm{MaskedMean}_{i,t}\\big(-g_{i,t} \\cdot \\log \\pi_\\theta(o_{i,t} \\mid q, o_{i,<t})\\big)$$
  4. Joint Objective (`clip_range = 0.2`, `kl_coef = 0.01`, `opd_coef = 0.01`):
     $$\\mathcal{L}_{\\mathrm{total}} = \\mathcal{L}_{\\mathrm{GRPO}} + \\beta_{\\mathrm{KL}} \\mathcal{L}_{\\mathrm{KL}} + \\lambda_{\\mathrm{OPD}} \\mathcal{L}_{\\mathrm{OPD}}$$
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

try:
    import torch  # type: ignore[import-not-found]

    HAS_TORCH = True
except ImportError:  # pragma: no cover - exercised locally on stdlib-only Mac
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False


def _is_torch_tensor(x: Any) -> bool:
    return bool(HAS_TORCH and torch is not None and isinstance(x, torch.Tensor))


def _safe_sigmoid_scalar(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-min(x, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -60.0))
    return z / (1.0 + z)


def _to_2d_floats(arr: Union[Sequence[float], Sequence[Sequence[float]]]) -> Tuple[List[List[float]], bool]:
    if not arr:
        return [], True
    first = arr[0]
    if isinstance(first, (int, float)):
        return [[float(v) for v in arr]], True  # type: ignore[arg-type]
    return [[float(v) for v in row] for row in arr], False  # type: ignore[union-attr]


def _default_mask_2d(rows: List[List[float]], mask: Optional[Any]) -> List[List[float]]:
    if mask is None:
        return [[1.0 for _ in r] for r in rows]
    m2d, _ = _to_2d_floats(mask)
    return m2d


def _masked_mean_2d(vals: List[List[float]], mask: List[List[float]]) -> float:
    num = 0.0
    den = 0.0
    for v_row, m_row in zip(vals, mask):
        for v, m in zip(v_row, m_row):
            if m > 0.0:
                num += v * m
                den += m
    return num / max(1e-9, den)


# =============================================================================
# Pure-Python Reference Implementations (Zero Dependencies)
# =============================================================================


def pure_compute_group_advantages(
    rewards: Sequence[float],
    eps: float = 1e-6,
) -> List[float]:
    """Compute GRPO group-relative normalized advantages `(r_i - mean(r)) / (std(r) + eps)`."""
    vals = [float(r) for r in rewards]
    n = len(vals)
    if n == 0:
        return []
    mean_r = sum(vals) / n
    var_r = sum((r - mean_r) ** 2 for r in vals) / n
    std_r = math.sqrt(max(0.0, var_r))
    denom = std_r + float(eps)
    return [(r - mean_r) / denom for r in vals]


def pure_k3_kl_divergence(
    logp_student: Union[float, Sequence[float], Sequence[Sequence[float]]],
    logp_ref: Union[float, Sequence[float], Sequence[Sequence[float]]],
) -> Union[float, List[float], List[List[float]]]:
    """Schulman K3 unbiased low-variance KL estimator: `exp(logp_ref - logp_student) - 1 - (logp_ref - logp_student)`."""
    if isinstance(logp_student, (int, float)) and isinstance(logp_ref, (int, float)):
        diff = max(-20.0, min(20.0, float(logp_ref) - float(logp_student)))
        return max(0.0, math.exp(diff) - 1.0 - diff)

    s2d, was_1d = _to_2d_floats(logp_student)  # type: ignore[arg-type]
    r2d, _ = _to_2d_floats(logp_ref)  # type: ignore[arg-type]
    out: List[List[float]] = []
    for s_row, r_row in zip(s2d, r2d):
        row_kl: List[float] = []
        for s_val, r_val in zip(s_row, r_row):
            diff = max(-20.0, min(20.0, r_val - s_val))
            row_kl.append(max(0.0, math.exp(diff) - 1.0 - diff))
        out.append(row_kl)
    return out[0] if was_1d else out


def pure_compute_opd_gated_loss(
    student_logp: Union[Sequence[float], Sequence[Sequence[float]]],
    teacher_hindsight_logp: Union[Sequence[float], Sequence[Sequence[float]]],
    gate_scale: float = 5.0,
    action_mask: Optional[Union[Sequence[float], Sequence[Sequence[float]]]] = None,
) -> Dict[str, Any]:
    """Pure-Python OPD token-gated NLL objective pushing student toward hindsight-supported action tokens."""
    s2d, was_1d = _to_2d_floats(student_logp)
    t2d, _ = _to_2d_floats(teacher_hindsight_logp)
    m2d = _default_mask_2d(s2d, action_mask)
    scale = float(gate_scale)

    deltas: List[List[float]] = []
    gates: List[List[float]] = []
    token_losses: List[List[float]] = []

    for s_row, t_row in zip(s2d, t2d):
        d_row: List[float] = []
        g_row: List[float] = []
        l_row: List[float] = []
        for s_lp, t_lp in zip(s_row, t_row):
            delta = t_lp - s_lp
            gate = _safe_sigmoid_scalar(scale * delta)
            # Token NLL = -student_logp weighted by stop-gradient hindsight gate in (0, 1)
            tok_loss = -gate * s_lp
            d_row.append(delta)
            g_row.append(gate)
            l_row.append(tok_loss)
        deltas.append(d_row)
        gates.append(g_row)
        token_losses.append(l_row)

    opd_loss = _masked_mean_2d(token_losses, m2d)
    mean_gate = _masked_mean_2d(gates, m2d)
    mean_delta = _masked_mean_2d(deltas, m2d)

    return {
        "loss": opd_loss,
        "delta": deltas[0] if was_1d else deltas,
        "gate": gates[0] if was_1d else gates,
        "per_token_loss": token_losses[0] if was_1d else token_losses,
        "mean_gate": mean_gate,
        "mean_delta": mean_delta,
    }


def pure_compute_joint_grpo_opd_loss(
    student_logp: Sequence[Sequence[float]],
    old_logp: Sequence[Sequence[float]],
    ref_logp: Sequence[Sequence[float]],
    teacher_hindsight_logp: Sequence[Sequence[float]],
    rewards: Sequence[float],
    action_mask: Optional[Sequence[Sequence[float]]] = None,
    clip_range: float = 0.2,
    kl_coef: float = 0.01,
    opd_coef: float = 0.01,
    opd_gate_scale: float = 5.0,
    adv_eps: float = 1e-6,
) -> Dict[str, Any]:
    """Pure-Python reference for clipped GRPO surrogate + Schulman K3 KL + Token-Gated OPD auxiliary loss."""
    s2d, _ = _to_2d_floats(student_logp)
    o2d, _ = _to_2d_floats(old_logp)
    r2d, _ = _to_2d_floats(ref_logp)
    t2d, _ = _to_2d_floats(teacher_hindsight_logp)
    m2d = _default_mask_2d(s2d, action_mask)

    advantages = pure_compute_group_advantages(rewards, eps=adv_eps)
    if len(advantages) != len(s2d):
        raise ValueError(f"Group size mismatch: len(rewards)={len(advantages)} vs batch={len(s2d)}")

    eps_clip = float(clip_range)
    ratios: List[List[float]] = []
    pg_terms: List[List[float]] = []
    clipped_flags: List[List[float]] = []

    for adv, s_row, o_row in zip(advantages, s2d, o2d):
        r_row: List[float] = []
        p_row: List[float] = []
        c_row: List[float] = []
        for s_lp, o_lp in zip(s_row, o_row):
            log_ratio = max(-20.0, min(20.0, s_lp - o_lp))
            ratio = math.exp(log_ratio)
            clipped = max(1.0 - eps_clip, min(1.0 + eps_clip, ratio))
            surr1 = ratio * adv
            surr2 = clipped * adv
            pg_val = min(surr1, surr2)
            r_row.append(ratio)
            p_row.append(-pg_val)
            c_row.append(1.0 if abs(ratio - 1.0) > eps_clip else 0.0)
        ratios.append(r_row)
        pg_terms.append(p_row)
        clipped_flags.append(c_row)

    grpo_loss = _masked_mean_2d(pg_terms, m2d)
    kl_matrix = pure_k3_kl_divergence(s2d, r2d)
    assert isinstance(kl_matrix, list)
    kl_loss = _masked_mean_2d(kl_matrix, m2d)  # type: ignore[arg-type]
    opd_res = pure_compute_opd_gated_loss(
        student_logp=s2d,
        teacher_hindsight_logp=t2d,
        gate_scale=opd_gate_scale,
        action_mask=m2d,
    )
    opd_loss = float(opd_res["loss"])
    total_loss = grpo_loss + float(kl_coef) * kl_loss + float(opd_coef) * opd_loss
    clip_frac = _masked_mean_2d(clipped_flags, m2d)

    return {
        "total_loss": total_loss,
        "grpo_loss": grpo_loss,
        "kl_loss": kl_loss,
        "opd_loss": opd_loss,
        "advantages": advantages,
        "ratio": ratios,
        "gate": opd_res["gate"],
        "delta": opd_res["delta"],
        "clip_fraction": clip_frac,
        "mean_gate": opd_res["mean_gate"],
        "mean_delta": opd_res["mean_delta"],
    }


# =============================================================================
# Unified Dispatchers (PyTorch Tensor Autograd when `torch` present, else Pure)
# =============================================================================


def _torch_masked_mean(tensor: Any, mask: Optional[Any]) -> Any:
    if mask is None:
        return tensor.mean()
    m = mask.to(dtype=tensor.dtype, device=tensor.device)
    denom = m.sum().clamp_min(1e-9)
    return (tensor * m).sum() / denom


def compute_group_advantages(
    rewards: Any,
    eps: float = 1e-6,
) -> Any:
    """Compute GRPO group-relative normalized advantages `(r_i - mean(r)) / (std(r) + eps)`."""
    if _is_torch_tensor(rewards):
        r = rewards.float()
        if r.numel() == 0:
            return r
        mean_r = r.mean()
        std_r = torch.sqrt(torch.mean((r - mean_r) ** 2))
        return (r - mean_r) / (std_r + float(eps))
    return pure_compute_group_advantages(rewards, eps=eps)


def k3_kl_divergence(
    logp_student: Any,
    logp_ref: Any,
) -> Any:
    """Schulman K3 unbiased low-variance KL estimator (`>= 0`, `0` at identity)."""
    if _is_torch_tensor(logp_student) or _is_torch_tensor(logp_ref):
        assert torch is not None
        s = logp_student if _is_torch_tensor(logp_student) else torch.as_tensor(logp_student, dtype=torch.float32)
        r = logp_ref.to(dtype=s.dtype, device=s.device) if _is_torch_tensor(logp_ref) else torch.as_tensor(
            logp_ref, dtype=s.dtype, device=s.device
        )
        diff = torch.clamp(r - s, min=-20.0, max=20.0)
        return torch.clamp(torch.exp(diff) - 1.0 - diff, min=0.0)
    return pure_k3_kl_divergence(logp_student, logp_ref)


def compute_opd_gated_loss(
    student_logp: Any,
    teacher_hindsight_logp: Any,
    gate_scale: float = 5.0,
    action_mask: Optional[Any] = None,
) -> Dict[str, Any]:
    """Compute token-level hindsight-gated OPD loss (supports `torch.Tensor` autograd & pure-Python)."""
    if _is_torch_tensor(student_logp):
        assert torch is not None
        s_lp = student_logp.float()
        t_lp = (
            teacher_hindsight_logp.detach().to(dtype=s_lp.dtype, device=s_lp.device)
            if _is_torch_tensor(teacher_hindsight_logp)
            else torch.as_tensor(teacher_hindsight_logp, dtype=s_lp.dtype, device=s_lp.device)
        )
        # Stop-gradient on delta & gate; gradients flow cleanly into `-s_lp`!
        delta = t_lp - s_lp.detach()
        gate = torch.sigmoid(float(gate_scale) * delta)
        per_token_loss = -gate * s_lp
        loss = _torch_masked_mean(per_token_loss, action_mask)
        mean_gate = float(_torch_masked_mean(gate, action_mask).detach().item())
        mean_delta = float(_torch_masked_mean(delta, action_mask).detach().item())
        return {
            "loss": loss,
            "delta": delta,
            "gate": gate,
            "per_token_loss": per_token_loss,
            "mean_gate": mean_gate,
            "mean_delta": mean_delta,
        }
    return pure_compute_opd_gated_loss(
        student_logp=student_logp,
        teacher_hindsight_logp=teacher_hindsight_logp,
        gate_scale=gate_scale,
        action_mask=action_mask,
    )


def compute_joint_grpo_opd_loss(
    student_logp: Any,
    old_logp: Any,
    ref_logp: Any,
    teacher_hindsight_logp: Any,
    rewards: Any,
    action_mask: Optional[Any] = None,
    clip_range: float = 0.2,
    kl_coef: float = 0.01,
    opd_coef: float = 0.01,
    opd_gate_scale: float = 5.0,
    adv_eps: float = 1e-6,
) -> Dict[str, Any]:
    """Joint clipped GRPO surrogate + K3 KL penalty + Token-Gated OPD auxiliary loss."""
    if _is_torch_tensor(student_logp):
        assert torch is not None
        s_lp = student_logp.float()
        if s_lp.ndim == 1:
            s_lp = s_lp.unsqueeze(-1)

        o_lp = old_logp.detach().to(dtype=s_lp.dtype, device=s_lp.device)
        if o_lp.ndim == 1:
            o_lp = o_lp.unsqueeze(-1)

        r_lp = ref_logp.detach().to(dtype=s_lp.dtype, device=s_lp.device)
        if r_lp.ndim == 1:
            r_lp = r_lp.unsqueeze(-1)

        t_lp = teacher_hindsight_logp.detach().to(dtype=s_lp.dtype, device=s_lp.device)
        if t_lp.ndim == 1:
            t_lp = t_lp.unsqueeze(-1)

        mask_t = None
        if action_mask is not None:
            mask_t = action_mask.to(dtype=s_lp.dtype, device=s_lp.device)
            if mask_t.ndim == 1:
                mask_t = mask_t.unsqueeze(-1)

        rew_t = (
            rewards.to(dtype=s_lp.dtype, device=s_lp.device)
            if _is_torch_tensor(rewards)
            else torch.as_tensor(rewards, dtype=s_lp.dtype, device=s_lp.device)
        )
        advantages = compute_group_advantages(rew_t, eps=adv_eps)
        adv_2d = advantages.unsqueeze(-1)

        log_ratio = torch.clamp(s_lp - o_lp, min=-20.0, max=20.0)
        ratio = torch.exp(log_ratio)
        eps_c = float(clip_range)
        clipped_ratio = torch.clamp(ratio, min=1.0 - eps_c, max=1.0 + eps_c)

        surr1 = ratio * adv_2d
        surr2 = clipped_ratio * adv_2d
        pg_obj = torch.minimum(surr1, surr2)
        grpo_loss = -_torch_masked_mean(pg_obj, mask_t)

        kl_per_tok = k3_kl_divergence(s_lp, r_lp)
        kl_loss = _torch_masked_mean(kl_per_tok, mask_t)

        opd_res = compute_opd_gated_loss(
            student_logp=s_lp,
            teacher_hindsight_logp=t_lp,
            gate_scale=opd_gate_scale,
            action_mask=mask_t,
        )
        opd_loss = opd_res["loss"]

        total_loss = grpo_loss + float(kl_coef) * kl_loss + float(opd_coef) * opd_loss
        clipped_flag = (torch.abs(ratio.detach() - 1.0) > eps_c).to(dtype=s_lp.dtype)
        clip_frac = float(_torch_masked_mean(clipped_flag, mask_t).item())

        return {
            "total_loss": total_loss,
            "grpo_loss": grpo_loss,
            "kl_loss": kl_loss,
            "opd_loss": opd_loss,
            "advantages": advantages.detach(),
            "ratio": ratio.detach(),
            "gate": opd_res["gate"],
            "delta": opd_res["delta"],
            "clip_fraction": clip_frac,
            "mean_gate": opd_res["mean_gate"],
            "mean_delta": opd_res["mean_delta"],
        }

    return pure_compute_joint_grpo_opd_loss(
        student_logp=student_logp,
        old_logp=old_logp,
        ref_logp=ref_logp,
        teacher_hindsight_logp=teacher_hindsight_logp,
        rewards=rewards,
        action_mask=action_mask,
        clip_range=clip_range,
        kl_coef=kl_coef,
        opd_coef=opd_coef,
        opd_gate_scale=opd_gate_scale,
        adv_eps=adv_eps,
    )
