"""Batch 4 Training & Serving Suite: `GRPO + OPD` Token-Gated Loss, Single-`141GB H20` Trainer, and vLLM Load Tester."""

from alpha_solo.training.opd_loss import (
    HAS_TORCH,
    compute_group_advantages,
    compute_joint_grpo_opd_loss,
    compute_opd_gated_loss,
    k3_kl_divergence,
    pure_compute_group_advantages,
    pure_compute_joint_grpo_opd_loss,
    pure_compute_opd_gated_loss,
    pure_k3_kl_divergence,
)

__all__ = [
    "HAS_TORCH",
    "compute_group_advantages",
    "compute_joint_grpo_opd_loss",
    "compute_opd_gated_loss",
    "k3_kl_divergence",
    "pure_compute_group_advantages",
    "pure_compute_joint_grpo_opd_loss",
    "pure_compute_opd_gated_loss",
    "pure_k3_kl_divergence",
]
