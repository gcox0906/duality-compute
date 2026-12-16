"""Standalone unit tests for Track 155 Continual Growable 4K Cinema in duality-compute."""
from __future__ import annotations

from compute_core.continual_growable_cinema import simulate_continual_growable_cinema


def test_continual_growable_cinema_pay_as_you_go() -> None:
    res = simulate_continual_growable_cinema()
    assert res["sleep_parity_err"] < 1e-13
    assert res["dom0_forgetting_drift"] < 1e-13
    assert res["unfold_collateral_err"] < 1e-13
    assert res["unfold_dom0_err"] < 1e-13
    assert res["final_experts"] == 10
    assert res["inference_flop_overhead_ratio"] == 1.0
    assert res["base_cinema_usd"] < 20.0
    assert res["per_new_domain_usd"] < 5.0
    assert res["total_10_expert_studio_usd"] < 40.0
