"""Unit test suite for duality-compute (Track 148-151 RTL + 3D Haar-OT Video + Compute Paradigms)."""
from __future__ import annotations

from pathlib import Path

from compute_core.haar_mera_ot_video import (
    benchmark_1shot_zero_backprop_style_injection,
    benchmark_3d_haar_video_compression,
    benchmark_4step_ot_flow_vs_50step_curved,
)
from compute_core.hadamard_e8_tropical_rtl import verify_rtl_bit_exact_and_fpga_budget


def test_zero_multiplier_verilog_rtl_bit_exact() -> None:
    rtl_path = Path(__file__).resolve().parents[1] / "rtl" / "duality_hadamard_e8_tropical_core.v"
    assert rtl_path.exists()
    res = verify_rtl_bit_exact_and_fpga_budget(rtl_path, n_vectors=1000, seed=151)
    assert res["multiplier_star_count"] == 0
    assert res["balanced_endmodule"] is True
    assert res["dsp48_multipliers_used"] == 0
    assert res["max_h8_bit_err"] == 0
    assert res["max_h8_involution_bit_err"] == 0
    assert res["max_e8_dot_bit_err"] == 0
    assert res["max_tropical_bit_err"] == 0
    assert res["sparse_skip_output"] == 0
    assert res["dram_bandwidth_cut_4bit_e8_x"] > 3.8


def test_3d_haar_video_ot_flow_and_1shot_style() -> None:
    c = benchmark_3d_haar_video_compression()
    assert c["parseval_rel_err"] < 1e-13
    assert c["coarse_lll_compression_x"] == 64.0
    assert c["attention_flop_reduction_x"] > 400.0
    assert c["compressed_psnr_db"] > 30.0

    f = benchmark_4step_ot_flow_vs_50step_curved()
    assert f["step_speedup_vs_50step"] == 12.5
    assert f["ot_4step_beats_vp_50step"] is True

    s = benchmark_1shot_zero_backprop_style_injection()
    assert s["max_forgetting_and_recall_err"] < 1e-12
    assert s["surgical_retraction_collateral_err"] < 1e-12
