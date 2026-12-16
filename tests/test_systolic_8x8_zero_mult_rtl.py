"""Pytest Suite for Track 165 8x8 Pipelined Systolic Zero-Multiplier AXI-Stream RTL."""
from __future__ import annotations

from compute_core.systolic_8x8_zero_mult_rtl import verify_8x8_systolic_rtl


def test_8x8_systolic_zero_multiplier_axi_rtl() -> None:
    res = verify_8x8_systolic_rtl(n_tiles=512)
    assert res["rtl_exists"] is True
    assert res["pe_multiplier_ops"] == 0
    assert res["has_axi_stream_handshake"] is True
    assert res["has_8x8_systolic_generate"] is True
    assert res["max_linear_bit_err"] == 0
    assert res["max_tropical_bit_err"] == 0
    assert res["dsp48_used"] == 0
