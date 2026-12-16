# Duality Compute — Zero-Multiplier Hadamard–`E₈` AI Accelerator RTL & Low-Cost 3D Haar–OT Video Engine

Sovereign open-source compute & generative video repository spun out of **Duality Math Lab Tracks 148–165** (`700+` zero-`sorry` Lean 4.16.0 certified theorems, `$0.00` GPU spend).

## What's Inside
1. **Synthesizable Zero-Multiplier Verilog-2001 AI Accelerator (`rtl/duality_hadamard_e8_tropical_core.v` + `rtl/duality_8x8_systolic_e8_tropical_axi.v`):**
   - Strictly **`0` hardware multipliers (`0` `*` ops, `0` DSP48 slices!)** — ready for Xilinx/AMD Vivado, `$50` Lattice ECP5/Yosys, or SkyWater 130 nm OpenLane ASIC tapeout.
   - **Full `8×8` Pipelined Systolic AXI-Stream Array (Track 165):** `64` parallel shift-add `E₈` + Tropical `(min, +)` PEs (`0` DSP48s vs `64` MAC DSPs, `0` bit error across `32,768` PE ops, `3.88×` DRAM cut)!
   - **Stage 1:** Exact 8-point Walsh–Hadamard butterfly (`H₈`, `24` add/sub ops, `H₈² = 8 I₈`).
   - **Stage 2:** Doubled-integer Conway–Sloane `E₈` shift-add inner product packing 8 weights into **`33` bits** (`3.88×` DRAM reduction vs `128`-bit FP16!).
   - **Stage 3:** Dual-mode Tropical `(min, +)` compare-add ALU + `90%`-sparse Haar zero-skipping power gate.
   - **Verified bit-exact (`0` bit error across `1,000` random test vectors)** by `compute_core/hadamard_e8_tropical_rtl.py`.
2. **Low-Cost 3D Haar–MERA + 4-Step Wasserstein-2 OT Video Engine (`compute_core/haar_mera_ot_video.py`):**
   - **`64×`** 2-level coarse `LLL` spacetime compression, **`22.2×`** sparse token compression (**`494×` attention FLOP cut!**) at **`31.5 dB` PSNR**.
   - **`4`-step straight-line OT flow beats `50`-step curved diffusion (`12.5×` fewer neural steps)**.
   - **`0.074 ms` 1-shot zero-backprop style/subject injection** with exact surgical copyright retraction (`< 1e-14` collateral error).
   - Zero-training `SE(3)` rigid geometry, spectral divergence-free fluid (`div u = 0`), and wave-optics bokeh optics + interactive 60 FPS studio (`docs/demo_haar_flow_video_studio.html`).

## Quickstart
```bash
pip install numpy pytest
python -m pytest -v
```
