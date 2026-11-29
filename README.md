# Impact of Prolonged Thermal Throttling on Frame Pacing in Counter-Strike 2

Reproducibility package for the *Architecture of Computers* Student Research Challenge (Vistula University, Winter Semester 2026/27).

- **Author:** Bakai Rakhimzhanov (Student ID: 77722)
- **Hardware:** Acer Nitro (Intel Core i7-12700H, NVIDIA GeForce RTX 3050 Ti Laptop GPU, 16 GiB DDR4-3200, BIOS V2.21, Driver 610.62)
- **Workload:** Counter-Strike 2 — *CS2 FPS Benchmark* Workshop map (~112.3 s deterministic flythrough, 1280×960 4:3 Fullscreen Low, FSR Performance, V-Sync/G-Sync Off, NVIDIA Reflex On, `fps_max 999`, Windows Memory Integrity Off)
- **Composite Thermal Regimes:** `baseline1–5` (Elevated Cold-Start: rear elevated ~2–3 cm, cooled to ≤ 55 °C before each run) vs. `heatsoak1–5` (Flat-Surface Heat-Soak: flat desk, 20–25 min 20-player DM pre-conditioning, five consecutive runs without cool-down)

## Repository Structure
- `raw_data.zip` — 10 CapFrameX 1.9.1.5 `.json` captures (PresentMon 2.6.0 + PawnIO 2.2.0 sensors) and 10 corresponding TechPowerUp GPU-Z `.txt` sensor logs
- `analyze_research.py` — End-to-end Python script computing FPS percentiles, frame-time dispersion, PresentMon pipeline timings (`CpuActive`, `GpuActive`, `PcLatency`), 64-tick cadence verification, Welch's *t*-tests, Mann-Whitney *U* tests, Holm–Bonferroni corrections, Hedges' *g*, sensitivity analysis, within-group correlations, and 300 DPI figures
- `analysis_output/` — Generated summary tables (`summary_per_run.csv`, `summary_comparison.csv`, `sensitivity_no_baseline5.csv`, `within_group_correlations.csv`) and figures (`fig1`–`fig5`)
- `requirements.txt` — Python dependencies

## How to Reproduce
1. Extract `raw_data.zip` so that all `.json` and `.txt` files are located inside the `raw_data/` directory.
2. Install dependencies and run the analysis script:

```bash
pip install -r requirements.txt
python analyze_research.py
