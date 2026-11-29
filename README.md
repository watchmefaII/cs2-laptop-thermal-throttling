# Impact of Prolonged Thermal Throttling on 1% Low FPS and Frame-Time Consistency in Counter-Strike 2

Reproducibility package for the *Architecture of Computers* Student Research Challenge (Vistula University, Winter Semester 2026/27).

- **Author:** Bakai Rakhimzhanov (Student ID: 77722)
- **Hardware:** Acer Nitro (Intel Core i7-12700H, NVIDIA GeForce RTX 3050 Ti Laptop GPU, 16 GB DDR4-3200, BIOS V2.21, Driver 610.62)
- **Workload:** Counter-Strike 2 — *CS2 FPS Benchmark* Workshop map (~112.3 s deterministic flythrough, 1280x960 4:3 Fullscreen Low, FSR Performance, V-Sync/G-Sync Off, Reflex On, `fps_max 999`, Windows Memory Integrity Off)
- **Conditions:** `baseline1–5` (rear elevated ~2–3 cm, cold start ≤ 55 °C) vs. `heatsoak1–5` (flat desk, 20–25 min 20-player DM pre-conditioning, consecutive runs)

## Repository Structure
- `raw_data/` — 10 CapFrameX 1.9.1.5 `.json` captures and 10 paired TechPowerUp GPU-Z `.txt` sensor logs
- `analyze_research.py` — End-to-end Python script computing FPS percentiles, frame-time stability, CPU/GPU telemetry summaries, Welch's t-tests, Mann-Whitney U tests, Cohen's d, and 300 DPI figures
- `analysis_output/` — Generated summary tables (`summary_per_run.csv`, `summary_comparison.csv`) and figures (`fig1`–`fig5`)
- `requirements.txt` — Python dependencies

## How to Reproduce
```bash
pip install -r requirements.txt
python analyze_research.py
