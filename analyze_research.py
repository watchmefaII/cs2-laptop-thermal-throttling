import glob
import json
import os
import re
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

DATA_DIR = "raw_data"
OUT_DIR = "analysis_output"
os.makedirs(OUT_DIR, exist_ok=True)


def parse_run_label(text):
    t = text.lower()
    m = re.search(r"(\d+)(?!.*\d)", t)
    run_num = int(m.group(1)) if m else 0
    if "heat" in t or "soak" in t:
        return "heatsoak", run_num, f"heatsoak{run_num}"
    if "base" in t or "baes" in t:
        return "baseline", run_num, f"baseline{run_num}"
    return None, 0, None


def extract_capframex_sensors(run_obj):
    out = {}
    sd2 = run_obj.get("SensorData2")
    if isinstance(sd2, dict):
        for key, obj in sd2.items():
            if not isinstance(obj, dict):
                continue
            vals = obj.get("Values")
            if not isinstance(vals, list) or len(vals) == 0:
                continue
            arr = pd.to_numeric(pd.Series(vals), errors="coerce").dropna()
            if len(arr) == 0:
                continue
            name = str(obj.get("Name", "")).strip().lower()
            stype = str(obj.get("Type", "")).strip().lower()
            if name == "cpu package" and stype == "temperature":
                out["cfx_cpu_temp_mean"] = float(arr.mean())
                out["cfx_cpu_temp_max"] = float(arr.max())
            elif name == "cpu package" and stype == "power":
                out["cfx_cpu_power_mean"] = float(arr.mean())
            elif name == "cpu effective" and stype == "clock":
                out["cfx_cpu_eff_clock_mean"] = float(arr.mean())
            elif name == "cpu max" and stype == "clock":
                out["cfx_cpu_max_clock_mean"] = float(arr.mean())
            elif name == "cpu total" and stype == "load":
                out["cfx_cpu_load_mean"] = float(arr.mean())
            elif name == "cpu max" and stype == "load":
                out["cfx_cpu_max_core_load_mean"] = float(arr.mean())
    return out


def load_capframex_files(data_dir):
    records = {}
    raw_frametimes = {}
    for path in sorted(glob.glob(os.path.join(data_dir, "*.json"))):
        with open(path, "r", encoding="utf-8-sig") as f:
            data = json.load(f)
        comment = str(data.get("Info", {}).get("Comment", "") or "")
        cond, num, label = parse_run_label(comment if comment else os.path.basename(path))
        if not label:
            continue
        run_obj = data["Runs"][0]
        cap = run_obj["CaptureData"]
        if "MsBetweenPresents" in cap and len(cap["MsBetweenPresents"]) > 0:
            ft = np.asarray(cap["MsBetweenPresents"], dtype=float)
        else:
            ts = np.asarray(cap["TimeInSeconds"], dtype=float)
            ft = np.diff(ts) * 1000.0
        ft = ft[np.isfinite(ft) & (ft > 0)]
        duration_s = float(np.sum(ft) / 1000.0)
        avg_fps = float(1000.0 / np.mean(ft))
        p99_ms = float(np.percentile(ft, 99))
        p999_ms = float(np.percentile(ft, 99.9))
        p1_fps = float(1000.0 / p99_ms)
        p01_fps = float(1000.0 / p999_ms)
        sorted_ft = np.sort(ft)[::-1]
        n_1pct = max(1, int(np.ceil(len(sorted_ft) * 0.01)))
        low_1pct_avg_fps = float(1000.0 / np.mean(sorted_ft[:n_1pct]))
        median_ms = float(np.median(ft))
        stutter_2x_pct = float(np.mean(ft > 2.0 * median_ms) * 100.0)
        stutter_16ms_pct = float(np.mean(ft > 16.67) * 100.0)

        rec = {
            "run_label": label,
            "condition": cond,
            "run_num": num,
            "json_file": os.path.basename(path),
            "frames": len(ft),
            "duration_s": duration_s,
            "avg_fps": avg_fps,
            "p1_fps": p1_fps,
            "low_1pct_avg_fps": low_1pct_avg_fps,
            "p01_fps": p01_fps,
            "ft_mean_ms": float(np.mean(ft)),
            "ft_median_ms": median_ms,
            "ft_sd_ms": float(np.std(ft, ddof=1)),
            "ft_p99_ms": p99_ms,
            "ft_p999_ms": p999_ms,
            "stutter_2x_median_pct": stutter_2x_pct,
            "stutter_gt16ms_pct": stutter_16ms_pct,
        }
        rec.update(extract_capframex_sensors(run_obj))
        records[label] = rec
        raw_frametimes[label] = ft
    return records, raw_frametimes


def find_col(columns, substr):
    for c in columns:
        if substr.lower() in c.lower():
            return c
    return None


def load_gpuz_files(data_dir):
    records = {}
    timeseries = {}
    for path in sorted(glob.glob(os.path.join(data_dir, "*.txt"))):
        cond, num, label = parse_run_label(os.path.basename(path))
        if not label:
            continue
        df = pd.read_csv(
            path,
            encoding="latin1",
            skipinitialspace=True,
            na_values=["-", ""],
            on_bad_lines="skip",
        )
        df.columns = [c.strip() for c in df.columns]
        df = df.loc[:, [c for c in df.columns if c and not c.startswith("Unnamed")]]

        col_gpu_clk = find_col(df.columns, "GPU Clock")
        col_gpu_temp = find_col(df.columns, "GPU Temperature")
        col_hotspot = find_col(df.columns, "Hot Spot")
        col_gpu_load = find_col(df.columns, "GPU Load")
        col_pwr = find_col(df.columns, "Board Power Draw")
        col_perfcap = find_col(df.columns, "PerfCap Reason")
        col_cpu_temp = find_col(df.columns, "CPU Temperature")
        col_ram = find_col(df.columns, "System Memory Used")

        for col in [col_gpu_clk, col_gpu_temp, col_hotspot, col_gpu_load, col_pwr, col_perfcap, col_cpu_temp, col_ram]:
            if col:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        if col_gpu_load:
            active = df[df[col_gpu_load] >= 15].copy()
            if len(active) < 10:
                active = df.copy()
        else:
            active = df.copy()

        active = active.reset_index(drop=True)
        active["elapsed_s"] = np.arange(len(active))

        perf = active[col_perfcap].dropna().astype(int) if col_perfcap else pd.Series([], dtype=int)
        n_perf = max(1, len(perf))

        records[label] = {
            "gpuz_file": os.path.basename(path),
            "gpuz_active_samples": len(active),
            "gpu_temp_mean_c": float(active[col_gpu_temp].mean()) if col_gpu_temp else np.nan,
            "gpu_temp_max_c": float(active[col_gpu_temp].max()) if col_gpu_temp else np.nan,
            "gpu_hotspot_mean_c": float(active[col_hotspot].mean()) if col_hotspot else np.nan,
            "gpu_hotspot_max_c": float(active[col_hotspot].max()) if col_hotspot else np.nan,
            "gpu_clock_mean_mhz": float(active[col_gpu_clk].mean()) if col_gpu_clk else np.nan,
            "gpu_clock_min_mhz": float(active[col_gpu_clk].min()) if col_gpu_clk else np.nan,
            "gpu_power_mean_w": float(active[col_pwr].mean()) if col_pwr else np.nan,
            "gpu_load_mean_pct": float(active[col_gpu_load].mean()) if col_gpu_load else np.nan,
            "cpu_temp_mean_c": float(active[col_cpu_temp].mean()) if col_cpu_temp else np.nan,
            "cpu_temp_max_c": float(active[col_cpu_temp].max()) if col_cpu_temp else np.nan,
            "ram_used_mean_mb": float(active[col_ram].mean()) if col_ram else np.nan,
            "perfcap_pwr_pct": float(((perf & 1) > 0).sum() / n_perf * 100.0),
            "perfcap_thrm_pct": float(((perf & 2) > 0).sum() / n_perf * 100.0),
            "perfcap_vrel_pct": float(((perf & 4) > 0).sum() / n_perf * 100.0),
            "perfcap_vop_pct": float(((perf & 8) > 0).sum() / n_perf * 100.0),
            "perfcap_util_pct": float(((perf & 16) > 0).sum() / n_perf * 100.0),
        }
        timeseries[label] = active.rename(
            columns={
                col_gpu_temp: "gpu_temp",
                col_cpu_temp: "cpu_temp",
                col_gpu_clk: "gpu_clock",
                col_pwr: "gpu_power",
                col_perfcap: "perfcap",
            }
        )
    return records, timeseries


def cohens_d(a, b):
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return np.nan
    va, vb = np.var(a, ddof=1), np.var(b, ddof=1)
    pooled = np.sqrt(((na - 1) * va + (nb - 1) * vb) / (na + nb - 2))
    return float((np.mean(b) - np.mean(a)) / pooled) if pooled > 0 else 0.0


def build_comparison_table(df):
    metrics = [
        "avg_fps",
        "p1_fps",
        "low_1pct_avg_fps",
        "p01_fps",
        "ft_mean_ms",
        "ft_sd_ms",
        "ft_p99_ms",
        "ft_p999_ms",
        "stutter_2x_median_pct",
        "stutter_gt16ms_pct",
        "gpu_temp_mean_c",
        "gpu_temp_max_c",
        "gpu_hotspot_mean_c",
        "gpu_clock_mean_mhz",
        "gpu_power_mean_w",
        "gpu_load_mean_pct",
        "cpu_temp_mean_c",
        "cpu_temp_max_c",
        "perfcap_thrm_pct",
        "perfcap_pwr_pct",
        "perfcap_vrel_pct",
        "perfcap_util_pct",
        "cfx_cpu_temp_mean",
        "cfx_cpu_temp_max",
        "cfx_cpu_power_mean",
        "cfx_cpu_eff_clock_mean",
        "cfx_cpu_max_clock_mean",
        "cfx_cpu_load_mean",
        "cfx_cpu_max_core_load_mean",
    ]
    base = df[df["condition"] == "baseline"]
    heat = df[df["condition"] == "heatsoak"]
    rows = []
    for m in metrics:
        if m not in df.columns:
            continue
        a = base[m].dropna().values
        b = heat[m].dropna().values
        if len(a) == 0 or len(b) == 0:
            continue
        t_stat, p_welch = stats.ttest_ind(a, b, equal_var=False) if (len(a) > 1 and len(b) > 1) else (np.nan, np.nan)
        _, p_mwu = stats.mannwhitneyu(a, b, alternative="two-sided") if (len(a) > 0 and len(b) > 0) else (np.nan, np.nan)
        mean_a, mean_b = float(np.mean(a)), float(np.mean(b))
        pct_diff = ((mean_b - mean_a) / mean_a * 100.0) if mean_a != 0 else np.nan
        rows.append(
            {
                "metric": m,
                "baseline_mean": mean_a,
                "baseline_sd": float(np.std(a, ddof=1)) if len(a) > 1 else 0.0,
                "heatsoak_mean": mean_b,
                "heatsoak_sd": float(np.std(b, ddof=1)) if len(b) > 1 else 0.0,
                "delta": mean_b - mean_a,
                "pct_change": pct_diff,
                "welch_t": float(t_stat),
                "welch_p": float(p_welch),
                "mannwhitney_p": float(p_mwu),
                "cohens_d": cohens_d(a, b),
            }
        )
    return pd.DataFrame(rows)


def annotate_bars(ax, bars, sds=None, fmt="{:.1f}"):
    for i, bar in enumerate(bars):
        h = bar.get_height()
        offset = sds[i] if (sds is not None and np.isfinite(sds[i])) else 0.0
        ax.annotate(
            fmt.format(h),
            (bar.get_x() + bar.get_width() / 2, h + offset),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            fontsize=8,
        )


def generate_figures(df, raw_ft, ts_dict):
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})
    base = df[df["condition"] == "baseline"]
    heat = df[df["condition"] == "heatsoak"]
    w = 0.35

    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=300)
    labels = ["Average FPS", "1% Low (P99)", "1% Low Avg", "0.1% Low (P99.9)"]
    cols = ["avg_fps", "p1_fps", "low_1pct_avg_fps", "p01_fps"]
    x = np.arange(len(labels))
    b_means = [base[c].mean() for c in cols]
    b_sds = [base[c].std(ddof=1) for c in cols]
    h_means = [heat[c].mean() for c in cols]
    h_sds = [heat[c].std(ddof=1) for c in cols]
    r1 = ax.bar(x - w / 2, b_means, w, yerr=b_sds, capsize=4, label="Baseline (Cold Start)", color="#2563EB")
    r2 = ax.bar(x + w / 2, h_means, w, yerr=h_sds, capsize=4, label="Heat-Soak (Sustained)", color="#DC2626")
    annotate_bars(ax, r1, b_sds)
    annotate_bars(ax, r2, h_sds)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, max(b_means) * 1.15)
    ax.set_ylabel("Frames Per Second (FPS)")
    ax.set_title("CS2 Frame Rate Performance: Baseline vs. Heat-Soak (n = 5 per condition)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig1_fps_comparison.png"))
    plt.close()

    base_ft = np.concatenate([v for k, v in raw_ft.items() if k.startswith("baseline")])
    heat_ft = np.concatenate([v for k, v in raw_ft.items() if k.startswith("heatsoak")])
    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=300)
    for arr, lbl, clr in [(base_ft, "Baseline (Pooled)", "#2563EB"), (heat_ft, "Heat-Soak (Pooled)", "#DC2626")]:
        s = np.sort(arr)
        y = np.arange(1, len(s) + 1) / len(s) * 100.0
        ax.plot(s, y, label=lbl, color=clr, linewidth=1.8)
    ax.set_xlim(0, max(np.percentile(base_ft, 99.9), np.percentile(heat_ft, 99.9)) * 1.15)
    ax.set_ylim(90, 100.05)
    ax.axhline(99, color="gray", linestyle="--", linewidth=1, label="99th Percentile (1% Low)")
    ax.set_xlabel("Frame Time (ms)")
    ax.set_ylabel("Cumulative Percentage of Frames (%)")
    ax.set_title("Upper-Tail Frame-Time Distribution (90th–100th Percentile ECDF)")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig2_frametime_tail_ecdf.png"))
    plt.close()

    b_keys = sorted([k for k in ts_dict if k.startswith("baseline")])
    h_keys = sorted([k for k in ts_dict if k.startswith("heatsoak")])
    if b_keys and h_keys:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), dpi=300, sharex=True)
        for key, lbl, clr in [(b_keys[0], f"{b_keys[0]} (Cold Start)", "#2563EB"), (h_keys[0], f"{h_keys[0]} (Heat-Soak)", "#DC2626")]:
            tdf = ts_dict[key]
            ax1.plot(tdf["elapsed_s"], tdf["gpu_temp"], label=f"GPU Temp - {lbl}", color=clr, linewidth=1.6)
            ax1.plot(tdf["elapsed_s"], tdf["cpu_temp"], label=f"CPU Temp - {lbl}", color=clr, linestyle="--", alpha=0.65, linewidth=1.2)
            ax2.plot(tdf["elapsed_s"], tdf["gpu_clock"], label=f"GPU Clock - {lbl}", color=clr, linewidth=1.6)
        ax1.axhline(86.0, color="black", linestyle=":", linewidth=1, label="GPU Thermal Limit (~86°C)")
        ax1.set_ylabel("Temperature (°C)")
        ax1.set_title("Representative Thermal & GPU Clock Trajectory Over Benchmark Run")
        ax1.legend(ncol=2, fontsize=8)
        ax2.set_xlabel("Elapsed Benchmark Time (s)")
        ax2.set_ylabel("GPU Core Clock (MHz)")
        ax2.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, "fig3_thermal_clock_timeseries.png"))
        plt.close()

    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=300)
    pc_cols = ["perfcap_thrm_pct", "perfcap_pwr_pct", "perfcap_vrel_pct", "perfcap_util_pct"]
    pc_labels = ["Thermal Limit\n(Thrm)", "Power Limit\n(Pwr)", "Voltage Rel.\n(VRel)", "Utilization\n(Util)"]
    x = np.arange(len(pc_labels))
    b_pc = [base[c].mean() for c in pc_cols]
    h_pc = [heat[c].mean() for c in pc_cols]
    r1 = ax.bar(x - w / 2, b_pc, w, label="Baseline", color="#2563EB")
    r2 = ax.bar(x + w / 2, h_pc, w, label="Heat-Soak", color="#DC2626")
    annotate_bars(ax, r1, fmt="{:.1f}%")
    annotate_bars(ax, r2, fmt="{:.1f}%")
    ax.set_xticks(x)
    ax.set_xticklabels(pc_labels)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Active Benchmark Time (%)")
    ax.set_title("GPU Performance Cap Reasons (NVAPI Bitmask Flags)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig4_perfcap_reasons.png"))
    plt.close()

    needed_cpu = ["cfx_cpu_power_mean", "cfx_cpu_max_clock_mean", "cfx_cpu_eff_clock_mean"]
    if all(c in df.columns for c in needed_cpu):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 4.3), dpi=300)
        p_cols = ["cfx_cpu_power_mean", "gpu_power_mean_w"]
        p_lbls = ["CPU Package\nPower", "GPU Board\nPower"]
        xp = np.arange(len(p_lbls))
        bp_m = [base[c].mean() for c in p_cols]
        bp_s = [base[c].std(ddof=1) for c in p_cols]
        hp_m = [heat[c].mean() for c in p_cols]
        hp_s = [heat[c].std(ddof=1) for c in p_cols]
        r1 = ax1.bar(xp - w / 2, bp_m, w, yerr=bp_s, capsize=4, label="Baseline", color="#2563EB")
        r2 = ax1.bar(xp + w / 2, hp_m, w, yerr=hp_s, capsize=4, label="Heat-Soak", color="#DC2626")
        annotate_bars(ax1, r1, bp_s, fmt="{:.1f}W")
        annotate_bars(ax1, r2, hp_s, fmt="{:.1f}W")
        ax1.set_xticks(xp)
        ax1.set_xticklabels(p_lbls)
        ax1.set_ylim(0, max(bp_m) * 1.2)
        ax1.set_ylabel("Mean Power Draw (W)")
        ax1.set_title("Power Budget Contraction")
        ax1.legend()

        c_cols = ["cfx_cpu_max_clock_mean", "cfx_cpu_eff_clock_mean", "gpu_clock_mean_mhz"]
        c_lbls = ["CPU Max\nClock", "CPU Effective\nClock", "GPU Core\nClock"]
        xc = np.arange(len(c_lbls))
        bc_m = [base[c].mean() for c in c_cols]
        bc_s = [base[c].std(ddof=1) for c in c_cols]
        hc_m = [heat[c].mean() for c in c_cols]
        hc_s = [heat[c].std(ddof=1) for c in c_cols]
        r3 = ax2.bar(xc - w / 2, bc_m, w, yerr=bc_s, capsize=4, label="Baseline", color="#2563EB")
        r4 = ax2.bar(xc + w / 2, hc_m, w, yerr=hc_s, capsize=4, label="Heat-Soak", color="#DC2626")
        annotate_bars(ax2, r3, bc_s, fmt="{:.0f}")
        annotate_bars(ax2, r4, hc_s, fmt="{:.0f}")
        ax2.set_xticks(xc)
        ax2.set_xticklabels(c_lbls)
        ax2.set_ylim(0, max(bc_m) * 1.18)
        ax2.set_ylabel("Mean Frequency (MHz)")
        ax2.set_title("CPU & GPU Clock Throttling")
        ax2.legend()

        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, "fig5_cpu_gpu_power_clocks.png"))
        plt.close()


def main():
    cfx_rec, raw_ft = load_capframex_files(DATA_DIR)
    gpuz_rec, ts_dict = load_gpuz_files(DATA_DIR)

    all_labels = sorted(set(cfx_rec.keys()) | set(gpuz_rec.keys()))
    merged = []
    for lbl in all_labels:
        row = {}
        row.update(cfx_rec.get(lbl, {"run_label": lbl}))
        row.update(gpuz_rec.get(lbl, {}))
        merged.append(row)

    df = pd.DataFrame(merged).sort_values(["condition", "run_num"]).reset_index(drop=True)
    comp = build_comparison_table(df)

    df.to_csv(os.path.join(OUT_DIR, "summary_per_run.csv"), index=False)
    comp.to_csv(os.path.join(OUT_DIR, "summary_comparison.csv"), index=False)
    generate_figures(df, raw_ft, ts_dict)

    print("=== PER-RUN SUMMARY ===")
    cols_show = [
        "run_label",
        "avg_fps",
        "p1_fps",
        "gpu_temp_mean_c",
        "gpu_clock_mean_mhz",
        "gpu_power_mean_w",
        "cfx_cpu_power_mean",
        "cfx_cpu_max_clock_mean",
        "cfx_cpu_eff_clock_mean",
        "perfcap_thrm_pct",
    ]
    print(df[[c for c in cols_show if c in df.columns]].to_string(index=False))
    print("\n=== BASELINE VS HEAT-SOAK COMPARISON ===")
    print(comp[["metric", "baseline_mean", "baseline_sd", "heatsoak_mean", "heatsoak_sd", "pct_change", "welch_p", "cohens_d"]].to_string(index=False))


if __name__ == "__main__":
    main()