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
    ts_data = {}
    sd2 = run_obj.get("SensorData2")
    if isinstance(sd2, dict):
        mt = sd2.get("MeasureTime")
        if isinstance(mt, dict) and isinstance(mt.get("Values"), list):
            ts_data["time_s"] = pd.to_numeric(pd.Series(mt["Values"]), errors="coerce").values

        for key, obj in sd2.items():
            if not isinstance(obj, dict):
                continue
            vals = obj.get("Values")
            if not isinstance(vals, list) or len(vals) == 0:
                continue
            series = pd.to_numeric(pd.Series(vals), errors="coerce")
            arr = series.dropna()
            if len(arr) == 0:
                continue
            name = str(obj.get("Name", "")).strip().lower()
            stype = str(obj.get("Type", "")).strip().lower()
            if name == "cpu package" and stype == "temperature":
                out["cfx_cpu_temp_mean"] = float(arr.mean())
                out["cfx_cpu_temp_max"] = float(arr.max())
                ts_data["cpu_temp"] = series.values
            elif name == "cpu package" and stype == "power":
                out["cfx_cpu_power_mean"] = float(arr.mean())
                ts_data["cpu_power"] = series.values
            elif name == "cpu effective" and stype == "clock":
                out["cfx_cpu_eff_clock_mean"] = float(arr.mean())
                ts_data["cpu_eff_clock"] = series.values
            elif name == "cpu max" and stype == "clock":
                out["cfx_cpu_max_clock_mean"] = float(arr.mean())
                ts_data["cpu_max_clock"] = series.values
            elif name == "cpu total" and stype == "load":
                out["cfx_cpu_load_mean"] = float(arr.mean())
            elif name == "cpu max" and stype == "load":
                out["cfx_cpu_max_core_load_mean"] = float(arr.mean())
            elif name == "gpu core" and stype == "temperature":
                ts_data["gpu_temp_cfx"] = series.values
            elif name == "gpu core" and stype == "clock":
                ts_data["gpu_clock_cfx"] = series.values
    return out, ts_data


def load_capframex_files(data_dir):
    records = {}
    raw_frametimes = {}
    cfx_timeseries = {}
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
            ft_raw = np.asarray(cap["MsBetweenPresents"], dtype=float)
            ts_raw = np.asarray(cap.get("TimeInSeconds", np.cumsum(ft_raw) / 1000.0), dtype=float)
        else:
            ts_raw = np.asarray(cap["TimeInSeconds"], dtype=float)
            ft_raw = np.diff(ts_raw) * 1000.0
            ts_raw = ts_raw[1:]

        valid_mask = np.isfinite(ft_raw) & (ft_raw > 0)
        ft = ft_raw[valid_mask]
        ts = ts_raw[:len(valid_mask)][valid_mask]

        duration_s = float(np.sum(ft) / 1000.0)
        avg_fps = float(1000.0 / np.mean(ft))
        p25_ms = float(np.percentile(ft, 25))
        median_ms = float(np.median(ft))
        p75_ms = float(np.percentile(ft, 75))
        p95_ms = float(np.percentile(ft, 95))
        p99_ms = float(np.percentile(ft, 99))
        p999_ms = float(np.percentile(ft, 99.9))
        p1_fps = float(1000.0 / p99_ms)
        p01_fps = float(1000.0 / p999_ms)

        sorted_ft = np.sort(ft)[::-1]
        n_1pct = max(1, int(np.ceil(len(sorted_ft) * 0.01)))
        low_1pct_avg_fps = float(1000.0 / np.mean(sorted_ft[:n_1pct]))

        # Tail dispersion and 64-tick simulation cadence verification
        gt2x_mask = ft > 2.0 * median_ms
        frames_gt2x_median_pct = float(np.mean(gt2x_mask) * 100.0)
        big_ts = ts[gt2x_mask]
        tick_cadence_hz = float(1.0 / np.median(np.diff(big_ts))) if len(big_ts) > 10 else np.nan

        # Genuine severe frame-time spikes
        stutter_gt10ms_pct = float(np.mean(ft > 10.0) * 100.0)
        stutter_gt16ms_pct = float(np.mean(ft > 16.67) * 100.0)

        # Consecutive frame-to-frame delta |FT_i - FT_{i-1}|
        dft = np.abs(np.diff(ft))

        # PresentMon 2.6.0 per-frame pipeline timings (CpuActive, GpuActive, PcLatency)
        cpu_act = pd.to_numeric(pd.Series(cap.get("CpuActive", [])), errors="coerce").dropna().values
        gpu_act = pd.to_numeric(pd.Series(cap.get("GpuActive", [])), errors="coerce").dropna().values
        pc_lat = pd.to_numeric(pd.Series(cap.get("PcLatency", [])), errors="coerce").dropna().values

        n_both = min(len(cpu_act), len(gpu_act))
        cpu_bound_pct = float(np.mean(cpu_act[:n_both] > gpu_act[:n_both]) * 100.0) if n_both > 0 else np.nan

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
            "ft_iqr_ms": p75_ms - p25_ms,
            "ft_p95_ms": p95_ms,
            "ft_p99_ms": p99_ms,
            "ft_p999_ms": p999_ms,
            "ft_p99_minus_p50_ms": p99_ms - median_ms,
            "consecutive_dft_mean_ms": float(np.mean(dft)),
            "consecutive_dft_p99_ms": float(np.percentile(dft, 99)),
            "frames_gt2x_median_pct": frames_gt2x_median_pct,
            "tick_cadence_hz": tick_cadence_hz,
            "stutter_gt10ms_pct": stutter_gt10ms_pct,
            "stutter_gt16ms_pct": stutter_gt16ms_pct,
            "cpu_active_mean_ms": float(np.mean(cpu_act)) if len(cpu_act) else np.nan,
            "cpu_active_p99_ms": float(np.percentile(cpu_act, 99)) if len(cpu_act) else np.nan,
            "gpu_active_mean_ms": float(np.mean(gpu_act)) if len(gpu_act) else np.nan,
            "gpu_active_p99_ms": float(np.percentile(gpu_act, 99)) if len(gpu_act) else np.nan,
            "cpu_bound_frames_pct": cpu_bound_pct,
            "pc_latency_mean_ms": float(np.mean(pc_lat)) if len(pc_lat) else np.nan,
            "pc_latency_p99_ms": float(np.percentile(pc_lat, 99)) if len(pc_lat) else np.nan,
        }
        sensors, ts_data = extract_capframex_sensors(run_obj)
        rec.update(sensors)
        records[label] = rec
        raw_frametimes[label] = ft
        cfx_timeseries[label] = ts_data
    return records, raw_frametimes, cfx_timeseries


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

        p_pwr = float(((perf & 1) > 0).sum() / n_perf * 100.0)
        p_thrm = float(((perf & 2) > 0).sum() / n_perf * 100.0)
        p_vrel = float(((perf & 4) > 0).sum() / n_perf * 100.0)
        p_vop = float(((perf & 8) > 0).sum() / n_perf * 100.0)
        p_util = float(((perf & 16) > 0).sum() / n_perf * 100.0)

        ram_mib = float(active[col_ram].mean()) if col_ram else np.nan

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
            "ram_used_mean_mb": ram_mib,
            "ram_used_mean_gib": ram_mib / 1024.0 if np.isfinite(ram_mib) else np.nan,
            "perfcap_pwr_pct": p_pwr,
            "perfcap_thrm_pct": p_thrm,
            "perfcap_vrel_pct": p_vrel,
            "perfcap_vop_pct": p_vop,
            "perfcap_util_pct": p_util,
            "perfcap_sum_pct": p_pwr + p_thrm + p_vrel + p_vop + p_util,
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


def cohens_d_and_hedges_g(a, b):
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return np.nan, np.nan
    va, vb = np.var(a, ddof=1), np.var(b, ddof=1)
    pooled = np.sqrt(((na - 1) * va + (nb - 1) * vb) / (na + nb - 2))
    if pooled == 0:
        return 0.0, 0.0
    d = float((np.mean(b) - np.mean(a)) / pooled)
    df_dof = na + nb - 2
    j = 1.0 - 3.0 / (4.0 * df_dof - 1.0)
    return d, float(d * j)


def holm_bonferroni(pvals):
    pvals = np.asarray(pvals, dtype=float)
    out = np.full(len(pvals), np.nan)
    valid = np.where(np.isfinite(pvals))[0]
    if len(valid) == 0:
        return out
    vp = pvals[valid]
    order = np.argsort(vp)
    m = len(vp)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, vp[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    out[valid] = adj
    return out


def build_comparison_table(df):
    metrics = [
        "avg_fps",
        "p1_fps",
        "low_1pct_avg_fps",
        "p01_fps",
        "ft_mean_ms",
        "ft_median_ms",
        "ft_sd_ms",
        "ft_iqr_ms",
        "ft_p99_ms",
        "ft_p99_minus_p50_ms",
        "ft_p999_ms",
        "consecutive_dft_mean_ms",
        "frames_gt2x_median_pct",
        "tick_cadence_hz",
        "stutter_gt10ms_pct",
        "stutter_gt16ms_pct",
        "cpu_active_mean_ms",
        "cpu_active_p99_ms",
        "gpu_active_mean_ms",
        "gpu_active_p99_ms",
        "cpu_bound_frames_pct",
        "pc_latency_mean_ms",
        "pc_latency_p99_ms",
        "gpu_temp_mean_c",
        "gpu_hotspot_mean_c",
        "gpu_clock_mean_mhz",
        "gpu_power_mean_w",
        "gpu_load_mean_pct",
        "cfx_cpu_temp_mean",
        "cpu_temp_mean_c",
        "cfx_cpu_power_mean",
        "cfx_cpu_max_clock_mean",
        "cfx_cpu_eff_clock_mean",
        "total_power_w",
        "perfcap_thrm_pct",
        "perfcap_pwr_pct",
        "perfcap_vrel_pct",
        "perfcap_util_pct",
        "ram_used_mean_gib",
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
        d_val, g_val = cohens_d_and_hedges_g(a, b)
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
                "cohens_d": d_val,
                "hedges_g": g_val,
            }
        )
    comp = pd.DataFrame(rows)
    comp["holm_p"] = holm_bonferroni(comp["welch_p"].values)
    return comp


def build_sensitivity_and_correlations(df):
    base_no5 = df[(df["condition"] == "baseline") & (df["run_label"] != "baseline5")]
    heat = df[df["condition"] == "heatsoak"]
    sens_rows = []
    for m in ["avg_fps", "p1_fps", "low_1pct_avg_fps", "p01_fps", "ft_p999_ms"]:
        a = base_no5[m].dropna().values
        b = heat[m].dropna().values
        t_stat, p_w = stats.ttest_ind(a, b, equal_var=False)
        _, p_u = stats.mannwhitneyu(a, b, alternative="two-sided")
        d_val, g_val = cohens_d_and_hedges_g(a, b)
        sens_rows.append(
            {
                "metric": m,
                "baseline_no5_mean": float(np.mean(a)),
                "baseline_no5_sd": float(np.std(a, ddof=1)),
                "heatsoak_mean": float(np.mean(b)),
                "heatsoak_sd": float(np.std(b, ddof=1)),
                "pct_change": float((np.mean(b) - np.mean(a)) / np.mean(a) * 100.0),
                "welch_p": float(p_w),
                "mannwhitney_p": float(p_u),
                "hedges_g": g_val,
            }
        )
    sens_df = pd.DataFrame(sens_rows)

    corr_pairs = [
        ("cfx_cpu_max_clock_mean", "avg_fps"),
        ("total_power_w", "p1_fps"),
        ("perfcap_thrm_pct", "p1_fps"),
        ("cpu_active_p99_ms", "ft_p99_ms"),
    ]
    corr_rows = []
    for cond in ["baseline", "heatsoak"]:
        sub = df[df["condition"] == cond]
        for xcol, ycol in corr_pairs:
            if xcol in sub.columns and ycol in sub.columns:
                r_val, p_val = stats.pearsonr(sub[xcol], sub[ycol])
                corr_rows.append({"condition": cond, "x": xcol, "y": ycol, "pearson_r": float(r_val), "p_val": float(p_val)})
    corr_df = pd.DataFrame(corr_rows)
    return sens_df, corr_df


def annotate_bars(ax, bars, sds=None, fmt="{:.2f}", fontsize=7.6):
    for i, bar in enumerate(bars):
        h = bar.get_height()
        offset = sds[i] if (sds is not None and np.isfinite(sds[i])) else 0.0
        ax.annotate(
            fmt.format(h),
            (bar.get_x() + bar.get_width() / 2, h + offset),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            fontsize=fontsize,
        )


def generate_figures(df, raw_ft, ts_dict, cfx_ts):
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})
    base = df[df["condition"] == "baseline"]
    heat = df[df["condition"] == "heatsoak"]
    w = 0.37

    # Fig 1: Frame Rate Comparison (2 decimals matching Table II)
    fig, ax = plt.subplots(figsize=(8.0, 4.6), dpi=300)
    labels = ["Average FPS", "1% Low (P99)", "1% Low Avg", "0.1% Low (P99.9)"]
    cols = ["avg_fps", "p1_fps", "low_1pct_avg_fps", "p01_fps"]
    x = np.arange(len(labels))
    b_means = [base[c].mean() for c in cols]
    b_sds = [base[c].std(ddof=1) for c in cols]
    h_means = [heat[c].mean() for c in cols]
    h_sds = [heat[c].std(ddof=1) for c in cols]
    r1 = ax.bar(x - w / 2, b_means, w, yerr=b_sds, capsize=4, label="Elevated Cold-Start Baseline", color="#2563EB")
    r2 = ax.bar(x + w / 2, h_means, w, yerr=h_sds, capsize=4, label="Flat-Surface Heat-Soak", color="#DC2626")
    annotate_bars(ax, r1, b_sds, fmt="{:.2f}", fontsize=7.5)
    annotate_bars(ax, r2, h_sds, fmt="{:.2f}", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, max(b_means) * 1.16)
    ax.set_ylabel("Frames Per Second (FPS)")
    ax.set_title("CS2 Frame Rate Performance: Baseline vs. Heat-Soak (n = 5 per condition)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig1_fps_comparison.png"))
    plt.close()

    # Fig 2: Upper-Tail Frame-Time ECDF (cropped cleanly to [5.5, 11.5] ms!)
    base_ft = np.concatenate([v for k, v in raw_ft.items() if k.startswith("baseline")])
    heat_ft = np.concatenate([v for k, v in raw_ft.items() if k.startswith("heatsoak")])
    fig, ax = plt.subplots(figsize=(7.6, 4.5), dpi=300)
    for arr, lbl, clr in [(base_ft, "Baseline (Pooled, n = 192,803 frames)", "#2563EB"),
                          (heat_ft, "Heat-Soak (Pooled, n = 144,441 frames)", "#DC2626")]:
        s = np.sort(arr)
        y = np.arange(1, len(s) + 1) / len(s) * 100.0
        ax.plot(s, y, label=lbl, color=clr, linewidth=1.9)
    x_min = max(0.0, np.floor(min(np.percentile(base_ft, 90), np.percentile(heat_ft, 90)) * 2.0) / 2.0 - 0.5)
    x_max = np.ceil(max(np.percentile(base_ft, 99.9), np.percentile(heat_ft, 99.9)) * 2.0) / 2.0 + 0.5
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(90, 100.1)
    ax.axhline(99, color="#475569", linestyle="--", linewidth=1.1, label="99th Percentile (1% Low Threshold)")
    ax.set_xlabel("Frame Time (ms)")
    ax.set_ylabel("Cumulative Percentage of Frames (%)")
    ax.set_title("Upper-Tail Frame-Time Distribution (90th–100th Percentile ECDF)")
    ax.legend(loc="lower right", framealpha=0.95)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig2_frametime_tail_ecdf.png"))
    plt.close()

    # Fig 3: 3-Panel Representative Time-Series (Temps + CPU Max Clock + GPU Core Clock)
    b_keys = sorted([k for k in ts_dict if k.startswith("baseline")])
    h_keys = sorted([k for k in ts_dict if k.startswith("heatsoak")])
    if b_keys and h_keys:
        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(8.2, 7.6), dpi=300, sharex=True)
        for key, lbl, clr in [(b_keys[0], f"{b_keys[0]} (Baseline)", "#2563EB"),
                              (h_keys[0], f"{h_keys[0]} (Heat-Soak)", "#DC2626")]:
            tdf = ts_dict[key]
            ax1.plot(tdf["elapsed_s"], tdf["gpu_temp"], label=f"GPU Temp — {lbl}", color=clr, linewidth=1.6)
            ax1.plot(tdf["elapsed_s"], tdf["cpu_temp"], label=f"CPU Temp — {lbl}", color=clr, linestyle="--", alpha=0.65, linewidth=1.2)
            ax3.plot(tdf["elapsed_s"], tdf["gpu_clock"], label=f"GPU Core Clock — {lbl}", color=clr, linewidth=1.5)
            if key in cfx_ts and "time_s" in cfx_ts[key] and "cpu_max_clock" in cfx_ts[key]:
                t_cfx = cfx_ts[key]["time_s"]
                c_clk = cfx_ts[key]["cpu_max_clock"]
                m_len = min(len(t_cfx), len(c_clk))
                ax2.plot(t_cfx[:m_len], c_clk[:m_len], label=f"CPU Max Clock — {lbl}", color=clr, linewidth=1.4)

        ax1.axhline(86.0, color="black", linestyle=":", linewidth=1.0, label="GPU Thermal Limit (~86 °C)")
        ax1.set_ylabel("Temperature (°C)")
        ax1.set_title("Representative Thermal, CPU Max Clock, and GPU Core Clock Trajectories")
        ax1.legend(ncol=2, fontsize=8, loc="lower right")

        ax2.set_ylabel("CPU Max Clock (MHz)")
        ax2.legend(fontsize=8, loc="lower left")

        ax3.set_xlabel("Elapsed Benchmark Time (s)")
        ax3.set_ylabel("GPU Core Clock (MHz)")
        ax3.legend(fontsize=8, loc="lower left")

        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, "fig3_thermal_clock_timeseries.png"))
        plt.close()

    # Fig 4: NVAPI PerfCap Reasons (2 decimals matching Table II + bitmask note)
    fig, ax = plt.subplots(figsize=(7.8, 4.6), dpi=300)
    pc_cols = ["perfcap_thrm_pct", "perfcap_pwr_pct", "perfcap_vrel_pct", "perfcap_util_pct"]
    pc_labels = ["Thermal Limit\n(Thrm)", "Power Limit\n(Pwr)", "Voltage Rel.\n(VRel)", "Utilization\n(Util)*"]
    x = np.arange(len(pc_labels))
    b_pc = [base[c].mean() for c in pc_cols]
    h_pc = [heat[c].mean() for c in pc_cols]
    r1 = ax.bar(x - w / 2, b_pc, w, label="Baseline", color="#2563EB")
    r2 = ax.bar(x + w / 2, h_pc, w, label="Heat-Soak", color="#DC2626")
    annotate_bars(ax, r1, fmt="{:.2f}%", fontsize=7.8)
    annotate_bars(ax, r2, fmt="{:.2f}%", fontsize=7.8)
    ax.set_xticks(x)
    ax.set_xticklabels(pc_labels)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Active Benchmark Time (%)")
    ax.set_title("GPU Performance Cap Reasons (Non-Exclusive NVAPI Bitmask Flags)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig4_perfcap_reasons.png"))
    plt.close()

    # Fig 5: CPU + GPU Power Contraction & Clock Throttling
    needed_cpu = ["cfx_cpu_power_mean", "cfx_cpu_max_clock_mean", "cfx_cpu_eff_clock_mean"]
    if all(c in df.columns for c in needed_cpu):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.4), dpi=300)
        p_cols = ["cfx_cpu_power_mean", "gpu_power_mean_w"]
        p_lbls = ["CPU Package\nPower", "GPU Board\nPower"]
        xp = np.arange(len(p_lbls))
        bp_m = [base[c].mean() for c in p_cols]
        bp_s = [base[c].std(ddof=1) for c in p_cols]
        hp_m = [heat[c].mean() for c in p_cols]
        hp_s = [heat[c].std(ddof=1) for c in p_cols]
        r1 = ax1.bar(xp - w / 2, bp_m, w, yerr=bp_s, capsize=4, label="Baseline", color="#2563EB")
        r2 = ax1.bar(xp + w / 2, hp_m, w, yerr=hp_s, capsize=4, label="Heat-Soak", color="#DC2626")
        annotate_bars(ax1, r1, bp_s, fmt="{:.2f} W", fontsize=7.8)
        annotate_bars(ax1, r2, hp_s, fmt="{:.2f} W", fontsize=7.8)
        ax1.set_xticks(xp)
        ax1.set_xticklabels(p_lbls)
        ax1.set_ylim(0, max(bp_m) * 1.22)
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
        annotate_bars(ax2, r3, bc_s, fmt="{:.0f}", fontsize=7.8)
        annotate_bars(ax2, r4, hc_s, fmt="{:.0f}", fontsize=7.8)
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
    cfx_rec, raw_ft, cfx_ts = load_capframex_files(DATA_DIR)
    gpuz_rec, ts_dict = load_gpuz_files(DATA_DIR)

    all_labels = sorted(set(cfx_rec.keys()) | set(gpuz_rec.keys()))
    merged = []
    for lbl in all_labels:
        row = {}
        row.update(cfx_rec.get(lbl, {"run_label": lbl}))
        row.update(gpuz_rec.get(lbl, {}))
        merged.append(row)

    df = pd.DataFrame(merged).sort_values(["condition", "run_num"]).reset_index(drop=True)
    if "cfx_cpu_power_mean" in df.columns and "gpu_power_mean_w" in df.columns:
        df["total_power_w"] = df["cfx_cpu_power_mean"] + df["gpu_power_mean_w"]

    comp = build_comparison_table(df)
    sens_df, corr_df = build_sensitivity_and_correlations(df)

    df.to_csv(os.path.join(OUT_DIR, "summary_per_run.csv"), index=False)
    comp.to_csv(os.path.join(OUT_DIR, "summary_comparison.csv"), index=False)
    sens_df.to_csv(os.path.join(OUT_DIR, "sensitivity_no_baseline5.csv"), index=False)
    corr_df.to_csv(os.path.join(OUT_DIR, "within_group_correlations.csv"), index=False)
    generate_figures(df, raw_ft, ts_dict, cfx_ts)

    print("=== KEY NEW PRESENTMON PIPELINE METRICS ===")
    new_cols = ["run_label", "avg_fps", "p1_fps", "cpu_active_mean_ms", "cpu_active_p99_ms",
                "gpu_active_mean_ms", "gpu_active_p99_ms", "cpu_bound_frames_pct",
                "pc_latency_mean_ms", "pc_latency_p99_ms", "tick_cadence_hz", "stutter_gt10ms_pct"]
    print(df[[c for c in new_cols if c in df.columns]].to_string(index=False))

    print("\n=== BASELINE VS HEAT-SOAK (WITH HOLM-BONFERRONI & HEDGES' g) ===")
    print(comp[["metric", "baseline_mean", "heatsoak_mean", "pct_change", "welch_p", "holm_p", "hedges_g"]].to_string(index=False))

    print("\n=== SENSITIVITY ANALYSIS (EXCLUDING baseline5) ===")
    print(sens_df.to_string(index=False))

    print("\n=== WITHIN-GROUP CORRELATIONS ===")
    print(corr_df.to_string(index=False))


if __name__ == "__main__":
    main()