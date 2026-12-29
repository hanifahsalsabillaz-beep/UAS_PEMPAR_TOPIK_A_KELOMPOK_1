import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "results"
FIG_DIR = RES_DIR / "figures"

REQUIRED_FILES = [
    "cpu_summary.csv",
    "gpu_summary.csv",
    "cpu_cold_start.csv",
    "gpu_cold_start.csv",
    "detection_snr.csv",
    "env_cpu.json",
    "env_gpu.json",
]

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def check_inputs():
    missing = [f for f in REQUIRED_FILES if not (RES_DIR / f).is_file()]
    if missing:
        print("[GAGAL] File berikut belum ada di folder results/:")
        for m in missing:
            print(f"  - {m}")
        sys.exit(1)


def find_breakeven_n(sizes, t_cpu, t_gpu):
    """Cari titik break-even N di mana t_gpu <= t_cpu (interpolasi log-log)."""
    sizes = np.asarray(sizes, dtype=float)
    t_cpu = np.asarray(t_cpu, dtype=float)
    t_gpu = np.asarray(t_gpu, dtype=float)
    ratio = t_gpu / t_cpu
    if np.all(ratio <= 1.0):
        return f"<= {int(sizes[0]):,} (GPU unggul di semua N)"
    if np.all(ratio > 1.0):
        return f"> {int(sizes[-1]):,} (CPU lebih cepat s.d. N maks)"
    for i in range(len(sizes) - 1):
        if ratio[i] > 1.0 and ratio[i + 1] <= 1.0:
            x0, x1 = np.log10(sizes[i]), np.log10(sizes[i + 1])
            y0, y1 = np.log10(ratio[i]), np.log10(ratio[i + 1])
            x_cross = x0 - y0 * (x1 - x0) / (y1 - y0)
            return f"~{int(round(10 ** x_cross)):,} sampel"
    return "Tidak terdeteksi perpotongan tunggal"


def build_combined_table(df_cpu: pd.DataFrame, df_gpu: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for op in ("fft", "correlate"):
        for n in sorted(df_cpu["n"].unique()):
            c_sub = df_cpu[(df_cpu["op"] == op) & (df_cpu["n"] == n)]
            g_sub = df_gpu[(df_gpu["op"] == op) & (df_gpu["n"] == n)]
            if c_sub.empty or g_sub.empty:
                continue

            c_seq = c_sub[c_sub["method"] == "numpy_seq"].iloc[0]
            c_par_all = c_sub[c_sub["method"] != "numpy_seq"]
            c_par_best = c_par_all.loc[c_par_all["median_s"].idxmin()]
            g_row = g_sub.iloc[0]

            cpu_seq_ms = c_seq["median_s"] * 1e3
            cpu_par_ms = c_par_best["median_s"] * 1e3
            h2d_ms = g_row["median_h2d_s"] * 1e3
            kern_ms = g_row["median_kernel_s"] * 1e3
            d2h_ms = g_row["median_d2h_s"] * 1e3
            tot_ms = g_row["median_total_s"] * 1e3
            overhead_pct = ((h2d_ms + d2h_ms) / tot_ms) * 100.0 if tot_ms > 0 else 0.0

            rows.append({
                "op": op,
                "n": int(n),
                "cpu_seq_ms": round(cpu_seq_ms, 4),
                "cpu_par_best_p": int(c_par_best["workers"]),
                "cpu_par_best_ms": round(cpu_par_ms, 4),
                "gpu_h2d_ms": round(h2d_ms, 4),
                "gpu_kernel_ms": round(kern_ms, 4),
                "gpu_d2h_ms": round(d2h_ms, 4),
                "gpu_total_ms": round(tot_ms, 4),
                "speedup_gpu_tot_vs_cpu_seq": round(cpu_seq_ms / tot_ms, 2),
                "speedup_gpu_tot_vs_cpu_par": round(cpu_par_ms / tot_ms, 2),
                "speedup_gpu_kern_vs_cpu_par": round(cpu_par_ms / kern_ms, 2),
                "gpu_transfer_pct": round(overhead_pct, 1),
                "cpu_seq_msps": round(c_seq["throughput_msps"], 2),
                "cpu_par_msps": round(c_par_best["throughput_msps"], 2),
                "gpu_tot_msps": round(g_row["throughput_total_msps"], 2),
                "gpu_kern_msps": round(g_row["throughput_kernel_msps"], 2),
            })
    return pd.DataFrame(rows)


def plot_fig1_runtime_breakeven(df_comb: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    titles = {"fft": "(a) FFT 1D Kompleks", "correlate": "(b) Korelasi / Matched Filter (M=128)"}

    for ax, op in zip(axes, ("fft", "correlate")):
        sub = df_comb[df_comb["op"] == op].sort_values("n")
        n = sub["n"].values
        ax.loglog(n, sub["cpu_seq_ms"], "o--", color="#555555", label="CPU Sekuensial (NumPy)")
        ax.loglog(n, sub["cpu_par_best_ms"], "s-", color="#1f77b4", label="CPU Paralel (Terbaik)")
        ax.loglog(n, sub["gpu_total_ms"], "^-", color="#d62728", linewidth=2, label="GPU Total (H2D+Kernel+D2H)")
        ax.loglog(n, sub["gpu_kernel_ms"], "v:", color="#2ca02c", label="GPU Kernel Saja")

        be = find_breakeven_n(n, sub["cpu_par_best_ms"], sub["gpu_total_ms"])
        ax.set_title(f"{titles[op]}\nBreak-even GPU vs CPU Par: {be}", fontsize=10)
        ax.set_xlabel("Ukuran Sinyal N (sampel kompleks)")
        ax.set_ylabel("Waktu Eksekusi Median (ms)")
        ax.set_xticks(n)
        ax.set_xticklabels([f"$10^{int(np.log10(v))}$" for v in n])
        ax.legend(loc="upper left", frameon=True)

    fig.suptitle("Perbandingan Waktu Eksekusi & Titik Break-Even CPU vs GPU (T4)", fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig1_runtime_and_breakeven.png")
    plt.close(fig)


def plot_fig2_cpu_scaling(df_cpu: pd.DataFrame):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6))
    ops = [("fft", "FFT CPU (SciPy)"), ("correlate", "Korelasi CPU (Numba)")]
    n_targets = [1_000_000, 10_000_000]
    styles = {1_000_000: ("o--", "#ff7f0e", "$N=10^6$"), 10_000_000: ("s-", "#1f77b4", "$N=10^7$")}

    for col, (op, label) in enumerate(ops):
        sub_op = df_cpu[(df_cpu["op"] == op) & (df_cpu["method"] != "numpy_seq")]
        workers = sorted(sub_op["workers"].unique())

        ax_s = axes[0, col]
        ax_s.plot(workers, workers, "k:", alpha=0.6, label="Ideal ($S=p$)")
        for n_val in n_targets:
            s_n = sub_op[sub_op["n"] == n_val].sort_values("workers")
            if s_n.empty:
                continue
            mk, clr, lbl = styles[n_val]
            ax_s.plot(s_n["workers"], s_n["speedup_rel"], mk, color=clr, linewidth=2, label=f"Speedup Rel ({lbl})")
        ax_s.set_title(f"Strong Scaling Speedup — {label}")
        ax_s.set_xlabel("Jumlah Thread (p)")
        ax_s.set_ylabel("Speedup Relatif ($T_1 / T_p$)")
        ax_s.set_xticks(workers)
        ax_s.legend(loc="upper left")

        ax_e = axes[1, col]
        ax_e.axhline(1.0, color="k", linestyle=":", alpha=0.6, label="Ideal ($E=1.0$)")
        for n_val in n_targets:
            s_n = sub_op[sub_op["n"] == n_val].sort_values("workers")
            if s_n.empty:
                continue
            mk, clr, lbl = styles[n_val]
            ax_e.plot(s_n["workers"], s_n["eff_rel"], mk, color=clr, linewidth=2, label=f"Efisiensi ({lbl})")
        ax_e.set_title(f"Efisiensi Paralel CPU — {label}")
        ax_e.set_xlabel("Jumlah Thread (p)")
        ax_e.set_ylabel("Efisiensi ($S_p / p$)")
        ax_e.set_xticks(workers)
        ax_e.set_ylim(0, 1.15)
        ax_e.legend(loc="lower left")

    fig.suptitle("Analisis Strong Scaling CPU Lokal (Speedup & Efisiensi)", fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig2_cpu_scaling_speedup_efficiency.png")
    plt.close(fig)


def plot_fig3_gpu_breakdown(df_comb: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    titles = {"fft": "(a) Proporsi Waktu GPU — FFT (cuFFT)", "correlate": "(b) Proporsi Waktu GPU — Korelasi (RawKernel)"}

    for ax, op in zip(axes, ("fft", "correlate")):
        sub = df_comb[df_comb["op"] == op].sort_values("n")
        x_idx = np.arange(len(sub))
        labels = [f"$10^{int(np.log10(v))}$" for v in sub["n"]]

        tot = sub["gpu_total_ms"].values
        h2d_p = (sub["gpu_h2d_ms"].values / tot) * 100.0
        kern_p = (sub["gpu_kernel_ms"].values / tot) * 100.0
        d2h_p = (sub["gpu_d2h_ms"].values / tot) * 100.0

        ax.bar(x_idx, h2d_p, width=0.55, color="#4e79a7", label="Transfer H2D")
        ax.bar(x_idx, kern_p, width=0.55, bottom=h2d_p, color="#59a14f", label="Komputasi Kernel")
        ax.bar(x_idx, d2h_p, width=0.55, bottom=h2d_p + kern_p, color="#e15759", label="Transfer D2H")

        for i in range(len(sub)):
            ax.text(i, 102, f"{tot[i]:.2f} ms", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
            if h2d_p[i] >= 10:
                ax.text(i, h2d_p[i] / 2, f"{h2d_p[i]:.0f}%", ha="center", va="center", color="white", fontsize=8, fontweight="bold")
            if kern_p[i] >= 10:
                ax.text(i, h2d_p[i] + kern_p[i] / 2, f"{kern_p[i]:.0f}%", ha="center", va="center", color="white", fontsize=8, fontweight="bold")
            if d2h_p[i] >= 10:
                ax.text(i, h2d_p[i] + kern_p[i] + d2h_p[i] / 2, f"{d2h_p[i]:.0f}%", ha="center", va="center", color="white", fontsize=8, fontweight="bold")

        ax.set_title(titles[op])
        ax.set_xlabel("Ukuran Sinyal N")
        ax.set_ylabel("Proporsi Waktu Total GPU (%)")
        ax.set_xticks(x_idx)
        ax.set_xticklabels(labels)
        ax.set_ylim(0, 115)
        ax.legend(loc="lower right", frameon=True)

    fig.suptitle("Pemecahan Waktu GPU: Overhead Transfer PCIe (H2D/D2H) vs Komputasi Kernel", fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig3_gpu_breakdown_h2d_kernel_d2h.png")
    plt.close(fig)


def plot_fig4_throughput_and_snr(df_comb: pd.DataFrame, df_det: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))

    ax1 = axes[0]
    sub_10m = df_comb[df_comb["n"] == 10_000_000].set_index("op")
    ops_order = ["fft", "correlate"]
    x = np.arange(len(ops_order))
    w = 0.2

    vals_seq = [sub_10m.loc[o, "cpu_seq_msps"] for o in ops_order]
    vals_par = [sub_10m.loc[o, "cpu_par_msps"] for o in ops_order]
    vals_gtot = [sub_10m.loc[o, "gpu_tot_msps"] for o in ops_order]
    vals_gkern = [sub_10m.loc[o, "gpu_kern_msps"] for o in ops_order]

    b1 = ax1.bar(x - 1.5 * w, vals_seq, w, color="#7f7f7f", label="CPU Seq")
    b2 = ax1.bar(x - 0.5 * w, vals_par, w, color="#1f77b4", label="CPU Paralel")
    b3 = ax1.bar(x + 0.5 * w, vals_gtot, w, color="#d62728", label="GPU Total")
    b4 = ax1.bar(x + 1.5 * w, vals_gkern, w, color="#2ca02c", label="GPU Kernel")

    ax1.set_yscale("log")
    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h * 1.12, f"{h:.0f}", ha="center", va="bottom", fontsize=7.5)

    ax1.set_title("(a) Throughput Pemrosesan pada $N=10^7$")
    ax1.set_ylabel("Throughput (Msps, skala log)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(["FFT 1D", "Korelasi (M=128)"])
    ax1.set_ylim(top=max(vals_gkern) * 3.0)
    ax1.legend(loc="upper left", ncol=2, frameon=True)

    ax2 = axes[1]
    df_det = df_det.sort_values("snr_db")
    ax2.plot(df_det["snr_db"], df_det["acc_pct"], "o-", color="#9467bd", linewidth=2, markersize=6)
    for xv, yv in zip(df_det["snr_db"], df_det["acc_pct"]):
        ax2.text(xv, yv - 6 if yv > 85 else yv + 4, f"{yv:.0f}%", ha="center", fontsize=8)
    ax2.set_title("(b) Akurasi Deteksi Matched Filter QPSK vs SNR")
    ax2.set_xlabel("Signal-to-Noise Ratio (dB)")
    ax2.set_ylabel("Akurasi Deteksi Puncak (%)")
    ax2.set_ylim(-5, 112)

    fig.suptitle("Throughput Puncak ($N=10^7$) & Validasi Deteksi Sinyal Lintas SNR", fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig4_throughput_and_snr.png")
    plt.close(fig)


def main():
    check_inputs()
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    df_cpu = pd.read_csv(RES_DIR / "cpu_summary.csv")
    df_gpu = pd.read_csv(RES_DIR / "gpu_summary.csv")
    df_cold_cpu = pd.read_csv(RES_DIR / "cpu_cold_start.csv")
    df_cold_gpu = pd.read_csv(RES_DIR / "gpu_cold_start.csv")
    df_det = pd.read_csv(RES_DIR / "detection_snr.csv")
    env_cpu = json.loads((RES_DIR / "env_cpu.json").read_text(encoding="utf-8"))
    env_gpu = json.loads((RES_DIR / "env_gpu.json").read_text(encoding="utf-8"))

    df_comb = build_combined_table(df_cpu, df_gpu)
    df_comb.to_csv(RES_DIR / "combined_comparison.csv", index=False)

    plot_fig1_runtime_breakeven(df_comb)
    plot_fig2_cpu_scaling(df_cpu)
    plot_fig3_gpu_breakdown(df_comb)
    plot_fig4_throughput_and_snr(df_comb, df_det)

    print("=== RINGKASAN LINGKUNGAN ===")
    print(f"CPU : {env_cpu['cpu']} | Fisik={env_cpu['core_fisik']}, Logis={env_cpu['core_logis']} | RAM={env_cpu['ram_gb']} GB | Python {env_cpu['python']} (GIL={env_cpu['gil_aktif']})")
    print(f"GPU : {env_gpu['gpu_name']} | VRAM={env_gpu['vram_gb']} GB | CUDA={env_gpu['cuda_runtime_version']} | CuPy={env_gpu['cupy_version']}")

    print("\n=== COLD-START (TERPISAH DARI WAKTU INTI) ===")
    for _, r in pd.concat([df_cold_cpu, df_cold_gpu], ignore_index=True).iterrows():
        print(f"  {r['op']:9s} | {r['method']:28s} : {r['time_s']:.4f} s")

    print("\n=== PERBANDINGAN CPU vs GPU (results/combined_comparison.csv) ===")
    cols_show = [
        "op", "n", "cpu_seq_ms", "cpu_par_best_p", "cpu_par_best_ms",
        "gpu_total_ms", "gpu_kernel_ms", "gpu_transfer_pct",
        "speedup_gpu_tot_vs_cpu_seq", "speedup_gpu_tot_vs_cpu_par",
    ]
    print(df_comb[cols_show].to_string(index=False))

    print("\n=== TITIK BREAK-EVEN (GPU TOTAL vs CPU PARALEL TERBAIK) ===")
    for op in ("fft", "correlate"):
        sub = df_comb[df_comb["op"] == op].sort_values("n")
        be = find_breakeven_n(sub["n"], sub["cpu_par_best_ms"], sub["gpu_total_ms"])
        print(f"  {op.upper():9s} : {be}")

    print("\n=== STRONG SCALING CPU & KARP-FLATT (N = 10,000,000) ===")
    sc10m = df_cpu[(df_cpu["n"] == 10_000_000) & (df_cpu["method"] != "numpy_seq")]
    print(sc10m[["op", "workers", "median_s", "speedup_abs", "speedup_rel", "eff_rel", "karp_flatt_rel", "median_freq_mhz", "peak_rss_mb"]].to_string(index=False))

    print("\n=== DETEKSI MATCHED FILTER LINTAS SNR ===")
    print(df_det.to_string(index=False))

    print(f"\nSELESAI! 4 grafik 300 DPI tersimpan di: {FIG_DIR}")
    for p in sorted(FIG_DIR.glob("*.png")):
        print(f"  - {p.name}")


if __name__ == "__main__":
    main()