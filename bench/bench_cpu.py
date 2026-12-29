import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import importlib
import json
import platform
import sys
import time
from pathlib import Path

import numba
import numpy as np
import pandas as pd
import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.rf_cpu import (
    fft_sequential,
    fft_cpu_parallel,
    correlate_sequential,
    correlate_cpu_numba,
    normalized_rel_error,
)

SIZES = [10_000, 100_000, 1_000_000, 10_000_000]
WORKERS_LIST = [1, 2, 4, 8]
N_RUNS = 5
OUT_DIR = ROOT / "results"


def find_data_dir() -> Path:
    for folder in ("Data", "data"):
        p = ROOT / folder / "verified" / "topik_a"
        if p.is_dir():
            return p
    sys.exit("[GAGAL] Folder verified/topik_a tidak ditemukan.")


def collect_env() -> dict:
    libs = {}
    for name in ("numpy", "scipy", "numba", "pandas", "matplotlib", "psutil", "threadpoolctl"):
        try:
            libs[name] = importlib.import_module(name).__version__
        except ImportError:
            libs[name] = None
    freq = psutil.cpu_freq()
    gil = getattr(sys, "_is_gil_enabled", lambda: True)()
    return {
        "host": platform.node(),
        "os": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
        "core_fisik": psutil.cpu_count(logical=False),
        "core_logis": psutil.cpu_count(logical=True),
        "cpu_freq_current_mhz": round(freq.current, 1) if freq else None,
        "cpu_freq_max_mhz": round(freq.max, 1) if freq else None,
        "numba_max_threads": numba.config.NUMBA_NUM_THREADS,
        "ram_gb": round(psutil.virtual_memory().total / 2**30, 2),
        "python": platform.python_version(),
        "gil_aktif": gil,
        "pustaka": libs,
        "env_threads": {
            k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
        },
    }


def measure_runs(fn, *args, n_runs=N_RUNS, warmup=1):
    proc = psutil.Process()
    for _ in range(warmup):
        out = fn(*args)
    times = []
    rss_list = []
    freq_list = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        out = fn(*args)
        t1 = time.perf_counter()
        times.append(t1 - t0)
        rss_list.append(proc.memory_info().rss / (1024 ** 2))
        f = psutil.cpu_freq()
        freq_list.append(f.current if f else np.nan)
    return times, rss_list, freq_list, out


def benchmark_detection_snr(frames_npz):
    """Uji deteksi matched filter pada rangkaian frame sintetis lintas SNR."""
    X = frames_npz["X"]
    snr_arr = frames_npz["snr"]
    mod_arr = frames_npz["mod"]
    rows = []
    p_use = min(4, numba.config.NUMBA_NUM_THREADS)
    for snr_val in sorted(set(snr_arr.tolist())):
        idx = np.where((mod_arr == "QPSK") & (snr_arr == snr_val))[0][:100]
        sub = X[idx]
        stream = (sub[:, 0, :] + 1j * sub[:, 1, :]).reshape(-1).astype(np.complex64)
        hits = 0
        trials = 20
        for t in range(trials):
            pos = t * 5
            tmpl = (sub[pos, 0, :] + 1j * sub[pos, 1, :]).astype(np.complex64)
            corr = correlate_cpu_numba(stream, tmpl, workers=p_use)
            if int(np.argmax(np.abs(corr))) == pos * 128:
                hits += 1
        rows.append({
            "mod": "QPSK",
            "snr_db": int(snr_val),
            "trials": trials,
            "hits": hits,
            "acc_pct": hits / trials * 100.0,
        })
    return pd.DataFrame(rows)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    env = collect_env()
    (OUT_DIR / "env_cpu.json").write_text(json.dumps(env, indent=2), encoding="utf-8")
    print("Lingkungan CPU:", json.dumps(env, indent=2))

    data_dir = find_data_dir()
    stream = np.load(data_dir / "iq_stream_10M_complex64.npy")
    frames_npz = np.load(data_dir / "frames_sintetis_N2x128.npz")
    frames = frames_npz["X"]
    h = (frames[0, 0] + 1j * frames[0, 1]).astype(np.complex64)

    raw_rows = []
    cold_rows = []

    # 1) Cold-start kompilasi JIT Numba (dipisahkan dari waktu inti)
    t0 = time.perf_counter()
    _ = correlate_cpu_numba(stream[:10_000], h, workers=1)
    t_jit = time.perf_counter() - t0
    cold_rows.append({
        "op": "correlate", "method": "numba_jit_compile_cold",
        "n": 10_000, "workers": 1, "time_s": t_jit,
    })
    print(f"\n[COLD-START] Kompilasi JIT Numba: {t_jit:.4f} s")

    for n in SIZES:
        x = stream[:n]
        print(f"\n--- Mengukur CPU N = {n:,} ---")

        # A) FFT Sekuensial (Absolute Baseline)
        times, rss, freqs, ref_fft = measure_runs(fft_sequential, x)
        for i, (t, r, fr) in enumerate(zip(times, rss, freqs), 1):
            raw_rows.append({
                "op": "fft", "method": "numpy_seq", "n": n, "workers": 1, "run": i,
                "time_s": t, "throughput_msps": (n / t) / 1e6, "rss_mb": r,
                "cpu_freq_mhz": fr, "rel_err": 0.0,
            })
        print(f"  FFT numpy_seq       : median={np.median(times)*1e3:8.3f} ms | {n/np.median(times)/1e6:7.2f} Msps")

        # B) FFT CPU Paralel (p = 1, 2, 4, 8)
        for p in WORKERS_LIST:
            times, rss, freqs, out_par = measure_runs(fft_cpu_parallel, x, p)
            err = normalized_rel_error(ref_fft, out_par)
            for i, (t, r, fr) in enumerate(zip(times, rss, freqs), 1):
                raw_rows.append({
                    "op": "fft", "method": "scipy_cpu", "n": n, "workers": p, "run": i,
                    "time_s": t, "throughput_msps": (n / t) / 1e6, "rss_mb": r,
                    "cpu_freq_mhz": fr, "rel_err": err,
                })
            print(f"  FFT scipy_cpu p={p:<2}  : median={np.median(times)*1e3:8.3f} ms | {n/np.median(times)/1e6:7.2f} Msps | err={err:.2e}")

        # C) Korelasi Sekuensial (Absolute Baseline)
        times, rss, freqs, ref_corr = measure_runs(correlate_sequential, x, h)
        for i, (t, r, fr) in enumerate(zip(times, rss, freqs), 1):
            raw_rows.append({
                "op": "correlate", "method": "numpy_seq", "n": n, "workers": 1, "run": i,
                "time_s": t, "throughput_msps": (n / t) / 1e6, "rss_mb": r,
                "cpu_freq_mhz": fr, "rel_err": 0.0,
            })
        print(f"  Corr numpy_seq      : median={np.median(times)*1e3:8.3f} ms | {n/np.median(times)/1e6:7.2f} Msps")

        # D) Korelasi CPU Paralel Numba (p = 1, 2, 4, 8)
        for p in WORKERS_LIST:
            if p > numba.config.NUMBA_NUM_THREADS:
                print(f"  Corr numba p={p:<2}     : dilewati (thread CPU maks={numba.config.NUMBA_NUM_THREADS})")
                continue
            times, rss, freqs, out_par = measure_runs(correlate_cpu_numba, x, h, p)
            err = normalized_rel_error(ref_corr, out_par)
            for i, (t, r, fr) in enumerate(zip(times, rss, freqs), 1):
                raw_rows.append({
                    "op": "correlate", "method": "numba_cpu", "n": n, "workers": p, "run": i,
                    "time_s": t, "throughput_msps": (n / t) / 1e6, "rss_mb": r,
                    "cpu_freq_mhz": fr, "rel_err": err,
                })
            print(f"  Corr numba_cpu p={p:<2} : median={np.median(times)*1e3:8.3f} ms | {n/np.median(times)/1e6:7.2f} Msps | err={err:.2e}")

    df_raw = pd.DataFrame(raw_rows)
    df_raw.to_csv(OUT_DIR / "cpu_raw_runs.csv", index=False)
    pd.DataFrame(cold_rows).to_csv(OUT_DIR / "cpu_cold_start.csv", index=False)

    df_det = benchmark_detection_snr(frames_npz)
    df_det.to_csv(OUT_DIR / "detection_snr.csv", index=False)

    grp = df_raw.groupby(["op", "method", "n", "workers"], as_index=False).agg(
        median_s=("time_s", "median"),
        mean_s=("time_s", "mean"),
        std_s=("time_s", "std"),
        throughput_msps=("throughput_msps", "median"),
        peak_rss_mb=("rss_mb", "max"),
        median_freq_mhz=("cpu_freq_mhz", "median"),
        max_rel_err=("rel_err", "max"),
    )

    summary_rows = []
    for (op, n), sub in grp.groupby(["op", "n"]):
        t1_abs = float(sub[sub["method"] == "numpy_seq"]["median_s"].iloc[0])
        par_sub = sub[sub["method"] != "numpy_seq"]
        t1_rel = float(par_sub[par_sub["workers"] == 1]["median_s"].iloc[0])
        for _, r in sub.iterrows():
            p = int(r["workers"])
            tp = float(r["median_s"])
            s_abs = t1_abs / tp
            s_rel = t1_rel / tp if r["method"] != "numpy_seq" else np.nan
            e_abs = s_abs / p
            e_rel = s_rel / p if pd.notna(s_rel) else np.nan
            kf_rel = ((1.0 / s_rel) - (1.0 / p)) / (1.0 - (1.0 / p)) if (pd.notna(s_rel) and p > 1) else np.nan
            summary_rows.append({
                **r.to_dict(),
                "speedup_abs": s_abs,
                "speedup_rel": s_rel,
                "eff_abs": e_abs,
                "eff_rel": e_rel,
                "karp_flatt_rel": kf_rel,
            })

    pd.DataFrame(summary_rows).to_csv(OUT_DIR / "cpu_summary.csv", index=False)
    print(f"\nSELESAI! Hasil CPU tersimpan di folder: {OUT_DIR}")


if __name__ == "__main__":
    main()