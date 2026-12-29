import sys
from pathlib import Path
import numba
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.rf_cpu import (
    fft_sequential,
    fft_cpu_parallel,
    correlate_sequential,
    correlate_cpu_numba,
    normalized_rel_error,
)

THRESHOLD = 1e-4
SIZES = [10_000, 100_000, 1_000_000, 10_000_000]


def find_data_dir() -> Path:
    for folder in ("Data", "data"):
        p = ROOT / folder / "verified" / "topik_a"
        if p.is_dir():
            return p
    sys.exit("[GAGAL] Folder verified/topik_a tidak ditemukan.")


def main():
    base = find_data_dir()
    stream = np.load(base / "iq_stream_10M_complex64.npy")
    frames = np.load(base / "frames_sintetis_N2x128.npz")["X"]
    h = (frames[0, 0] + 1j * frames[0, 1]).astype(np.complex64)

    p_test = min(4, numba.config.NUMBA_NUM_THREADS)
    print(f"=== UJI KRITERIA KEBENARAN TOPIK A (p={p_test}, ambang < {THRESHOLD}) ===")
    all_ok = True

    for n in SIZES:
        x = stream[:n]
        ref_fft = fft_sequential(x)
        par_fft = fft_cpu_parallel(x, workers=p_test)
        err_fft = normalized_rel_error(ref_fft, par_fft)
        ok_fft = err_fft < THRESHOLD

        ref_corr = correlate_sequential(x, h)
        par_corr = correlate_cpu_numba(x, h, workers=p_test)
        err_corr = normalized_rel_error(ref_corr, par_corr)
        ok_corr = err_corr < THRESHOLD

        print(
            f"N={n:>10,} | FFT rel_err={err_fft:.3e} [{'PASS' if ok_fft else 'FAIL'}] | "
            f"Corr rel_err={err_corr:.3e} [{'PASS' if ok_corr else 'FAIL'}]"
        )
        all_ok = all_ok and ok_fft and ok_corr

    # Uji deteksi puncak pada rangkaian 200 frame (2x128) untuk keperluan benchmarking
    seq_frames = frames[:200]
    concat_stream = (seq_frames[:, 0, :] + 1j * seq_frames[:, 1, :]).reshape(-1).astype(np.complex64)
    target_idx = 57
    template = (seq_frames[target_idx, 0, :] + 1j * seq_frames[target_idx, 1, :]).astype(np.complex64)

    c_seq = correlate_sequential(concat_stream, template)
    c_par = correlate_cpu_numba(concat_stream, template, workers=p_test)
    peak_seq = int(np.argmax(np.abs(c_seq)))
    peak_par = int(np.argmax(np.abs(c_par)))
    expected = target_idx * 128
    det_ok = (peak_seq == expected) and (peak_par == expected)
    print(
        f"Deteksi rangkaian benchmark: expected={expected}, seq={peak_seq}, par={peak_par} "
        f"[{'PASS' if det_ok else 'FAIL'}]"
    )

    if not (all_ok and det_ok):
        sys.exit(1)
    print("SEMUA UJI KEBENARAN LOLOS.")


if __name__ == "__main__":
    main()