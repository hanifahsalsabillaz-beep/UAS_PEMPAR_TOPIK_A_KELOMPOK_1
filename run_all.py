import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run_step(title: str, cmd: list[str], cwd: Path = ROOT):
    print(f"\n{'=' * 65}\n{title}\nPerintah: {' '.join(cmd)}\n{'=' * 65}")
    res = subprocess.run(cmd, cwd=str(cwd))
    if res.returncode != 0:
        sys.exit(f"[GAGAL] Tahap '{title}' berhenti dengan kode {res.returncode}.")


def find_dataset_script() -> Path:
    for folder in ("Data", "data"):
        p = ROOT / folder / "download_verified_datasets.py"
        if p.is_file():
            return p
    sys.exit("[GAGAL] download_verified_datasets.py tidak ditemukan di folder Data/.")


def main():
    parser = argparse.ArgumentParser(
        description="Pipeline reproduksi lengkap UAS Pempar Topik A (CPU vs GPU RF)."
    )
    parser.add_argument(
        "--skip-cpu-bench",
        action="store_true",
        help="Lewati benchmark CPU (gunakan CSV results/ yang sudah ada untuk verifikasi & plot).",
    )
    parser.add_argument(
        "--freeze-data",
        action="store_true",
        help="Bangkitkan ulang dataset sintetis seed 2026 sebelum verifikasi.",
    )
    args = parser.parse_args()

    py = sys.executable
    data_script = find_dataset_script()

    if args.freeze_data:
        run_step(
            "[0/4] Freeze Dataset Topik A (seed 2026)",
            [py, str(data_script), "freeze", "--topik", "A", "--force"],
            cwd=data_script.parent,
        )

    run_step(
        "[1/4] Verifikasi Integritas Dataset Topik A",
        [py, str(data_script), "verify", "--topik", "A"],
        cwd=data_script.parent,
    )

    run_step(
        "[2/4] Uji Kriteria Kebenaran (rel_err < 1e-4)",
        [py, str(ROOT / "tests" / "test_correctness.py")],
    )

    if not args.skip_cpu_bench:
        run_step(
            "[3/4] Benchmark CPU Lokal (FFT & Korelasi, 5x run)",
            [py, str(ROOT / "bench" / "bench_cpu.py")],
        )
    else:
        print("\n[3/4] Benchmark CPU dilewati (--skip-cpu-bench); memakai CSV results/ yang ada.")

    run_step(
        "[4/4] Analisis Gabungan CPU vs GPU & Generasi 4 Grafik 300 DPI",
        [py, str(ROOT / "bench" / "plot_results.py")],
    )

    print("\n[SELESAI] Seluruh pipeline reproduksi Topik A berhasil dijalankan.")


if __name__ == "__main__":
    main()