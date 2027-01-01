# UAS Pemrograman Paralel — Topik A (Akselerasi Pemrosesan Sinyal RF, CPU Multi-Core vs. GPU)

**Kelompok:** 1  
**Mata Kuliah:** Pemrograman Paralel  
**Topik:** Topik A (Akselerasi Pemrosesan Sinyal RF, CPU Multi-Core vs. GPU)

| No | Nama Lengkap | NIM |
| :-: | :--- | :--- |
| 1 | Hanifah Salsabila Zuheri | 2411513016 |
| 2 | Afelia Nasyifa | 2411513010 |
| 3 | Fatia Azzahra | 2411513014 |

---

## 1. Ringkasan Proyek

Repositori ini mengevaluasi kinerja, skalabilitas (*strong scaling*, efisiensi paralel, dan metrik Karp-Flatt), *overhead* transfer memori PCIe (H2D/D2H), serta titik *break-even* antara eksekusi CPU multi-core lokal dan akselerasi GPU (Google Colab NVIDIA Tesla T4) pada dua beban utama pemrosesan sinyal RF kompleks (`complex64`):

1. **FFT 1D Kompleks:** NumPy (sekuensial), SciPy PocketFFT (`workers = 1, 2, 4, 8`), dan CuPy cuFFT (GPU).
2. **Korelasi Silang / *Matched Filter* (M = 128):** NumPy `correlate` (sekuensial), Numba `@njit(parallel=True)` (`p = 1, 2, 4, 8`), dan CUDA `RawKernel` kustom (GPU).

Seluruh pengujian menggunakan dataset sintetis terverifikasi (`seed = 2026`, N = 10⁴, 10⁵, 10⁶, 10⁷), 5 kali pengulangan terukur setelah *warm-up*, pemisahan waktu *cold-start*, serta validasi kriteria kebenaran (`rel_err < 10⁻⁴`).

---

## 2. Lingkungan Pengujian

| Parameter | Lingkungan CPU Lokal | Lingkungan GPU Cloud |
| :--- | :--- | :--- |
| **Platform / OS** | Windows 10/11 (Lokal) | Google Colab |
| **Prosesor / GPU** | Intel64 Family 6 Model 142 Stepping 10 (4 core fisik, 8 logis) | NVIDIA Tesla T4 (Compute Capability 7.5) |
| **Memori** | RAM 7,85 GB | VRAM 14,56 GB |
| **Mode Daya & Clock** | **Plugged in (charger tercolok), Power Mode: Balanced**; clock stabil 1696,0 MHz (tanpa *throttling* turun di tengah pengujian) | Cloud GPU standar (CUDA Runtime 13.0) |
| **Python & GIL** | Python 3.13.15 (`GIL = True`) | Python Colab + CuPy 14.0.1 |
| **Kontrol Thread & Timing** | `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1` | `cp.cuda.Event()` + `synchronize()` |

---

## 3. Struktur Repositori

```text
.
├── Data/
│   ├── download_verified_datasets.py             # Generator & verifier dataset sintetis v2.0.0 (seed 2026)
│   └── verified/
│       └── topik_a/
│           └── dataset_manifest.json             # Metadata & checksum dataset terverifikasi
├── src/
│   └── rf_cpu.py                                 # Implementasi FFT & korelasi CPU (NumPy, SciPy, Numba)
├── tests/
│   └── test_correctness.py                       # Gerbang uji kebenaran (rel_err < 1e-4)
├── bench/
│   ├── bench_cpu.py                              # Benchmark CPU lokal (5x run, RSS, frekuensi CPU)
│   ├── bench_gpu_colab.py                        # Benchmark GPU Google Colab T4 (H2D, Kernel, D2H)
│   └── plot_results.py                           # Agregasi CPU vs GPU & generator 4 grafik 300 DPI
├── results/
│   ├── env_cpu.json / env_gpu.json               # Metadata lingkungan eksperimen
│   ├── cpu_raw_runs.csv / gpu_raw_runs.csv
│   ├── cpu_cold_start.csv / gpu_cold_start.csv
│   ├── cpu_summary.csv / gpu_summary.csv
│   ├── combined_comparison.csv
│   ├── detection_snr.csv
│   └── figures/                                  # 4 grafik publikasi 300 DPI (fig1 s.d. fig4)
├── bench_gpu_topik_a.ipynb                       # Notebook Google Colab (Tesla T4)
├── run_all.py                                    # Skrip reproduksi satu perintah
├── requirements.txt                              # Daftar pustaka utama
└── requirements.lock                             # Pengunci versi pustaka eksak (pip freeze)
```

---

## 4. Ringkasan Hasil Utama

### A. Perbandingan Waktu Median CPU vs GPU

| Operasi | N | CPU Seq (ms) | CPU Par Terbaik (ms, p) | GPU Total (ms) | GPU Kernel (ms) | Transfer PCIe (%) | Speedup GPU vs CPU Seq | Speedup GPU vs CPU Par |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **FFT** | 10⁴ | 3,8464 | 3,5403 (p=1) | 0,2104 | 0,0781 | 65,9% | 18,28× | 16,83× |
| **FFT** | 10⁵ | 16,2477 | 6,2677 (p=1) | 0,5505 | 0,0946 | 78,0% | 29,52× | 11,39× |
| **FFT** | 10⁶ | 89,6514 | 28,8248 (p=8) | 4,3429 | 0,3431 | 83,2% | 20,64× | 6,64× |
| **FFT** | 10⁷ | 1188,3430 | 313,6760 (p=1) | 58,2320 | 2,7621 | 96,2% | 20,41× | 5,39× |
| **Korelasi** | 10⁴ | 4,6955 | 1,0307 (p=4) | 0,2045 | 0,0485 | 77,3% | 22,96× | 5,04× |
| **Korelasi** | 10⁵ | 9,1362 | 10,8542 (p=2) | 0,6839 | 0,1732 | 70,9% | 13,36× | 15,87× |
| **Korelasi** | 10⁶ | 54,7540 | 100,0359 (p=8) | 5,2904 | 1,5513 | 65,7% | 10,35× | 18,91× |
| **Korelasi** | 10⁷ | 543,6697 | 858,4574 (p=8) | 79,4064 | 15,0245 | 77,6% | 6,85× | 10,81× |

### B. Temuan Kunci

- **Titik *Break-Even*:** GPU Tesla T4 unggul sejak ukuran terkecil (≤ 10⁴ sampel) baik untuk FFT maupun korelasi.
- **Overhead Transfer Memori GPU:** Pada N = 10⁷, transfer PCIe (H2D + D2H) menyumbang **96,2%** total waktu FFT GPU dan **77,6%** total waktu korelasi GPU.
- **Cold-Start (Terpisah dari Waktu Inti):** Kompilasi JIT Numba `1,9577 s`; inisialisasi konteks/cuFFT GPU `0,0674 s`; kompilasi `RawKernel` CUDA `0,2714 s`.
- **Strong Scaling CPU (N = 10⁷):** Korelasi Numba mencapai *speedup* relatif `3,01×` pada `p = 8` (Karp-Flatt `e ≈ 0,21–0,24`), namun kalah secara absolut (`0,63×`) terhadap kernel C/SIMD `np.correlate`. Sementara SciPy FFT `complex64` unggul `3,79×` dari `np.fft` pada `p = 1`, namun jenuh di *memory bandwidth* saat jumlah thread dinaikkan.
- **Validasi Kebenaran & Deteksi SNR:** Seluruh galat relatif di bawah 10⁻⁴ (`[PASS]`), dan deteksi *matched filter* QPSK (M = 128) mencapai akurasi **100%** pada rentang SNR -10 dB hingga +18 dB.

### C. Visualisasi Hasil (300 DPI)

| Runtime & Break-Even | Strong Scaling & Efisiensi CPU |
| :---: | :---: |
| ![Runtime dan Break-Even](results/figures/fig1_runtime_and_breakeven.png) | ![Strong Scaling CPU](results/figures/fig2_cpu_scaling_speedup_efficiency.png) |

| Breakdown Transfer PCIe GPU | Throughput & Akurasi Deteksi SNR |
| :---: | :---: |
| ![Breakdown GPU](results/figures/fig3_gpu_breakdown_h2d_kernel_d2h.png) | ![Throughput dan SNR](results/figures/fig4_throughput_and_snr.png) |

---

## 5. Cara Reproduksi

### 5.1 Instalasi Lingkungan (Lokal)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.lock
```

### 5.2 Bangkitkan & Verifikasi Dataset

*(Berkas biner besar `.npy` dan `.npz` sengaja tidak diunggah ke GitHub; bangkitkan ulang secara deterministik menggunakan perintah berikut)*

```powershell
python Data\download_verified_datasets.py freeze --topik A --force
python Data\download_verified_datasets.py verify --topik A
```

### 5.3 Jalankan Pipeline Lengkap (Satu Perintah)

```powershell
# Reproduksi penuh (verifikasi + uji kebenaran + benchmark CPU + regenerasi grafik):
python run_all.py

# Reproduksi cepat (verifikasi + uji kebenaran + regenerasi grafik dari CSV yang tersimpan):
python run_all.py --skip-cpu-bench
```

### 5.4 Reproduksi Benchmark GPU (Google Colab T4)

1. Buka `bench_gpu_topik_a.ipynb` di Google Colab dan pilih runtime **T4 GPU**.
2. Unggah `Data/download_verified_datasets.py` ke penyimpanan sesi (`/content/`), lalu jalankan Sel 1 (`freeze --topik A --force` dan `verify --topik A`).
3. Jalankan Sel 2 (atau skrip `bench/bench_gpu_colab.py`) dan pindahkan 4 berkas keluaran (`env_gpu.json`, `gpu_raw_runs.csv`, `gpu_cold_start.csv`, `gpu_summary.csv`) ke folder `results/`.
