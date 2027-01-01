UAS Pemrograman Paralel — Topik A (Akselerasi Pemrosesan Sinyal RF, CPU Multi-Core vs. GPU)Kelompok: 1Mata Kuliah: Pemrograman ParalelTopik: Topik A (Akselerasi Pemrosesan Sinyal RF, CPU Multi-Core vs. GPU)NoNama LengkapNIM1Hanifah Salsabila Zuheri24115130162Afelia Nasyifa24115130103Fatia Azzahra24115130141. Ringkasan ProyekRepositori ini mengevaluasi kinerja, skalabilitas (strong scaling, efisiensi paralel, dan metrik Karp-Flatt), overhead transfer memori PCIe (H2D/D2H), serta titik break-even antara eksekusi CPU multi-core lokal dan akselerasi GPU (Google Colab NVIDIA Tesla T4) pada dua beban utama pemrosesan sinyal RF kompleks (complex64):FFT 1D Kompleks: NumPy (sekuensial), SciPy PocketFFT (workers = 1, 2, 4, 8), dan CuPy cuFFT (GPU).Korelasi Silang / Matched Filter (M = 128): NumPy correlate (sekuensial), Numba @njit(parallel=True) (p = 1, 2, 4, 8), dan CUDA RawKernel kustom (GPU).Seluruh pengujian menggunakan dataset sintetis terverifikasi (seed = 2026, N = 10⁴, 10⁵, 10⁶, 10⁷), 5 kali pengulangan terukur setelah warm-up, pemisahan waktu cold-start, serta validasi kriteria kebenaran (rel_err < 10⁻⁴).2. Lingkungan PengujianParameterLingkungan CPU LokalLingkungan GPU CloudPlatform / OSWindows 10/11 (Lokal)Google ColabProsesor / GPUIntel64 Family 6 Model 142 Stepping 10 (4 core fisik, 8 logis)NVIDIA Tesla T4 (Compute Capability 7.5)MemoriRAM 7,85 GBVRAM 14,56 GBMode Daya & ClockPlugged in (charger tercolok), Power Mode: Balanced; clock stabil 1696,0 MHz (tanpa throttling turun di tengah pengujian)Cloud GPU standar (CUDA Runtime 13.0)Python & GILPython 3.13.15 (GIL = True)Python Colab + CuPy 14.0.1Kontrol Thread & TimingOMP_NUM_THREADS=1, OPENBLAS_NUM_THREADS=1, MKL_NUM_THREADS=1cp.cuda.Event() + synchronize()3. Struktur Repositori.
├── Data/
│   ├── download_verified_datasets.py   # Generator & verifier dataset sintetis (v2.0.0, seed 2026)
│   └── verified/
│       └── topik_a/
│           └── dataset_manifest.json   # Metadata & checksum dataset sintetis Topik A
├── src/
│   └── rf_cpu.py                       # Implementasi FFT & korelasi CPU (NumPy, SciPy, Numba)
├── tests/
│   └── test_correctness.py             # Gerbang uji kebenaran (rel_err < 1e-4)
├── bench/
│   ├── bench_cpu.py                    # Benchmark CPU lokal (5x run, RSS, frekuensi CPU)
│   ├── bench_gpu_colab.py              # Skrip benchmark GPU Google Colab T4 (H2D, Kernel, D2H)
│   └── plot_results.py                 # Agregasi CPU vs GPU & generator 4 grafik 300 DPI
├── results/
│   ├── env_cpu.json / env_gpu.json     # Metadata lingkungan eksperimen
│   ├── cpu_raw_runs.csv / gpu_raw_runs.csv
│   ├── cpu_cold_start.csv / gpu_cold_start.csv
│   ├── cpu_summary.csv / gpu_summary.csv
│   ├── combined_comparison.csv
│   ├── detection_snr.csv
│   └── figures/                        # 4 grafik publikasi 300 DPI (fig1 s.d. fig4)
├── bench_gpu_topik_a.ipynb             # Notebook Google Colab untuk benchmark GPU Tesla T4
├── run_all.py                          # Skrip reproduksi satu perintah
├── requirements.txt                    # Daftar pustaka utama
├── requirements.lock                   # Pengunci versi pustaka eksak (pip freeze)
└── .gitignore                          # Pengecualian .venv & berkas data besar (.npy/.npz)
4. Ringkasan Hasil UtamaA. Perbandingan Waktu Median CPU vs GPUOperasiNCPU Seq (ms)CPU Par Terbaik (ms, p)GPU Total (ms)GPU Kernel (ms)Transfer PCIe (%)Speedup GPU vs CPU SeqSpeedup GPU vs CPU ParFFT10⁴3,84643,5403 (p=1)0,21040,078165,9%18,28×16,83×FFT10⁵16,24776,2677 (p=1)0,55050,094678,0%29,52×11,39×FFT10⁶89,651428,8248 (p=8)4,34290,343183,2%20,64×6,64×FFT10⁷1188,3430313,6760 (p=1)58,23202,762196,2%20,41×5,39×Korelasi10⁴4,69551,0307 (p=4)0,20450,048577,3%22,96×5,04×Korelasi10⁵9,136210,8542 (p=2)0,68390,173270,9%13,36×15,87×Korelasi10⁶54,7540100,0359 (p=8)5,29041,551365,7%10,35×18,91×Korelasi10⁷543,6697858,4574 (p=8)79,406415,024577,6%6,85×10,81×B. Temuan KunciTitik Break-Even: GPU Tesla T4 unggul sejak ukuran terkecil (≤ 10⁴ sampel) baik untuk FFT maupun korelasi.Overhead Transfer Memori GPU: Pada N = 10⁷, transfer PCIe (H2D + D2H) menyumbang 96,2% total waktu FFT GPU dan 77,6% total waktu korelasi GPU.Cold-Start (Terpisah dari Waktu Inti): Kompilasi JIT Numba 1,9577 s; inisialisasi konteks/cuFFT GPU 0,0674 s; kompilasi RawKernel CUDA 0,2714 s.Strong Scaling CPU (N = 10⁷): Korelasi Numba mencapai speedup relatif 3,01× pada p = 8 (Karp-Flatt e ≈ 0,21–0,24), namun kalah secara absolut (0,63×) terhadap kernel C/SIMD np.correlate. Sementara SciPy FFT complex64 unggul 3,79× dari np.fft pada p = 1, namun jenuh di memory bandwidth saat jumlah thread dinaikkan.Validasi Kebenaran & Deteksi SNR: Seluruh galat relatif di bawah 10⁻⁴ ([PASS]), dan deteksi matched filter QPSK (M = 128) mencapai akurasi 100% pada rentang SNR -10 dB hingga +18 dB.C. Visualisasi Hasil (300 DPI)Runtime & Break-EvenStrong Scaling & Efisiensi CPUBreakdown Transfer PCIe GPUThroughput & Akurasi Deteksi SNR5. Cara Reproduksi5.1 Instalasi Lingkungan (Lokal)python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.lock
(Alternatif: gunakan pip install -r requirements.txt jika menggunakan versi Python berbeda.)5.2 Bangkitkan & Verifikasi DatasetCatatan: Berkas data biner berukuran besar (iq_stream_10M_complex64.npy dan frames_sintetis_N2x128.npz) tidak diunggah ke GitHub. Jalankan perintah berikut untuk membangkitkan ulang secara deterministik (seed = 2026) dan memverifikasinya terhadap dataset_manifest.json:python Data\download_verified_datasets.py freeze --topik A --force
python Data\download_verified_datasets.py verify --topik A
5.3 Jalankan Pipeline Lengkap (Satu Perintah)# Reproduksi penuh (verifikasi + uji kebenaran + benchmark CPU + regenerasi grafik):
python run_all.py

# Reproduksi cepat (verifikasi + uji kebenaran + regenerasi grafik dari CSV yang tersimpan):
python run_all.py --skip-cpu-bench
5.4 Reproduksi Benchmark GPU (Google Colab T4)Buka notebook bench_gpu_topik_a.ipynb di Google Colab dan ubah runtime ke T4 GPU (Runtime → Change runtime type → T4 GPU).Unggah Data/download_verified_datasets.py ke panel Files (/content/).Jalankan Sel 1 (cek GPU, freeze, dan verify --topik A), lalu Sel 2 (benchmark GPU FFT & korelasi), dan Sel 3 untuk mengunduh gpu_results.zip.Ekstrak 4 berkas keluaran (env_gpu.json, gpu_raw_runs.csv, gpu_cold_start.csv, gpu_summary.csv) ke folder results/. (Sebagai alternatif skrip mandiri, dapat juga menjalankan bench/bench_gpu_colab.py.)
