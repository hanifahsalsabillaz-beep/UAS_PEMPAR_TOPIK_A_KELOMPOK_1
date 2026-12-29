import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import scipy.fft as sfft
import numba
from numba import njit, prange
from threadpoolctl import threadpool_limits


def normalized_rel_error(ref: np.ndarray, test: np.ndarray) -> float:
    """Kriteria kebenaran Topik A: ||a - b|| / ||a|| (ambang < 1e-4)."""
    a = np.asarray(ref, dtype=np.complex128)
    b = np.asarray(test, dtype=np.complex128)
    denom = np.linalg.norm(a)
    if denom == 0.0:
        return float(np.linalg.norm(a - b))
    return float(np.linalg.norm(a - b) / denom)


def fft_sequential(x: np.ndarray) -> np.ndarray:
    """Baseline absolut FFT: numpy.fft.fft murni 1 thread."""
    with threadpool_limits(limits=1):
        out = np.fft.fft(x)
    return out.astype(np.complex64, copy=False)


def fft_cpu_parallel(x: np.ndarray, workers: int) -> np.ndarray:
    """CPU paralel FFT: scipy.fft.fft(x, workers=p)."""
    with threadpool_limits(limits=1):
        out = sfft.fft(x, workers=workers)
    return out.astype(np.complex64, copy=False)


def correlate_sequential(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Baseline absolut korelasi/matched filter: np.correlate mode='valid' 1 thread."""
    with threadpool_limits(limits=1):
        out = np.correlate(x, h, mode="valid")
    return out.astype(np.complex64, copy=False)


@njit(parallel=True, fastmath=False)
def _correlate_numba_kernel(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Cross-correlation / matched filter paralel: y[k] = sum_m x[k+m] * conj(h[m])."""
    n_x = x.shape[0]
    m_len = h.shape[0]
    n_out = n_x - m_len + 1
    out = np.empty(n_out, dtype=np.complex64)

    for k in prange(n_out):
        acc_re = np.float32(0.0)
        acc_im = np.float32(0.0)
        for m in range(m_len):
            xv = x[k + m]
            hv = h[m]
            xr = xv.real
            xi = xv.imag
            hr = hv.real
            hi = hv.imag
            acc_re += xr * hr + xi * hi
            acc_im += xi * hr - xr * hi
        out[k] = complex(acc_re, acc_im)
    return out


def correlate_cpu_numba(x: np.ndarray, h: np.ndarray, workers: int) -> np.ndarray:
    """CPU paralel korelasi: Numba @njit(parallel=True) dengan prange."""
    x_c = np.ascontiguousarray(x, dtype=np.complex64)
    h_c = np.ascontiguousarray(h, dtype=np.complex64)
    target = max(1, min(workers, numba.config.NUMBA_NUM_THREADS))
    numba.set_num_threads(target)
    return _correlate_numba_kernel(x_c, h_c)