"""Bouc-Wen hysteretic benchmark simulator (Noel & Schoukens 2016), re-implemented in Python from BoucWenBenchmark.pdf and
BoucWen_ExampleIntegration.m (the official integrator is an encrypted MATLAB p-file):
  m y'' + c y' + k y + z = u,  z' = alpha y' - beta (gamma |y'| |z|^(nu-1) z + delta y' |z|^nu),
  m=2, c=10, k=5e4, alpha=5e4, beta=1e3, gamma=0.8, delta=-1.1, nu=1; Newmark a=.5, b=.25, c=.5 with Newton-Raphson correction;
  working fs = 750 Hz, integration at 20x (h = 1/15000), FIR decimation by the prime factors of 20.
check(): simulates the official validation inputs (band-limited -> FFT-resampled to the integration rate) from zero initial
  conditions and reports the relative RMSE against the official validation outputs.
usage: python pat347/bw_sim.py check"""
import os
import sys

import numpy as np
from scipy import signal

M, C, K, AL, BE, GA, DE, NU = 2.0, 10.0, 5e4, 5e4, 1e3, 0.8, -1.1, 1.0
FS, UP = 750, 20
A_, B_, C_ = 0.5, 0.25, 0.5


def zdot(v, z):
    return AL * v - BE * (GA * abs(v) * abs(z) ** (NU - 1) * z + DE * v * abs(z) ** NU)


def integrate(u, h, y0=0.0, v0=0.0, z0=0.0, tol=1e-12, it=50):
    n = len(u)
    out = np.empty(n)
    y, v, z = y0, v0, z0
    a = (u[0] - C * v - K * y - z) / M
    zd = zdot(v, z)
    out[0] = y
    for i in range(1, n):
        # unknowns: a1 (acceleration), zd1 (z rate) at t+h; predictors with a1 = zd1 = 0
        a1, zd1 = 0.0, 0.0
        for _ in range(it):
            v1 = v + (1 - A_) * h * a + A_ * h * a1
            y1 = y + h * v + (0.5 - B_) * h * h * a + B_ * h * h * a1
            z1 = z + (1 - C_) * h * zd + C_ * h * zd1
            f1 = M * a1 + C * v1 + K * y1 + z1 - u[i]
            f2 = zd1 - zdot(v1, z1)
            # Jacobian (nu = 1): d zdot / d v = alpha - beta (gamma sign(v) |z| + delta |z|) ... z-derivative uses sign(z)
            s_v, s_z = np.sign(v1), np.sign(z1)
            dzd_dv = AL - BE * (GA * s_v * z1 * (abs(z1) ** (NU - 1)) + DE * abs(z1) ** NU)
            dzd_dz = -BE * (GA * abs(v1) * (NU * abs(z1) ** (NU - 1) if NU != 1 else 1.0) + DE * v1 * NU * abs(z1) ** (NU - 1) * s_z)
            j11 = M + C * A_ * h + K * B_ * h * h
            j12 = C_ * h
            j21 = -dzd_dv * A_ * h
            j22 = 1.0 - dzd_dz * C_ * h
            det = j11 * j22 - j12 * j21
            da = (f1 * j22 - j12 * f2) / det
            dz_ = (j11 * f2 - j21 * f1) / det
            a1 -= da; zd1 -= dz_
            if abs(da) < tol * (1 + abs(a1)) and abs(dz_) < tol * (1 + abs(zd1)):
                break
        y = y + h * v + (0.5 - B_) * h * h * a + B_ * h * h * a1                # uses the old velocity
        v = v + (1 - A_) * h * a + A_ * h * a1
        z = z + (1 - C_) * h * zd + C_ * h * zd1
        a, zd = a1, zd1
        out[i] = y
    return out


def simulate(u_fs, periodic=True):
    """u at 750 Hz -> y at 750 Hz (upsample by FFT resampling, integrate, FIR-decimate by 2, 2, 5)."""
    n = len(u_fs)
    u_int = signal.resample(u_fs, n * UP) if periodic else signal.resample_poly(u_fs, UP, 1)
    y = integrate(u_int, 1.0 / (FS * UP))
    for q in (2, 2, 5):
        y = signal.decimate(y, q, ftype='fir')
    return y


def check():
    import scipy.io as sio
    d = 'pat_data/sysid/BoucWen/BoucWenFiles/Test signals/Validation signals'
    for name, periodic in (('multisine', True),):
        u = sio.loadmat(f'{d}/uval_{name}.mat')[f'uval_{name}'].ravel()
        y = sio.loadmat(f'{d}/yval_{name}.mat')[f'yval_{name}'].ravel()
        # the validation multisine is periodic: simulate two periods, keep the second (steady state)
        ys = simulate(np.r_[u, u], periodic)[len(u):]
        e = ys - y
        print(f'{name}: rel RMSE {np.sqrt(np.mean(e ** 2)) / np.std(y):.4f} (RMSE {np.sqrt(np.mean(e ** 2)):.3e}, y std {np.std(y):.3e})')


if __name__ == '__main__':
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    check()
