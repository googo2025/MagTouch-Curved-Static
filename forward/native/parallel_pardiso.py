"""LP64 Intel MKL PARDISO for a real symmetric indefinite SciPy CSR matrix.

Only the upper triangle is supplied; residuals are evaluated against the original
complete operator by the caller. Existing MKL runtime is used without installation.
"""
import ctypes
import os
import time
import numpy as np
from scipy.sparse import triu


class Pardiso:
    def __init__(self, matrix, threads=15, phase_callback=None):
        self.n = ctypes.c_int(matrix.shape[0])
        assert matrix.shape[0] == matrix.shape[1] and matrix.shape[0] < 2**31
        self.a = triu(matrix, format='csr')
        self.a.sum_duplicates(); self.a.sort_indices()
        assert self.a.nnz < 2**31 and np.isfinite(self.a.data).all()
        self.values = np.ascontiguousarray(self.a.data, dtype=np.float64)
        self.rowptr = np.ascontiguousarray(self.a.indptr, dtype=np.int32)
        self.colind = np.ascontiguousarray(self.a.indices, dtype=np.int32)
        self.pt = (ctypes.c_void_p * 64)()
        self.iparm = np.zeros(64, dtype=np.int32)
        for i, value in {0:1, 1:3, 2:int(threads), 7:4, 9:13, 10:1,
                         12:0, 17:-1, 18:-1, 20:1, 26:1, 34:1}.items():
            self.iparm[i] = value
        self.lib = ctypes.CDLL(os.environ.get('MAGTOUCH_MKL_LIBRARY','libmkl_rt.so.2'), mode=ctypes.RTLD_GLOBAL)
        self.lib.MKL_Set_Num_Threads.argtypes = [ctypes.c_int]
        self.lib.MKL_Set_Num_Threads(ctypes.c_int(threads))
        self.lib.MKL_Set_Dynamic.argtypes = [ctypes.c_int]
        self.lib.MKL_Set_Dynamic(ctypes.c_int(0))
        self.lib.pardiso.restype = None
        self.callback = phase_callback
        self.closed = False
        self.timings = {}
        self.b = np.zeros(matrix.shape[0], dtype=np.float64)
        self.x = np.zeros_like(self.b)
        for phase, name in [(11, 'analysis'), (22, 'factorization')]:
            if self.callback:self.callback(name, self)
            t = time.perf_counter(); self._call(phase)
            self.timings[name] = time.perf_counter()-t

    def _call(self, phase):
        one=ctypes.c_int(1); kind=ctypes.c_int(-2); step=ctypes.c_int(phase)
        message=ctypes.c_int(0); error=ctypes.c_int(0)
        ptr=lambda a:a.ctypes.data_as(ctypes.c_void_p)
        self.lib.pardiso(self.pt,ctypes.byref(one),ctypes.byref(one),ctypes.byref(kind),
            ctypes.byref(step),ctypes.byref(self.n),ptr(self.values),ptr(self.rowptr),
            ptr(self.colind),None,ctypes.byref(one),ptr(self.iparm),ctypes.byref(message),
            ptr(self.b),ptr(self.x),ctypes.byref(error))
        if error.value:raise RuntimeError(f'PARDISO phase{phase} error{error.value}')

    def solve(self, rhs):
        self.b[:] = rhs; self.x.fill(0); self._call(33)
        return self.x.copy()

    def close(self):
        if not self.closed:
            self._call(-1); self.closed=True

    def __del__(self):
        try:self.close()
        except Exception:pass
