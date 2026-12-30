"""Share a single helper thread between NumPy/PyTorch without changing inherited environment."""
import ctypes
from pathlib import Path
import subprocess
import sys

def retire_numpy_worker():
    path = next(Path(sys.prefix).glob('lib/python*/site-packages/numpy.libs/*blas*'))
    lib = ctypes.CDLL(str(path))
    symbols = {s.split()[-1]:int(s.split()[0],16) for s in
               subprocess.check_output(['nm',str(path)],text=True).splitlines() if len(s.split())==3}
    setter = lib.scipy_openblas_set_num_threads64_
    setter.argtypes = [ctypes.c_int]
    setter(1)
    base = ctypes.cast(setter,ctypes.c_void_p).value-symbols['scipy_openblas_set_num_threads64_']
    ctypes.CFUNCTYPE(None)(base+symbols['blas_thread_shutdown_'])()

def retire_torch_auxiliary_worker():
    import torch
    path = Path(torch.__file__).parent/'lib/libtorch_cpu.so'
    lib = ctypes.CDLL(str(path))
    wanted = {'pthreadpool_create','_ZN6caffe211pthreadpoolEm','_ZN6caffe211PThreadPool16set_thread_countEm'}
    symbols = {}
    with subprocess.Popen(['nm',str(path)],stdout=subprocess.PIPE,text=True) as proc:
        for line in proc.stdout:
            s = line.split()
            if len(s)==3 and s[2] in wanted: symbols[s[2]]=int(s[0],16)
    assert symbols.keys() == wanted
    base = ctypes.cast(lib.pthreadpool_create,ctypes.c_void_p).value-symbols['pthreadpool_create']
    pool = ctypes.CFUNCTYPE(ctypes.c_void_p,ctypes.c_size_t)(base+symbols['_ZN6caffe211pthreadpoolEm'])(1)
    ctypes.CFUNCTYPE(None,ctypes.c_void_p,ctypes.c_size_t)(base+symbols['_ZN6caffe211PThreadPool16set_thread_countEm'])(pool,1)
