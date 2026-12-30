"""Import before JAX; CPU by default, Kaggle explicitly opts into GPU."""
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get('HEIAN_WORK', str(Path.cwd() / 'work')))
WORK.mkdir(parents=True, exist_ok=True)
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
os.environ['TMPDIR'] = str(WORK)
CPU_THREADS = int(os.environ.get('HEIAN_CPU_THREADS', '2'))
if not 1 <= CPU_THREADS <= 6:
    raise ValueError('HEIAN_CPU_THREADS must be between 1 and 6')
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'TF_NUM_INTRAOP_THREADS', 'TF_NUM_INTEROP_THREADS'):
    os.environ[key] = str(CPU_THREADS)
os.environ.setdefault('XLA_FLAGS', f'--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads={CPU_THREADS}')
# XLA compilation also uses affinity to size pools.
if os.environ['JAX_PLATFORMS'] == 'cpu' and hasattr(os, 'sched_getaffinity'):
    os.sched_setaffinity(0, set(sorted(os.sched_getaffinity(0))[:CPU_THREADS]))

# Shared by CPU checks, PPO, evaluation and the Kaggle entry point.
import jax
CACHE = WORK.resolve() / 'jax_cache'
CACHE.mkdir(parents=True, exist_ok=True)
jax.config.update('jax_compilation_cache_dir', str(CACHE))
jax.config.update('jax_persistent_cache_min_compile_time_secs', 1.)
