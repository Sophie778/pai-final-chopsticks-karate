"""Keep the launcher's fixed thread environment, including for child processes."""
import os

KEYS = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')


def child_env(env):
    result = dict(env)
    # Copy explicit inherited values; the caller owns thread policy.
    # Missing/non-2 values do not make the application abort at startup.
    for key in KEYS:
        if key in os.environ:
            result[key] = os.environ[key]
    return result
