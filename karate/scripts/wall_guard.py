"""One-shot comparison with this run's phase-zero, step-zero evaluation."""
import math


class BaselineGuard:
    def __init__(self, after_seconds, margin=0.):
        self.after_seconds = after_seconds
        self.margin = margin  # evaluation noise allowance, in control steps
        self.baseline = None
        self.checked = False

    def observe(self, steps, length, elapsed):
        if not math.isfinite(length):
            raise ValueError('baseline guard requires a finite evaluation length')
        if steps == 0:
            self.baseline = length
            return None
        if self.baseline is None:
            raise ValueError('baseline guard requires step-zero evaluation')
        if self.checked or elapsed < self.after_seconds:
            return None
        self.checked = True
        return 'STOP' if length < self.baseline - self.margin else 'GO'
