"""Thread-safe rate limiter with automatic slow-down when the server pushes back."""
import threading
import time


class Limiter:
    def __init__(self, gap):
        self.gap = self.base = gap
        self._lock = threading.Lock()
        self._t = 0.0
        self._ok = 0

    def wait(self):
        with self._lock:
            d = self._t + self.gap - time.time()
            if d > 0:
                time.sleep(d)
            self._t = time.time()

    def slow(self):
        with self._lock:
            self.gap = min(max(self.gap, 0.2) * 1.6, 3.0)
            self._ok = 0

    def good(self):
        with self._lock:
            self._ok += 1
            if self._ok >= 25 and self.gap > self.base:
                self.gap = max(self.base, self.gap / 1.25)
                self._ok = 0

    def reset(self, gap):
        with self._lock:
            self.gap = self.base = gap
