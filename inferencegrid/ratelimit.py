import time


class TokenBucket:
    def __init__(self, rate_per_s: float, burst: int, clock=time.monotonic):
        self.rate, self.burst, self.clock = rate_per_s, burst, clock
        self.tokens, self.t = float(burst), clock()

    def allow(self) -> bool:
        now = self.clock()
        self.tokens = min(self.burst, self.tokens + (now - self.t) * self.rate)
        self.t = now
        if self.tokens >= 1:
            self.tokens -= 1
            return True
        return False


class RateLimiter:
    def __init__(self, rate_per_s=10.0, burst=20, clock=time.monotonic):
        self.args, self.clock, self.buckets = (rate_per_s, burst), clock, {}

    def allow(self, key: str) -> bool:
        b = self.buckets.setdefault(key, TokenBucket(*self.args, clock=self.clock))
        return b.allow()
