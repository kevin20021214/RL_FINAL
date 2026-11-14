"""Wilson interval (copied unchanged from the study code)."""
import math


def wilson(k: int, n: int, z: float = 1.959964) -> tuple:
    """二項比例 k/n 的 Wilson 95% 區間。"""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))
