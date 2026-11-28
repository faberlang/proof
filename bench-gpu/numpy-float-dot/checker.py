"""Independent oracle: exact integer arithmetic over the sixteenth domain.

The shared inputs are the scenario contract (README): with zero-based i,
a[i] = (((1103515245*i + 12345) mod 16) - 8) / 4 and
b[i] = (((2654435761*i + 987654321) mod 16) - 8) / 4. Every product is an
integer multiple of 1/16 with magnitude <= 4, and the complete sum over
n <= 2**23 is an integer multiple of 1/16 with magnitude <= 2**25 (<= 29
significant bits), so every partial sum in any order is exact in float64:
the fused Faber loop, the tensor library ops and the BLAS ddot all return
the same value, compared here with plain equality. This module imports
neither competitor and shares no code with either implementation.
"""

NUMERATOR_A = 1103515245
OFFSET_A = 12345
NUMERATOR_B = 2654435761
OFFSET_B = 987654321
MODULUS = 16
HALF_WIDTH = 8
SCALE = 4


def scaled_a(i):
    return (NUMERATOR_A * i + OFFSET_A) % MODULUS - HALF_WIDTH


def scaled_b(i):
    return (NUMERATOR_B * i + OFFSET_B) % MODULUS - HALF_WIDTH


def expected_scaled_sum(n):
    """Exact integer sum of qa(i)*qb(i); the dot value is this divided by 16."""
    if not isinstance(n, int) or isinstance(n, bool) or n < 1:
        raise ValueError('n must be a positive integer')
    if n > 2 ** 23:
        raise ValueError('n exceeds the proven exact float64 domain')
    return sum(scaled_a(i) * scaled_b(i) for i in range(n))


def oracle(n):
    return float(expected_scaled_sum(n)) / (SCALE * SCALE)


def check(actual, expected):
    if type(actual) not in (int, float) or actual != expected:
        raise ValueError(f'dot value {actual!r} != {expected!r}')


def parse_value(line):
    import math
    try:
        value = float(line)
    except (TypeError, ValueError) as error:
        raise ValueError(f'not a decimal value: {line!r}') from error
    if not math.isfinite(value):  # exact-equality domain has no non-finite values
        raise ValueError('non-finite dot value')
    return value


def inputs_sha256(n):
    """Hash of the complete deterministic input contract (both scaled arrays)."""
    import hashlib
    import json
    payload = json.dumps([[scaled_a(i) for i in range(n)],
                          [scaled_b(i) for i in range(n)]]).encode()
    return hashlib.sha256(payload).hexdigest()
