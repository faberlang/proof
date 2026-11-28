"""Independent oracle: per-index integer arithmetic, no array library.

The shared inputs are the scenario contract (README): with zero-based i,
a[i] = ((1103515245*i + 12345) mod 8192) - 4096 and
b[i] = ((2654435761*i + 987654321) mod 8192) - 4096. Both operands and every
sum are integers in [-8192, 8190], exactly representable in float32, so the
expected output is computed here in exact integer arithmetic and compared with
plain float equality: no tolerance, no sampling. This module imports neither
competitor and shares no code with either implementation.
"""

MODULUS = 8192


def value_a(i):
    return (1103515245 * i + 12345) % MODULUS - 4096


def value_b(i):
    return (2654435761 * i + 987654321) % MODULUS - 4096


def oracle(n):
    if not isinstance(n, int) or isinstance(n, bool) or n < 1:
        raise ValueError('n must be a positive integer')
    return [value_a(i) + value_b(i) for i in range(n)]


def check(actual, expected):
    if len(actual) != len(expected):
        raise ValueError('output length differs')
    for index, (got, want) in enumerate(zip(actual, expected)):
        if type(got) not in (int, float) or got != want:
            raise ValueError(f'output {index}: {got!r} != {want!r}')


def inputs_sha256(n):
    """Hash of the complete deterministic input contract (both operand arrays)."""
    import hashlib
    import json
    payload = json.dumps([[value_a(i) for i in range(n)],
                          [value_b(i) for i in range(n)]]).encode()
    return hashlib.sha256(payload).hexdigest()


def parse_values(text, n):
    lines = text.splitlines()
    if len(lines) != n:
        raise ValueError('output line count differs')
    values = []
    for index, line in enumerate(lines):
        try:
            values.append(float(line))
        except ValueError as error:
            raise ValueError(f'output {index} is not a decimal value: {line!r}') from error
    return values


def expected_token(n, calls):
    """The exact consuming-token total for `calls` timed solves."""
    if not isinstance(calls, int) or isinstance(calls, bool) or calls < 1:
        raise ValueError('calls must be a positive integer')
    return calls * float(oracle(n)[n // 2])
