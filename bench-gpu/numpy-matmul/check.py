"""Independent full-output oracle, without importing either implementation."""
import math
from fractions import Fraction


def oracle(fixture):
    m, k, n = (fixture[key] for key in ('m', 'k', 'n'))
    if not (1 <= k <= 2048) or any(
            not isinstance(x, (int, float)) or not math.isfinite(x)
            or abs(x) > 1 or x * 16 != int(x * 16)
            for key in ('a', 'b') for x in fixture[key]):
        raise ValueError('fixture is outside the proven exact float32 domain')
    if len(fixture['a']) != m*k or len(fixture['b']) != k*n:
        raise ValueError('wrong input length')
    result = []
    for i in range(m):
        for j in range(n):
            terms = [fixture['a'][i*k+p] * fixture['b'][p*n+j] for p in range(k)]
            value = math.fsum(terms)  # Independent scalar float64 dot products.
            exact = sum((Fraction(fixture['a'][i*k+p]) * Fraction(fixture['b'][p*n+j])
                         for p in range(k)), Fraction())
            if Fraction(value) != exact:
                raise ValueError('fixture exceeds the exact float64 oracle contract')
            result.append(value)
    return result


def check(fixture, output):
    if output.get('shape') != [fixture['m'], fixture['n']]:
        raise ValueError('wrong shape')
    if output.get('dtype') != 'float32':
        raise ValueError('wrong dtype')
    expected = oracle(fixture)
    values = output.get('values')
    if not isinstance(values, list) or len(values) != len(expected):
        raise ValueError('truncated or oversized output')
    for index, (actual, wanted) in enumerate(zip(values, expected)):
        if type(actual) not in (int, float) or not math.isfinite(actual) or actual != wanted:
            raise ValueError(f'element {index}: {actual!r} != {wanted!r}')
    return len(expected)


def rejection_checks(fixture, good):
    bad = [dict(good, values=good['values'][:-1]),
           dict(good, shape=good['shape'][::-1]),
           dict(good, values=[float('nan')] + good['values'][1:]),
           dict(good, values=[good['values'][0] + 1] + good['values'][1:])]
    # Transposed bytes with a forged original shape must fail as well.
    m, n = good['shape']
    bad.append(dict(good, values=[good['values'][i*n+j] for j in range(n) for i in range(m)]))
    for output in bad:
        try:
            check(fixture, output)
        except ValueError:
            continue
        raise AssertionError('checker accepted a deliberately invalid result')
    return ['truncated', 'transposed-shape', 'non-finite', 'corrupted', 'transposed-values']
