"""Deterministic inputs and an independent analytic DFT oracle.

The oracle is specific to the affine permutation ramp generated here. It uses
only modular integer arithmetic and elementary trigonometry; it never invokes
an FFT implementation.
"""
import math

import numpy as np


DEFAULT_SEED = 20261101
_EPSILON = np.finfo(np.float64).eps
_BOUND_FACTOR = 64.0
_OFFSET_STEP = 0x9E3779B1


def _dimensions(batch, length):
    if (isinstance(batch, bool) or not isinstance(batch, int) or batch < 1
            or isinstance(length, bool) or not isinstance(length, int)
            or length < 1 or length & (length - 1)):
        raise ValueError('batch must be positive and length must be a positive power of two')


def _seed(seed):
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError('seed must be an integer')


def _row_parameters(row, length, seed):
    # The step is odd, so every offset is stable and well distributed over a
    # power-of-two length as the row index changes.
    multiplier = 2 * row + 3
    offset = (seed + row * _OFFSET_STEP) % length
    return multiplier, offset


def make_input(batch, length, seed=DEFAULT_SEED):
    """Return the shared deterministic ramp batch as float64 C-order data.

    Row ``r`` is ``x[j] = (((2*r+3)*j + c) mod N) / N - 0.5``, where ``c``
    is derived from ``seed``. Since N is a power of two, every input value is
    exactly representable in binary float64 for the scenario's sizes.
    """
    _dimensions(batch, length)
    _seed(seed)
    j = np.arange(length, dtype=np.int64)
    result = np.empty((batch, length), dtype=np.float64, order='C')
    for row in range(batch):
        multiplier, offset = _row_parameters(row, length, seed)
        result[row] = ((multiplier * j + offset) % length) / length - 0.5
    return result


def _analytic_row(length, multiplier, offset):
    """Evaluate one exact DFT row for an odd affine permutation ramp."""
    inverse = pow(multiplier, -1, length)
    bins = np.arange(length, dtype=np.int64)
    permuted_bins = (bins * inverse) % length
    spectrum = np.empty(length, dtype=np.complex128)
    spectrum[0] = -0.5
    if length == 1:
        return spectrum

    # Reduce both angles to at most pi before libm calls. The modular factors
    # are exact integers, which avoids loss of phase precision at large N.
    signed_bins = np.where(permuted_bins > length // 2,
                           permuted_bins - length, permuted_bins)
    phase_bins = (permuted_bins * offset) % length
    signed_phase_bins = np.where(phase_bins > length // 2,
                                 phase_bins - length, phase_bins)
    angle = math.pi * signed_bins[1:] / length
    phase = math.tau * signed_phase_bins[1:] / length
    cotangent = np.cos(angle) / np.sin(angle)
    phase_factor = np.cos(phase) + 1j * np.sin(phase)
    spectrum[1:] = phase_factor * (-0.5 + 0.5j * cotangent)
    return spectrum


def reference(batch, length, seed=DEFAULT_SEED):
    """Return the complete forward DFT as a complex128 C-order matrix.

    For ``x[j] = t/N - 1/2`` with ``t=(a*j+c) mod N``, the permutation maps
    output bin ``k`` to ``m=k*a⁻¹ mod N``. For ``m != 0``, its DFT is
    ``exp(2πi*m*c/N) * (-1/2 + i*cot(π*m/N)/2)``; DC is exactly ``-1/2``.
    """
    _dimensions(batch, length)
    _seed(seed)
    result = np.empty((batch, length), dtype=np.complex128, order='C')
    for row in range(batch):
        multiplier, offset = _row_parameters(row, length, seed)
        result[row] = _analytic_row(length, multiplier, offset)
    return result


def _checked_matrix(value, label, dtype, shape):
    try:
        matrix = np.asarray(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f'{label} is malformed') from exc
    if matrix.ndim != 2 or matrix.shape != shape:
        raise ValueError(f'{label} shape')
    if matrix.dtype != np.dtype(dtype):
        raise ValueError(f'{label} dtype must be {np.dtype(dtype)}')
    if not np.isfinite(matrix).all():
        raise ValueError(f'{label} contains non-finite values')
    return matrix


def check_output(actual, expected, inputs):
    """Validate every coefficient against a scenario-derived error envelope.

    A radix-2 FFT has ``log2(N)`` butterfly stages. The envelope allocates
    ``64*eps*(log2(N)+1)*L1(row)`` to accumulated FFT roundoff, then adds
    ``64*eps*(1+abs(expected[k]))`` for the reduced-angle trigonometry and
    complex products in the analytic oracle. The factor 64 covers multiple
    real operations per stage and several libm ulps; this is a conservative
    engineering envelope, not a formal guarantee for every libm.

    ``actual`` may be a complex128 ndarray or a rectangular nested sequence of
    Python complex values (such as the parsed Faber output). The checker
    reports the largest complex-magnitude error and that error normalized by
    each coefficient's own envelope. A normalized maximum over 1 is rejected.
    """
    if not isinstance(inputs, np.ndarray) or inputs.dtype != np.dtype(np.float64):
        raise ValueError('inputs dtype must be a float64 ndarray')
    if inputs.ndim != 2 or not inputs.flags.c_contiguous:
        raise ValueError('inputs must be a C-contiguous matrix')
    batch, length = inputs.shape
    _dimensions(batch, length)
    if not np.isfinite(inputs).all():
        raise ValueError('inputs contain non-finite values')

    shape = (batch, length)
    actual_matrix = _checked_matrix(actual, 'actual', np.complex128, shape)
    expected_matrix = _checked_matrix(expected, 'expected', np.complex128, shape)

    # Inputs are exact dyadic rationals, so fsum gives a tight L1 scale without
    # adding a material reduction error to the FFT's forward-error allowance.
    row_l1 = np.fromiter((math.fsum(map(abs, row)) for row in inputs),
                         dtype=np.float64, count=batch)
    fft_envelope = (_BOUND_FACTOR * _EPSILON * (math.log2(length) + 1.0)
                    * row_l1[:, None])
    oracle_envelope = (_BOUND_FACTOR * _EPSILON
                       * (1.0 + np.abs(expected_matrix)))
    envelope = fft_envelope + oracle_envelope
    errors = np.abs(actual_matrix - expected_matrix)
    normalized = errors / envelope
    max_absolute = float(np.max(errors))
    max_normalized = float(np.max(normalized))
    max_allowed = float(np.max(envelope))
    if max_normalized > 1.0:
        raise ValueError(
            f'coefficient error {max_absolute} exceeds analytic envelope '
            f'(maximum normalized error {max_normalized})')
    return {
        'max_absolute_error': max_absolute,
        'max_normalized_error': max_normalized,
        'max_allowed_error': max_allowed,
        'coefficient_count': int(batch * length),
    }
