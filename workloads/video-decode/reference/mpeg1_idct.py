"""MPEG-1 inverse quantisation and FFmpeg's simple integer IDCT.

The transform is ported from FFmpeg n7.1.2,
``libavcodec/simple_idct_template.c`` (the 8-bit ``ff_simple_idct_put`` path).
It uses integer multiplies, arithmetic right shifts, and signed-16-bit row
intermediates; it does not use a floating-point transform.
"""

# MPEG-1 default intra matrix in natural (row-major) coefficient order.
DEFAULT_INTRA_QUANTISER_MATRIX = (
    8, 16, 19, 22, 26, 27, 29, 34,
    16, 16, 22, 24, 27, 29, 34, 37,
    19, 22, 26, 27, 29, 34, 34, 38,
    22, 22, 26, 27, 29, 34, 37, 40,
    22, 26, 27, 29, 32, 35, 40, 48,
    26, 27, 29, 32, 35, 40, 48, 58,
    26, 27, 29, 34, 38, 46, 56, 69,
    27, 29, 35, 38, 46, 56, 69, 83,
)
DEFAULT_NON_INTRA_QUANTISER_MATRIX = (16,) * 64

# A scan position maps to its natural-order (row-major) coefficient index.
ZIGZAG = (
    0, 1, 8, 16, 9, 2, 3, 10,
    17, 24, 32, 25, 18, 11, 4, 5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13, 6, 7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63,
)

_W1, _W2, _W3, _W4, _W5, _W6, _W7 = 22725, 21407, 19266, 16383, 12873, 8867, 4520
_ROW_SHIFT = 11
_COL_SHIFT = 20


def _check_block(values, name):
    values = tuple(values)
    if len(values) != 64:
        raise ValueError("%s must contain exactly 64 values" % name)
    if any(not isinstance(value, int) for value in values):
        raise TypeError("%s values must be integers" % name)
    return values


def _clip_coefficient(value):
    return min(2047, max(-2048, value))


def _int16(value):
    """C's conversion to int16_t, including wrap for out-of-range values."""
    return (value + 0x8000) % 0x10000 - 0x8000


def _uint32(value):
    """FFmpeg's 8-bit simple-IDCT SUINT accumulation on 32-bit int targets."""
    return value & 0xFFFFFFFF


def _int32(value):
    """Interpret an unsigned 32-bit IDCT accumulator as the source's int cast."""
    value &= 0xFFFFFFFF
    return value - 0x100000000 if value & 0x80000000 else value


def _idct_row(row):
    """One FFmpeg 8-bit simple-IDCT row pass; return int16 intermediates."""
    if not any(row[1:]):
        dc = _int16(row[0] << 3)
        return [dc] * 8

    a0 = _uint32(_W4 * row[0] + (1 << (_ROW_SHIFT - 1)))
    a1 = a0
    a2 = a0
    a3 = a0

    a0 = _uint32(a0 + _W2 * row[2])
    a1 = _uint32(a1 + _W6 * row[2])
    a2 = _uint32(a2 - _W6 * row[2])
    a3 = _uint32(a3 - _W2 * row[2])

    b0 = _uint32(_W1 * row[1] + _W3 * row[3])
    b1 = _uint32(_W3 * row[1] - _W7 * row[3])
    b2 = _uint32(_W5 * row[1] - _W1 * row[3])
    b3 = _uint32(_W7 * row[1] - _W5 * row[3])

    a0 = _uint32(a0 + _W4 * row[4] + _W6 * row[6])
    a1 = _uint32(a1 - _W4 * row[4] - _W2 * row[6])
    a2 = _uint32(a2 - _W4 * row[4] + _W2 * row[6])
    a3 = _uint32(a3 + _W4 * row[4] - _W6 * row[6])

    b0 = _uint32(b0 + _W5 * row[5] + _W7 * row[7])
    b1 = _uint32(b1 - _W1 * row[5] - _W5 * row[7])
    b2 = _uint32(b2 + _W7 * row[5] + _W3 * row[7])
    b3 = _uint32(b3 + _W3 * row[5] - _W1 * row[7])

    return [
        _int16(_int32(a0 + b0) >> _ROW_SHIFT),
        _int16(_int32(a1 + b1) >> _ROW_SHIFT),
        _int16(_int32(a2 + b2) >> _ROW_SHIFT),
        _int16(_int32(a3 + b3) >> _ROW_SHIFT),
        _int16(_int32(a3 - b3) >> _ROW_SHIFT),
        _int16(_int32(a2 - b2) >> _ROW_SHIFT),
        _int16(_int32(a1 - b1) >> _ROW_SHIFT),
        _int16(_int32(a0 - b0) >> _ROW_SHIFT),
    ]


def _idct_column(column):
    """One FFmpeg 8-bit simple-IDCT column pass, in output top-to-bottom order."""
    # This is the source's W4 * (col[0] + ((1 << (COL_SHIFT-1)) / W4)).
    # Integer division here is part of the fixed-point algorithm.
    a0 = _uint32(_W4 * (column[0] + ((1 << (_COL_SHIFT - 1)) // _W4)))
    a1 = a0
    a2 = a0
    a3 = a0

    a0 = _uint32(a0 + _W2 * column[2])
    a1 = _uint32(a1 + _W6 * column[2])
    a2 = _uint32(a2 - _W6 * column[2])
    a3 = _uint32(a3 - _W2 * column[2])

    b0 = _uint32(_W1 * column[1] + _W3 * column[3])
    b1 = _uint32(_W3 * column[1] - _W7 * column[3])
    b2 = _uint32(_W5 * column[1] - _W1 * column[3])
    b3 = _uint32(_W7 * column[1] - _W5 * column[3])

    a0 = _uint32(a0 + _W4 * column[4])
    a1 = _uint32(a1 - _W4 * column[4])
    a2 = _uint32(a2 - _W4 * column[4])
    a3 = _uint32(a3 + _W4 * column[4])

    b0 = _uint32(b0 + _W5 * column[5])
    b1 = _uint32(b1 - _W1 * column[5])
    b2 = _uint32(b2 + _W7 * column[5])
    b3 = _uint32(b3 + _W3 * column[5])

    a0 = _uint32(a0 + _W6 * column[6])
    a1 = _uint32(a1 - _W2 * column[6])
    a2 = _uint32(a2 + _W2 * column[6])
    a3 = _uint32(a3 - _W6 * column[6])

    b0 = _uint32(b0 + _W7 * column[7])
    b1 = _uint32(b1 - _W5 * column[7])
    b2 = _uint32(b2 + _W3 * column[7])
    b3 = _uint32(b3 - _W1 * column[7])

    values = (
        _int32(a0 + b0) >> _COL_SHIFT,
        _int32(a1 + b1) >> _COL_SHIFT,
        _int32(a2 + b2) >> _COL_SHIFT,
        _int32(a3 + b3) >> _COL_SHIFT,
        _int32(a3 - b3) >> _COL_SHIFT,
        _int32(a2 - b2) >> _COL_SHIFT,
        _int32(a1 - b1) >> _COL_SHIFT,
        _int32(a0 - b0) >> _COL_SHIFT,
    )
    return tuple(min(255, max(0, value)) for value in values)


def simple_idct(block):
    """Return FFmpeg's 8-bit ``-idct simple`` output for one natural-order block.

    ``block`` is 64 signed 16-bit DCT coefficients in row-major/natural order.
    The returned value is an 8-by-8 tuple of pixels, with the same 0..255
    clipping as ``ff_simple_idct_put``. Negative right shifts are arithmetic
    (flooring), and the row pass stores signed 16-bit intermediates as FFmpeg
    does.
    """
    values = _check_block(block, "block")
    if any(not -32768 <= value <= 32767 for value in values):
        raise ValueError("simple_idct block values must fit signed 16-bit coefficients")
    work = [
        _idct_row(values[row * 8:(row + 1) * 8])
        for row in range(8)
    ]
    output = [[0] * 8 for _ in range(8)]
    for x in range(8):
        column = _idct_column([work[y][x] for y in range(8)])
        for y, value in enumerate(column):
            output[y][x] = value
    return tuple(tuple(row) for row in output)


def quantiser_matrix_from_zigzag(matrix):
    """Convert a sequence-header quantiser matrix to natural coefficient order."""
    matrix = _check_block(matrix, "quantiser matrix")
    natural = [0] * 64
    for scan_index, natural_index in enumerate(ZIGZAG):
        natural[natural_index] = matrix[scan_index]
    return tuple(natural)


def _oddify_magnitude(value):
    """MPEG-1 mismatch-control oddification used by FFmpeg's decoder."""
    # FFmpeg's MPEG-1 inverse quantiser uses (value - 1) | 1 on the magnitude.
    return (value - 1) | 1


def dequantize_block(coefficients, quantiser_scale, *, intra,
                     quantiser_matrix=None):
    """Inverse-quantise one MPEG-1 8x8 coefficient block.

    Coefficients and the optional matrix are in natural (row-major) order;
    sequence-header matrices can be converted with
    :func:`quantiser_matrix_from_zigzag`. ``quantiser_scale`` is the 1..31
    value from the MPEG-1 bitstream. For intra blocks coefficient zero is the
    DC predictor and is reconstructed as ``dc * 8``; the intra matrix and
    oddification apply only to AC coefficients. Non-intra coefficients all
    use the non-intra inverse-quantisation rule. Results are oddified before
    clipping to the MPEG coefficient range [-2048, 2047].
    """
    coefficients = _check_block(coefficients, "coefficients")
    if not isinstance(quantiser_scale, int) or not 1 <= quantiser_scale <= 31:
        raise ValueError("quantiser_scale must be an integer in 1..31")
    if not isinstance(intra, bool):
        raise TypeError("intra must be a bool")

    if quantiser_matrix is None:
        matrix = (DEFAULT_INTRA_QUANTISER_MATRIX if intra
                  else DEFAULT_NON_INTRA_QUANTISER_MATRIX)
    else:
        matrix = _check_block(quantiser_matrix, "quantiser matrix")
        if any(not isinstance(value, int) or not 1 <= value <= 255 for value in matrix):
            raise ValueError("quantiser matrix entries must be integers in 1..255")

    result = [0] * 64
    if intra:
        result[0] = _clip_coefficient(coefficients[0] * 8)
        start = 1
    else:
        start = 0

    for index in range(start, 64):
        level = coefficients[index]
        if level == 0:
            continue
        magnitude = abs(level)
        if intra:
            magnitude = (magnitude * quantiser_scale * matrix[index]) // 8
        else:
            magnitude = ((2 * magnitude + 1) * quantiser_scale * matrix[index]) // 16
        magnitude = _oddify_magnitude(magnitude)
        reconstructed = -magnitude if level < 0 else magnitude
        result[index] = _clip_coefficient(reconstructed)

    return tuple(result)
