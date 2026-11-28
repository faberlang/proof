"""Independent oracle: coordinate dictionaries and neighbor displacements.

The recurrence is the scenario contract (README): a 1D three-point Jacobi
diffusion over integers — every interior cell becomes the floor average of
its two neighbors, both end cells stay zero, and the exact whole-field sum is
reported after every timestep. The initial interior value is
(31·i + 7·i² + 19) mod 256. The oracle recomputes the solve with coordinate
dictionaries and a neighbor-displacement set, independently of both
implementations' buffer loops (the numba-heat2d checker pattern); values stay
in [0, 255] by induction, so every comparison is exact integer equality.
"""

DISPLACEMENTS = ((-1,), (1,))


def initial(cells):
    if not isinstance(cells, int) or isinstance(cells, bool) or cells < 3:
        raise ValueError('cells must be an integer of at least 3')
    return [(31 * i + 7 * i * i + 19) % 256 if 0 < i < cells - 1 else 0
            for i in range(cells)]


def oracle(field, steps):
    if not isinstance(steps, int) or isinstance(steps, bool) or steps < 0:
        raise ValueError('steps must be a nonnegative integer')
    cells = len(field)
    values = {i: field[i] for i in range(cells)}
    interior = list(range(1, cells - 1))
    sums = []
    for _ in range(steps):
        updates = {i: sum(values[i + d[0]] for d in DISPLACEMENTS) // 2
                   for i in interior}
        values.update(updates)
        values[0] = 0
        values[cells - 1] = 0
        sums.append(sum(values.values()))
    return sums + [values[i] for i in range(cells)]


def check(actual, expected):
    if len(actual) != len(expected):
        raise ValueError('output length differs')
    for index, (got, want) in enumerate(zip(actual, expected)):
        if type(got) is not int or got != want:
            raise ValueError(f'output {index}: {got!r} != {want!r}')


def parse_output(text, cells, steps):
    lines = text.splitlines()
    if len(lines) != steps + cells:
        raise ValueError('output line count differs')
    values = []
    for index, line in enumerate(lines):
        try:
            value = int(line)
        except ValueError as error:
            raise ValueError(f'output {index} is not an integer: {line!r}') from error
        values.append(value)
    return values


def inputs_sha256(cells):
    """Hash of the complete deterministic input field."""
    import hashlib
    import json
    return hashlib.sha256(json.dumps(initial(cells)).encode()).hexdigest()
