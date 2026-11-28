"""Independent oracle: coordinate dictionaries and neighbor displacements."""

def initial(rows, cols):
    if rows < 3 or cols < 3:
        raise ValueError('dimensions must be at least 3')
    return [[(r*17+c*31+r*c*7+19) % 256 if 0 < r < rows-1 and 0 < c < cols-1 else 0
             for c in range(cols)] for r in range(rows)]


def oracle(field, steps):
    if steps < 0:
        raise ValueError('negative steps')
    rows, cols = len(field), len(field[0])
    cells = {(r, c): field[r][c] for r in range(rows) for c in range(cols)}
    interior = [(r, c) for r in range(1, rows-1) for c in range(1, cols-1)]
    sums = []
    for _ in range(steps):
        updates = {p: sum(cells[p[0]+dr, p[1]+dc] for dr, dc in
                         ((-1, 0), (1, 0), (0, -1), (0, 1))) // 4 for p in interior}
        cells.update(updates)
        sums.append(sum(updates.values()))
    return sums + [cells[r, c] for r in range(rows) for c in range(cols)]


def check(actual, expected):
    if len(actual) != len(expected):
        raise ValueError('output length differs')
    for index, (got, want) in enumerate(zip(actual, expected)):
        if type(got) is not int or got != want:
            raise ValueError(f'output {index}: {got} != {want}')
