#!/usr/bin/env python3
"""Independent scalar-oracle check of all 12 exact search answers."""
import csv
import io
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'oracle'))
import drone
import scenarios as S


def scalar_answers():
    """Exhaustive discrete search through the float64 scalar mission oracle.

    This intentionally does not reuse either competitor's bisection or lane
    kernel. The candidate spacing and endpoint rule are the public workload.
    """
    answers = []
    for aircraft_name in S.AIRCRAFT_ORDER:
        ac = S.AIRCRAFT[aircraft_name]
        for distance in S.SUMMARY_DISTANCES_M:
            passing = [i * S.PAYLOAD_RES_KG
                       for i in range(int(S.PAYLOAD_CAP_KG / S.PAYLOAD_RES_KG) + 1)
                       if drone.passes(ac, S.MISSION, i * S.PAYLOAD_RES_KG, distance)]
            answers.append(max(passing) if passing else None)
        for payload in S.SUMMARY_PAYLOADS_KG:
            passing = [i * S.RANGE_RES_M
                       for i in range(int(S.RANGE_CAP_M / S.RANGE_RES_M) + 1)
                       if drone.passes(ac, S.MISSION, payload, i * S.RANGE_RES_M)]
            answers.append(max(passing) if passing else None)
    return answers


def summary_rows(text):
    sections, current = {}, None
    for line in text.splitlines():
        if line.startswith('== '):
            current = line[3:].strip()
            sections[current] = []
        elif current is not None and line.strip():
            sections[current].append(line)
    if 'summary' not in sections:
        raise ValueError('missing == summary section')
    rows = list(csv.DictReader(io.StringIO('\n'.join(sections['summary']))))
    if len(rows) != 12:
        raise ValueError(f'expected exactly 12 answers, got {len(rows)}')
    return rows


def check(text):
    rows = summary_rows(text)
    expected = scalar_answers()
    expected_keys = []
    for ac in S.AIRCRAFT_ORDER:
        expected_keys.extend(('max_payload', ac, '', str(d)) for d in S.SUMMARY_DISTANCES_M)
        expected_keys.extend(('max_range', ac, str(p), '') for p in S.SUMMARY_PAYLOADS_KG)
    for index, (row, answer, wanted) in enumerate(zip(rows, expected, expected_keys)):
        try:
            key = (row['search'], row['aircraft'],
                   float(row['payload_kg']) if row['payload_kg'].strip() else None,
                   float(row['distance_m']) if row['distance_m'].strip() else None)
        except ValueError as exc:
            raise ValueError(f'answer {index}: invalid search input fields') from exc
        wanted_key = (wanted[0], wanted[1], float(wanted[2]) if wanted[2] else None,
                      float(wanted[3]) if wanted[3] else None)
        if key != wanted_key:
            raise ValueError(f'answer {index}: wrong search tuple {key!r}, expected {wanted_key!r}')
        actual = row['result'].strip()
        if answer is None:
            if actual.lower() not in ('none', 'null', ''):
                raise ValueError(f'answer {index}: expected no feasible point, got {actual}')
        else:
            try:
                numeric = float(actual)
            except ValueError as exc:
                raise ValueError(f'answer {index}: nonnumeric result {actual!r}') from exc
            if not math.isfinite(numeric) or numeric != float(answer):
                raise ValueError(f'answer {index}: {numeric!r} != exact oracle {answer!r}')
    return len(rows)


if __name__ == '__main__':
    print(f'PASS: {check(Path(sys.argv[1]).read_text())} exact scalar-oracle answers')
