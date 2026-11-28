import csv
import unittest

from checker import check_trace, serialize_trace_rows


def valid_trace(cells: int) -> str:
    """A zero-step, uniform, physically valid trace with the given cell count."""
    state = "1.0,0.0,250000.0,0.0,100000.0,348.37206"
    lines = [
        "q1d_trace,version,1",
        "run,termination,segment_limit,accepted_steps,0,segment_accepted_steps,0,issue,",
        "time_history,accepted_step,time_s,time_over_t0,dt_s,dt_over_t0,cfl,retries",
        "geometry,cell,x,cell_volume",
    ]
    lines += [f"geometry,{cell},{float(cell)},1.0" for cell in range(cells)]
    lines.append("profile,endpoint,time_s,time_over_t0,cell,x_host_m,cell_volume_host_m3,"
                 "cell_volume_runtime_m3,rho_kg_m3,momentum_x_kg_m2_s,total_energy_J_m3,"
                 "ux_m_s,pressure_Pa,temperature_K")
    for endpoint in ("start", "end"):
        lines += [f"profile,{endpoint},0.0,0.0,{cell},{float(cell)},1.0,1.0,{state}"
                  for cell in range(cells)]
    lines.append("stock,endpoint,time_s,time_over_t0,mass,momentum,energy")
    for endpoint in ("start", "end"):
        lines.append(f"stock,{endpoint},0.0,0.0,{float(cells)},0.0,{250000.0 * cells}")
    lines.append("budget,interval_index")
    return "\n".join(lines) + "\n"


def corrupt_first_end_density(trace: str) -> str:
    rows = []
    corrupted = False
    for row in csv.reader(trace.splitlines()):
        if len(row) >= 14 and row[0] == "profile" and row[1] == "end" and row[4] != "cell" and not corrupted:
            row[8] = str(-abs(float(row[8])))
            corrupted = True
        rows.append(row)
    assert corrupted
    return serialize_trace_rows(rows)


class CorruptedTraceTests(unittest.TestCase):
    def test_uncorrupted_traces_pass_at_each_mesh_size(self):
        for cells in (1, 64, 128):
            with self.subTest(cells=cells):
                self.assertEqual(check_trace(valid_trace(cells), cells, 0)["cells"], cells)

    def test_negative_density_corruption_reaches_physical_state_validation(self):
        for cells in (1, 64, 128):
            with self.subTest(cells=cells):
                with self.assertRaisesRegex(ValueError, "nonphysical end state at cell 0"):
                    check_trace(corrupt_first_end_density(valid_trace(cells)), cells, 0)

    def test_wrong_cell_count_is_rejected_for_the_mesh_not_the_corruption(self):
        with self.assertRaisesRegex(ValueError, "geometry row count"):
            check_trace(valid_trace(64), 128, 0)


if __name__ == "__main__":
    unittest.main()
