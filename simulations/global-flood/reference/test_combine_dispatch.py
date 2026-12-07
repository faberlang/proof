"""Guard the uniform combine dispatch and its mode-specific memory reads."""
import re
import unittest
from pathlib import Path


class CombineDispatchTest(unittest.TestCase):
    def test_modes_dispatch_before_donors_and_only_read_their_inputs(self):
        source = (Path(__file__).resolve().parents[1] / "src/kernels.fab").read_text()
        kernel = source.split("kernel combine<", 1)[1].split("\nkernel potential<", 1)[0]
        kernel = re.sub(r"(?m)#.*$", "", kernel)
        preamble, dispatch = kernel.split("thread lane let ? {", 1)
        # The signature names the tensors; only inspect the body before the loop.
        preamble = preamble.split("→ void {", 1)[1]
        self.assertNotRegex(preamble, r"CLK_(?:OM|AL)_|PRM_(?:MANNING|GRAVITY|RADIUS)")
        branches = []
        for header in ("if mode ≺ 1 {", "elif mode ≡ 1 {", "elif mode ≢ 3 {", "else {"):
            self.assertTrue(dispatch.lstrip().startswith(header), header)
            start = dispatch.index("{") + 1
            depth = 1
            end = start
            while depth:
                depth += (dispatch[end] == "{") - (dispatch[end] == "}")
                end += 1
            branches.append(dispatch[start:end - 1])
            dispatch = dispatch[end:]
        for branch in branches:
            self.assertNotRegex(branch, r"\bmode\b")
            self.assertIn("dr_r0[[i, j]]", branch)
        for branch in branches[:2]:
            self.assertNotIn("CLK_OM_", branch)
        self.assertNotRegex(branches[0], r"\bbase_\w+\[\[")
        self.assertNotRegex(branches[0], r"PRM_(?:MANNING|GRAVITY)")
        for branch in branches[2:]:
            self.assertNotRegex(branch, r"\b(?:cur_\w+|area|mass|rx|ry|rz)\[\[")
            self.assertNotRegex(branch, r"CLK_AL_|PRM_(?:MANNING|GRAVITY|RADIUS)")
        self.assertIn("CLK_AL_START_0", branches[0])
        self.assertIn("CLK_AL_END_0", branches[1])
        self.assertIn("CLK_OM_START_0", branches[2])
        self.assertIn("CLK_OM_END_0", branches[3])


if __name__ == "__main__":
    unittest.main()
