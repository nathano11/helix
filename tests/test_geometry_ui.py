"""Exercise the JavaScript inspector without a browser or a running service."""
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest


@unittest.skipUnless(shutil.which("node"), "Node is optional for the static UI regression")
class GeometryUiTests(unittest.TestCase):
    def test_rotation_recomputes_selected_projection_group(self):
        html = (Path(__file__).resolve().parents[1] / "qwen_learning" / "geometry_ui.html").read_text(encoding="utf-8")
        script = re.search(r"<script>(.*?)</script>", html, re.S).group(1)
        groups = next(line for line in script.splitlines() if line.startswith("function groupsFor("))
        inspect = next(line for line in script.splitlines() if line.startswith("function inspectCell("))
        harness = """
const assert=require('node:assert/strict');
const dom={}; const $=id=>(dom[id]??={value:'product',textContent:'',replaceChildren(){}});
const pass=()=>true, draw=()=>{};
const state={view:'xz',geometry:{cells:[
 {id:0,codon:'AAA',coordinate:[0,0,0],rotated_coordinate:[0,0,0],x:0,y:0},
 {id:1,codon:'AAC',coordinate:[0,1,0],rotated_coordinate:[0,1,0],x:1,y:0}
]}};
""" + groups + "\n" + inspect + """
inspectCell(0,[0,1]);
assert.deepEqual(JSON.parse($('inspector').textContent).projection_cell_ids,[0,1]);
state.geometry.cells[1].rotated_coordinate=[1,0,0];
inspectCell(0,[0,1]);
assert.deepEqual(JSON.parse($('inspector').textContent).projection_cell_ids,[0]);
state.view='3d'; inspectCell(1,[0,1]);
assert.deepEqual(JSON.parse($('inspector').textContent).projection_cell_ids,[1]);
"""
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory) / "geometry.js"
            file.write_text(script, encoding="utf-8")
            check = subprocess.run([shutil.which("node"), "--check", str(file)], capture_output=True, text=True, timeout=10)
            self.assertEqual(check.returncode, 0, check.stderr)
            file.write_text(harness, encoding="utf-8")
            result = subprocess.run([shutil.which("node"), str(file)], capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
