"""Real negative controls, invoked only on a Docker-capable Linux runner."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
spec=importlib.util.spec_from_file_location("coding",Path(__file__).resolve().parents[1]/"scripts"/"Benchmark-Coding.py")
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

class IsolationChecks(unittest.TestCase):
    def test_rejects_bad_solutions(self):
        task=m.read_tasks()[0]
        image=m.image_id("mcr.microsoft.com/dotnet/sdk:10.0")
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            bad=m.evaluate(task,"public static class Solution { syntax error }",image,root/"bad",90)
            self.assertEqual(bad["status"],"COMPILE_FAIL")
            wrong=m.evaluate(task,"public static class Solution { public static int[] Solve(int[] values) => new int[0]; }",image,root/"wrong",90)
            self.assertEqual(wrong["status"],"TEST_FAIL")
            self.assertLess(wrong["passed"],wrong["total"])
if __name__=="__main__":unittest.main()
