import json
from pathlib import Path
import runpy
import sys
import tempfile
import unittest

v = runpy.run_path(str(Path(__file__).resolve().parents[1]/"scripts/Gate34-Wsl.py"))
source = Path(sys.argv.pop(1)) if len(sys.argv)>1 and not sys.argv[1].startswith("-") else None


class Gate34(unittest.TestCase):
    def test_plan(self):
        p = v["plan"]()
        self.assertEqual(json.loads(json.dumps(p)),p)
        self.assertEqual(p["options"]["CMAKE_CUDA_ARCHITECTURES"],"86-real")
        self.assertEqual(p["options"]["GGML_CUDA"],"ON")
        self.assertEqual(p["flags"]["--spec-draft-p-min"],"0.25")
        self.assertEqual(p["flags"]["--ctx-size"],"16384")
        self.assertEqual(p["flags"]["--ubatch-size"],"512")

    def test_loopback(self):
        args = v["server_args"](Path("/models"))
        self.assertEqual(args[args.index("--host")+1],"127.0.0.1")
        self.assertEqual(args[args.index("--port")+1],"18080")
        self.assertIn("--api-key-file",args)
        self.assertIn("--no-webui",args)
        self.assertIn("mtp.gguf",args[args.index("--model")+1])
        self.assertIn("mmproj",args[args.index("--mmproj")+1])

    @unittest.skipUnless(source,"Pass a pristine pinned checkout")
    def test_patch(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            expected=v["plan"]()["patch"]
            for name in expected:
                path=root/name
                path.parent.mkdir(parents=True,exist_ok=True)
                path.write_bytes((source/name).read_bytes())
            v["patch"](root)
            for name,digest in expected.items():
                self.assertEqual(v["build"].git_blob((root/name).read_bytes()),digest)
            with self.assertRaises(ValueError):
                v["patch"](root)


if __name__=="__main__":
    unittest.main()
