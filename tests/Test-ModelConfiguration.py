"""Validate the repository's llama.cpp router preset format, without loading models."""
import configparser
import importlib.util
import unittest
from pathlib import Path

CONFIG = Path(__file__).resolve().parents[1] / "config" / "Models.ini"
PROFILES = {
    "Bonsai-2.0-27B",
    "Bonsai-2.5-27B",
    "Bonsai-2.5-27B-MTP",
    "Bonsai-2.5-27B-Vision",
    "Bonsai-2.5-27B-MTP-Vision",
}


def validate(text):
    # llama.cpp permits a top-level version key; standard ConfigParser does not.
    config = configparser.ConfigParser(interpolation=None)
    config.read_string("[__preamble__]\n" + text)
    if dict(config["__preamble__"]) != {"version": "1"}:
        raise ValueError("Expected exactly one top-level version = 1")
    if set(config.sections()) != PROFILES | {"*", "__preamble__"}:
        raise ValueError("Unexpected or missing router profiles")
    if config["*"].getint("parallel") != 1:
        raise ValueError("Expected one inference slot in the workstation baseline")
    for profile in PROFILES:
        section = config[profile]
        if not section.get("model", "").lower().endswith(".gguf"):
            raise ValueError(f"{profile}: missing GGUF model")
        if section.getint("c", fallback=0) <= 0:
            raise ValueError(f"{profile}: invalid context size")
        has_vision = "Vision" in profile
        if has_vision != bool(section.get("mmproj", "").lower().endswith(".gguf")):
            raise ValueError(f"{profile}: unexpected or missing vision projector")
        if "MTP" in profile:
            if section.get("spec-type") != "draft-mtp":
                raise ValueError(f"{profile}: missing MTP decoding")
            if not 1 <= section.getint("spec-draft-n-max", fallback=0) <= 6:
                raise ValueError(f"{profile}: invalid draft count")
    return config

def assert_vision_baseline(config):
    """Compare actual merged presets with the standalone benchmark plan."""
    script = CONFIG.parents[1] / "scripts" / "Benchmark-Vision.py"
    spec = importlib.util.spec_from_file_location("vision_benchmark", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    profiles = module.plan(Path("C:/LocalAI/Bonsai27B"), "Both", 1, 4096, False)
    aliases = {"--ctx-size": "c", "--spec-draft-type-k": "spec-draft-type-k",
               "--spec-draft-type-v": "spec-draft-type-v"}
    for profile in profiles:
        effective = dict(config["*"])
        effective.update(dict(config[profile["model"]]))
        args = profile["arguments"]
        i = 0
        while i < len(args):
            flag = args[i]
            if flag == "--jinja":
                if effective.get("jinja") != "true":
                    raise ValueError("Vision Jinja mismatch")
                i += 1
                continue
            value = args[i + 1]
            i += 2
            if flag in ("--host", "--port", "--alias"):
                continue
            key = aliases.get(flag, flag.removeprefix("--"))
            actual = effective.get(key, "")
            if flag in ("--model", "--mmproj"):
                actual = actual.replace("\\", "/").casefold()
                value = value.replace("\\", "/").casefold()
            if actual != value:
                raise ValueError(f"{profile['model']}: {key} differs from standalone plan ({actual} != {value})")
        for key, expected in {"temp": 0.0, "top-p": 0.95, "top-k": 20, "min-p": 0}.items():
            if float(effective.get(key, "nan")) != expected:
                raise ValueError(f"{profile['model']}: {key} differs from benchmark sampling")


class ModelConfigurationTests(unittest.TestCase):
    def setUp(self):
        self.text = CONFIG.read_text(encoding="utf-8-sig")

    def test_actual_config(self):
        config = validate(self.text)
        self.assertEqual(len(config.sections()) - 1, 6)

    def test_vision_matches_standalone_benchmark(self):
        assert_vision_baseline(validate(self.text))

    def test_vision_drift_rejected(self):
        config = validate(self.text)
        config["Bonsai-2.5-27B-MTP-Vision"]["spec-draft-n-max"] = "2"
        with self.assertRaises(ValueError):
            assert_vision_baseline(config)

    def test_vision_temperature_drift_rejected(self):
        config = validate(self.text)
        config["Bonsai-2.5-27B-MTP-Vision"]["temp"] = "1"
        with self.assertRaises(ValueError):
            assert_vision_baseline(config)

    def test_wrong_version(self):
        with self.assertRaises(ValueError):
            validate(self.text.replace("version = 1", "version = 9", 1))

    def test_missing_profile(self):
        with self.assertRaises(ValueError):
            validate(self.text.replace("[Bonsai-2.0-27B]", "[Unexpected]", 1))

    def test_invalid_draft(self):
        import re
        with self.assertRaises(ValueError):
            validate(re.sub(r"spec-draft-n-max\s*=\s*\d+", "spec-draft-n-max = 0", self.text, count=1))

    def test_duplicate_section(self):
        with self.assertRaises(configparser.DuplicateSectionError):
            validate(self.text + "\n[*]\nparallel = 1\n")


if __name__ == "__main__":
    unittest.main()
