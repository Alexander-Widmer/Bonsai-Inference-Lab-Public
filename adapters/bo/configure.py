"""Save connection metadata only. Never copy the runtime key."""
import json
import os
from pathlib import Path
import tempfile

os.umask(0o077)
folder = Path.home() / ".config" / "bo-public"
target = folder / "runtime.json"
model = input("Model alias: ").strip()
port = input("Local port: ").strip()
key = Path(input("Absolute path to runtime key file (never paste the key): ").strip()).expanduser()
if not model or not model.isprintable() or not port.isascii() or not port.isdecimal() or not 1 <= int(port) <= 65535:
    raise SystemExit("Provide a model alias and a port from 1 to 65535.")
if not key.is_absolute() or key.is_symlink() or not key.is_file():
    raise SystemExit("Provide an existing, absolute, non-symlink key file path.")
info = key.stat()
if info.st_uid != os.getuid() or info.st_mode & 0o077:
    raise SystemExit("Use a key file owned by this user with mode 600.")
folder.mkdir(parents=True, exist_ok=True)
if target.exists() and input("Replace existing Bo settings? [y/N] ").strip().lower() != "y":
    raise SystemExit("Settings unchanged.")
with tempfile.NamedTemporaryFile("w", dir=folder, delete=False) as stream:
    json.dump(dict(model=model, port=int(port), key_file=str(key)), stream)
os.replace(stream.name, target)
print("Saved ~/.config/bo-public/runtime.json. Run bash bo.sh check.")
