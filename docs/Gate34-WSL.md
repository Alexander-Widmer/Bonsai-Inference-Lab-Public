# Gate34 on WSL2

Experimental Linux port for an RTX 3060 Ti. Finish V39, including publication, before updating the Windows checkout, installing software or running workloads. Stop the Windows router before GPU testing. No Windows files are replaced. This is a local inference endpoint only.

## Check the host

In Windows PowerShell, run `wsl --list --verbose`. Use a version 2 distribution. If Ubuntu 24.04 is absent and you want a new distribution, run `wsl --install -d Ubuntu-24.04` as administrator after the benchmark. Restart if Windows requests it. Create a normal Linux user.

## Prepare Ubuntu 24.04 x86-64

Inside Ubuntu, verify that `nvidia-smi` sees the RTX and `test -e /dev/dxg` succeeds. Keep the Windows NVIDIA driver. Never install a Linux GPU driver in WSL. Follow the [NVIDIA WSL instructions](https://docs.nvidia.com/cuda/cuda-quick-start-guide/index.html) for other distributions. For a fresh Ubuntu 24.04 installation with CUDA 13.5 use the distribution repository.

```bash
sudo apt-get update
sudo apt-get install -y git cmake ninja-build build-essential python3 wget ca-certificates
wget -O cuda-keyring.deb https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring.deb
sudo apt-get update
sudo apt-get install -y cuda-toolkit-13-5
export PATH=/usr/local/cuda-13.5/bin:$PATH
nvcc --version
```

## Build and validate

Use a Linux-native checkout as an ordinary user. If already cloned, update with `git pull --ff-only` inside the checkout instead of cloning again.

```bash
git clone https://github.com/Alexander-Widmer/Bonsai-Inference-Lab.git ~/Bonsai-Inference-Lab
cd ~/Bonsai-Inference-Lab
python3 scripts/Gate34-Wsl.py plan
python3 scripts/Gate34-Wsl.py build
```

The build applies the V14 Gate34 edits to the pinned PrismML revision and checks the resulting blobs. It runs the 18 V11 CUDA comparisons automatically. Repeat with `python3 scripts/Gate34-Wsl.py validate`. Inspect `~/.local/share/bonsai-gate34/backend.log` on failure. This validates selected operations, not model performance or kernel dispatch.

## Local-only API

With Windows drive mounts enabled, reuse the two pinned GGUF files without copying them.

```bash
python3 scripts/Gate34-Wsl.py serve --models /mnt/c/LocalAI/Bonsai27B/Models
```

Alternatively place the model and projector named by the plan in `~/.local/share/bonsai-gate34/models/` and omit the models argument. The script checks both hashes before loading. Keep the generated key private. In a second Ubuntu terminal, test the authenticated model list.

```bash
printf 'Authorization: Bearer %s\n' "$(cat ~/.local/share/bonsai-gate34/api.key)" | curl -fsS -H @- http://127.0.0.1:18080/v1/models
```

Stop with Ctrl+C. This endpoint uses HTTP on loopback. Windows may reach it through WSL localhost forwarding. Do not forward the port, expose it publicly or share the key. No MCP connection is configured. The Windows HTTPS router remains separate.
