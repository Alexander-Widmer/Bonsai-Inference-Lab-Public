# Gate34 on WSL2

Experimental Linux port for an RTX 3060 Ti. Stop the Windows router before GPU testing. No Windows files are replaced. This is a local inference endpoint only.

## Check the host

In Windows PowerShell, run `wsl --list --verbose`. Use a version 2 distribution. If Ubuntu 24.04 is absent and you want a new distribution, run `wsl --install -d Ubuntu-24.04` as administrator when no benchmark is running. Restart if Windows requests it. Create a normal Linux user.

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
git clone https://github.com/Alexander-Widmer/Bonsai-Inference-Lab-Public.git ~/Bonsai-Inference-Lab-Public
cd ~/Bonsai-Inference-Lab-Public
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

Stop with Ctrl+C. This endpoint uses HTTP on loopback. Windows may reach it through WSL localhost forwarding. Do not forward the port, expose it publicly or share the key. MCP is optional and configured separately. The Windows HTTPS router remains separate.

## Using the runtime with ChatGPT

The server provides a local OpenAI-compatible HTTP API. It does not implement
the Model Context Protocol (MCP). A hosted ChatGPT session cannot reach the
WSL loopback address directly. The [public Bo adapter](../adapters/bo/README.md) provides the MCP layer. Bring your own credentials.

1. Start the server as described above. Confirm the authenticated model list,
   then test a short completion in the same WSL distribution.

   ```bash
   printf 'Authorization: Bearer %s\n' "$(cat ~/.local/share/bonsai-gate34/api.key)" |
     curl -fsS -H @- -H 'Content-Type: application/json' \
       --max-time 120 http://127.0.0.1:18080/v1/chat/completions \
       --data '{"model":"Bonsai-2.5-27B-MTP-Vision","messages":[{"role":"user","content":"Reply with OK."}],"max_tokens":256,"stream":false}'
   ```

   Check for a nonempty assistant response in `choices[0].message.content`.
   A valid model list alone does not establish that generation works.

2. In a second WSL terminal, run the following from the public repository root. The default settings use the Gate34 alias, local port and key file.

   ```bash
   cd adapters/bo
   bash setup.sh
   ~/.local/share/bo-public/venv/bin/python check.py
   ```

   Setup runs the offline test. The second command after changing directories checks the live runtime. See the [adapter guide](../adapters/bo/README.md) for other model aliases, the three tools and the optional tunnel commands.
3. For an eligible workspace, follow the [OpenAI Secure MCP Tunnel guide](https://developers.openai.com/api/docs/guides/secure-mcp-tunnels).
   Check workspace eligibility and admin permissions first. Configure the
   tunnel client to launch the adapter over stdio or reach its local MCP
   endpoint. Never point the tunnel directly at the completion endpoint.
4. Associate the tunnel with the intended workspace, connect the private
   MCP app and verify its tool list. Send a synthetic prompt and confirm
   the call reaches the local server. Stop the tunnel client when finished.

The tunnel uses outbound HTTPS. No inbound port forwarding is required.
Prompts and replies pass through the hosted service. Keep private files,
tokens and personal data out of test requests. This is a private connection
pattern, not a public plugin submission or automatic ChatGPT account provisioning.
