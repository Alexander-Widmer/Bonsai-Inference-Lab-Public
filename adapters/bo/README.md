# Bo Local — MCP adapter for our local AI coding agent

**Bo** is the name we give our local AI coding agent. In the [Bonsai Inference Lab](../../README.md#bo-quick-start), we use Bonsai 2.5 27B with Gate34 to review code and draft tests. You can connect your own local model instead.

This adapter exposes three tools through the Model Context Protocol (MCP) over stdio. Your client chooses the text to send. The adapter forwards it to a local OpenAI-compatible chat server and returns the model’s reply. It has no tools to read files, execute commands or apply patches.

## Repository launcher

Run `bash bo.sh help` at the repository root to see all commands. The steps below also work directly from this folder. Use `bash bo.sh setup` before configuring a custom model.

For persistent settings, run `bash bo.sh configure` from the repository root. The wizard checks the port and key file permissions. It writes only the model alias, port and key file path to `~/.config/bo-public/runtime.json` with mode 600. The key must already exist. Restart the MCP client after changes. Environment overrides take priority over saved values, then Gate34 defaults apply. To restore defaults, move the settings file aside and unset the overrides.

For a stdio client, replace the example path with the output of `realpath bo.sh` at the repository root.

```json
{
  "mcpServers": {
    "bo": {
      "command": "/bin/bash",
      "args": ["/absolute/path/to/bo.sh", "run"]
    }
  }
}
```

## 1. Install and test without a GPU

Run in Ubuntu on WSL2 with Python 3.11 or newer. Use a Linux directory with a simple path. The commands assume you are at the root of this repository.

```bash
sudo apt-get install -y python3-venv
cd adapters/bo
bash setup.sh
```

Setup installs the dependencies into `~/.local/share/bo-public/venv` and runs a real MCP client against a temporary loopback test server. Installation requires internet access. Repeat the offline check with:

```bash
~/.local/share/bo-public/venv/bin/python check.py --offline
```

## 2. Connect your own runtime

Start [Gate34 on WSL2](../../docs/Gate34-WSL.md) in a separate terminal. Its default port, alias and key file are already configured. For another runtime in the same Linux environment, set these overrides in the shell launching the client:

```bash
export BO_PORT=8080
export BO_MODEL='your-model-alias'
export BO_KEY_FILE="$HOME/.config/bo/runtime.key"
```

Use a regular file owned by your Linux user, mode 600, with one ASCII bearer key of 16 to 1024 characters. Configure the inference server with that same key. Keep it outside the checkout. Leave all three overrides unset for Gate34.

Run the live check from this directory. It sends one short synthetic prompt. A successful check confirms MCP discovery and a nonempty final answer.

```bash
~/.local/share/bo-public/venv/bin/python check.py
```

Configure a local MCP client with command `/bin/bash` and the absolute path to `run.sh` as its only argument. Set any overrides in that client's environment. The server waits for JSON-RPC on stdin. It opens no listening port. The inference destination is fixed to HTTP on IPv4 loopback at `/v1/chat/completions`. A Windows host service under WSL NAT may be unreachable. Run the adapter and inference service together instead of opening a firewall port.

## 3. Optional private ChatGPT connection

Check [OpenAI Secure MCP Tunnel](https://developers.openai.com/api/docs/guides/secure-mcp-tunnels) for current availability, permissions and installation. You need a compatible workspace, custom MCP access, a tunnel associated with the intended workspace and the official verified `tunnel-client` on PATH. The adapter does not provision an account, key or tunnel.

From this directory, in the same shell as any overrides:

```bash
bash tunnel.sh init
bash tunnel.sh doctor
bash tunnel.sh run
```

Use a dedicated tunnel ID. Init stores a profile named `bo-public` pointing at the absolute launcher path. If that name is already taken, set a unique name with `export BO_TUNNEL_PROFILE=bo-lab` before all three commands. Each invocation prompts privately for the tunnel runtime key (Tunnels Read + Use). It is separate from the inference key. Never paste either key into a chat. Reinitialize after moving the checkout.

Keep the client running. In the authorized ChatGPT workspace connect a private MCP app through this tunnel. Refresh tools and verify the three names below. Start with a synthetic test such as “Use ask_bonsai to suggest one edge case for an empty list.” Verify that your local server receives the request. Stop the tunnel with Ctrl+C.

## Tool behavior

| Tool | Input | Result |
| --- | --- | --- |
| `ask_bonsai` | prompt, optional max_tokens (512) | Short answer within 45 seconds |
| `start_bonsai_reasoning` | prompt, optional max_tokens (4096) | Private ticket for a task with a 300-second timeout |
| `get_bonsai_result` | ticket | running, done, error or unknown |

One generation at a time per process. A second request gets `busy`. Poll every few seconds using the same process. Jobs live only in memory. Results expire ten minutes after completion, with a cap of 16 retained jobs. A restart or a client opening a new stdio process loses access to prior tickets. Use direct calls for clients that cannot keep a session. The longer mode increases the budget and does not force model-specific thinking. Only final content is returned.

Prompts are limited to 12,000 characters and generation budgets to 1–4096 tokens. Actual context limits depend on the model. Check the truncated flag before using an answer. No model downloads, private queue, persistent memory, vision inputs or automatic code execution are included.

Only authorize trusted users. Anyone with tool access can consume local compute. Hosted clients receive prompts and results. Treat responses as untrusted, review code and run tests before using suggestions. Keep the runtime on loopback and never send sensitive material through the tools.
