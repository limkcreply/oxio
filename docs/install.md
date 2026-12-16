# Install

Prebuilt binary, no Rust toolchain needed.

| Platform | Command |
|---|---|
| macOS, Linux | `curl -LsSf https://limkc.com/oxio \| sh` |
| Windows PowerShell | `irm https://limkc.com/install.ps1 \| iex` |
| Windows cmd | `curl -fsSL https://limkc.com/install.cmd -o install.cmd && install.cmd && del install.cmd` |
| Any, from GitHub | `curl -LsSf https://github.com/limkcreply/oxio/releases/latest/download/oxio-installer.sh \| sh` |

The installer puts `oxio` and `oxio-update` in `~/.cargo/bin` (Windows: `%USERPROFILE%\.cargo\bin`).

On Windows, shell commands run in Git Bash when Git is installed, otherwise PowerShell.

## From source

Needs a Rust toolchain.

```bash
git clone https://github.com/limkcreply/oxio
cd oxio
cargo install --path crates/oxio
```

A source install has no `oxio-update`; update it by pulling and running `cargo install` again.

## First run

`oxio` with no config scans known local servers (Ollama, LM Studio, llama.cpp, MLX, vLLM and others) and shows a picker. Pick a model, or add a custom endpoint or a cloud provider.

Check the setup: `oxio doctor`.
