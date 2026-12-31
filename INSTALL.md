<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# Clean-machine setup

Tested on Ubuntu 24.04 (x86_64) with only `gcc`, `make`, `curl`, and
Python 3. No QEMU, kernel headers, GPU, or model weights required for
the default gate.

```bash
sudo apt-get update && sudo apt-get install -y gcc make curl git
curl -LsSf https://astral.sh/uv/install.sh | sh
git clone <repo-url> mncp && cd mncp
uv sync --frozen

make check
```

`make check` verifies the UNCP-W1 specification, C11 ABI header, and
manifest agree (see [README.md](README.md)). `make test-sims` is
currently broken (the Sim 2 fabric suite depends on the quarantined
`conformance` package, which lives on the `tainted` branch only); see
[prd-prototype.md](prd-prototype.md) for the evidence status.
