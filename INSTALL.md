<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# Clean-machine setup

Tested on Ubuntu 24.04 (x86_64) with only `gcc`, `make`, `curl`, and
Python 3. No QEMU, kernel headers, GPU, or model weights required for
the default gate.

```bash
sudo apt-get update && sudo apt-get install -y gcc make curl git
curl -LsSf https://astral.sh/uv/install.sh | sh
git clone <repo-url> mncp && cd mncp

make                                        # builds build/uncp-devd, build/uncp_vertical_slice
uv sync --frozen                            # creates .venv (fetches Python >=3.15 if needed)

uv run --frozen pytest -q \
  tests/test_conformance_foundations.py \
  tests/test_q2_vertical_slice.py \
  tests/test_q6_fallback_cost_model.py \
  tests/test_c0_rope_scaling_v03.py \
  tests/test_q3_semantics_and_quant.py \
  tests/test_q4_dynamic_graphs.py \
  tests/test_q5_model_coverage.py \
  tests/test_q7_full_conformance.py \
  tests/test_c7_vendor_sdk.py
```

The remaining suites need heavier hosts and are documented, not gated
here: QEMU integration (`test_c1`), the Linux 6.8 kernel driver
(`test_c2`, needs kernel headers and `make kernel-driver`), the
llama.cpp backend (`test_c4`, needs the `external/llama.cpp`
checkout), real-model inference (`test_c5`, needs weights), and
sanitizer/fuzz runs (`test_c6`, needs clang + libFuzzer).

## SDK prerelease (from this checkout)

```bash
bash scripts/build_sdk.sh                   # writes dist/uncp-v0.3-sdk.tar.gz + MANIFEST.sha256
sha256sum dist/uncp-v0.3-sdk.tar.gz | tee dist/uncp-v0.3-sdk.tar.gz.sha256
rm -rf /tmp/uncp-sdk && mkdir -p /tmp/uncp-sdk
tar -xzf dist/uncp-v0.3-sdk.tar.gz -C /tmp/uncp-sdk
cd /tmp/uncp-sdk/uncp-v0.3-sdk && ./sdk/verify_sdk.sh   # expect UNCP_V03_SDK_VERIFY_PASS
```

## Minimal example

See [examples/minimal/](examples/minimal/): it starts the reference
device daemon, connects over IPC, and prints the IDENTIFY descriptor.
