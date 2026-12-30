CC := gcc
CFLAGS := -std=c11 -O2 -Wall -Wextra -Werror -Iinclude -Iinclude/uapi -Idevice -Iruntime
BUILD_DIR := build
KDIR ?= /lib/modules/$(shell uname -r)/build
QEMU_BUILD_IMAGE ?= aipliance-uncp-qemu:c1

.PHONY: all clean clean-kernel kernel-driver release-qualify

all: $(BUILD_DIR)/uncp-devd $(BUILD_DIR)/uncp_vertical_slice

release-qualify: all
	PYTHONDONTWRITEBYTECODE=1 uv run scripts/vm/run_c10_surprise_remove_runs.py --out-report reviews/stage2c-c2/c10_surprise_remove_runs.json
	PYTHONDONTWRITEBYTECODE=1 UNCP_RELEASE_QUALIFY=1 uv run pytest -p no:cacheprovider tests/test_c4_ggml_backend.py -q
	PYTHONDONTWRITEBYTECODE=1 uv run scripts/eval/run_model_parity.py --n-gen 32 --n-ctx 1024 --out-report reviews/stage2c-c5/c5_parity_report.json
	PYTHONDONTWRITEBYTECODE=1 uv run scripts/vm/run_qemu_c5.py --out-report reviews/stage2c-c5/c5_qemu_2layer_report.json
	PYTHONDONTWRITEBYTECODE=1 uv run scripts/security/run_c6_hardening.py --out-report reviews/stage2c-c6/c6_hardening_report.json
	./scripts/build_sdk.sh
	PYTHONDONTWRITEBYTECODE=1 uv run scripts/write_c7_sdk_report.py
	PYTHONDONTWRITEBYTECODE=1 UNCP_RELEASE_QUALIFY_VERIFY=1 uv run pytest -p no:cacheprovider tests/ -q

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/uncp-devd: device/uncp_pci_dev.c device/uncp_ops.c device/uncp_graph.c device/uncp_dev_ipc.c include/uncp_abi.h device/uncp_pci_dev.h device/uncp_ops.h device/uncp_graph.h device/uncp_pci_bridge.h | $(BUILD_DIR)
	$(CC) $(CFLAGS) device/uncp_pci_dev.c device/uncp_ops.c device/uncp_graph.c device/uncp_dev_ipc.c -o $@ -lm

$(BUILD_DIR)/uncp_vertical_slice: runtime/libuncp.c runtime/uncp_transport_ipc.c runtime/uncp_transport_drm.c runtime/uncp_vertical_slice.c include/uncp_abi.h include/uapi/drm/uncp_drm.h device/uncp_pci_bridge.h runtime/libuncp.h runtime/uncp_transport.h | $(BUILD_DIR)
	$(CC) $(CFLAGS) runtime/libuncp.c runtime/uncp_transport_ipc.c runtime/uncp_transport_drm.c runtime/uncp_vertical_slice.c -o $@ -lm -pthread

kernel-driver:
	@if [ -d "$(KDIR)" ]; then \
		$(MAKE) -C "$(KDIR)" M="$(CURDIR)/driver/linux" modules; \
	else \
		docker run --rm -v "$(CURDIR):/workspace:ro" "$(QEMU_BUILD_IMAGE)" sh -ceu '\
			work=$$(mktemp -d); \
			trap "rm -rf \"$$work\"" EXIT; \
			cp -a /workspace/include "$$work/include"; \
			cp -a /workspace/driver "$$work/driver"; \
			make -C /opt/linux-build M="$$work/driver/linux" modules >&2; \
			cat "$$work/driver/linux/uncp_accel.ko"' > "$(CURDIR)/driver/linux/uncp_accel.ko.tmp" \
		&& mv "$(CURDIR)/driver/linux/uncp_accel.ko.tmp" "$(CURDIR)/driver/linux/uncp_accel.ko" \
		|| { rm -f "$(CURDIR)/driver/linux/uncp_accel.ko.tmp"; exit 1; }; \
	fi

clean-kernel:
	@if [ -d "$(KDIR)" ]; then \
		$(MAKE) -C "$(KDIR)" M="$(CURDIR)/driver/linux" clean || true; \
	fi
	rm -f driver/linux/*.ko driver/linux/*.ko.tmp driver/linux/*.o driver/linux/*.mod* driver/linux/Module.symvers driver/linux/modules.order driver/linux/.*.cmd

clean: clean-kernel
	rm -rf $(BUILD_DIR)
