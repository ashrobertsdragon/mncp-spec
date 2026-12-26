CC := gcc
CFLAGS := -std=c11 -O2 -Wall -Wextra -Werror -Iinclude -Iinclude/uapi -Idevice -Iruntime
BUILD_DIR := build
KDIR ?= /lib/modules/$(shell uname -r)/build
QEMU_BUILD_IMAGE ?= aipliance-uncp-qemu:c1

.PHONY: all clean kernel-driver

all: $(BUILD_DIR)/uncp-devd $(BUILD_DIR)/uncp_vertical_slice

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

clean:
	rm -rf $(BUILD_DIR)
	@if [ -d "$(KDIR)" ]; then \
		$(MAKE) -C "$(KDIR)" M="$(CURDIR)/driver/linux" clean || true; \
	fi
	rm -f driver/linux/*.ko driver/linux/*.ko.tmp driver/linux/*.o driver/linux/*.mod* driver/linux/Module.symvers driver/linux/modules.order driver/linux/.*.cmd
