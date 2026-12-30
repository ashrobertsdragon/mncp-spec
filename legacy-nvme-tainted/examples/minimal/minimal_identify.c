// SPDX-License-Identifier: Apache-2.0 OR MIT
// Minimal UNCP host application: connect to a reference device over IPC,
// fetch the 4 KiB IDENTIFY descriptor, print who answered, and exit.

#include <inttypes.h>
#include <stdio.h>

#include "libuncp.h"

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "Usage: %s <ipc-socket-path>\n", argv[0]);
        return 2;
    }

    struct uncp_device *dev = uncp_open_ipc(argv[1], 8);
    if (!dev) {
        fprintf(stderr, "error: could not open UNCP device at %s\n", argv[1]);
        return 1;
    }

    struct uncp_identify id;
    if (uncp_identify(dev, &id) != 0) {
        fprintf(stderr, "error: OP_ADMIN_IDENTIFY failed\n");
        uncp_close(dev);
        return 1;
    }

    printf("bridge : %.64s\n", id.bridge_name);
    printf("fw_rev : 0x%08" PRIx32 "\n", id.bridge_fw_rev);
    printf("spec   : 0x%08" PRIx32 "\n", id.spec_version);

    uint32_t ctxs = 0, handles = 0;
    uint64_t bytes = 0;
    if (uncp_query_stats(dev, &ctxs, &handles, &bytes) == 0) {
        printf("stats  : %" PRIu32 " contexts, %" PRIu32 " handles, %" PRIu64 " bytes\n",
               ctxs, handles, bytes);
    }

    uncp_close(dev);
    return 0;
}
