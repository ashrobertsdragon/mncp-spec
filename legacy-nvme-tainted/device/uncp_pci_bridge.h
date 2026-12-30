/**
 * @file uncp_pci_bridge.h
 * @brief Pure PCIe-over-UNIX-socket IPC wire protocol between uncp-devd and independent clients.
 */

#ifndef UNCP_PCI_BRIDGE_H
#define UNCP_PCI_BRIDGE_H

#include <stdint.h>

#define UNCP_IPC_MAGIC        0x554E4350U

#define UNCP_IPC_INIT_SHM     1U
#define UNCP_IPC_CFG_READ     2U
#define UNCP_IPC_CFG_WRITE    3U
#define UNCP_IPC_BAR0_READ    4U
#define UNCP_IPC_BAR0_WRITE   5U
#define UNCP_IPC_FLR             6U
#define UNCP_IPC_CTRL_RESET      7U
#define UNCP_IPC_STATS           8U
#define UNCP_IPC_SURPRISE_REMOVE 9U
#define UNCP_IPC_IRQ_COUNT       10U

/** @brief Fixed 32-byte IPC request header over UNIX stream socket. */
struct uncp_ipc_req {
    uint32_t magic;
    uint32_t op;
    uint32_t size;
    uint32_t reserved;
    uint64_t addr;
    uint64_t value;
};
_Static_assert(sizeof(struct uncp_ipc_req) == 32, "uncp_ipc_req must be 32 bytes");

/** @brief Fixed 32-byte IPC response header over UNIX stream socket. */
struct uncp_ipc_resp {
    int32_t  status;
    uint32_t ctx_count;
    uint32_t handle_count;
    uint32_t reserved;
    uint64_t value;
    uint64_t allocated_bytes;
};
_Static_assert(sizeof(struct uncp_ipc_resp) == 32, "uncp_ipc_resp must be 32 bytes");

#endif
