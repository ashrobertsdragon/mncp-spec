/**
 * @file uncp_dev_ipc.c
 * @brief Out-of-process C11 virtual UNCP PCIe device daemon over UNIX domain socket + memfd DMA.
 */

#define _POSIX_C_SOURCE 200809L

#include "uncp_pci_bridge.h"
#include "uncp_pci_dev.h"

#include <errno.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

/** @brief Flag set by signal handler to trigger clean daemon exit. */
static volatile sig_atomic_t g_stop_requested = 0;

/** @brief Record SIGTERM or SIGINT without performing unsafe operations. */
static void handle_stop_signal(int sig) {
    (void)sig;
    g_stop_requested = 1;
}

/** @brief Shared host DMA aperture mapped via SCM_RIGHTS memfd. */
struct uncp_shm_dma_ctx {
    uint8_t *base;
    size_t   size;
    uint64_t iova_base;
    uint64_t irq_count;
};

/** @brief Read bytes from client-shared host DMA aperture. */
static int shm_dma_read(void *opaque, uint64_t iova, void *dst, size_t len) {
    struct uncp_shm_dma_ctx *ctx = (struct uncp_shm_dma_ctx *)opaque;
    uint64_t off;

    if (ctx->base == NULL || iova < ctx->iova_base) {
        return -1;
    }
    off = iova - ctx->iova_base;
    if (off > ctx->size || len > (ctx->size - (size_t)off)) {
        return -1;
    }
    memcpy(dst, ctx->base + off, len);
    return 0;
}

/** @brief Write bytes into client-shared host DMA aperture. */
static int shm_dma_write(void *opaque, uint64_t iova, const void *src, size_t len) {
    struct uncp_shm_dma_ctx *ctx = (struct uncp_shm_dma_ctx *)opaque;
    uint64_t off;

    if (ctx->base == NULL || iova < ctx->iova_base) {
        return -1;
    }
    off = iova - ctx->iova_base;
    if (off > ctx->size || len > (ctx->size - (size_t)off)) {
        return -1;
    }
    memcpy(ctx->base + off, src, len);
    return 0;
}

/** @brief Track IRQ assertions delivered while unmasked by INTMS. */
static void shm_raise_irq(void *opaque, uint16_t vector) {
    struct uncp_shm_dma_ctx *ctx = (struct uncp_shm_dma_ctx *)opaque;
    (void)vector;
    if (ctx != NULL) {
        ctx->irq_count += 1ULL;
    }
}

/** @brief Receive exact byte count and optional SCM_RIGHTS fd from UNIX socket. */
static int recv_req_with_fd(int sock, struct uncp_ipc_req *req, int *out_fd) {
    struct msghdr msg;
    struct iovec iov;
    char cbuf[CMSG_SPACE(sizeof(int))];
    ssize_t n;

    memset(&msg, 0, sizeof(msg));
    memset(cbuf, 0, sizeof(cbuf));
    iov.iov_base = req;
    iov.iov_len = sizeof(*req);
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;
    msg.msg_control = cbuf;
    msg.msg_controllen = sizeof(cbuf);

    *out_fd = -1;
    for (;;) {
        n = recvmsg(sock, &msg, MSG_WAITALL);
        if (n < 0 && errno == EINTR) {
            if (g_stop_requested != 0) {
                return 0;
            }
            continue;
        }
        break;
    }
    if (n == 0) {
        return 0;
    }
    if (n != (ssize_t)sizeof(*req)) {
        return -1;
    }
    if (msg.msg_controllen >= CMSG_LEN(sizeof(int))) {
        struct cmsghdr *cmsg = CMSG_FIRSTHDR(&msg);
        if (cmsg != NULL && cmsg->cmsg_level == SOL_SOCKET && cmsg->cmsg_type == SCM_RIGHTS) {
            memcpy(out_fd, CMSG_DATA(cmsg), sizeof(int));
        }
    }
    return 1;
}

/** @brief Send exact 32-byte IPC response to client. */
static int send_resp(int sock, const struct uncp_ipc_resp *resp) {
    const uint8_t *p = (const uint8_t *)resp;
    size_t sent = 0U;

    while (sent < sizeof(*resp)) {
        ssize_t n = send(sock, p + sent, sizeof(*resp) - sent, 0);
        if (n <= 0) {
            return -1;
        }
        sent += (size_t)n;
    }
    return 0;
}

/** @brief Handle a single connected client session until disconnect. */
static void serve_client(int client_fd, struct uncp_pci_dev *dev, struct uncp_shm_dma_ctx *shm) {
    while (g_stop_requested == 0) {
        struct uncp_ipc_req req;
        struct uncp_ipc_resp resp;
        struct uncp_resource_stats st;
        int passed_fd = -1;
        int rc = recv_req_with_fd(client_fd, &req, &passed_fd);

        if (rc <= 0) {
            if (passed_fd >= 0) {
                close(passed_fd);
            }
            break;
        }

        memset(&resp, 0, sizeof(resp));
        if (req.magic != UNCP_IPC_MAGIC) {
            if (passed_fd >= 0) {
                close(passed_fd);
            }
            resp.status = -EINVAL;
            send_resp(client_fd, &resp);
            continue;
        }

        switch (req.op) {
        case UNCP_IPC_INIT_SHM:
            if (passed_fd < 0 || req.value == 0ULL) {
                resp.status = -EINVAL;
            } else {
                void *mapped;
                if (shm->base != NULL) {
                    munmap(shm->base, shm->size);
                    shm->base = NULL;
                }
                mapped = mmap(NULL, (size_t)req.value, PROT_READ | PROT_WRITE, MAP_SHARED, passed_fd, 0);
                if (mapped == MAP_FAILED) {
                    resp.status = -EIO;
                } else {
                    shm->base = (uint8_t *)mapped;
                    shm->size = (size_t)req.value;
                    shm->iova_base = req.addr;
                }
            }
            if (passed_fd >= 0) {
                close(passed_fd);
                passed_fd = -1;
            }
            break;
        case UNCP_IPC_CFG_READ:
            resp.value = uncp_pci_dev_cfg_read(dev, (uint32_t)req.addr, req.size);
            break;
        case UNCP_IPC_CFG_WRITE:
            uncp_pci_dev_cfg_write(dev, (uint32_t)req.addr, (uint32_t)req.value, req.size);
            break;
        case UNCP_IPC_BAR0_READ:
            resp.value = uncp_pci_dev_bar0_read(dev, req.addr, req.size);
            break;
        case UNCP_IPC_BAR0_WRITE:
            uncp_pci_dev_bar0_write(dev, req.addr, req.value, req.size);
            break;
        case UNCP_IPC_FLR:
            uncp_pci_dev_flr(dev);
            break;
        case UNCP_IPC_CTRL_RESET:
            uncp_pci_dev_controller_reset(dev);
            break;
        case UNCP_IPC_STATS:
            break;
        case UNCP_IPC_SURPRISE_REMOVE:
            uncp_pci_dev_surprise_remove(dev);
            break;
        case UNCP_IPC_IRQ_COUNT:
            resp.value = shm->irq_count;
            break;
        default:
            resp.status = -ENOSYS;
            break;
        }

        if (passed_fd >= 0) {
            close(passed_fd);
        }

        st = uncp_pci_dev_stats(dev);
        resp.ctx_count = st.contexts;
        resp.handle_count = st.handles;
        resp.allocated_bytes = st.allocated_bytes;
        if (send_resp(client_fd, &resp) != 0) {
            break;
        }
    }
}

/** @brief Entry point for uncp-devd virtual PCIe device daemon. */
int main(int argc, char **argv) {
    const char *sock_path;
    uint64_t ram_bytes = UNCP_DEV_DEFAULT_MEM;
    int srv_fd;
    struct sockaddr_un addr;
    struct uncp_shm_dma_ctx shm;
    struct uncp_bus_ops bus;
    struct uncp_pci_dev *dev;
    struct sigaction sa;
    int argi;

    if (argc < 2) {
        fprintf(stderr, "Usage: %s <unix-socket-path> [--ram-mb <MB>]\n", argv[0]);
        return 2;
    }
    sock_path = argv[1];
    for (argi = 2; argi < argc; ++argi) {
        if (strcmp(argv[argi], "--ram-mb") == 0 && argi + 1 < argc) {
            char *endp = NULL;
            unsigned long mb = strtoul(argv[++argi], &endp, 10);
            if (endp == argv[argi] || *endp != '\0' || mb == 0UL
                || (uint64_t)mb > (UNCP_DEV_MAX_MEM / (1024ULL * 1024ULL))) {
                fprintf(stderr, "Invalid --ram-mb value (must be 1..%llu)\n",
                        (unsigned long long)(UNCP_DEV_MAX_MEM / (1024ULL * 1024ULL)));
                return 2;
            }
            ram_bytes = (uint64_t)mb * 1024ULL * 1024ULL;
        } else {
            fprintf(stderr, "Unknown argument: %s\n", argv[argi]);
            return 2;
        }
    }
    unlink(sock_path);

    srv_fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (srv_fd < 0) {
        perror("socket");
        return 1;
    }
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    if (strlen(sock_path) >= sizeof(addr.sun_path)) {
        close(srv_fd);
        return 1;
    }
    snprintf(addr.sun_path, sizeof(addr.sun_path), "%s", sock_path);
    if (bind(srv_fd, (const struct sockaddr *)&addr, sizeof(addr)) != 0 || listen(srv_fd, 4) != 0) {
        perror("bind/listen");
        close(srv_fd);
        return 1;
    }

    memset(&shm, 0, sizeof(shm));
    bus.opaque = &shm;
    bus.dma_read = shm_dma_read;
    bus.dma_write = shm_dma_write;
    bus.raise_irq = shm_raise_irq;

    dev = uncp_pci_dev_create(&bus, ram_bytes);
    if (dev == NULL) {
        close(srv_fd);
        return 1;
    }

    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = handle_stop_signal;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    if (sigaction(SIGTERM, &sa, NULL) != 0 || sigaction(SIGINT, &sa, NULL) != 0) {
        perror("sigaction");
        uncp_pci_dev_destroy(dev);
        close(srv_fd);
        unlink(sock_path);
        return 1;
    }

    fprintf(stdout, "READY %s\n", sock_path);
    fflush(stdout);

    while (g_stop_requested == 0) {
        int client_fd = accept(srv_fd, NULL, NULL);
        if (client_fd < 0) {
            if (errno == EINTR) {
                if (g_stop_requested != 0) {
                    break;
                }
                continue;
            }
            break;
        }
        serve_client(client_fd, dev, &shm);
        close(client_fd);
    }

    if (shm.base != NULL) {
        munmap(shm.base, shm.size);
    }
    uncp_pci_dev_destroy(dev);
    close(srv_fd);
    unlink(sock_path);
    return 0;
}
