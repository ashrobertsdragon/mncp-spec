CC := gcc
CFLAGS := -std=c11 -O2 -Wall -Wextra -Werror -I../../include -I../../include/uapi -I../../device -I../../runtime

all: minimal_identify

minimal_identify: minimal_identify.c
	$(CC) $(CFLAGS) minimal_identify.c \
		../../runtime/libuncp.c \
		../../runtime/uncp_transport_ipc.c \
		../../runtime/uncp_transport_drm.c \
		-o minimal_identify -lm -pthread

clean:
	rm -f minimal_identify

.PHONY: all clean
