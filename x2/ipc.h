#pragma once
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/socket.h>
#include <sys/mman.h>
#include <unistd.h>

constexpr size_t shared_size = 72u << 20;
struct Request {
    int op, width;
};
struct Reply {
    uint32_t offsets[3];
};

inline void require(bool ok, const char *msg) {
    if (!ok) {
        fprintf(stderr, "X2: %s\n", msg);
        std::exit(1);
    }
}
inline void send_buffer(int sock, int fd) {
    char data = 'X';
    iovec io{&data, 1};
    alignas(cmsghdr) char ancillary[CMSG_SPACE(sizeof(int))] = {};
    msghdr msg{};
    msg.msg_iov = &io;
    msg.msg_iovlen = 1;
    msg.msg_control = ancillary;
    msg.msg_controllen = sizeof ancillary;
    auto c = CMSG_FIRSTHDR(&msg);
    c->cmsg_level = SOL_SOCKET;
    c->cmsg_type = SCM_RIGHTS;
    c->cmsg_len = CMSG_LEN(sizeof(int));
    memcpy(CMSG_DATA(c), &fd, sizeof fd);
    require(sendmsg(sock, &msg, MSG_NOSIGNAL) == 1, "share activation buffer");
}
inline char *receive_buffer(int sock) {
    char data;
    iovec io{&data, 1};
    alignas(cmsghdr) char ancillary[CMSG_SPACE(sizeof(int))] = {};
    msghdr msg{};
    msg.msg_iov = &io;
    msg.msg_iovlen = 1;
    msg.msg_control = ancillary;
    msg.msg_controllen = sizeof ancillary;
    require(recvmsg(sock, &msg, MSG_CMSG_CLOEXEC) == 1 && data == 'X', "worker failed to share buffer");
    auto c = CMSG_FIRSTHDR(&msg);
    require(c && c->cmsg_level == SOL_SOCKET && c->cmsg_type == SCM_RIGHTS &&
                c->cmsg_len == CMSG_LEN(sizeof(int)),
            "invalid shared fd");
    int fd;
    memcpy(&fd, CMSG_DATA(c), sizeof fd);
    void *p = mmap(nullptr, shared_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    require(p != MAP_FAILED, "activation mmap");
    return (char *)p;
}
// The pinned HTP allocator reserves full tiles for FP16 leaf tensors.
inline size_t kv_offset(int width, int index) {
    int padded = width > 1 ? (width + 31) / 32 * 32 : 1;
    return 4096ull * (width * sizeof(float) + index * padded * sizeof(uint16_t));
}
