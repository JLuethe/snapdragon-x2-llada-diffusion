#pragma once
#include "ipc.h"
#include <cmath>

// The socket carries only command and offsets. The actual data is in FastRPC memory.
static void dispatch(ggml_tensor *out, int thread, int, void *arg) {
    if (thread)
        return;
    static int fd = atoi(getenv("LLADA_FD"));
    static char *shared = receive_buffer(fd);
    auto x = out->src[0];
    if ((uintptr_t)arg == 97) {
        // Q and rotary K are in [128,32,width]. The HTP kernel expects [128,width,32].
        int w = x->ne[2];
        require(w >= 1 && w <= 128, "attention width");
        for (int j = 0; j < 3; ++j) {
            auto t = out->src[j];
            require(ggml_is_contiguous(t) && t->type == GGML_TYPE_F32 && t->ne[0] == 128 && t->ne[1] == 32 &&
                        t->ne[2] == w,
                    "attention input");
            for (int head = 0; head < 32; ++head)
                for (int token = 0; token < w; ++token) {
                    auto src = (float *)t->data + 128 * (token * 32 + head);
                    auto dest = 128 * (head * w + token);
                    if (!j)
                        memcpy((float *)shared + dest, src, 128 * sizeof(float));
                    else
                        ggml_fp32_to_fp16_row(src, (ggml_fp16_t *)(shared + kv_offset(w, j - 1)) + dest, 128);
                }
        }
    } else {
        require(ggml_is_contiguous(x) && x->type == GGML_TYPE_F32 && x->ne[0] == 4096 && x->ne[1] <= 128 &&
                    ggml_is_matrix(x),
                "bad activation");
        memcpy(shared, x->data, ggml_nbytes(x));
    }
    Request req{int((uintptr_t)arg), int(x->ne[(uintptr_t)arg == 97 ? 2 : 1])};
    require(send(fd, &req, sizeof req, MSG_NOSIGNAL) == sizeof req, "dispatch");
    Reply reply{};
    require(recv(fd, &reply, sizeof reply, MSG_WAITALL) == sizeof reply, "device failed");
    size_t bytes = out->nb[2];
    for (int j = 0; j < out->ne[2]; ++j) {
        size_t pos = reply.offsets[j];
        require(pos && pos + bytes <= shared_size, "device output bounds");
        memcpy((char *)out->data + j * bytes, shared + pos, bytes);
    }
}
static ggml_tensor *block(ggml_context *ctx, ggml_tensor *x, int op, int count = 1) {
    return ggml_custom_4d(ctx, GGML_TYPE_F32, op == 96 ? 126464 : 4096, x->ne[1], count, 1, &x, 1, dispatch,
                          1, (void *)(uintptr_t)op);
}
