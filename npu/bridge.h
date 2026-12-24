// CPU graph callback. Keep the two GGML versions in separate processes.
#include <cstdlib>
#include <unistd.h>
#include <cerrno>
#include <vector>

static void transfer(int fd, void *data, size_t size, bool sending) {
    auto *p = static_cast<char *>(data);
    while (size) {
        ssize_t n = sending ? write(fd, p, size) : read(fd, p, size);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) {
            fprintf(stderr, "HTP worker disconnected\n");
            std::exit(2);
        }
        size -= n;
        p += n;
    }
}

static void project(ggml_tensor *out, int ith, int, void *) {
    if (ith) return;
    auto *w = out->src[0], *x = out->src[1];
    GGML_ASSERT(ggml_is_contiguous(x) && x->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(w) && w->ne[0] == x->ne[0]);
    const int fd = atoi(getenv("LLADA_FD"));
    static std::vector<ggml_tensor *> loaded;
    int index = 0;
    while (index < (int)loaded.size() && loaded[index] != w) ++index;
    int header[] = {index, int(x->ne[1]), int(w->ne[0]), int(w->ne[1]), int(w->type)};
    transfer(fd, header, sizeof header, true);
    if (index == (int)loaded.size()) {
        char name[64] = {};
        snprintf(name, sizeof name, "%s", ggml_get_name(w));
        transfer(fd, name, sizeof name, true);
        transfer(fd, w->data, ggml_nbytes(w), true);
        loaded.push_back(w);
    }
    transfer(fd, x->data, ggml_nbytes(x), true);
    transfer(fd, out->data, ggml_nbytes(out), false);
}

static ggml_tensor *dense(ggml_context *ctx, ggml_tensor *w, ggml_tensor *x, int layer) {
    const char *layers = getenv("LLADA_NPU");
    if (!layers || layer >= atoi(layers)) return ggml_mul_mat(ctx, w, x);
    ggml_tensor *inputs[] = {w, x};
    return ggml_custom_4d(ctx, GGML_TYPE_F32, w->ne[1], x->ne[1], 1, 1, inputs, 2,
                          project, 1, nullptr);
}
