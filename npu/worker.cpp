// The only compute backend in this process is HTP0.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <memory>
#include <algorithm>
#include <sys/socket.h>
#include <unistd.h>

int main(int argc, char **argv) {
    if (argc != 3 || !ggml_backend_load(argv[1])) return 2;
    int fd = atoi(argv[2]);
    auto dev = ggml_backend_init_by_name("HTP0", nullptr);
    if (!dev || strcmp(ggml_backend_name(dev), "HTP0")) return 3;

    auto wc = ggml_init({4u << 20, nullptr, true});
    std::vector<ggml_tensor *> weights;
    std::vector<ggml_backend_buffer_t> buffers;
    ggml_tallocr arena{};
    const auto buft = ggml_backend_get_default_buffer_type(dev);
    size_t capacity = 0, scratch_size = 0;
    ggml_backend_buffer_t scratch = nullptr;
    std::vector<float> values;
    std::unique_ptr<char[]> staging;
    size_t staged_capacity = 0, weight_bytes = 0, allocations = 0;
    int hdr[5], calls = 0;
    for (;;) {
        auto n = recv(fd, hdr, sizeof hdr, MSG_WAITALL);
        if (n == 0) break;
        if (n != sizeof hdr) return 4;
        int i = hdr[0], width = hdr[1];
        if (i < 0 || i >= 225 || i > (int)weights.size() || width < 1 || width > 512) return 5;
        int d = hdr[2], rows = hdr[3];
        auto type = (ggml_type)hdr[4];
        if ((d != 4096 && d != 12288) ||
            (rows != 4096 && rows != 12288 && rows != 126464) ||
            (type != GGML_TYPE_Q4_K && type != GGML_TYPE_Q6_K && type != GGML_TYPE_Q8_0)) return 14;
        if (i == (int)weights.size()) {
            auto w = ggml_new_tensor_2d(wc, type, d, rows);
            char name[64];
            if (recv(fd, name, sizeof name, MSG_WAITALL) != sizeof name) return 15;
            name[63] = 0;
            ggml_set_name(w, name);
            // recv overwrites the whole buffer. Do not zero-fill each matrix.
            const size_t bytes = ggml_nbytes(w);
            if (bytes > staged_capacity) {
                staging.reset(new char[bytes]);
                staged_capacity = bytes;
                ++allocations;
            }
            if (recv(fd, staging.get(), bytes, MSG_WAITALL) != (ssize_t)bytes) return 6;
            weight_bytes += bytes;
            // HTP has 64 map slots. Pack multiple projections into each allocation.
            size_t need = ggml_backend_buft_get_alloc_size(buft, w) + ggml_backend_buft_get_alignment(buft);
            if (arena.offset + need > capacity) {
                if (buffers.size() >= 48) return 17;
                capacity = std::max(size_t(192) << 20, need);
                auto buf = ggml_backend_alloc_buffer(dev, capacity);
                if (!buf) return 7;
                ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                buffers.push_back(buf);
                arena = ggml_tallocr_new(buf);
            }
            if (ggml_tallocr_alloc(&arena, w) != GGML_STATUS_SUCCESS) return 18;
            ggml_backend_tensor_set(w, staging.get(), 0, bytes);
            if (i == 224) staging.reset();
            weights.push_back(w);
        }
        if (weights[i]->ne[0] != d || weights[i]->ne[1] != rows || weights[i]->type != type) return 16;
        auto ctx = ggml_init({4u << 20, nullptr, true});
        auto x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, width);
        auto y = ggml_mul_mat(ctx, weights[i], x);
        ggml_format_name(y,"llada.mm.%d",i);
        auto gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, y);
        // The previous graph is synchronous and its result has already been copied.
        size_t bytes_needed = ggml_backend_buft_get_alloc_size(buft, x)
                            + ggml_backend_buft_get_alloc_size(buft, y)
                            + 2 * ggml_backend_buft_get_alignment(buft);
        if (bytes_needed > scratch_size) {
            if (scratch) ggml_backend_buffer_free(scratch);
            scratch_size = std::max(size_t(40) << 20, bytes_needed);
            scratch = ggml_backend_alloc_buffer(dev, scratch_size);
            if (!scratch) return 8;
        }
        auto tmp = ggml_tallocr_new(scratch);
        if (ggml_tallocr_alloc(&tmp, x) != GGML_STATUS_SUCCESS ||
            ggml_tallocr_alloc(&tmp, y) != GGML_STATUS_SUCCESS ||
            !ggml_backend_supports_op(dev,y)) return 8;
        values.resize(std::max(d,rows)*width);
        auto bytes = (ssize_t)ggml_nbytes(x);
        if (recv(fd, values.data(), bytes, MSG_WAITALL) != bytes) return 9;
        ggml_backend_tensor_set(x, values.data(), 0, bytes);
        if (ggml_backend_graph_compute(dev, gf) != GGML_STATUS_SUCCESS) return 10;
        bytes = ggml_nbytes(y);
        ggml_backend_tensor_get(y, values.data(), 0, bytes);
        for (float f : values) if (!__builtin_isfinite(f)) return 11;
        if (send(fd, values.data(), bytes, MSG_NOSIGNAL) != bytes) return 12;
        ++calls;

        ggml_free(ctx);
    }
    fprintf(stderr, "HTP0 projections=%d matrices=%zu\n", calls, weights.size());
    fprintf(stderr, "HTP0 weight_bytes=%zu staging_allocations=%zu weight_buffers=%zu\n",
            weight_bytes, allocations, buffers.size());
    if (scratch) ggml_backend_buffer_free(scratch);
    for (auto b : buffers) ggml_backend_buffer_free(b);
    ggml_free(wc);
    ggml_backend_free(dev);
    return calls ? 0 : 13;
}
