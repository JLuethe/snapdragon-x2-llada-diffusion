#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "htp-common.h"
#include "layout.h"
#include "ipc.h"
#include <algorithm>
#include <cmath>
#include <array>
#include <chrono>
#include <vector>
#include <dlfcn.h>

using Clock = std::chrono::steady_clock;
struct Graph {
    ggml_cgraph *gf = nullptr;
    ggml_tensor *outputs[3]{};
    Reply reply{};
};

int main(int argc, char **argv) try {
    if (argc != 4)
        return 2;
    const int fd = atoi(argv[2]);
    auto start = Clock::now();
    Mapping file(argv[3]);
    require(file.size >= sizeof(Index), "short cache");
    const Index &idx = *(const Index *)file.base;
    require(idx.magic == signature && idx.count == 225 && idx.size == file.size && idx.mixed <= 1,
            "wrong cache version or size");
    uint64_t offset = align4k(sizeof idx);
    for (int i = 0; i < 225; i++) {
        const auto &e = idx.entries[i];
        require(e.name[63] == 0 && e.name == matrix_name(i) && shape(e, i) &&
                    (e.source_type == GGML_TYPE_Q4_K || e.source_type == GGML_TYPE_Q6_K) &&
                    e.type == (idx.mixed && promote(i) ? GGML_TYPE_Q8_0 : e.source_type) &&
                    e.offset == offset && e.bytes == htp_tiled_row_size((ggml_type)e.type, e.cols) * e.rows,
                "bad matrix header");
        offset = align4k(offset + e.bytes);
    }
    require(offset == idx.size, "bad cache bounds");
    require(ggml_backend_load(argv[1]), "load plugin");
    auto dev = ggml_backend_init_by_name("HTP0", nullptr);
    require(dev && !strcmp(ggml_backend_name(dev), "HTP0"), "HTP0 unavailable");
    auto scratch = ggml_backend_alloc_buffer(dev, shared_size);
    require(scratch, "scratch allocation");
    auto base = (char *)ggml_backend_buffer_get_base(scratch);
    void *rpc = dlopen("libcdsprpc.so", RTLD_NOW | RTLD_NOLOAD);
    require(rpc, "FastRPC library unavailable");
    auto get_fd = (int (*)(void *))dlsym(rpc, "rpcmem_to_fd");
    require(get_fd, "missing rpcmem_to_fd");
    int dma_fd = get_fd(base);
    require(dma_fd >= 0, "FastRPC buffer export");
    send_buffer(fd, dma_fd);
    auto wc = ggml_init({2u << 20, nullptr, true});
    ggml_tensor *w[225];
    std::vector<ggml_backend_buffer_t> buffers;
    const auto buft = ggml_backend_get_default_buffer_type(dev);
    ggml_tallocr arena{};
    size_t capacity = 0;
    for (int i = 0; i < 225; i++) {
        const auto &e = idx.entries[i];
        auto t = w[i] = ggml_new_tensor_2d(wc, (ggml_type)e.type, e.cols, e.rows);
        ggml_set_name(t, e.name);
        require(ggml_backend_buft_get_alloc_size(buft, t) == e.bytes, "incompatible tile layout");
        size_t need = e.bytes + ggml_backend_buft_get_alignment(buft);
        if (arena.offset + need > capacity) {
            require(buffers.size() < 48, "map limit");
            capacity = std::max(size_t(192) << 20, need);
            auto b = ggml_backend_alloc_buffer(dev, capacity);
            require(b, "weight allocation");
            ggml_backend_buffer_set_usage(b, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            arena = ggml_tallocr_new(b);
            buffers.push_back(b);
        }
        require(ggml_tallocr_alloc(&arena, t) == GGML_STATUS_SUCCESS, "tile allocation");
        memcpy(t->data, file.base + e.offset, e.bytes);
        ggml_hexagon_tensor_set_flags(t, HTP_TENSOR_WEIGHT | HTP_TENSOR_TILED);
    }
    madvise(file.base, file.size, MADV_DONTNEED);
    fprintf(stderr, "X2 packed=%u buffers=%zu ready_ms=%.2f\n", idx.count, buffers.size(),
            std::chrono::duration<double, std::milli>(Clock::now() - start).count());
    // The vocabulary head sees only pending positions. Do not evict the layer
    // graphs when the head width changes. Bound layer metadata with four banks.
    struct Bank {
        ggml_context *ctx = nullptr;
        std::array<Graph, 98> ops{};
        int width = 0;
        int used = -1;
    };
    std::array<Bank, 4> banks{};
    std::array<Graph, 129> heads{};
    auto head_ctx = ggml_init({4u << 20, nullptr, true});
    int builds = 0, hits = 0, calls = 0;
    for (;;) {
        Request req{};
        ssize_t n = recv(fd, &req, sizeof req, MSG_WAITALL);
        if (n == 0)
            break;
        require(n == sizeof req && req.op >= 0 && req.op < 98 && req.width > 0 && req.width <= 128,
                "bad dispatch");
        const int width = req.width;
        auto ctx = head_ctx;
        Graph *slot = &heads[width];
        if (req.op != 96) {
            auto bank =
                std::find_if(banks.begin(), banks.end(), [&](const Bank &b) { return b.width == width; });
            if (bank == banks.end()) {
                bank = std::min_element(banks.begin(), banks.end(),
                                        [](const Bank &a, const Bank &b) { return a.used < b.used; });
                bank->width = width;
                bank->ops = {};
                if (bank->ctx)
                    ggml_reset(bank->ctx);
                else
                    bank->ctx = ggml_init({4u << 20, nullptr, true});
            }
            bank->used = calls;
            ctx = bank->ctx;
            slot = &bank->ops[req.op];
        }
        Graph &g = *slot;
        if (!g.gf) {
            ++builds;
            auto alloc = ggml_tallocr_new(scratch);
            auto bind = [&](ggml_tensor *t) {
                require(ggml_tallocr_alloc(&alloc, t) == GGML_STATUS_SUCCESS, "scratch bounds");
                return t;
            };
            auto x = req.op == 97 ? bind(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 128, width, 32))
                                  : bind(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4096, width));
            require(x->data == base, "input alignment");
            g.gf = ggml_new_graph_custom(ctx, 32, false);
            auto mm = [&](int i, ggml_tensor *input) { return bind(ggml_mul_mat(ctx, w[i], input)); };
            int k = req.op / 3 * 7;
            if (req.op == 97) {
                auto key = bind(ggml_new_tensor_3d(ctx, GGML_TYPE_F16, 128, width, 32));
                auto value = bind(ggml_new_tensor_3d(ctx, GGML_TYPE_F16, 128, width, 32));
                require(key->data == base + kv_offset(width, 0) && value->data == base + kv_offset(width, 1),
                        "flash input alignment");
                g.outputs[0] =
                    bind(ggml_flash_attn_ext(ctx, x, key, value, nullptr, 1.0f / sqrtf(128.0f), 0, 0));
            } else if (req.op == 96)
                g.outputs[0] = mm(224, x);
            else if (req.op % 3 == 0) {
                for (int j = 0; j < 3; j++)
                    g.outputs[j] = mm(k + j, x);
            } else if (req.op % 3 == 1)
                g.outputs[0] = mm(k + 3, x);
            else {
                auto gate = mm(k + 4, x), up = mm(k + 5, x);
                auto activated = bind(ggml_swiglu_split(ctx, gate, up));
                g.outputs[0] = mm(k + 6, activated);
            }
            for (int j = 0; j < 3 && g.outputs[j]; j++) {
                ggml_build_forward_expand(g.gf, g.outputs[j]);
                g.reply.offsets[j] = (char *)g.outputs[j]->data - base;
            }
            for (int j = 0; j < ggml_graph_n_nodes(g.gf); j++)
                require(ggml_backend_supports_op(dev, ggml_graph_node(g.gf, j)),
                        "unsupported graph operation");
        } else
            ++hits;
        require(ggml_backend_graph_compute(dev, g.gf) == GGML_STATUS_SUCCESS, "graph execution");
        ++calls;
        require(send(fd, &g.reply, sizeof g.reply, MSG_NOSIGNAL) == sizeof g.reply, "reply");
    }
    fprintf(stderr, "X2 graph_builds=%d graph_hits=%d dispatches=%d\n", builds, hits, calls);
    for (auto &bank : banks)
        if (bank.ctx)
            ggml_free(bank.ctx);
    ggml_free(head_ctx);
    ggml_backend_buffer_free(scratch);
    for (auto b : buffers)
        ggml_backend_buffer_free(b);
    ggml_free(wc);
    ggml_backend_free(dev);
    dlclose(rpc);
    return calls ? 0 : 3;
} catch (const std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
}
