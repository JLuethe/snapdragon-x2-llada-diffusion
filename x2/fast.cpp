#include "diffuse-common.h"
#include "ipc.h"
#include "policy.h"
#include <chrono>
#include <sstream>
#include <iostream>
#include <array>
#ifdef __aarch64__
#include <arm_neon.h>
#endif

namespace fast {
using Tensor = ggml_tensor;
constexpr int hidden = 4096, dim = 128, heads = 32, vocab = 126464;
using Clock = std::chrono::steady_clock;
struct Device {
    int fd;
    char *base;
    explicit Device(int sock) : fd(sock), base(sock < 0 ? nullptr : receive_buffer(sock)) {}
    ~Device() {
        if (base)
            munmap(base, shared_size);
    }
};
struct Op {
    Device *device;
    int id;
};
static void dispatch(Tensor *out, int thread, int, void *arg) {
    if (thread)
        return;
    auto &op = *(Op *)arg;
    auto &dev = *op.device;
    Request req{op.id, int(out->ne[1])};
    require(out->src[0]->data == dev.base, "unbound input");
    require(send(dev.fd, &req, sizeof req, MSG_NOSIGNAL) == sizeof req, "device dispatch");
    Reply reply{};
    require(recv(dev.fd, &reply, sizeof reply, MSG_WAITALL) == sizeof reply, "worker disconnected");
    for (int j = 0; j < out->ne[2]; j++)
        require(dev.base + reply.offsets[j] == (char *)out->data + j * out->nb[2],
                "activation offset mismatch");
}
// Every producer writes directly into FastRPC memory. The graph is a single chain:
// all consumers of one reply finish before the next producer can reuse that arena.
struct Pass {
    Device &dev;
    ggml_context *ctx;
    std::array<Op, 97> ops;
    Tensor *project(Tensor *x, int id) {
        require(x->data == dev.base && ggml_is_matrix(x) && ggml_is_contiguous(x), "shared shape");
        ops[id] = {&dev, id};
        int count = id < 96 && id % 3 == 0 ? 3 : 1;
        ggml_set_no_alloc(ctx, true);
        auto y = ggml_custom_4d(ctx, GGML_TYPE_F32, id == 96 ? vocab : hidden, x->ne[1], count, 1, &x, 1,
                                dispatch, 1, &ops[id]);
        ggml_set_no_alloc(ctx, false);
        // FFN keeps gate, up and SwiGLU results (each 3x hidden) before its output.
        // The v81 allocator also reserves space for a tiled FP16 leaf on short batches.
        size_t width = x->ne[1];
        size_t offset = hidden * sizeof(float) * ((width > 1 && width < 16) ? 16 : width);
        if (id % 3 == 2)
            offset += 9 * ggml_nbytes(x);
        require(offset + ggml_nbytes(y) <= shared_size, "activation bounds");
        y->data = dev.base + offset;
        return y;
    }
    Tensor *norm(Tensor *x, Tensor *scale, float eps) {
        auto normalized = ggml_rms_norm(ctx, x, eps);
        if (dev.base)
            ggml_set_no_alloc(ctx, true);
        auto y = ggml_mul(ctx, normalized, scale);
        if (dev.base) {
            ggml_set_no_alloc(ctx, false);
            y->data = dev.base;
        }
        return y;
    }
};

struct KV {
    std::vector<float> keys, values;
    const Ids *positions = nullptr;
    explicit KV(int capacity) : keys(capacity * hidden), values(capacity * hidden) {}
};
// Store keys after absolute-position RoPE. Write values directly in the
// transposed attention layout with a fixed stride, even as a block grows.
template <bool keys> static void scatter(Tensor *out, int ith, int nth, void *ptr) {
    const auto &pos = *(Ids *)ptr;
    auto src = (float *)out->src[0]->data;
    auto dst = (float *)out->data;
    for (int i = ith; i < (int)pos.size(); i += nth) {
        int p = pos[i];
        if (keys)
            std::copy_n(src + i * hidden, hidden, dst + p * hidden);
        else {
            const size_t stride = out->nb[1] / sizeof(float);
            for (int j = 0; j < hidden; j += 4) {
#ifdef __aarch64__
                auto values = vld1q_f32(src + i * hidden + j);
                for (int lane = 0; lane < 4; lane++)
                    dst[(j + lane) * stride + p] = values[lane];
#else
                for (int lane = 0; lane < 4; lane++)
                    dst[(j + lane) * stride + p] = src[i * hidden + j + lane];
#endif
            }
        }
    }
}
static Tensor *cached(ggml_context *ctx, Tensor *x, KV &kv, int length, bool keys) {
    ggml_set_no_alloc(ctx, true);
    auto y = ggml_custom_4d(ctx, GGML_TYPE_F32, keys ? dim : length, keys ? length : dim, heads, 1, &x, 1,
                            keys ? scatter<true> : scatter<false>, 4, (void *)kv.positions);
    ggml_set_no_alloc(ctx, false);
    y->data = keys ? kv.keys.data() : kv.values.data();
    if (keys) {
        y->nb[1] = hidden * sizeof(float);
        y->nb[2] = dim * sizeof(float);
    } else {
        y->nb[1] = (kv.values.size() / hidden) * sizeof(float);
        y->nb[2] = dim * y->nb[1];
    }
    y->nb[3] = kv.keys.size() * sizeof(float);
    return y;
}
static Tensor *indices(ggml_context *ctx, const Ids &ids) {
    auto t = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, ids.size());
    std::copy(ids.begin(), ids.end(), (int *)t->data);
    return t;
}
static std::vector<Choice> forward(diffuse_model *model, Device &dev, const Ids &seq, const Plan &p,
                                   std::vector<KV> &cache, int threads, ggml_context *ctx) {
    int n = p.active.size(), len = seq.size();
    ggml_reset(ctx);
    Pass pass{dev, ctx, {}};
    auto gf = ggml_new_graph_custom(ctx, 4096, false);
    Ids tokens;
    for (int i : p.active)
        tokens.push_back(seq[i]);
    auto x = ggml_get_rows(ctx, model->tok_embd, indices(ctx, tokens));
    auto positions = indices(ctx, p.active);
    const auto &hp = model->hparams;
    for (int layer = 0; layer < 32; layer++) {
        const auto &l = model->layers[layer];
        auto res = x;
        auto input = pass.norm(x, l.attn_norm, hp.rms_norm_eps);
        Tensor *q, *k, *v;
        if (dev.base) {
            auto all = pass.project(input, layer * 3);
            auto view = [&](int i) { return ggml_view_2d(ctx, all, hidden, n, all->nb[1], i * all->nb[2]); };
            q = view(0);
            k = view(1);
            v = view(2);
        } else {
            q = ggml_mul_mat(ctx, l.wq, input);
            k = ggml_mul_mat(ctx, l.wk, input);
            v = ggml_mul_mat(ctx, l.wv, input);
        }
        auto rope = [&](Tensor *t) {
            return ggml_rope_ext(ctx, ggml_reshape_3d(ctx, t, dim, heads, n), positions, nullptr, dim,
                                 GGML_ROPE_TYPE_NEOX, 0, hp.rope_theta, 1, 0, 1, 0, 0);
        };
        q = ggml_permute(ctx, rope(q), 0, 2, 1, 3);
        auto &kv = cache[layer];
        kv.positions = &p.active;
        k = cached(ctx, rope(k), kv, len, true);
        v = cached(ctx, v, kv, len, false);
        auto scores =
            ggml_soft_max(ctx, ggml_scale(ctx, ggml_mul_mat(ctx, k, q), 1.f / std::sqrt(float(dim))));
        auto permuted = ggml_permute(ctx, ggml_mul_mat(ctx, v, scores), 0, 2, 1, 3);
        if (dev.base)
            ggml_set_no_alloc(ctx, true);
        auto mix = ggml_cont(ctx, permuted);
        if (dev.base) {
            ggml_set_no_alloc(ctx, false);
            mix->data = dev.base;
        }
        auto attn = ggml_reshape_2d(ctx, mix, hidden, n);
        auto wo = dev.base ? pass.project(attn, layer * 3 + 1) : ggml_mul_mat(ctx, l.wo, attn);
        res = ggml_add(ctx, wo, res);
        input = pass.norm(res, l.ffn_norm, hp.rms_norm_eps);
        Tensor *ff;
        if (dev.base)
            ff = pass.project(input, layer * 3 + 2);
        else {
            auto gate = ggml_silu(ctx, ggml_mul_mat(ctx, l.ffn_gate, input));
            ff = ggml_mul_mat(ctx, l.ffn_down, ggml_mul(ctx, gate, ggml_mul_mat(ctx, l.ffn_up, input)));
        }
        x = ggml_add(ctx, ff, res);
    }
    if (p.head.size() != p.active.size())
        x = ggml_get_rows(ctx, x, indices(ctx, p.head));
    x = pass.norm(x, model->output_norm, hp.rms_norm_eps);
    auto logits = dev.base ? pass.project(x, 96) : ggml_mul_mat(ctx, model->output, x);
    ggml_build_forward_expand(gf, logits);
    require(ggml_graph_compute_with_ctx(ctx, gf, threads) == GGML_STATUS_SUCCESS, "forward");
    std::vector<Choice> choices(p.pending.size());
    int valid = 1;
#pragma omp parallel for num_threads(threads) reduction(& : valid)
    for (size_t i = 0; i < p.pending.size(); i++) {
        try {
            choices[i] = score((float *)logits->data + i * vocab, vocab, p.pending[i]);
        } catch (const std::runtime_error &) {
            valid = 0;
        }
    }
    require(valid, "non-finite scores");

    return choices;
}
static void generate(diffuse_model *model, Device &dev, int threads, const Ids &prompt, int slots, int steps,
                     int block, double entropy, double confidence, int refresh) {
    const int prefix = prompt.size(), cap = prefix + slots;
    // Lazily backed address space. Only the current graph and one turn's K/V survive a step.
    size_t mem = (32ull << 20) + size_t(cap) * (16ull << 20);
    std::unique_ptr<ggml_context, decltype(&ggml_free)> arena(ggml_init({mem, nullptr, false}), ggml_free);
    require(arena.get(), "graph allocation");
    std::vector<KV> cache;
    for (int i = 0; i < 32; i++)
        cache.emplace_back(cap);
    auto start = Clock::now();
    auto seq = decode(
        prompt, slots, block, steps, refresh, entropy, confidence,
        [&](const Ids &seq, const Plan &p) {
            return forward(model, dev, seq, p, cache, threads, arena.get());
        },
        [&](size_t length, const Plan &p, int accepted) {
            auto now = Clock::now();
            auto ms = std::chrono::duration<double, std::milli>(now - start).count();
            fprintf(stderr, "fast fwd=%.3fms active=%zu/%zu scored=%zu accepted=%d\n", ms, p.active.size(),
                    length, p.pending.size(), accepted);
            std::cout << ms << ":" << length << ":" << p.active.size() << ":" << p.pending.size() << ":"
                      << accepted << " ";
            start = now;
        });
    std::cout << "|";
    for (size_t i = prefix; i < seq.size(); i++)
        std::cout << " " << seq[i];
    std::cout << std::endl;
}
} // namespace fast
int main(int argc, char **argv) try {
    using namespace fast;
    if (argc != 3)
        return 2;
    const int threads = atoi(argv[2]);
    if (threads < 1 || threads > 4)
        return 2;
    auto model = diffuse_model_load(argv[1], threads);
    require(model && model->hparams.n_layer == 32 && model->hparams.n_vocab == vocab &&
                model->hparams.n_embd == hidden && model->hparams.n_head == heads &&
                model->hparams.n_head_kv == heads && model->hparams.mask_token_id == mask,
            "wrong model");
    auto fd = getenv("LLADA_FD");
    Device dev(fd ? atoi(fd) : -1);
    std::string line;
    while (std::getline(std::cin, line)) {
        int slots, steps, block, refresh, id;
        double entropy, confidence;
        std::istringstream in(line);
        if (!(in >> slots >> steps >> entropy >> block >> confidence >> refresh) || block < 1 ||
            block > 128 || slots < 1 || slots >= 128 || steps < 1 || steps > block || entropy < 0 ||
            entropy > 5 || confidence < 0 || confidence > 1 || refresh < 0)
            return 4;
        Ids prompt;
        while (in >> id) {
            if (id < 0 || id >= vocab || id == mask)
                return 5;
            prompt.push_back(id);
        }
        if (!in.eof() || prompt.empty() || prompt.size() + slots > 128)
            return 6;
        generate(model, dev, threads, prompt, slots, steps, block, entropy, confidence, refresh);
    }
    diffuse_model_free(model);
} catch (const std::exception &e) {
    std::cerr << e.what() << std::endl;
    return 1;
}
