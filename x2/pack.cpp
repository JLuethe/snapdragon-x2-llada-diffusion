#include "layout.h"
#include "gguf.h"
#include "htp-repack.h"
#include <memory>
#include <vector>
#include <cstdio>

int main(int argc, char **argv) try {
    if (argc != 4)
        return 2;
    Mapping src(argv[1]);
    ggml_context *ctx = nullptr;
    auto meta = gguf_init_from_file(argv[1], {true, &ctx});
    if (!meta || !ctx || src.size != 5465720256ULL)
        return 3;
    Index idx{};
    idx.size = align4k(sizeof idx);
    idx.count = matrices;
    idx.mixed = std::string(argv[3]) == "mixed";
    const char *inputs[matrices];
    for (int i = 0; i < matrices; i++) {
        Entry &e = idx.entries[i];
        auto name = matrix_name(i);
        auto t = ggml_get_tensor(ctx, name.c_str());
        auto id = gguf_find_tensor(meta, name.c_str());
        if (!t || id < 0 || !ggml_is_matrix(t))
            return 4;
        strcpy(e.name, name.c_str());
        e.cols = t->ne[0];
        e.rows = t->ne[1];
        e.source_type = t->type;
        e.type = idx.mixed && promote(i) ? GGML_TYPE_Q8_0 : t->type;
        if (!shape(e, i) || !htp_is_tiled_weight_tensor(t))
            return 5;
        size_t start = gguf_get_data_offset(meta) + gguf_get_tensor_offset(meta, id);
        if (start > src.size || ggml_nbytes(t) > src.size - start)
            return 6;
        inputs[i] = src.base + start;
        e.offset = idx.size;
        e.bytes = htp_tiled_row_size((ggml_type)e.type, e.cols) * e.rows;
        idx.size = align4k(idx.size + e.bytes);
    }
    Mapping dst(argv[2], idx.size);
    auto work = ggml_init({2u << 20, nullptr, true});
    for (int i = 0; i < matrices; ++i) {
        const auto &e = idx.entries[i];
        auto t = ggml_new_tensor_2d(work, (ggml_type)e.type, e.cols, e.rows);
        const void *input = inputs[i];
        const size_t raw = ggml_nbytes(t);
        std::unique_ptr<char[]> quant;
        if (e.type != e.source_type) {
            quant.reset(new char[raw]);
            auto traits = ggml_get_type_traits((ggml_type)e.source_type);
            std::vector<float> row(e.cols);
            for (int j = 0; j < e.rows; j++) {
                traits->to_float(inputs[i] + j * ggml_row_size((ggml_type)e.source_type, e.cols), row.data(),
                                 e.cols);
                ggml_quantize_chunk(GGML_TYPE_Q8_0, row.data(), quant.get() + j * t->nb[1], 0, 1, e.cols,
                                    nullptr);
            }
            input = quant.get();
        }
        t->data = dst.base + e.offset;
        htp_repack_tensor_tiled(t, input, raw);
        if (i % 56 == 0)
            fprintf(stderr, "packed %d/225\n", i + 1);
    }
    idx.magic = signature;
    memcpy(dst.base, &idx, sizeof idx);
    ggml_free(work);
    gguf_free(meta);
    ggml_free(ctx);
    printf("packed 225 matrices, mixed=%u bytes=%lu\n", idx.mixed, idx.size);
    return 0;
} catch (const std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
}
