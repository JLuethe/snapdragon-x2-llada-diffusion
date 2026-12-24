#pragma once
#include <cstdint>
#include <string>
#include <stdexcept>
#include <cstring>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>

// Local little-endian cache for the pinned LLaDA GGUF and v81 repacker.
constexpr uint64_t signature = 0x31385448414c4c02ULL;
constexpr int matrices = 225;
struct Entry {
    char name[64];
    int32_t cols, rows, type, source_type;
    uint64_t offset, bytes;
};
static_assert(sizeof(Entry) == 96);
struct Index {
    uint64_t magic, size;
    uint32_t mixed, count;
    Entry entries[matrices];
};
inline uint64_t align4k(uint64_t x) { return (x + 4095) & ~uint64_t(4095); }
inline std::string matrix_name(int i) {
    static const char *roles[] = {"attn_q",   "attn_k", "attn_v",  "attn_output",
                                  "ffn_gate", "ffn_up", "ffn_down"};
    if (i == 224)
        return "output.weight";
    return "blk." + std::to_string(i / 7) + "." + roles[i % 7] + ".weight";
}
inline bool promote(int i) { return i < 224 && (i / 7 == 0 || i / 7 == 31) && i % 7 < 2; }
inline bool shape(const Entry &e, int i) {
    return e.cols == (i % 7 == 6 ? 12288 : 4096) &&
           e.rows == (i == 224 ? 126464 : (i % 7 == 4 || i % 7 == 5 ? 12288 : 4096));
}
struct Mapping {
    size_t size;
    int fd;
    char *base;
    explicit Mapping(const char *path, size_t bytes = 0) {
        fd = open(path, bytes ? O_RDWR | O_CREAT | O_EXCL : O_RDONLY, 0600);
        struct stat st{};
        if (fd < 0 || (bytes && ftruncate(fd, bytes)) || fstat(fd, &st) || st.st_size <= 0)
            throw std::runtime_error(std::string("Cannot open or size ") + path);
        size = st.st_size;
        base = (char *)mmap(nullptr, size, bytes ? PROT_READ | PROT_WRITE : PROT_READ, MAP_SHARED, fd, 0);
        if (base == MAP_FAILED)
            throw std::runtime_error("mmap failed");
    }
    Mapping(const Mapping &) = delete;
    ~Mapping() {
        munmap(base, size);
        close(fd);
    }
};
