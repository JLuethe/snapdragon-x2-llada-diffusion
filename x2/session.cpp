// One model per process, fresh diffusion state for each independent turn.
#include "diffuse.h"
#include <chrono>
#include <iostream>
#include <sstream>
#include <cstdlib>
using Clock = std::chrono::steady_clock;
int main(int argc, char **argv) {
    if (argc != 3)
        return 2;
    int threads = std::atoi(argv[2]);
    if (threads < 1 || threads > 4)
        return 2;
    auto *model = diffuse_model_load(argv[1], threads);
    if (!model)
        return 3;
    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream in(line);
        int slots, steps, id;
        float entropy;
        if (!(in >> slots >> steps >> entropy) || slots > 256 || steps < 1 || steps > slots)
            return 4;
        std::vector<int32_t> ids;
        while (in >> id) {
            if (id < 0 || id >= 126464 || id == 126336)
                return 5;
            ids.push_back(id);
        }
        if (!in.eof() || ids.empty() || ids.size() + slots > 512)
            return 6;
        auto *ctx = diffuse_context_new(model, ids.size() + slots, threads);
        diffuse_sampler_params p;
        p.use_cache = false;
        p.schedule = diffuse_schedule::LINEAR;
        p.n_steps = steps;
        if (entropy > 0) {
            p.remasking = diffuse_remasking::ENTROPY_EXIT;
            p.entropy_threshold = entropy;
        }
        std::vector<double> times;
        auto start = Clock::now();
        auto result = diffuse_generate(ctx, ids, slots, p, [&](int, int, const auto &) {
            auto now = Clock::now();
            times.push_back(std::chrono::duration<double, std::milli>(now - start).count());
            start = now;
        });
        diffuse_context_free(ctx);
        for (auto ms : times)
            std::cout << ms << " ";
        std::cout << "|";
        for (auto token : result)
            std::cout << " " << token;
        std::cout << std::endl;
    }
    diffuse_model_free(model);
}
