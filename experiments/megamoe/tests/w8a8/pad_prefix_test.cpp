// Copyright (c) 2026 Huawei Technologies Co., Ltd.
#include <array>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <vector>

#include "kernels/mega_moe/common/mega_moe_w8a8_pad_prefix.hpp"

namespace {
using namespace MegaMoeTrainW8A8;

void CheckPrefix(const std::vector<uint32_t>& rows)
{
    constexpr uint32_t canary = 0xdeadbeefU;
    constexpr size_t cacheLineWords = 64 / sizeof(uint32_t);
    constexpr size_t prefixWords = kPadPrefixBytes / sizeof(uint32_t);
    constexpr size_t pipeline = prefixWords + cacheLineWords;
    std::array<uint32_t, pipeline + cacheLineWords> scratch;
    scratch.fill(canary);
    auto* const prefix = scratch.data() + pipeline - prefixWords;
    std::vector<uint32_t> raw(rows.size() + 1);
    std::partial_sum(rows.begin(), rows.end(), raw.begin() + 1);

    // Reuse the same storage for a second invocation with changed row counts.
    for (size_t invocation = 0; invocation < 2; ++invocation) {
        uint32_t reads = 0, writes = 0;
        WritePadPrefix(static_cast<uint32_t>(rows.size()),
            [&](uint32_t i) {
                assert(i == reads++);
                return raw.at(i);
            },
            [&](uint32_t i, uint32_t begin) {
                assert(i == writes++);
                prefix[i] = begin;
            });
        assert(reads == raw.size() && writes == raw.size());

        // Tail-to-head and arbitrary lookups follow physical slots, regardless of visit order.
        for (size_t e = rows.size() + 1; e-- > 0;) {
            uint32_t expected = 0;
            for (size_t i = 0; i < e; ++i) expected += (raw[i + 1] - raw[i] + 63U) / 64U * 64U;
            assert(prefix[e] == expected);
        }
        for (size_t i = 0; i < scratch.size(); ++i) {
            if (i < cacheLineWords || i >= cacheLineWords + raw.size()) assert(scratch[i] == canary);
        }
        for (size_t i = 1; i < raw.size(); ++i) raw[i] += i;
    }
}
}  // namespace

int main(int argc, char**)
{
    static_assert(kPadPrefixBytes == 512);
    for (uint32_t slots : {31U, 32U, 33U, 63U, 64U}) {
        assert(PadPrefixBytes(false, slots) == 0);
        assert(PadPrefixBytes(true, slots) == (slots > 32 ? 512 : 0));
        std::vector<uint32_t> rows(slots);
        CheckPrefix(rows);
        for (uint32_t i = 0; i < slots; ++i) {
            constexpr std::array<uint32_t, 9> pattern{0, 1, 63, 64, 65, 0, 0, 513, 127};
            rows[i] = pattern[i % pattern.size()];
        }
        CheckPrefix(rows);
        for (uint32_t e = slots / 2; e < slots; ++e) rows[e] = 0;
        CheckPrefix(rows);
    }
    size_t datasets = 0;
    if (argc > 1) {
        uint32_t slots = 0;
        while (std::cin >> slots) {
            assert(slots > 0 && slots <= 64);
            std::vector<uint32_t> rows(slots);
            for (auto& count : rows) {
                std::cin >> count;
                assert(std::cin);
            }
            CheckPrefix(rows);
            ++datasets;
        }
        assert(std::cin.eof() && datasets > 0);
    }
    std::cout << "PadPrefix tests passed (" << datasets << " frozen rank datasets)\n";
}
