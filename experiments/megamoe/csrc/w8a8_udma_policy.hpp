#pragma once

#include <cstdlib>
#include <string_view>

#include <c10/util/Exception.h>

#include "kernels/mega_moe/common/mega_moe_transport.hpp"

namespace deepep::megamoe {

inline uint32_t W8A8TrainingTransport(uint32_t stages, uint32_t hidden)
{
    stages &= ~MegaMoeTransport::kW8A8SmallHiddenTuning;
#ifdef DEEPEP_MEGAMOE_UDMA
    const char* env = std::getenv("DEEPEP_MEGAMOE_W8A8_SMALL_H_UDMA");
    const std::string_view mode = env ? env : "auto";
    TORCH_CHECK(mode == "auto" || mode == "0" || mode == "1",
                "DEEPEP_MEGAMOE_W8A8_SMALL_H_UDMA must be auto, 0 or 1");
    if (mode == "1" || (mode == "auto" && hidden <= 4096)) {
        stages |= MegaMoeTransport::kW8A8SmallHiddenTuning;
    }
#endif
    return stages;
}

}  // namespace deepep::megamoe
