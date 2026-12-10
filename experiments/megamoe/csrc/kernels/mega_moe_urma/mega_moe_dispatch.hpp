#pragma once

#include <cstdint>
#include "kernel_operator.h"
#include "shmem.h"

namespace MegaMoeUrma {

// Forward GET and deferred Combine PUT share a QP and use the scalar WQE writer.
template <class SourceRow>
__aicore__ inline void GetForwardRows(__gm__ uint8_t* destination, __gm__ uint8_t* symmetricSource, uint32_t rows,
                                     uint32_t rowBytes, int peer, uint32_t qp, SourceRow sourceRow)
{
    for (uint32_t row = 0; row < rows; ++row) {
        aclshmemx_udma_qp_get_nbi<uint8_t, PIPE_S>(
            destination + uint64_t(row) * rowBytes, symmetricSource + uint64_t(sourceRow(row)) * rowBytes,
            nullptr, rowBytes, peer, qp);
    }
    if (rows != 0U) aclshmemx_udma_qp_quiet(peer, qp);
}

// Pull one peer's rows into the caller's contiguous expert-row slice. sourceRow(i)
// returns a token index in that peer's symmetric payload. The caller owns the
// (peer, qp) queue and supplies 64 * RowsPerBatch bytes of WQE scratch and a
// free event ID. RowsPerBatch must be smaller than the configured SQ depth.
// When paired data and scale reads use the same peer/QP, the scale pass drains both.
template <uint32_t RowsPerBatch, bool WaitForCompletion = true, class SourceRow>
__aicore__ inline void GetIndexedRows(__gm__ uint8_t* destination, __gm__ uint8_t* symmetricSource, uint32_t rows,
                                      uint32_t rowBytes, int peer, uint32_t qp, __ubuf__ uint8_t* scratch,
                                      uint32_t eventId, SourceRow sourceRow)
{
    static_assert(RowsPerBatch > 0);
    uint32_t first = 0;
    while (first < rows) {
        const uint32_t count = rows - first < RowsPerBatch ? rows - first : RowsPerBatch;
        aclshmemx_submit_state_t state{};
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t row = first + i;
            auto* dst = destination + uint64_t(row) * rowBytes;
            auto* src = symmetricSource + uint64_t(sourceRow(row)) * rowBytes;
            if (i + 1 == count) {
                aclshmemx_udma_qp_get_nbi<uint8_t>(dst, src, scratch, rowBytes, peer, qp, eventId,
                                                   aclshmemx_submit_t(state));
            } else {
                aclshmemx_udma_qp_get_nbi<uint8_t>(dst, src, scratch, rowBytes, peer, qp, eventId,
                                                   aclshmemx_defer_t(state));
            }
        }
        first += count;
    }
    // Local GET completion. The stage publishes its existing ready flag after
    // completing any local conversion (MXFP8 data and scale for W8A8 dHp).
    if constexpr (WaitForCompletion) {
        if (rows != 0) aclshmemx_udma_qp_quiet(peer, qp);
    }
}

}  // namespace MegaMoeUrma
