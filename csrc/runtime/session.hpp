// Copyright (c) 2026, Lu Lu

#pragma once
#include <acl/acl.h>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>
#include <array>
#include <limits>
#include <stdexcept>
#ifdef DEEPEP_BUILD_EP_GMM_FUSED
#include <memory>
#include <vector>
#endif

namespace deepep {
struct ExternalBufferDesc {
    uintptr_t address = 0;
    uint64_t bytes = 0;
    uintptr_t handle = 0;
};

// Standalone 2 MiB-granularity CANN VMM allocation suitable for registration
// via aclshmemx_init_attr_with_buffers. Must be closed AFTER Session::close().
class VmmBuffer {
public:
    explicit VmmBuffer(uint64_t bytes);
    VmmBuffer(const VmmBuffer&) = delete;
    VmmBuffer& operator=(const VmmBuffer&) = delete;
    ~VmmBuffer() = default;  // Explicit close after SHMEM finalize.
    void close();
    bool closed() const { return closed_; }
    uintptr_t address() const { return reinterpret_cast<uintptr_t>(source_); }
    uintptr_t handle() const { return reinterpret_cast<uintptr_t>(handle_); }
    uint64_t size() const { return bytes_; }
    static uint64_t granularity();

private:
    aclrtContext context_ = nullptr;
    aclrtDrvMemHandle handle_ = nullptr;
    void* source_ = nullptr;
    uint64_t bytes_ = 0;
    bool mapped_ = false;
    bool closed_ = true;
};

// The framework owns ACL initialization, device and context. Only this workspace
// and the SHMEM instance are owned here. Destruction is an explicit collective.
class Session {
public:
    Session(int rank, int size, uint64_t bytes, const std::string& endpoint, unsigned timeout, bool udma = false,
            bool megamoe = false, bool mpi = false, bool combine_only = false, bool use_1g_huge_pages = false,
            const std::vector<uint8_t>& uid_bytes = {}, bool megamoe_train = false,
            const std::vector<ExternalBufferDesc>& external_buffers = {}, uint32_t megamoe_udma_qps = 0,
            bool udma_port_weighted_qps = false);
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;
    ~Session() = default;  // Never start collectives from Python GC/interpreter exit.
    void barrier();
    void close();
    bool closed() const
    {
        return closed_;
    }
    uint64_t capacity() const
    {
        return bytes_;
    }
    bool use_1g_huge_pages() const
    {
        return use_1g_huge_pages_;
    }
    uint64_t workspace_allocation_bytes() const
    {
        return use_1g_huge_pages_ ? huge_page_bytes_ : allocation_bytes_;
    }
    static bool busy();
    uint32_t instance_id() const
    {
        return instance_id_;
    }
    // 仅借给可选 MegaMoE 扩展；内存仍由本 Session 独占并显式销毁。
    uintptr_t workspace_address() const;
    std::vector<uintptr_t> external_peer_addresses(size_t index) const;
    size_t external_buffer_count() const { return external_sym_ptrs_.size(); }
#ifdef DEEPEP_BUILD_EP_GMM_FUSED
    static std::unique_ptr<Session> create_udma(int rank, int size, uint64_t heap_bytes, uint64_t workspace_bytes,
                                                const std::string& endpoint, const std::vector<uint8_t>& uid_bytes);
    static size_t udma_unique_id_size();
    static std::vector<uint8_t> udma_unique_id();
    uintptr_t udma_workspace_address() const;
#endif

    void* workspace() const
    {
        check_context();
        return workspace_;
    }
    int rank() const
    {
        return rank_;
    }
    int world() const
    {
        return world_;
    }
    bool combine_only() const
    {
        return combine_only_;
    }
    bool sparse_qp_enabled() const
    {
        return sparse_qp_enabled_;
    }
    bool peer_table() const
    {
        return peer_table_;
    }
    uint64_t next_generation()
    {
        if (generation_ == std::numeric_limits<uint64_t>::max())
            throw std::overflow_error("Dispatch generation exhausted; recreate Session");
        return ++generation_;
    }
    using DispatchControlLayout = std::array<uint64_t, 10>;
    bool dispatch_controls_match(const DispatchControlLayout& layout) const
    {
        return dispatch_controls_valid_ && dispatch_control_layout_ == layout;
    }
    void invalidate_dispatch_controls()
    {
        dispatch_controls_valid_ = false;
    }
    void remember_dispatch_controls(const DispatchControlLayout& layout)
    {
        dispatch_control_layout_ = layout;
        dispatch_controls_valid_ = true;
    }
    bool udma() const
    {
        return udma_;
    }

private:
#ifdef DEEPEP_BUILD_EP_GMM_FUSED
    Session() = default;
#endif
    void check_context() const;
    void allocate_huge_workspace(uint64_t bytes);
    void allocate_vmm_workspace(uint64_t bytes);
    void release_huge_workspace();
    uint32_t instance_id_ = 0;
    aclrtContext context_ = nullptr;
    void* workspace_ = nullptr;
    std::vector<void*> external_sym_ptrs_;
    bool external_registered_ = false;
    void* huge_page_source_ = nullptr;
    aclrtDrvMemHandle huge_page_handle_ = nullptr;
    uint64_t huge_page_bytes_ = 0;
    bool huge_page_mapped_ = false;
    bool use_1g_huge_pages_ = false;
    uint64_t bytes_ = 0;
    uint64_t allocation_bytes_ = 0;
    bool closed_ = true;
    bool poisoned_ = false;
    int rank_ = 0;
    int world_ = 0;
    bool udma_ = false;
    bool combine_only_ = false;
    bool sparse_qp_enabled_ = false;
    bool peer_table_ = false;
    uint64_t generation_ = 0;
    bool dispatch_controls_valid_ = false;
    DispatchControlLayout dispatch_control_layout_{};
};
}  // namespace deepep
