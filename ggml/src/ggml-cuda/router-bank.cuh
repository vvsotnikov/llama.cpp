#pragma once

// Included by ggml-cuda.cu in CUDA graph builds.
#include "ggml-router.h"
#include "ggml-cuda-router.h"
#include "../ggml-router-bindings.hpp"

#include <map>
#include <set>
#include <string>
#include <vector>

struct ggml_router_bank {
    ggml_backend_t backend = nullptr;
    ggml_cuda_router_plan * plan = nullptr;
    cudaGraphExec_t executable = nullptr;
    struct controls {
        uint32_t budget, retained, extra;
        float values[8];
    };
    int offered = 0;
    int first_width = 1;
    ggml_cgraph * wide = nullptr;
    ggml_cuda_router_qsa qsa{};
    controls * host = nullptr;

    ~ggml_router_bank() {
        if (plan) ggml_cuda_router_plan_destroy(plan);
        if (host) cudaFreeHost(host);
    }
};

namespace {
struct router_capture {
    cudaGraph_t graph = nullptr;
    ~router_capture() { if (graph) cudaGraphDestroy(graph); }
};
using namespace ggml_router;

static bool capture_widths(ggml_backend_t backend, ggml_cgraph * const * suffix, ggml_cgraph * wide,
        const router_bindings & inputs, int begin, int end, int32_t * pool_rows, router_capture * tail, cudaGraph_t * graphs) {
    for (int i = begin; i < end; ++i) {
        if (!suffix[i]) return false;
        auto narrow = router_inputs(backend, suffix[i]);
        auto * nr = router_input(narrow, "qsa_new_pool_rep");
        if (!nr || nr->ne[0] < 1 || nr->ne[0] > (i+1)/4+1 || (pool_rows[i] && nr->ne[0] != pool_rows[i])) return false;
        pool_rows[i] = nr->ne[0];
        if (!router_capture_suffix(backend, suffix[i], wide, inputs, [&] {
                    return ggml_cuda_router_capture(backend, suffix[i], &tail[i].graph) == cudaSuccess;
                })) return false;
        graphs[i] = tail[i].graph;
    }
    return true;
}

static ggml_router_bank * ggml_cuda_router_create(ggml_backend_t backend, ggml_cgraph * prefix,
        ggml_cgraph * const * suffix, int offered, int kv_extent) {
    if (offered < 2 || offered > 8 || kv_extent < 1 || !suffix || !suffix[offered-1]) return nullptr;
    auto * wide = suffix[offered-1];
    const auto inputs = router_inputs(backend, wide);
    auto * positions = router_input(inputs, "inp_pos");
    auto * cells = router_input(inputs, "qsa_pool_cells");
    auto * members = router_input(inputs, "qsa_pool_idxs");
    auto * mask = router_input(inputs, "qsa_pool_mask");
    auto * newpos = router_input(inputs, "qsa_new_pool_pos");
    auto * newmem = router_input(inputs, "qsa_new_pool_flat");
    auto * reps = router_input(inputs, "qsa_new_pool_rep");
    auto * offer = router_input(inputs, "attn_inp_k_idxs");
    if (!positions || !cells || !members || !mask || !newpos || !newmem || !reps || !offer) return nullptr;
    if (mask->type != GGML_TYPE_F16 || cells->ne[0] != mask->ne[0] || mask->ne[1] != offered ||
            ggml_nelements(positions) != 4*offered || members->ne[0] != 4) return nullptr;
    auto bank = std::make_unique<ggml_router_bank>();
    auto & qsa = bank->qsa;
    qsa.positions = static_cast<int32_t *>(positions->data);
    qsa.new_pool_positions = static_cast<int32_t *>(newpos->data);
    qsa.new_pool_members = static_cast<int32_t *>(newmem->data);
    qsa.new_pool_reps = static_cast<int64_t *>(reps->data);
    qsa.pool_cells = static_cast<int32_t *>(cells->data);
    qsa.pool_members = static_cast<int32_t *>(members->data);
    qsa.offer_cells = static_cast<int64_t *>(offer->data);
    qsa.pool_mask = static_cast<uint16_t *>(mask->data);
    qsa.n_pools = cells->ne[0];
    qsa.missing_cell = kv_extent;
    qsa.padding_cell = 0;
    router_capture boundary;
    if (ggml_cuda_router_capture(backend, prefix, &boundary.graph) != cudaSuccess) return nullptr;
    size_t n = 0;
    if (cudaGraphGetNodes(boundary.graph, nullptr, &n) != cudaSuccess) return nullptr;
    std::vector<cudaGraphNode_t> nodes(n);
    if (cudaGraphGetNodes(boundary.graph, nodes.data(), &n) != cudaSuccess) return nullptr;
    cudaGraphNode_t selector = nullptr;
    for (auto node : nodes) {
        cudaGraphNodeType type;
        if (cudaGraphNodeGetType(node, &type) != cudaSuccess || type != cudaGraphNodeTypeKernel) continue;
        cudaKernelNodeParams params;
        const char * name = nullptr;
        if (cudaGraphKernelNodeGetParams(node, &params) == cudaSuccess &&
                cudaFuncGetName(&name, params.func) == cudaSuccess && strstr(name, "topk_moe_cuda")) {
            if (selector) return nullptr;
            selector = node;
        }
    }
    if (!selector) return nullptr;
    router_capture tail[8];
    cudaGraph_t graphs[8]{};
    int first = 0;
    while (first < offered && !suffix[first]) ++first;
    // Qwen4 bounds a captured suffix's new sparse pools by its physical width.
    // Install this metadata in the parent once, then verify it on extension.
    for (int i = 0; i < first; ++i) qsa.new_pool_rows[i] = std::min<int64_t>(reps->ne[0], (i+1)/4+1);
    if (!capture_widths(backend, suffix, wide, inputs, first, offered, qsa.new_pool_rows, tail, graphs)) return nullptr;
    bank->wide = wide;
    bank->backend = backend;
    bank->offered = offered;
    bank->first_width = first + 1;
    if (cudaHostAlloc(&bank->host, sizeof(*bank->host), cudaHostAllocMapped) != cudaSuccess) return nullptr;
    ggml_router_bank::controls * device = nullptr;
    if (cudaHostGetDevicePointer(&device, bank->host, 0) != cudaSuccess) return nullptr;
    auto * ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    if (ggml_cuda_router_plan_create_bank(boundary.graph, selector, graphs, offered, bank->first_width, &device->budget, &device->retained,
            &qsa, ctx->stream(), &bank->plan, &bank->executable, device->values, &device->extra) != cudaSuccess) return nullptr;
    return bank.release();
}

static bool ggml_cuda_router_extend(ggml_router_bank * bank, ggml_cgraph * const * suffix, int first_width) {
    if (!bank || !suffix || first_width < 1 || first_width >= bank->first_width || suffix[bank->offered-1] != bank->wide) return false;
    const auto inputs = router_inputs(bank->backend, bank->wide);
    router_capture tail[8];
    cudaGraph_t graphs[8]{};
    const int begin = first_width - 1;
    const int end = bank->first_width - 1;
    if (!capture_widths(bank->backend, suffix, bank->wide, inputs, begin, end, bank->qsa.new_pool_rows, tail, graphs)) return false;
    auto * ctx = static_cast<ggml_backend_cuda_context *>(bank->backend->context);
    if (ggml_cuda_router_plan_add_tails(bank->plan, graphs, begin, end, ctx->stream()) != cudaSuccess) return false;
    bank->first_width = first_width;
    return true;
}

static ggml_status ggml_cuda_router_execute(ggml_router_bank * bank, uint32_t budget, const float * values) {
    // A caller changing the policy must first make every newly reachable
    // width available. Never dispatch a missing device graph.
    const bool feedback = values && budget == GGML_ROUTER_PREFIX_FEEDBACK;
    if (feedback && !(values[0] >= 0 && values[0] <= 56)) return GGML_STATUS_FAILED;
    if (bank->first_width > 1 && ggml_router_first_width(bank->offered, 8, budget, values) < bank->first_width) {
        return GGML_STATUS_FAILED;
    }
    bank->host->budget = values ? (budget >= GGML_ROUTER_PREFIX_LONGEST ? budget : UINT32_MAX)
                                : std::min(budget, GGML_ROUTER_PREFIX_LONGEST - 1);
    bank->host->retained = 0;
    if (values) std::copy_n(values, bank->offered, bank->host->values);
    return ggml_cuda_router_launch(bank->backend, bank->executable) == cudaSuccess ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
}

static int ggml_cuda_router_finish(const ggml_router_bank * bank, int * extra) {
    *extra = bank->host->extra;
    return int(bank->host->retained);
}
static void ggml_cuda_router_destroy(ggml_router_bank * bank) { delete bank; }
} // namespace
