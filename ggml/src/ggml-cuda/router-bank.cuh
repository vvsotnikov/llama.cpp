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

static ggml_router_bank * ggml_cuda_router_create(ggml_backend_t backend, ggml_cgraph * prefix,
        ggml_cgraph * const * suffix, int offered, int kv_extent) {
    if (offered < 2 || offered > 8 || kv_extent < 1) return nullptr;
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
    ggml_cuda_router_qsa qsa{};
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
    for (int i = 0; i < offered; ++i) {
        auto narrow = router_inputs(backend, suffix[i]);
        auto * nr = router_input(narrow, "qsa_new_pool_rep");
        if (!nr || nr->ne[0] > (i+1)/4+1) return nullptr;
        qsa.new_pool_rows[i] = nr->ne[0];
        if (!router_capture_suffix(backend, suffix[i], wide, inputs, [&] {
                    return ggml_cuda_router_capture(backend, suffix[i], &tail[i].graph) == cudaSuccess;
                })) return nullptr;
        graphs[i] = tail[i].graph;
    }
    auto bank = std::make_unique<ggml_router_bank>();
    bank->backend = backend;
    bank->offered = offered;
    if (cudaHostAlloc(&bank->host, sizeof(*bank->host), cudaHostAllocMapped) != cudaSuccess) return nullptr;
    ggml_router_bank::controls * device = nullptr;
    if (cudaHostGetDevicePointer(&device, bank->host, 0) != cudaSuccess) return nullptr;
    auto * ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    if (ggml_cuda_router_plan_create_values(boundary.graph, selector, graphs, offered, &device->budget, &device->retained,
            &qsa, ctx->stream(), &bank->plan, &bank->executable, device->values, &device->extra) != cudaSuccess) return nullptr;
    return bank.release();
}

static ggml_status ggml_cuda_router_execute(ggml_router_bank * bank, uint32_t budget, const float * values) {
    bank->host->budget = values ? (budget >= GGML_ROUTER_PREFIX_EXTENSION ? budget : UINT32_MAX)
                                : std::min(budget, GGML_ROUTER_PREFIX_EXTENSION - 1);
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
