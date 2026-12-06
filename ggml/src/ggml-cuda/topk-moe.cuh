#pragma once

#include "common.cuh"
#include "ggml.h"

#include <initializer_list>

// Rows that one CUDA block handles.
#define TOPK_MOE_ROWS_PER_BLOCK 8

struct ggml_cuda_topk_moe_args {
    bool sigmoid{};
    bool sqrt_softplus{};
    bool softmax{};
    bool delayed_softmax{};
    bool prob_bias{};
    bool norm{};
    bool norm_bias{};    // the weight sum gets SCALE (sum + bias) instead of CLAMP
    bool scale{};
    int  n_groups{};     // > 0: pick experts only from the top n_group_used expert groups
    int  n_group_used{};
};

void ggml_cuda_op_topk_moe(ggml_backend_cuda_context &     ctx,
                           const ggml_tensor *             logits,
                           ggml_tensor *                   weights,
                           ggml_tensor *                   ids,
                           const ggml_tensor *             denom,
                           const ggml_tensor *             scale,
                           const ggml_tensor *             bias,
                           const ggml_cuda_topk_moe_args & args);

bool ggml_cuda_should_use_topk_moe(const ggml_tensor * gating_op,
                                   const ggml_tensor * weights,
                                   const ggml_tensor * logits,
                                   const ggml_tensor * ids);

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 12080
#include "ggml-cuda-router.h"
cudaError_t ggml_cuda_router_plan_create(cudaGraph_t prefix, cudaGraphNode_t router, const cudaGraph_t * suffix,
                                         int offered, const uint32_t * budget, uint32_t * retained, cudaStream_t stream,
                                         ggml_cuda_router_plan ** plan, cudaGraphExec_t * executable);
cudaError_t ggml_cuda_router_plan_create_qsa(cudaGraph_t prefix, cudaGraphNode_t router, const cudaGraph_t * suffix,
                                             int offered, const uint32_t * budget, uint32_t * retained,
                                             const ggml_cuda_router_qsa * qsa, cudaStream_t stream,
                                             ggml_cuda_router_plan ** plan, cudaGraphExec_t * executable);
cudaError_t ggml_cuda_router_plan_create_values(cudaGraph_t prefix, cudaGraphNode_t router, const cudaGraph_t * suffix,
            int offered, const uint32_t * budget, uint32_t * retained, const ggml_cuda_router_qsa * qsa,
            cudaStream_t stream, ggml_cuda_router_plan ** plan, cudaGraphExec_t * executable,
            const float * values, uint32_t * selected_cost);
cudaError_t ggml_cuda_router_plan_create_bank(cudaGraph_t prefix, cudaGraphNode_t router, const cudaGraph_t * suffix,
            int offered, int first_width, const uint32_t * budget, uint32_t * retained, const ggml_cuda_router_qsa * qsa,
            cudaStream_t stream, ggml_cuda_router_plan ** plan, cudaGraphExec_t * executable,
            const float * values, uint32_t * selected_cost);
void ggml_cuda_router_plan_destroy(ggml_cuda_router_plan * plan);
cudaError_t ggml_cuda_router_plan_add_tails(ggml_cuda_router_plan * plan, const cudaGraph_t * suffix,
        int begin, int end, cudaStream_t stream);
#endif
