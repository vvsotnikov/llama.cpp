#pragma once

// Optional CUDA backend procedures for device-selected Qwen4 verification.
// Look up the create/destroy functions by name with ggml_backend_reg_get_proc_address.
#include "ggml-backend.h"
#include <cuda_runtime_api.h>
#include <stdint.h>

typedef struct ggml_cuda_router_plan ggml_cuda_router_plan;

// Capture an allocated single-device GGML graph without executing it. Inputs,
// weights and workspace must have stable addresses. The caller owns the CUDA
// graph and serializes access to the backend and its stream during capture.
typedef cudaError_t (*ggml_cuda_router_capture_fn)(
        ggml_backend_t backend, struct ggml_cgraph * graph, cudaGraph_t * captured);

// prefix contains the actual first-router top-k node and ends before expert
// evaluation. suffix[k-1] consumes its tensors and is compiled for k rows.
// All graphs belong to the stream device. budget and retained are persistent
// device scalars, and the graph tensors must outlive the executable plan.
// Construction uploads each graph once. Inference launches only *executable.
// It is owned by *plan. Wait for outstanding launches before destroying it.
typedef cudaError_t (*ggml_cuda_router_plan_create_fn)(
        cudaGraph_t prefix, cudaGraphNode_t router, const cudaGraph_t * suffix, int offered,
        const uint32_t * budget, uint32_t * retained, cudaStream_t stream,
        ggml_cuda_router_plan ** plan, cudaGraphExec_t * executable);

// Enqueue the plan on the GGML backend stream that owns its inputs and outputs.
typedef cudaError_t (*ggml_cuda_router_launch_fn)(ggml_backend_t backend, cudaGraphExec_t executable);

// Optional Qwen4 sparse-attention inputs shared by all physical suffixes.
// All pointers address device storage. The owner populates them for the full
// offer before each launch. The router repacks them in place for one suffix.
// This layout describes one sequence with ordered, four-member pools and an
// FP16 mask whose visible entries form a contiguous zero-valued prefix.
// Each suffix must share the same padded pool count and KV extent. Use the
// ordinary verifier across changes to those extents or the input addresses.
// positions and new_pool_positions have four coordinate planes. Pool slots
// and members use the native KV cell indices, including under rollback.
struct ggml_cuda_router_qsa {
    int32_t * positions;
    int32_t * new_pool_positions;
    int32_t * new_pool_members;
    int64_t * new_pool_reps;
    int32_t * pool_cells;
    int32_t * pool_members;
    const int64_t * offer_cells;
    const uint16_t * pool_mask;
    int32_t n_pools;
    int32_t missing_cell;  // native n_kv sentinel
    int32_t padding_cell;  // unused representative for padded new pools
    int32_t new_pool_rows[8];  // allocated rows for widths 1 through offered
};

// The host descriptor is copied at creation. Its device buffers, pool counts
// and padding conventions must remain valid for this plan's lifetime.
typedef cudaError_t (*ggml_cuda_router_plan_create_qsa_fn)(
        cudaGraph_t prefix, cudaGraphNode_t router, const cudaGraph_t * suffix, int offered,
        const uint32_t * budget, uint32_t * retained, const struct ggml_cuda_router_qsa * qsa,
        cudaStream_t stream, ggml_cuda_router_plan ** plan, cudaGraphExec_t * executable);
// UINT32_MAX enables scoring. Each row is valued in units of additional
// experts. Ties choose the shortest prefix. Other budgets apply a hard cap.
// selected_cost receives the actual union outside the anchor in either mode.
typedef cudaError_t (*ggml_cuda_router_plan_create_values_fn)(
        cudaGraph_t prefix, cudaGraphNode_t router, const cudaGraph_t * suffix, int offered,
        const uint32_t * budget, uint32_t * retained, const struct ggml_cuda_router_qsa * qsa,
        cudaStream_t stream, ggml_cuda_router_plan ** plan, cudaGraphExec_t * executable,
        const float * values, uint32_t * selected_cost);
typedef void (*ggml_cuda_router_plan_destroy_fn)(ggml_cuda_router_plan * plan);
