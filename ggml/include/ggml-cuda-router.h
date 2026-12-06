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
typedef void (*ggml_cuda_router_plan_destroy_fn)(ggml_cuda_router_plan * plan);
