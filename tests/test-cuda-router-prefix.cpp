#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda-router.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static void check(bool ok, const char * message) {
    if (!ok) {
        std::fprintf(stderr, "%s\n", message);
        std::exit(1);
    }
}

static void cuda_check(cudaError_t status) {
    check(status == cudaSuccess, cudaGetErrorString(status));
}

int main() {
    ggml_backend_load_all();
    auto reg = ggml_backend_reg_by_name("CUDA");
    if (!reg || ggml_backend_reg_dev_count(reg) == 0) return 77;
    auto capture = reinterpret_cast<ggml_cuda_router_capture_fn>(
        ggml_backend_reg_get_proc_address(reg, "ggml_cuda_router_capture"));
    auto create = reinterpret_cast<ggml_cuda_router_plan_create_fn>(
        ggml_backend_reg_get_proc_address(reg, "ggml_cuda_router_plan_create"));
    auto destroy = reinterpret_cast<ggml_cuda_router_plan_destroy_fn>(
        ggml_backend_reg_get_proc_address(reg, "ggml_cuda_router_plan_destroy"));
    if (!capture || !create || !destroy) return 77;

    auto backend = ggml_backend_dev_init(ggml_backend_reg_dev_get(reg, 0), nullptr);
    check(backend, "CUDA backend initialization failed");
    constexpr int experts = 256, ranks = 8, rows = 5;
    auto ctx = ggml_init({1u << 20, nullptr, true});
    auto logits = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, experts, rows);
    auto probs = ggml_soft_max(ctx, logits);
    auto ids = ggml_argsort_top_k(ctx, probs, ranks);
    auto weights = ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, experts, rows), ids);
    auto graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, weights);
    auto storage = ggml_backend_alloc_ctx_tensors(ctx, backend);
    check(storage, "router tensor allocation failed");

    // Row one reuses the anchor. Rows two and four each add one distinct
    // expert. Row three reuses the same new expert as row two.
    constexpr int last[rows] = {7, 7, 100, 100, 255};
    std::array<float, rows * experts> data{};
    for (int row = 0; row < rows; ++row) {
        for (int rank = 0; rank < ranks - 1; ++rank) data[row * experts + rank] = 9.0f - rank;
        data[row * experts + last[row]] = 1.0f;
    }
    ggml_backend_tensor_set(logits, data.data(), 0, sizeof(data));
    check(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "native router failed");
    std::array<float, rows * ranks> expected{};
    ggml_backend_tensor_get(weights, expected.data(), 0, sizeof(expected));

    cudaGraph_t prefix;
    cuda_check(capture(backend, graph, &prefix));
    size_t count = 0;
    cuda_check(cudaGraphGetNodes(prefix, nullptr, &count));
    std::vector<cudaGraphNode_t> nodes(count);
    cuda_check(cudaGraphGetNodes(prefix, nodes.data(), &count));
    cudaGraphNode_t router = nullptr;
    for (auto node : nodes) {
        cudaGraphNodeType type;
        cuda_check(cudaGraphNodeGetType(node, &type));
        if (type != cudaGraphNodeTypeKernel) continue;
        cudaKernelNodeParams params{};
        cuda_check(cudaGraphKernelNodeGetParams(node, &params));
        const char * name;
        cuda_check(cudaFuncGetName(&name, params.func));
        if (std::strstr(name, "topk_moe_cuda")) {
            check(!router, "unexpected second fused router");
            router = node;
        }
    }
    check(router, "native fused top-k router absent from capture");

    uint32_t *device = nullptr;
    cudaStream_t stream;
    cuda_check(cudaStreamCreate(&stream));
    cuda_check(cudaMalloc(reinterpret_cast<void **>(&device), (rows + 2) * sizeof(*device)));
    std::array<cudaGraph_t, rows> tails{};
    for (int i = 0; i < rows; ++i) {
        cuda_check(cudaGraphCreate(&tails[i], 0));
        cudaMemsetParams witness{};
        witness.dst = device + 2 + i;
        witness.elementSize = sizeof(*device);
        witness.value = i + 1;
        witness.width = witness.height = 1;
        cudaGraphNode_t node;
        cuda_check(cudaGraphAddMemsetNode(&node, tails[i], nullptr, 0, &witness));
    }
    ggml_cuda_router_plan * plan;
    cudaGraphExec_t executable;
    cuda_check(create(prefix, router, tails.data(), rows, device, device + 1, stream, &plan, &executable));
    for (auto tail : tails) cuda_check(cudaGraphDestroy(tail));
    cuda_check(cudaGraphDestroy(prefix));

    constexpr uint32_t expected_width[] = {2, 4, 5};
    for (uint32_t budget = 0; budget < 3; ++budget) {
        std::array<uint32_t, rows + 2> result{};
        result[0] = budget;
        cuda_check(cudaMemcpyAsync(device, result.data(), sizeof(result), cudaMemcpyHostToDevice, stream));
        cuda_check(cudaMemsetAsync(weights->data, 0xff, sizeof(expected), stream));
        cuda_check(cudaGraphLaunch(executable, stream));
        cuda_check(cudaMemcpyAsync(result.data(), device, sizeof(result), cudaMemcpyDeviceToHost, stream));
        cuda_check(cudaStreamSynchronize(stream));
        check(result[1] == expected_width[budget], "wrong cumulative prefix width");
        for (uint32_t width = 1; width <= rows; ++width) {
            check(result[width + 1] == (width == result[1] ? width : 0), "incorrect suffix execution");
        }
        std::array<float, rows * ranks> actual{};
        ggml_backend_tensor_get(weights, actual.data(), 0, sizeof(actual));
        check(actual == expected, "native routing weights changed");
    }
    destroy(plan);
    cuda_check(cudaFree(device));
    cuda_check(cudaStreamDestroy(stream));
    ggml_backend_buffer_free(storage);
    ggml_free(ctx);
    ggml_backend_free(backend);
    std::puts("cumulative CUDA router: PASS");
}
