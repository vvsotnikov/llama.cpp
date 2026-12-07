#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda-router.h"
#include "ggml-router.h"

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
    std::array<float, 8> bounds = {0, 8, 16, 24, 32, 40, 48, 55};
    check(ggml_router_first_width(8, 8, GGML_ROUTER_PREFIX_LIMITS, bounds.data()) == 7, "final prefix can cross");
    bounds[7] = 56;
    check(ggml_router_first_width(8, 8, GGML_ROUTER_PREFIX_LIMITS, bounds.data()) == 8, "equality is affordable");
    bounds[2] = 7;
    check(ggml_router_first_width(8, 8, GGML_ROUTER_PREFIX_EXTENSION, bounds.data()) == 2, "extension can cross");
    check(ggml_router_first_width(8, 8, 0, bounds.data()) == 1, "value scoring can choose the anchor");
    check(ggml_router_first_width(8, 8, 38, nullptr) == 5, "hard cumulative budget");

    bounds = {0, -1, 16, -1, 32, -1, 47, -1};
    check(ggml_router_first_width(8, 8, GGML_ROUTER_PREFIX_LONGEST, bounds.data()) == 5,
          "later guaranteed width bounds the graph bank");
    bounds[4] = -1;
    check(ggml_router_first_width(8, 8, GGML_ROUTER_PREFIX_LONGEST, bounds.data()) == 3,
          "an ambiguous late width cannot remove the lower suffix");

    // Forced full and one-short calibration use exactly the same sparse graph bounds as the live policy.
    for (int n = 2; n <= 8; ++n) {
        float limits[8] = {};
        for (int j = 1; j < n; ++j) limits[j] = float(8*j);
        check(ggml_router_first_width(n, 8, GGML_ROUTER_PREFIX_CURVE, limits) == n, "full curve keeps every row");
        for (int j = n-1; j >= 1; --j) {
            limits[j] -= 1;
            check(ggml_router_first_width(n, 8, GGML_ROUTER_PREFIX_CURVE, limits) == j, "calibration width can cross");
            check(ggml_router_first_width(n, 8, GGML_ROUTER_PREFIX_LIMITS, limits) == j, "live width can cross");
        }
    }

    ggml_backend_load_all();
    auto reg = ggml_backend_reg_by_name("CUDA");
    if (!reg || ggml_backend_reg_dev_count(reg) == 0) return 77;
    auto capture = reinterpret_cast<ggml_cuda_router_capture_fn>(
        ggml_backend_reg_get_proc_address(reg, "ggml_cuda_router_capture"));
    auto create = reinterpret_cast<ggml_cuda_router_plan_create_fn>(
        ggml_backend_reg_get_proc_address(reg, "ggml_cuda_router_plan_create"));
    auto destroy = reinterpret_cast<ggml_cuda_router_plan_destroy_fn>(
        ggml_backend_reg_get_proc_address(reg, "ggml_cuda_router_plan_destroy"));
    auto create_qsa = reinterpret_cast<ggml_cuda_router_plan_create_qsa_fn>(
        ggml_backend_reg_get_proc_address(reg, "ggml_cuda_router_plan_create_qsa"));
    auto create_values = reinterpret_cast<ggml_cuda_router_plan_create_values_fn>(
        ggml_backend_reg_get_proc_address(reg, "ggml_cuda_router_plan_create_values"));
    auto launch = reinterpret_cast<ggml_cuda_router_launch_fn>(
        ggml_backend_reg_get_proc_address(reg, "ggml_cuda_router_launch"));
    if (!capture || !create) return 77;
    check(destroy && create_qsa && create_values && launch, "CUDA router graph procedures missing");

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
    // All eight anchor IDs belong to one CUDA lane. The two new IDs share
    // another lane, so they exercise distinct bits in the same lane mask.
    constexpr int last[rows] = {224, 224, 31, 31, 255};
    std::array<float, rows * experts> data{};
    for (int row = 0; row < rows; ++row) {
        for (int rank = 0; rank < ranks - 1; ++rank) data[row * experts + 32 * rank] = 9.0f - rank;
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
    struct attention_inputs {
        int32_t positions[rows*4];
        int32_t pool_positions[8];
        int32_t new_members[8];
        int64_t reps[2];
        int32_t cells[4];
        int32_t members[16];
        int64_t slots[rows];
        uint16_t mask[rows*4];
    } input{};
    static_assert(rows == 5, "pool transitions in this fixture occur on rows zero and four");
    for (int i = 0; i < rows*4; ++i) input.positions[i] = 100 + i;
    for (int i = 0; i < 8; ++i) {
        input.pool_positions[i] = 200 + i;
        input.new_members[i] = 30 + i;
    }
    input.reps[0] = 20;
    input.reps[1] = 27;
    const int64_t slots[] = {20, 12, 22, 13, 27};
    std::copy_n(slots, rows, input.slots);
    for (int i = 0; i < 4; ++i) input.cells[i] = 10 + i;
    for (int i = 0; i < 16; ++i) input.members[i] = i;
    for (int row = 0; row < rows; ++row) {
        for (int j = 0; j < 4; ++j) input.mask[4*row + j] = j < (row == 4 ? 3 : 2) ? 0 : 0xfc00;
    }
    attention_inputs * gpu = nullptr;
    cuda_check(cudaMalloc(reinterpret_cast<void **>(&gpu), sizeof(input)));
    const ggml_cuda_router_qsa qsa = {
        gpu->positions, gpu->pool_positions, gpu->new_members, gpu->reps,
        gpu->cells, gpu->members, gpu->slots, gpu->mask, 4, 100, 9, {1, 1, 1, 2, 2},
    };
    ggml_cuda_router_plan * qsa_plan;
    cudaGraphExec_t qsa_exec;
    auto oversized = qsa;
    oversized.new_pool_rows[0] = 2;
    check(create_qsa(prefix, router, tails.data(), rows, device, device + 1, &oversized, stream, &qsa_plan, &qsa_exec)
            == cudaErrorInvalidValue && !qsa_plan && !qsa_exec, "oversized warm pool list accepted");
    cuda_check(create_qsa(prefix, router, tails.data(), rows, device, device + 1, &qsa, stream, &qsa_plan, &qsa_exec));
    struct scores {
        float value[rows];
        uint32_t cost;
    };
    scores * scored = nullptr;
    cuda_check(cudaMalloc(reinterpret_cast<void **>(&scored), sizeof(scores)));
    ggml_cuda_router_plan * value_plan;
    cudaGraphExec_t value_exec;
    cuda_check(create_values(prefix, router, tails.data(), rows, device, device + 1, &qsa, stream,
                &value_plan, &value_exec, scored->value, &scored->cost));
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
    for (uint32_t budget = 0; budget < 3; ++budget) {
        const int keep = expected_width[budget];
        auto wanted = input;
        if (keep < rows) {
            for (int axis = 0; axis < 4; ++axis) {
                for (int i = 0; i < keep; ++i) wanted.positions[axis*keep + i] = input.positions[axis*rows + i];
            }
            const int count = qsa.new_pool_rows[keep - 1];
            for (int i = 0; i < 4; ++i) {
                wanted.pool_positions[i*count] = input.pool_positions[2*i];
                if (count == 2) {
                    wanted.pool_positions[i*count + 1] = 0;
                    wanted.new_members[4 + i] = qsa.padding_cell;
                }
                wanted.members[8 + i] = qsa.missing_cell;
            }
            if (count == 2) wanted.reps[1] = qsa.padding_cell;
            wanted.cells[2] = input.slots[0];
        }
        cuda_check(cudaMemcpyAsync(gpu, &input, sizeof(input), cudaMemcpyHostToDevice, stream));
        cuda_check(cudaMemcpyAsync(device, &budget, sizeof(budget), cudaMemcpyHostToDevice, stream));
        cuda_check(cudaStreamSynchronize(stream));
        cuda_check(launch(backend, qsa_exec));
        ggml_backend_synchronize(backend);
        attention_inputs got{};
        cuda_check(cudaMemcpyAsync(&got, gpu, sizeof(got), cudaMemcpyDeviceToHost, stream));
        cuda_check(cudaStreamSynchronize(stream));
        check(std::memcmp(&wanted, &got, sizeof(got)) == 0, "incorrect selected QSA metadata");
    }
    // Actual cumulative costs are 0, 0, 1, 1, 2. Check tied values, each
    // physical width, and a hard cap through the same scored executable.
    for (int force = -4; force < rows; ++force) {
        scores data{{0, 0, 1, 1, 2}, 99};
        if (force >= 0) data.value[force] += 10;
        std::array<uint32_t, rows + 2> result{};
        if (force == -3) {
            // Row two exceeds its cumulative limit. Later high values must
            // never reopen the prefix after observing future sampled tokens.
            data.value[2] = 0;
            data.value[3] = data.value[4] = 1024;
        }
        if (force == -4) {
            // Prefix 3 repeats the previous union. Prefix 4 adds one expert.
            data.value[3] = data.value[4] = 0;
        }
        result[0] = force == -4 ? GGML_ROUTER_PREFIX_EXTENSION : force == -3 ? GGML_ROUTER_PREFIX_LIMITS : force == -2 ? 1u : UINT32_MAX;
        const int chosen = force == -4 ? 4 : force == -3 ? 2 : force == -2 ? 4 : force < 0 ? 1 : force + 1;
        cuda_check(cudaMemcpyAsync(gpu, &input, sizeof(input), cudaMemcpyHostToDevice, stream));
        cuda_check(cudaMemcpyAsync(scored, &data, sizeof(data), cudaMemcpyHostToDevice, stream));
        cuda_check(cudaMemcpyAsync(device, result.data(), sizeof(result), cudaMemcpyHostToDevice, stream));
        cuda_check(cudaGraphLaunch(value_exec, stream));
        cuda_check(cudaMemcpyAsync(result.data(), device, sizeof(result), cudaMemcpyDeviceToHost, stream));
        cuda_check(cudaMemcpyAsync(&data, scored, sizeof(data), cudaMemcpyDeviceToHost, stream));
        cuda_check(cudaStreamSynchronize(stream));
        constexpr uint32_t costs[] = {0, 0, 1, 1, 2};
        check(result[1] == uint32_t(chosen) && data.cost == costs[chosen-1], "incorrect scored prefix");
        for (int i = 1; i <= rows; ++i) {
            check(result[i+1] == uint32_t(i == chosen ? chosen : 0), "scored plan ran a discarded suffix");
        }
    }
    for (uint32_t cap : {0u, 1u, 2u, 31u}) {
        scores data{};
        data.value[0] = float(cap);
        std::array<uint32_t, rows + 2> result{};
        result[0] = GGML_ROUTER_PREFIX_FEEDBACK;
        cuda_check(cudaMemcpyAsync(gpu, &input, sizeof(input), cudaMemcpyHostToDevice, stream));
        cuda_check(cudaMemcpyAsync(scored, &data, sizeof(data), cudaMemcpyHostToDevice, stream));
        cuda_check(cudaMemcpyAsync(device, result.data(), sizeof(result), cudaMemcpyHostToDevice, stream));
        cuda_check(cudaGraphLaunch(value_exec, stream));
        cuda_check(cudaMemcpyAsync(result.data(), device, sizeof(result), cudaMemcpyDeviceToHost, stream));
        cuda_check(cudaMemcpyAsync(&data, scored, sizeof(data), cudaMemcpyDeviceToHost, stream));
        cuda_check(cudaStreamSynchronize(stream));
        const uint32_t first = data.cost & 255, end = data.cost >> 8;
        const uint32_t w = cap == 0 ? 2 : cap == 1 ? 4 : 5;
        check(result[1] == w && first <= cap && cap < end, "budget outside the reported interval");
        for (uint32_t b = 0; b < 32; ++b) {
            const uint32_t expected = b == 0 ? 2 : b == 1 ? 4 : 5;
            check((first <= b && b < end) == (expected == w), "incorrect budget equivalence interval");
        }
        for (uint32_t j = 1; j <= rows; ++j) check(result[j+1] == (j == w ? w : 0), "wrong feedback suffix");
    }
    for (int width = 1; width <= rows; ++width) {
        scores data{};
        std::fill_n(data.value, rows, 56.0f);
        if (width < rows) data.value[width] = -1.0f;
        std::array<uint32_t, rows + 2> result{};
        result[0] = GGML_ROUTER_PREFIX_CURVE;
        cuda_check(cudaMemcpyAsync(gpu, &input, sizeof(input), cudaMemcpyHostToDevice, stream));
        cuda_check(cudaMemcpyAsync(scored, &data, sizeof(data), cudaMemcpyHostToDevice, stream));
        cuda_check(cudaMemcpyAsync(device, result.data(), sizeof(result), cudaMemcpyHostToDevice, stream));
        cuda_check(cudaGraphLaunch(value_exec, stream));
        cuda_check(cudaMemcpyAsync(result.data(), device, sizeof(result), cudaMemcpyDeviceToHost, stream));
        cuda_check(cudaMemcpyAsync(&data, scored, sizeof(data), cudaMemcpyDeviceToHost, stream));
        cuda_check(cudaStreamSynchronize(stream));
        check(result[1] == uint32_t(width) && data.cost == 0x1010u, "incorrect full prefix curve");
        for (int j = 1; j <= rows; ++j) check(result[j+1] == (j == width ? uint32_t(width) : 0), "wrong curve suffix");
    }
    constexpr uint32_t known_costs[] = {0, 0, 1, 1, 2};
    for (unsigned mask = 0; mask < (1u << (rows-1)); ++mask) {
        scores data{};
        std::array<uint32_t, rows+2> result{};
        result[0] = GGML_ROUTER_PREFIX_LONGEST;
        int expected = 1;
        for (int j=1; j<rows; ++j) {
            const bool affordable = (mask & (1u << (j-1))) != 0;
            data.value[j] = float(known_costs[j]) - (affordable ? 0.f : 1.f);
            if (affordable) expected = j+1;
        }
        cuda_check(cudaMemcpyAsync(gpu, &input, sizeof(input), cudaMemcpyHostToDevice, stream));
        cuda_check(cudaMemcpyAsync(device, result.data(), sizeof(result), cudaMemcpyHostToDevice, stream));
        cuda_check(cudaMemcpyAsync(scored, &data, sizeof(data), cudaMemcpyHostToDevice, stream));
        cuda_check(cudaGraphLaunch(value_exec, stream));
        cuda_check(cudaMemcpyAsync(result.data(), device, sizeof(result), cudaMemcpyDeviceToHost, stream));
        cuda_check(cudaMemcpyAsync(&data, scored, sizeof(data), cudaMemcpyDeviceToHost, stream));
        cuda_check(cudaStreamSynchronize(stream));
        check(result[1] == uint32_t(expected) && data.cost == known_costs[expected-1], "incorrect longest affordable prefix");
        for (int j=1; j<=rows; ++j) check(result[j+1] == (j == expected ? uint32_t(expected) : 0), "wrong longest suffix executed");
    }
    destroy(value_plan);
    cuda_check(cudaFree(scored));
    destroy(qsa_plan);
    cuda_check(cudaFree(gpu));
    destroy(plan);
    // A hard cap of ranks*(rows-1) covers disjoint routes. Only the wide
    // suffix exists. A stricter or value-based policy must fail before launch.
    auto sparse_create = reinterpret_cast<ggml_router_create_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_router_create_sparse"));
    auto bank_extend = reinterpret_cast<ggml_router_extend_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_router_extend"));
    auto bank_execute = reinterpret_cast<ggml_router_execute_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_router_execute"));
    auto bank_finish = reinterpret_cast<ggml_router_finish_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_router_finish"));
    auto bank_destroy = reinterpret_cast<ggml_router_destroy_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_router_destroy"));
    check(sparse_create && bank_extend && bank_execute && bank_finish && bank_destroy, "sparse router procedures missing");
    auto tail_ctx = ggml_init({1u << 20, nullptr, true});
    auto wide = ggml_new_graph(tail_ctx);
    auto input_tensor = [&](const char * name, ggml_type type, int dim0, int dim1) {
        auto * t = ggml_new_tensor_2d(tail_ctx, type, dim0, dim1);
        ggml_set_name(t, name);
        ggml_set_input(t);
        ggml_build_forward_expand(wide, ggml_reshape_1d(tail_ctx, t, dim0*dim1));
        return t;
    };
    input_tensor("inp_pos", GGML_TYPE_I32, 4*rows, 1);
    input_tensor("qsa_pool_cells", GGML_TYPE_I32, 4, 1);
    input_tensor("qsa_pool_idxs", GGML_TYPE_I32, 4, 4);
    input_tensor("qsa_pool_mask", GGML_TYPE_F16, 4, rows);
    input_tensor("qsa_new_pool_pos", GGML_TYPE_I32, 2, 4);
    input_tensor("qsa_new_pool_flat", GGML_TYPE_I32, 4, 2);
    auto * reps = input_tensor("qsa_new_pool_rep", GGML_TYPE_I64, 2, 1);
    input_tensor("attn_inp_k_idxs", GGML_TYPE_I64, rows, 1);
    auto * witness = input_tensor("witness", GGML_TYPE_F32, 1, 1);
    auto * output = ggml_scale(tail_ctx, witness, 2);
    ggml_set_name(output, "result_output");
    ggml_set_output(output);
    ggml_build_forward_expand(wide, output);
    auto * four = ggml_new_graph(tail_ctx);
    ggml_build_forward_expand(four, ggml_reshape_1d(tail_ctx, reps, 2));
    auto * four_output = ggml_scale(tail_ctx, witness, 3);
    ggml_set_name(four_output, "result_output");
    ggml_set_output(four_output);
    ggml_build_forward_expand(four, four_output);
    auto tail_storage = ggml_backend_alloc_ctx_tensors(tail_ctx, backend);
    check(tail_storage, "sparse witness allocation failed");
    ggml_backend_buffer_clear(tail_storage, 0);
    const float three = 3;
    ggml_backend_tensor_set(witness, &three, 0, sizeof(three));
    std::array<ggml_cgraph *, rows> sparse{};
    sparse.back() = wide;
    auto * bank = sparse_create(backend, graph, sparse.data(), rows, 100);
    check(bank, "wide-only plan rejected");
    constexpr int full_budget = ranks*(rows-1);
    check(bank_execute(bank, full_budget-1, nullptr) == GGML_STATUS_FAILED, "unsafe hard cap accepted");
    check(bank_execute(bank, full_budget, expected.data()) == GGML_STATUS_FAILED, "unsafe scored policy accepted");
    check(bank_execute(bank, full_budget, nullptr) == GGML_STATUS_SUCCESS, "affordable wide suffix rejected");
    ggml_backend_synchronize(backend);
    int extra = -1;
    check(bank_finish(bank, &extra) == rows && extra == 2, "wrong sparse width or expert count");
    float got = 0;
    ggml_backend_tensor_get(output, &got, 0, sizeof(got));
    check(got == 6, "wide suffix did not execute");
    check(!bank_extend(bank, sparse.data(), 4), "missing suffix accepted");
    sparse[3] = four;
    check(bank_extend(bank, sparse.data(), 4), "could not add the four-row suffix");
    data.fill(0);
    for (int row = 0; row < rows; ++row) {
        std::fill_n(data.data() + row*experts + row*ranks, ranks, 1.0f);
    }
    ggml_backend_tensor_set(logits, data.data(), 0, sizeof(data));
    for (int keep : {4, 5}) {
        check(bank_execute(bank, (keep-1)*ranks, nullptr) == GGML_STATUS_SUCCESS, "extended plan launch failed");
        ggml_backend_synchronize(backend);
        check(bank_finish(bank, &extra) == keep && extra == (keep-1)*ranks, "extended plan chose the wrong suffix");
        ggml_backend_tensor_get(output, &got, 0, sizeof(got));
        check(got == (keep == 4 ? 9 : 6), "wrong executable after extension");
    }
    bank_destroy(bank);
    ggml_backend_buffer_free(tail_storage);
    ggml_free(tail_ctx);
    cuda_check(cudaFree(device));
    cuda_check(cudaStreamDestroy(stream));
    ggml_backend_buffer_free(storage);
    ggml_free(ctx);
    ggml_backend_free(backend);
    std::puts("cumulative CUDA router: PASS");
}
