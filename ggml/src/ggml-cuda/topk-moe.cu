#include "ggml-cuda/common.cuh"
#include "ggml.h"
#include "topk-moe.cuh"
#include "ggml-router.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <new>
#include <memory>
#include <initializer_list>

// Kernel config struct - passed by value to CUDA kernel
struct topk_moe_config {
    bool  use_sigmoid;
    bool  use_sqrt_softplus;
    bool  with_norm;
    bool  delayed_softmax;
    int   n_groups;
    int   n_group_used;
    float norm_bias;
};

// Warp-local softmax used for both the pre-top-k logits and the post-top-k delayed path.
template <int experts_per_thread, bool use_limit>
__device__ void softmax_warp_inplace(float (&vals)[experts_per_thread], const int limit, const int lane) {
    float max_val = -INFINITY;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * warp_size;
        const bool active = !use_limit || (idx < limit);
        if (active) {
            max_val = max(max_val, vals[i]);
        }
    }

    max_val = warp_reduce_max<warp_size>(max_val);

    float sum = 0.f;

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * warp_size;
        const bool active = !use_limit || (idx < limit);
        if (active) {
            const float val = expf(vals[i] - max_val);
            vals[i]         = val;
            sum += val;
        } else {
            vals[i] = 0.f;
        }
    }

    sum = warp_reduce_sum<warp_size>(sum);

    const float inv_sum = 1.0f / sum;

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * warp_size;
        const bool active = !use_limit || (idx < limit);
        if (active) {
            vals[i] *= inv_sum;
        }
    }
}

template <int experts_per_thread, bool use_limit>
__device__ void sigmoid_warp_inplace(float (&vals)[experts_per_thread], const int limit, const int lane) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * warp_size;
        const bool active = !use_limit || (idx < limit);
        vals[i]           = active ? 1.f / (1.f + expf(-vals[i])) : -INFINITY;
    }
}

template <int experts_per_thread, bool use_limit>
__device__ void sqrt_softplus_warp_inplace(float (&vals)[experts_per_thread], const int limit, const int lane) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * warp_size;
        const bool active = !use_limit || (idx < limit);
        vals[i]           = active ? sqrtf(vals[i] > 20.0f ? vals[i] : log1pf(expf(vals[i]))) : -INFINITY;
    }
}

// Set -inf for experts outside the top n_group_used groups. Group score is the sum of its top-2 experts (DeepSeek V3).
template <int n_experts, int experts_per_thread>
__device__ void group_mask_warp_inplace(float (&vals)[experts_per_thread], const int n_groups, const int n_group_used, const int lane) {
    const int n_per_group = n_experts / n_groups;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    float score = -INFINITY; // lane g holds the score of group g
    for (int g = 0; g < n_groups; g++) {
        float top1 = -INFINITY;
        float top2 = -INFINITY;
#pragma unroll
        for (int i = 0; i < experts_per_thread; i++) {
            if ((i * warp_size + lane) / n_per_group == g) {
                top2 = fmaxf(top2, fminf(top1, vals[i]));
                top1 = fmaxf(top1, vals[i]);
            }
        }
#pragma unroll
        for (int offset = warp_size / 2; offset > 0; offset >>= 1) {
            const float o1 = ggml_cuda_shfl_xor(top1, offset, warp_size);
            const float o2 = ggml_cuda_shfl_xor(top2, offset, warp_size);
            top2 = fmaxf(fminf(top1, o1), fmaxf(top2, o2));
            top1 = fmaxf(top1, o1);
        }
        if (lane == g) {
            score = top1 + top2;
        }
    }

    // rank of each group, lower index wins ties
    int rank = 0;
    for (int g = 0; g < n_groups; g++) {
        const float other = ggml_cuda_shfl(score, g, warp_size);
        rank += other > score || (other == score && g < lane);
    }
    const auto keep = ggml_cuda_ballot(lane < n_groups && rank < n_group_used);

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int g = (i * warp_size + lane) / n_per_group;
        if (g >= n_groups || !((keep >> g) & 1)) {
            vals[i] = -INFINITY;
        }
    }
}

static __device__ constexpr int calc_experts_per_thread(int n_experts, int warp_size)
{
    if(n_experts <= warp_size) {
        return 1;
    }
    if(n_experts % warp_size == 0) {
        return n_experts / warp_size;
    }
    return n_experts / warp_size + 1;
}

/*
    This kernel does the following:
    1. optionally softmax over the logits per token [n_experts, n_tokens]
    2. argmax reduce over the top-k (n_experts_used) logits
    3. write weights + ids to global memory
    4. optionally normalize the weights or apply softmax over the selected logits

    It is intended as fusion of softmax->top-k->get_rows pipeline for MoE models
*/
template <int n_experts, bool has_bias, bool record_selection = false>
__device__ __forceinline__ void topk_moe_row(const float *         logits,
                              float *               weights,
                              int32_t *             ids,
                              float *               bias,
                              const int             n_rows,
                              const int             n_expert_used,
                              const float           clamp_val,
                              const float           scale_val,
                              const topk_moe_config config, uint32_t * selected = nullptr) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

#if defined(GGML_USE_MUSA)
    // MUSA: every warp of a partially filled block must reach the barrier below.
    const int row = MIN(blockIdx.x * blockDim.y + threadIdx.y, n_rows - 1);
#else
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
#endif // defined(GGML_USE_MUSA)
    if (row >= n_rows) {
        return;
    }

    logits += n_experts * row;
    weights += n_expert_used * row;
    ids += n_experts * row;

    constexpr int experts_per_thread = calc_experts_per_thread(n_experts, warp_size);

    float wt[experts_per_thread];

    // Initialize all slots to -INFINITY
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        wt[i] = -INFINITY;
    }

    ggml_cuda_pdl_sync();
#pragma unroll
    for (int i = 0; i < n_experts; i += warp_size) {
        const int expert  = i + threadIdx.x;
        wt[i / warp_size] = (n_experts % warp_size == 0 || expert < n_experts) ? logits[expert] : -INFINITY;
    }

    // Weights and IDs can alias logits, so wait until every row in the block reads its logits.
    __syncthreads();

    if (!config.delayed_softmax) {
        if (config.use_sigmoid) {
           sigmoid_warp_inplace<experts_per_thread, false>(wt, n_experts, threadIdx.x);
        } else if (config.use_sqrt_softplus) {
           sqrt_softplus_warp_inplace<experts_per_thread, false>(wt, n_experts, threadIdx.x);
        } else {
           softmax_warp_inplace<experts_per_thread, false>(wt, n_experts, threadIdx.x);
        }
    }

    // Sanitize NaN to -FLT_MAX so the iterative argmax produces unique expert IDs.
    // NaN comparisons always return false, which would cause the same expert to be
    // selected repeatedly. -FLT_MAX compares normally and is still excluded by the
    // -INFINITY sentinel used after each selection round.
    // More relevant for the cuBLAS path. See https://github.com/ggml-org/llama.cpp/issues/19659
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        if (__isnanf(wt[i])) {
            wt[i] = -FLT_MAX;
        }
    }

    // selection_wt is only needed when bias is present (selection uses wt + bias)
    // when no bias, we use wt directly for both selection and weight values
    [[maybe_unused]] float selection_wt[has_bias ? experts_per_thread : 1];

    if constexpr (has_bias) {
#pragma unroll
        for (int i = 0; i < experts_per_thread; i++) {
            selection_wt[i] = -INFINITY;
        }
#pragma unroll
        for (int i = 0; i < n_experts; i += warp_size) {
            const int expert = i + threadIdx.x;
            selection_wt[i / warp_size] =
                (n_experts % warp_size == 0 || expert < n_experts) ? wt[i / warp_size] + bias[expert] : -INFINITY;
            if (__isnanf(selection_wt[i / warp_size])) {
                selection_wt[i / warp_size] = -FLT_MAX;
            }
        }
    }

    // without bias, masking wt is safe: the matcher ensures the kept groups hold all used experts
    if (config.n_groups > 0) {
        if constexpr (has_bias) {
            group_mask_warp_inplace<n_experts>(selection_wt, config.n_groups, config.n_group_used, threadIdx.x);
        } else {
            group_mask_warp_inplace<n_experts>(wt, config.n_groups, config.n_group_used, threadIdx.x);
        }
    }

    //at this point, each thread holds either a portion of the softmax distribution
    //or the raw logits. We do the argmax reduce over n_expert_used, each time marking
    //the expert weight as -inf to exclude from the next iteration

    // With a 256-expert router each lane owns eight experts spaced a warp apart.
    // Reuse the winning lane's register before it writes the ordinary expert ID.
    static_assert(!record_selection || (n_experts == 256 && warp_size == 32));
    [[maybe_unused]] uint32_t membership = 0;
    float wt_sum = 0.f;

    float output_weights[experts_per_thread];

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        output_weights[i] = 0.f;
    }

    ggml_cuda_pdl_lc();
    for (int k = 0; k < n_expert_used; k++) {
        float max_val    = wt[0];
        int   max_expert = threadIdx.x;

        if constexpr (has_bias) {
            float max_val_s = selection_wt[0];

#pragma unroll
            for (int i = 1; i < experts_per_thread; i++) {
                const int expert = threadIdx.x + i * warp_size;
                if ((n_experts % warp_size == 0 || expert < n_experts) && selection_wt[i] > max_val_s) {
                    max_val    = wt[i];
                    max_val_s  = selection_wt[i];
                    max_expert = expert;
                }
            }

#pragma unroll
            for (int mask = warp_size / 2; mask > 0; mask /= 2) {
                const float val    = ggml_cuda_shfl_xor(max_val, mask, warp_size);
                const float val_s  = ggml_cuda_shfl_xor(max_val_s, mask, warp_size);
                const int   expert = ggml_cuda_shfl_xor(max_expert, mask, warp_size);
                if (val_s > max_val_s || (val_s == max_val_s && expert < max_expert)) {
                    max_val    = val;
                    max_val_s  = val_s;
                    max_expert = expert;
                }
            }

            if ((max_expert & (warp_size - 1)) == threadIdx.x) {
                selection_wt[max_expert / warp_size] = -INFINITY;
            }
        } else {
#pragma unroll
            for (int i = 1; i < experts_per_thread; i++) {
                const int expert = threadIdx.x + i * warp_size;
                if ((n_experts % warp_size == 0 || expert < n_experts) && wt[i] > max_val) {
                    max_val    = wt[i];
                    max_expert = expert;
                }
            }

#pragma unroll
            for (int mask = warp_size / 2; mask > 0; mask /= 2) {
                const float val    = ggml_cuda_shfl_xor(max_val, mask, warp_size);
                const int   expert = ggml_cuda_shfl_xor(max_expert, mask, warp_size);
                if (val > max_val || (val == max_val && expert < max_expert)) {
                    max_val    = val;
                    max_expert = expert;
                }
            }

            if ((max_expert & (warp_size - 1)) == threadIdx.x) {
                wt[max_expert / warp_size] = -INFINITY;
            }
        }

        if ((k & (warp_size - 1)) == threadIdx.x) {
            output_weights[k / warp_size] = max_val;
        }

        if ((max_expert & (warp_size - 1)) == threadIdx.x) {
            ids[k] = max_expert;
            if constexpr (record_selection) {
                membership |= 1u << (max_expert / warp_size);
            }
            if (config.with_norm) {
                wt_sum += max_val;
            }
        }
    }

    if constexpr (record_selection) {
        selected[row * warp_size + threadIdx.x] = membership;
    }

    if (config.with_norm) {
        wt_sum              = warp_reduce_sum<warp_size>(wt_sum);
        wt_sum              = max(wt_sum, clamp_val) + config.norm_bias;
        const float inv_sum = 1.0f / wt_sum;

        for (int i = 0; i < experts_per_thread; i++) {
            output_weights[i] *= inv_sum;
        }
    }

    if (config.delayed_softmax) {
        softmax_warp_inplace<experts_per_thread, true>(output_weights, n_expert_used, threadIdx.x);
    }

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int idx = i * warp_size + threadIdx.x;
        if (idx < n_expert_used) {
            weights[idx] = output_weights[i] * scale_val;
        }
    }
}


template <int n_experts, bool has_bias>
__launch_bounds__(TOPK_MOE_ROWS_PER_BLOCK * ggml_cuda_get_physical_warp_size(), 1)
__global__ void topk_moe_cuda(const float *         logits,
                              float *               weights,
                              int32_t *             ids,
                              float *               bias,
                              const int             n_rows,
                              const int             n_expert_used,
                              const float           clamp_val,
                              const float           scale_val,
                              const topk_moe_config config) {
    topk_moe_row<n_experts, has_bias>(logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 12080
static __device__ int visible_pools(const uint16_t * mask, int count) {
    int begin = 0;
    while (begin < count) {
        const int middle = begin + (count - begin)/2;
        if (mask[middle] == 0) {
            begin = middle + 1;
        } else {
            count = middle;
        }
    }
    return begin;
}

static __device__ void trim_qsa_inputs(const ggml_cuda_router_qsa & qsa, int keep, int offered) {
    if (keep == offered) {
        return;
    }
    const int lane = threadIdx.x;
    const int narrow = qsa.new_pool_rows[keep - 1];
    const int wide   = qsa.new_pool_rows[offered - 1];

    // Read all source planes before any lane repacks the same storage.
    const int32_t pos = lane < 4*keep ? qsa.positions[(lane/keep)*offered + lane%keep] : 0;
    int64_t rep = 0;
    int32_t member = 0;
    int32_t pool_pos = 0;
    if (lane < 4*narrow) {
        const int pool = lane/4;
        rep = qsa.new_pool_reps[pool];
        bool omitted = false;
        for (int row = keep; row < offered; ++row) {
            omitted |= rep == qsa.offer_cells[row];
        }
        member   = omitted ? qsa.padding_cell : qsa.new_pool_members[lane];
        pool_pos = omitted ? 0 : qsa.new_pool_positions[(lane%4)*wide + pool];
        if (omitted) {
            rep = qsa.padding_cell;
        }
    }

    int first = 0;
    int last  = 0;
    if (lane == 0) {
        first = visible_pools(qsa.pool_mask + size_t(keep - 1)*qsa.n_pools, qsa.n_pools);
        last  = visible_pools(qsa.pool_mask + size_t(offered - 1)*qsa.n_pools, qsa.n_pools);
    }
    first = __shfl_sync(0xffffffff, first, 0);
    last  = __shfl_sync(0xffffffff, last, 0);
    __syncwarp();

    if (lane < 4*keep) {
        qsa.positions[lane] = pos;
    }
    if (lane < 4*narrow) {
        qsa.new_pool_members[lane] = member;
        qsa.new_pool_positions[(lane%4)*narrow + lane/4] = pool_pos;
        if (lane%4 == 0) {
            qsa.new_pool_reps[lane/4] = rep;
        }
    }
    for (int i = lane; i < (last - first)*4; i += warpSize) {
        qsa.pool_members[4*first + i] = qsa.missing_cell;
        if (i%4 == 0) {
            qsa.pool_cells[first + i/4] = qsa.offer_cells[0];
        }
    }
    __syncwarp();
}

// Each resident warp owns one offered row. The first warp selects the suffix.
template<bool with_qsa, bool with_values = false>
static __global__ void topk_moe_prefix_cuda(const float * logits, float * weights, int32_t * ids, float * bias,
                                            int n_rows, int n_expert_used, float clamp_val, float scale_val,
                                            topk_moe_config config, const uint32_t * budget, uint32_t * retained,
                                            const cudaGraphExec_t * suffix, ggml_cuda_router_qsa qsa, const float * values, uint32_t * selected_cost) {
    __shared__ uint32_t selected[TOPK_MOE_ROWS_PER_BLOCK * 32];
    topk_moe_row<256, false, true>(logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val,
                                  config, selected);
    __syncthreads();
    if (threadIdx.y != 0) {
        return;
    }
    const uint32_t anchor = selected[threadIdx.x];
    uint32_t added = 0;
    const unsigned limit = *budget;
    const bool feedback = with_values && limit == GGML_ROUTER_PREFIX_FEEDBACK;
    const unsigned hard_limit = feedback ? unsigned(values[0]) : limit;
    unsigned next_cost = (n_rows - 1) * n_expert_used;
    const bool compare_values = with_values && limit == UINT32_MAX;
    const bool prefix_limits = with_values && limit >= GGML_ROUTER_PREFIX_EXTENSION;
    const bool extension = with_values && limit == GGML_ROUTER_PREFIX_EXTENSION;
    const bool longest = with_values && limit == GGML_ROUTER_PREFIX_LONGEST;
    int keep = compare_values || longest ? 1 : n_rows;
    unsigned cost = 0, packed_curve = 0;
    float best = compare_values ? values[0] : 0.0f;
    for (int row = 1; row < n_rows; ++row) {
        added |= selected[row * 32 + threadIdx.x] & ~anchor;
        const unsigned extra = warp_reduce_sum(__popc(added));
        if (with_values && limit == GGML_ROUTER_PREFIX_CURVE) {
            // Continue measuring the union after the first rejection. Its
            // suffix choice stays fixed from the first unaffordable prefix.
            packed_curve |= (extra - cost) << (4 * (row - 1));
            if (keep == n_rows && float(extra) > values[row]) keep = row;
            cost = extra;
        } else if (longest) {
            if (float(extra) <= values[row]) { keep = row + 1; cost = extra; }
        } else if (compare_values) {
            const float net = values[row] - extra;
            if (net > best) {
                keep = row + 1;
                cost = extra;
                best = net;
            }
        } else {
            const unsigned charged = extension ? extra - cost : extra;
            if (prefix_limits ? float(charged) > values[row] : extra > hard_limit) {
                next_cost = extra;
                keep = row;
                break;
            }
            cost = extra;
        }
    }
    if constexpr (with_values) {
        if (threadIdx.x == 0) *selected_cost = limit == GGML_ROUTER_PREFIX_CURVE ? packed_curve : feedback ? cost | (next_cost << 8) : cost;
    }
    if constexpr (with_qsa) {
        trim_qsa_inputs(qsa, keep, n_rows);
    }
    if (threadIdx.x == 0) {
        // The tail starts after all boundary work and completes before the
        // parent graph retires. Zero is reserved for a failed device launch.
        *retained = cudaGraphLaunch(suffix[keep - 1], cudaStreamGraphTailLaunch) == cudaSuccess ? keep : 0;
    }
}

static cudaError_t ggml_cuda_bind_router_prefix(cudaGraphNode_t node, int offered, const uint32_t * budget,
                                         uint32_t * retained, const cudaGraphExec_t * suffix, const ggml_cuda_router_qsa * qsa,
                                         const float * values, uint32_t * selected_cost) {
    cudaKernelNodeParams params{};
    cudaError_t status = cudaGraphKernelNodeGetParams(node, &params);
    if (status != cudaSuccess) {
        return status;
    }
    // Captured graph functions may be returned as either host stubs or
    // kernel handles. Check the actual specialization before inspecting its ABI.
    const char * actual = nullptr;
    const char * expected = nullptr;
    status = cudaFuncGetName(&actual, params.func);
    if (status != cudaSuccess) {
        return status;
    }
    status = cudaFuncGetName(&expected, reinterpret_cast<const void *>(topk_moe_cuda<256, false>));
    if (status != cudaSuccess) {
        return status;
    }
    if (strcmp(actual, expected) != 0 || !params.kernelParams ||
        offered < 1 || offered > TOPK_MOE_ROWS_PER_BLOCK || !budget || !retained || !suffix ||
        params.gridDim.x != 1 || params.gridDim.y != 1 || params.gridDim.z != 1 ||
        params.blockDim.x != 32 || params.blockDim.y != TOPK_MOE_ROWS_PER_BLOCK || params.blockDim.z != 1 ||
        *static_cast<const int *>(params.kernelParams[4]) != offered ||
        *static_cast<const int *>(params.kernelParams[5]) != 8) {
        return cudaErrorInvalidValue;
    }
    ggml_cuda_router_qsa layout = qsa ? *qsa : ggml_cuda_router_qsa{};
    void * args[15];
    std::copy_n(params.kernelParams, 9, args);
    args[9] = &budget;
    args[10] = &retained;
    args[11] = &suffix;
    args[12] = &layout;
    args[13] = &values;
    args[14] = &selected_cost;
    params.func = values ? reinterpret_cast<void *>(topk_moe_prefix_cuda<true, true>) : qsa ? reinterpret_cast<void *>(topk_moe_prefix_cuda<true>) :
                        reinterpret_cast<void *>(topk_moe_prefix_cuda<false>);
    // Inactive warps could leave topk_moe_row before its logits/IDs alias fence
    // and meet the outer membership fence. Launch exactly the validated rows.
    params.blockDim.y = offered;
    params.kernelParams = args;
    return cudaGraphKernelNodeSetParams(node, &params);
}

struct ggml_cuda_router_plan {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    std::array<cudaGraphExec_t, TOPK_MOE_ROWS_PER_BLOCK> tails{};
    cudaGraphExec_t * table = nullptr;
    int offered = 0;

    ~ggml_cuda_router_plan() {
        if (exec) cudaGraphExecDestroy(exec);
        if (graph) cudaGraphDestroy(graph);
        for (auto tail : tails) {
            if (tail) cudaGraphExecDestroy(tail);
        }
        if (table) cudaFree(table);
    }
};

// Install only missing executables. The shared table has a stable address in
// the parent graph. Previously installed widths keep their executable handles.
static cudaError_t install_router_tails(ggml_cuda_router_plan * plan, const cudaGraph_t * suffix,
                                        int begin, int end, bool upload_parent, cudaStream_t stream) {
    if (!plan || !suffix || begin < 0 || begin >= end || end > plan->offered) return cudaErrorInvalidValue;
    ggml_cuda_router_plan pending;
    auto table = plan->tails;
    for (int i = begin; i < end; ++i) {
        if (table[i] || !suffix[i]) return cudaErrorInvalidValue;
        const auto status = cudaGraphInstantiate(&pending.tails[i], suffix[i], cudaGraphInstantiateFlagDeviceLaunch);
        if (status != cudaSuccess) return status;
        table[i] = pending.tails[i];
    }
    cudaError_t status = cudaSuccess;
    for (int i = begin; i < end && status == cudaSuccess; ++i) status = cudaGraphUpload(pending.tails[i], stream);
    if (status == cudaSuccess && upload_parent) status = cudaGraphUpload(plan->exec, stream);
    if (status == cudaSuccess) {
        status = cudaMemcpyAsync(plan->table, table.data(), plan->offered * sizeof(table[0]), cudaMemcpyHostToDevice, stream);
    }
    const cudaError_t done = cudaStreamSynchronize(stream);
    if (status != cudaSuccess) return status;
    if (done != cudaSuccess) return done;
    for (int i = begin; i < end; ++i) std::swap(plan->tails[i], pending.tails[i]);
    return cudaSuccess;
}

cudaError_t ggml_cuda_router_plan_add_tails(ggml_cuda_router_plan * plan, const cudaGraph_t * suffix,
        int begin, int end, cudaStream_t stream) {
    return install_router_tails(plan, suffix, begin, end, false, stream);
}

static cudaError_t create_router_plan(cudaGraph_t prefix, cudaGraphNode_t router, const cudaGraph_t * suffix,
                                      int offered, const uint32_t * budget, uint32_t * retained,
                                      const ggml_cuda_router_qsa * qsa, cudaStream_t stream,
                                      ggml_cuda_router_plan ** plan, cudaGraphExec_t * executable,
                                      const float * values = nullptr, uint32_t * selected_cost = nullptr, int first_width = 1) {
    if (!plan || !executable) return cudaErrorInvalidValue;
    *plan = nullptr;
    *executable = nullptr;
    if (!prefix || !router || !suffix || !budget || !retained || first_width < 1 || first_width > offered || offered > TOPK_MOE_ROWS_PER_BLOCK) {
        return cudaErrorInvalidValue;
    }
    if (qsa) {
        if (!qsa->positions || !qsa->new_pool_positions || !qsa->new_pool_members || !qsa->new_pool_reps ||
            !qsa->pool_cells || !qsa->pool_members || !qsa->offer_cells || !qsa->pool_mask ||
            qsa->n_pools < 1 || qsa->missing_cell < 1 || qsa->padding_cell < 0 ||
            qsa->padding_cell >= qsa->missing_cell) {
            return cudaErrorInvalidValue;
        }
        int previous = 0;
        for (int i = first_width - 1; i < offered; ++i) {
            const int count = qsa->new_pool_rows[i];
            if (count < 1 || count < previous || count > (i + 1)/4 + 1) return cudaErrorInvalidValue;
            previous = count;
        }
    }
    std::unique_ptr<ggml_cuda_router_plan> result(new (std::nothrow) ggml_cuda_router_plan);
    if (!result) return cudaErrorMemoryAllocation;
    const auto flags = cudaGraphInstantiateFlagDeviceLaunch;
    cudaError_t status = cudaGraphClone(&result->graph, prefix);
    if (status != cudaSuccess) return status;
    cudaGraphNode_t copy = nullptr;
    status = cudaGraphNodeFindInClone(&copy, router, result->graph);
    if (status != cudaSuccess) return status;
    const size_t bytes = offered * sizeof(cudaGraphExec_t);
    status = cudaMalloc(&result->table, bytes);
    if (status != cudaSuccess) return status;
    status = ggml_cuda_bind_router_prefix(copy, offered, budget, retained, result->table, qsa, values, selected_cost);
    if (status != cudaSuccess) return status;
    result->offered = offered;
    status = cudaGraphInstantiate(&result->exec, result->graph, flags);
    if (status != cudaSuccess) return status;
    status = install_router_tails(result.get(), suffix, first_width - 1, offered, true, stream);
    if (status != cudaSuccess) return status;
    *executable = result->exec;
    *plan = result.release();
    return cudaSuccess;
}

cudaError_t ggml_cuda_router_plan_create(cudaGraph_t prefix, cudaGraphNode_t router, const cudaGraph_t * suffix,
                                         int offered, const uint32_t * budget, uint32_t * retained, cudaStream_t stream,
                                         ggml_cuda_router_plan ** plan, cudaGraphExec_t * executable) {
    return create_router_plan(prefix, router, suffix, offered, budget, retained, nullptr, stream, plan, executable);
}

cudaError_t ggml_cuda_router_plan_create_qsa(cudaGraph_t prefix, cudaGraphNode_t router, const cudaGraph_t * suffix,
                                             int offered, const uint32_t * budget, uint32_t * retained,
                                             const ggml_cuda_router_qsa * qsa, cudaStream_t stream,
                                             ggml_cuda_router_plan ** plan, cudaGraphExec_t * executable) {
    if (!qsa) return cudaErrorInvalidValue;
    return create_router_plan(prefix, router, suffix, offered, budget, retained, qsa, stream, plan, executable);
}

cudaError_t ggml_cuda_router_plan_create_values(cudaGraph_t prefix, cudaGraphNode_t router, const cudaGraph_t * suffix,
            int offered, const uint32_t * budget, uint32_t * retained, const ggml_cuda_router_qsa * qsa,
            cudaStream_t stream, ggml_cuda_router_plan ** plan, cudaGraphExec_t * executable,
            const float * values, uint32_t * selected_cost) {
    return ggml_cuda_router_plan_create_bank(prefix, router, suffix, offered, 1, budget, retained, qsa, stream, plan, executable, values, selected_cost);
}

cudaError_t ggml_cuda_router_plan_create_bank(cudaGraph_t prefix, cudaGraphNode_t router, const cudaGraph_t * suffix,
            int offered, int first_width, const uint32_t * budget, uint32_t * retained, const ggml_cuda_router_qsa * qsa,
            cudaStream_t stream, ggml_cuda_router_plan ** plan, cudaGraphExec_t * executable,
            const float * values, uint32_t * selected_cost) {
    if (!qsa || !values || !selected_cost) return cudaErrorInvalidValue;
    return create_router_plan(prefix, router, suffix, offered, budget, retained, qsa, stream, plan, executable, values, selected_cost, first_width);
}

void ggml_cuda_router_plan_destroy(ggml_cuda_router_plan * plan) {
    delete plan;
}
#endif

template<bool has_bias>
static void launch_topk_moe_cuda(ggml_backend_cuda_context & ctx,
                                 const float *               logits,
                                 float *                     weights,
                                 int32_t *                   ids,
                                 float *                     bias,
                                 const int                   n_rows,
                                 const int                   n_expert,
                                 const int                   n_expert_used,
                                 const float                 clamp_val,
                                 const float                 scale_val,
                                 const topk_moe_config       config) {
    GGML_ASSERT(!(config.with_norm && config.delayed_softmax) &&
                "delayed softmax is not supported with weight normalization");
    const int    rows_per_block = TOPK_MOE_ROWS_PER_BLOCK;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    dim3         grid_dims((n_rows + rows_per_block - 1) / rows_per_block, 1, 1);
    dim3         block_dims(warp_size, rows_per_block, 1);
    cudaStream_t stream = ctx.stream();
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);

    switch (n_expert) {
        case 1:
            ggml_cuda_kernel_launch(topk_moe_cuda<1, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 2:
            ggml_cuda_kernel_launch(topk_moe_cuda<2, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 4:
            ggml_cuda_kernel_launch(topk_moe_cuda<4, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 8:
            ggml_cuda_kernel_launch(topk_moe_cuda<8, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 16:
            ggml_cuda_kernel_launch(topk_moe_cuda<16, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 32:
            ggml_cuda_kernel_launch(topk_moe_cuda<32, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 64:
            ggml_cuda_kernel_launch(topk_moe_cuda<64, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 128:
            ggml_cuda_kernel_launch(topk_moe_cuda<128, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 256:
            ggml_cuda_kernel_launch(topk_moe_cuda<256, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 288: // StepFun 3.7
            ggml_cuda_kernel_launch(topk_moe_cuda<288, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 384: // DeepSeek V4.1
            ggml_cuda_kernel_launch(topk_moe_cuda<384, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 512:
            ggml_cuda_kernel_launch(topk_moe_cuda<512, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 576:
            ggml_cuda_kernel_launch(topk_moe_cuda<576, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        default:
            GGML_ASSERT(false && "fatal error");
    }
}

void ggml_cuda_op_topk_moe(ggml_backend_cuda_context &     ctx,
                           const ggml_tensor *             logits,
                           ggml_tensor *                   weights,
                           ggml_tensor *                   ids,
                           const ggml_tensor *             denom,
                           const ggml_tensor *             scale,
                           const ggml_tensor *             bias,
                           const ggml_cuda_topk_moe_args & args) {
    GGML_ASSERT(logits->type == GGML_TYPE_F32);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(ids->type == GGML_TYPE_I32);

    const int n_experts = logits->ne[0];
    const int n_rows    = logits->ne[1];

    const float * logits_d  = (const float *) logits->data;
    float *       weights_d = (float *) weights->data;
    int32_t *     ids_d     = (int32_t *) ids->data;
    float *       bias_d    = bias ? (float *) bias->data : nullptr;

    float scale_val = scale ? ggml_get_op_params_f32(scale, 0) : 1.0f;

    GGML_ASSERT(ids->nb[1] / ggml_type_size(ids->type) == (size_t) n_experts);

    const int n_expert_used = weights->ne[1];

    const bool with_norm = denom != nullptr;

    // the sum is clamped from below (CLAMP) or gets an additive bias (SCALE with scale 1)
    float clamp_val = -INFINITY;
    float norm_bias = 0.0f;
    if (denom && denom->op == GGML_OP_SCALE) {
        norm_bias = ggml_get_op_params_f32(denom, 1);
    } else if (denom) {
        clamp_val = ggml_get_op_params_f32(denom, 0);
    }

    topk_moe_config config;
    config.use_sigmoid       = args.sigmoid;
    config.use_sqrt_softplus = args.sqrt_softplus;
    config.with_norm         = with_norm;
    config.delayed_softmax   = args.delayed_softmax;
    config.n_groups          = args.n_groups;
    config.n_group_used      = args.n_group_used;
    config.norm_bias         = norm_bias;

    if (bias) {
        launch_topk_moe_cuda<true>(ctx, logits_d, weights_d, ids_d, bias_d, n_rows, n_experts, n_expert_used, clamp_val,
                             scale_val, config);
    } else {
        launch_topk_moe_cuda<false>(ctx, logits_d, weights_d, ids_d, bias_d, n_rows, n_experts, n_expert_used, clamp_val,
                             scale_val, config);
    }
}

bool ggml_cuda_should_use_topk_moe(const ggml_tensor * gating_op,
                                   const ggml_tensor * weights,
                                   const ggml_tensor * logits,
                                   const ggml_tensor * ids) {
    // must match an instantiation of launch_topk_moe_cuda: a power of 2 up to 512,
    // or one of the non-power-of-2 expert counts of supported models
    const int n_expert = ids->nb[1] / ids->nb[0];
    if (((n_expert & (n_expert - 1)) != 0 || n_expert > 512) && n_expert != 288 && n_expert != 384 && n_expert != 576) {
        return false;
    }

    if (!ggml_is_contiguous(weights) || !ggml_is_contiguous(logits)) {
        return false;
    }

    // the fused kernel reads and writes F32 only
    if (weights->type != GGML_TYPE_F32 || logits->type != GGML_TYPE_F32) {
        return false;
    }

    if (gating_op->op == GGML_OP_SOFT_MAX) {
        const ggml_tensor * softmax  = gating_op;
        float               scale    = 1.0f;
        float               max_bias = 0.0f;

        memcpy(&scale, (const float *) softmax->op_params + 0, sizeof(float));
        memcpy(&max_bias, (const float *) softmax->op_params + 1, sizeof(float));

        if (!ggml_is_contiguous(softmax->src[0])) {
            return false;
        }

        if (scale != 1.0f || max_bias != 0.0f) {
            return false;
        }

        // don't fuse when masks or sinks are present
        if (softmax->src[1] || softmax->src[2]) {
            return false;
        }
    } else if (gating_op->op == GGML_OP_UNARY) {
        ggml_unary_op op = ggml_get_unary_op(gating_op);

        if (op != GGML_UNARY_OP_SIGMOID && op != GGML_UNARY_OP_SOFTPLUS) {
            return false;
        }
    }

    return true;
}
