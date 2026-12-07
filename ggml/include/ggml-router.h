#pragma once
#include "ggml-backend.h"

// With a values array, each bound limits the cumulative union outside the anchor.
#define GGML_ROUTER_PREFIX_LIMITS (UINT32_MAX - 1u)
// Bound the increase in that same cumulative union between consecutive prefixes.
#define GGML_ROUTER_PREFIX_EXTENSION (UINT32_MAX - 2u)
// Hard budget in values[0]. Report the retained and first unaffordable unions in bytes 0 and 1.
#define GGML_ROUTER_PREFIX_FEEDBACK (UINT32_MAX - 3u)
// Per-row cumulative bounds as for PREFIX_LIMITS. For diagnostics, encode the union
// increase of each proposal in successive four-bit fields of the existing result.
#define GGML_ROUTER_PREFIX_CURVE (UINT32_MAX - 4u)
// Retain the longest prefix whose own cumulative demand fits its bound.
#define GGML_ROUTER_PREFIX_LONGEST (UINT32_MAX - 5u)

// A prefix always includes the anchor. A cumulative bound through proposal j
// cannot be exceeded when it covers j * top_k new experts. An extension adds
// at most top_k. Unconstrained value scoring can choose any physical width.
static inline int ggml_router_first_width(int offered, uint32_t top_k, uint32_t budget, const float * values) {
    if (values && budget == GGML_ROUTER_PREFIX_FEEDBACK) {
        if (!(values[0] >= 0 && values[0] <= 56)) return 1;
        budget = (uint32_t)values[0];
        values = NULL;
    }
    if (!values) {
        const uint32_t guaranteed = budget / top_k;
        return guaranteed < (uint32_t) (offered - 1) ? 1 + (int) guaranteed : offered;
    }
    if (budget == GGML_ROUTER_PREFIX_LONGEST) {
        for (int row = offered - 1; row >= 1; --row) {
            if (values[row] >= (float) ((uint32_t) row * top_k)) return row + 1;
        }
        return 1;
    }
    if (budget != GGML_ROUTER_PREFIX_EXTENSION && budget != GGML_ROUTER_PREFIX_LIMITS && budget != GGML_ROUTER_PREFIX_CURVE) {
        return 1;
    }
    for (int row = 1; row < offered; ++row) {
        const uint32_t max_extra = budget == GGML_ROUTER_PREFIX_EXTENSION ? top_k : (uint32_t) row * top_k;
        if (!(values[row] >= (float) max_extra)) {
            return row;
        }
    }
    return offered;
}

// Optional single-device Qwen4 verification procedures. The last graph is the
// ordinary wide suffix. The other allocated graphs specialize its row count.
// A backend advertising ggml_router_create_sparse also accepts leading null
// suffixes for widths proved unreachable under a hard budget.
// Tensors and their storage outlive the plan. Call finish after synchronizing
// the backend and before launching another offer in the same context.
struct ggml_router_bank;
typedef struct ggml_router_bank * (*ggml_router_create_fn)(ggml_backend_t backend,
        struct ggml_cgraph * prefix, struct ggml_cgraph * const * suffix, int offered, int kv_extent);
// On an idle bank, install the missing consecutive widths down to first_width.
// The last array entry still identifies the original wide graph.
typedef bool (*ggml_router_extend_fn)(struct ggml_router_bank * bank, struct ggml_cgraph * const * suffix, int first_width);
typedef enum ggml_status (*ggml_router_execute_fn)(struct ggml_router_bank * bank, uint32_t budget, const float * values);
typedef int (*ggml_router_finish_fn)(const struct ggml_router_bank * bank, int * extra);
typedef void (*ggml_router_destroy_fn)(struct ggml_router_bank * bank);
