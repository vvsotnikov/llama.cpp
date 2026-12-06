#pragma once
#include "ggml-backend.h"

// With a values array, each bound limits the cumulative union outside the anchor.
#define GGML_ROUTER_PREFIX_LIMITS (UINT32_MAX - 1u)
// Bound the increase in that same cumulative union between consecutive prefixes.
#define GGML_ROUTER_PREFIX_EXTENSION (UINT32_MAX - 2u)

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
