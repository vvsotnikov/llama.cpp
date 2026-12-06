#pragma once
#include "ggml-router.h"
#include "ggml-metal-context.h"
#include "ggml-metal-device.h"

#ifdef __cplusplus
extern "C" {
#endif

struct ggml_metal_router_params {
    uint32_t budget, offered, pools, missing;
    uint32_t new_rows[8];
    uint32_t ranges[8][2];
    float values[8];
};

struct ggml_router_bank * ggml_metal_router_begin(ggml_metal_t ctx, const struct ggml_metal_router_params * params,
        const struct ggml_metal_buffer_id inputs[8]);
bool ggml_metal_router_record(struct ggml_router_bank * bank, struct ggml_cgraph * graph, bool prefix);
bool ggml_metal_router_seal(struct ggml_router_bank * bank);
enum ggml_status ggml_metal_router_execute(struct ggml_router_bank * bank, uint32_t budget, const float * values);
int ggml_metal_router_finish(const struct ggml_router_bank * bank, int * extra);
void ggml_metal_router_destroy(struct ggml_router_bank * bank);
void * ggml_metal_pipeline_obj(ggml_metal_pipeline_t pipeline);
uint32_t ggml_metal_router_buffer_mask(void * pipeline);
#ifdef __cplusplus
}
#endif
