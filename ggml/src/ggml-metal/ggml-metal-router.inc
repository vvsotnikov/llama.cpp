// The regular Metal op encoder sends its normal binding and dispatch messages
// to this recorder once per graph geometry. No target kernels run at capture.
#import "ggml-metal-router.h"

@interface GGMLRouterCommand : NSObject {
@public
    id<MTLComputePipelineState> pipeline;
    NSDictionary *buffers, *bytes, *lengths;
    MTLSize grid, threads;
    BOOL barrier;
}
@end
@implementation GGMLRouterCommand
- (void)dealloc {
    [pipeline release]; [buffers release]; [bytes release]; [lengths release]; [super dealloc];
}
@end

@interface GGMLRouterRecorder : NSObject {
@public
    NSMutableArray *commands;
    NSMutableDictionary *buffers, *bytes, *lengths;
    id<MTLComputePipelineState> pipeline;
}
@end
@implementation GGMLRouterRecorder
- (id)init {
    if ((self = [super init])) {
        commands = [NSMutableArray new]; buffers = [NSMutableDictionary new];
        bytes = [NSMutableDictionary new]; lengths = [NSMutableDictionary new];
    }
    return self;
}
- (id)computeCommandEncoder { return self; }
- (id)computeCommandEncoderWithDispatchType:(MTLDispatchType)type { (void)type; return self; }
- (void)setComputePipelineState:(id<MTLComputePipelineState>)p { pipeline = p; }
- (void)setBuffer:(id<MTLBuffer>)b offset:(NSUInteger)o atIndex:(NSUInteger)i {
    [bytes removeObjectForKey:@(i)];
    if (b) buffers[@(i)] = @[b,@(o)];
    else [buffers removeObjectForKey:@(i)];
}
- (void)setBytes:(const void *)ptr length:(NSUInteger)size atIndex:(NSUInteger)i {
    [buffers removeObjectForKey:@(i)];
    bytes[@(i)] = [NSData dataWithBytes:ptr length:size];
}
- (void)setThreadgroupMemoryLength:(NSUInteger)n atIndex:(NSUInteger)i { lengths[@(i)] = @(n); }
- (void)dispatchThreadgroups:(MTLSize)grid threadsPerThreadgroup:(MTLSize)threads {
    GGMLRouterCommand *op = [GGMLRouterCommand new];
    op->pipeline = [pipeline retain]; op->buffers = [buffers copy]; op->bytes = [bytes copy];
    op->lengths = [lengths copy]; op->grid = grid; op->threads = threads;
    [commands addObject:op]; [op release];
}
- (void)memoryBarrierWithScope:(MTLBarrierScope)scope {
    (void)scope;
    GGMLRouterCommand *last = commands.lastObject;
    if (last) last->barrier = YES;
}
- (void)pushDebugGroup:(NSString *)label { (void)label; }
- (void)popDebugGroup {}
- (void)endEncoding {}
- (void)dealloc {
    [commands release]; [buffers release]; [bytes release]; [lengths release]; [super dealloc];
}
@end

struct ggml_router_bank {
    ggml_metal_t ctx;
    id<MTLIndirectCommandBuffer> list;
    id<MTLBuffer> parameters, choice, constants;
    id<MTLComputePipelineState> selector;
    NSMutableArray *tapes;
    NSMutableSet *resources;
    id<MTLResource> *resource_array;
    NSUInteger resource_count, prefix_count;
    id residency;
    struct ggml_metal_buffer_id inputs[8];
};

struct ggml_router_bank * ggml_metal_router_begin(ggml_metal_t ctx, const struct ggml_metal_router_params * p,
        const struct ggml_metal_buffer_id inputs[8]) {
    id<MTLDevice> dev = ggml_metal_device_get_obj(ctx->dev);
    if (![dev supportsFamily:MTLGPUFamilyApple7] || !ctx->use_concurrency || ctx->abort_callback || ctx->has_error) return NULL;
    struct ggml_metal_pipeline_with_params selector = ggml_metal_library_compile_pipeline(
            ggml_metal_device_get_library(ctx->dev), "kernel_qwen4_router_prefix", "kernel_qwen4_router_prefix", NULL);
    id<MTLComputePipelineState> shader = ggml_metal_pipeline_obj(selector.pipeline);
    if (!shader || !shader.supportIndirectCommandBuffers) return NULL;
    struct ggml_router_bank *bank = calloc(1,sizeof(*bank));
    bank->ctx = ctx;
    bank->selector = [shader retain];
    bank->tapes = [NSMutableArray new];
    bank->resources = [NSMutableSet new];
    bank->parameters = [dev newBufferWithBytes:p length:sizeof(*p) options:MTLResourceStorageModeShared];
    bank->choice = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
    memcpy(bank->inputs, inputs, sizeof(bank->inputs));
    if (!bank->parameters || !bank->choice) { ggml_metal_router_destroy(bank); return NULL; }
    return bank;
}

bool ggml_metal_router_record(struct ggml_router_bank *bank, struct ggml_cgraph *graph, bool prefix) {
    @autoreleasepool {
        GGMLRouterRecorder *recorder = [[GGMLRouterRecorder new] autorelease];
        ggml_metal_op_t op = ggml_metal_op_init(bank->ctx->dev, recorder, graph, bank->ctx->finfo, 0,
            ggml_graph_n_nodes(graph), bank->ctx->use_concurrency, false, 0);
        bool success = true;
        for (int i = 0; i < ggml_metal_op_n_nodes(op); ) {
            int encoded = ggml_metal_op_encode(op,i);
            if (encoded <= 0) { success = false; break; }
            i += encoded;
        }
        ggml_metal_op_free(op);
        if (!success || !recorder->commands.count) return false;
        int selectors = 0;
        for (GGMLRouterCommand *cmd in recorder->commands) {
            if (!cmd->pipeline.supportIndirectCommandBuffers) return false;
            if (prefix && [cmd->pipeline.label isEqualToString:@"kernel_topk_moe_f32"]) {
                [cmd->pipeline release]; cmd->pipeline = [bank->selector retain];
                struct ggml_metal_router_params *p = bank->parameters.contents;
                cmd->grid = MTLSizeMake(1,1,1); cmd->threads = MTLSizeMake(32*p->offered,1,1);
                NSMutableDictionary *args = [[cmd->buffers mutableCopy] autorelease];
                args[@5] = @[bank->parameters,@0]; args[@6] = @[bank->choice,@0];
                for (int i=0;i<8;i++) args[@(7+i)] = @[(id)bank->inputs[i].metal,@(bank->inputs[i].offs)];
                [cmd->buffers release]; cmd->buffers = [args copy]; ++selectors;
            }
        }
        if (prefix && selectors != 1) return false;
        [bank->tapes addObject:recorder->commands];
        return true;
    }
}

bool ggml_metal_router_seal(struct ggml_router_bank *bank) {
    @autoreleasepool {
        id<MTLDevice> dev = ggml_metal_device_get_obj(bank->ctx->dev);
        struct ggml_metal_router_params *p = bank->parameters.contents;
        if (bank->tapes.count != p->offered+1) return false;
        NSMutableDictionary *offsets = [NSMutableDictionary dictionary];
        NSUInteger n = 0, constant_bytes = 0;
        for (NSArray *tape in bank->tapes) {
            n += tape.count;
            for (GGMLRouterCommand *op in tape) for (NSData *value in op->bytes.allValues) {
                if (offsets[value] != nil) continue;
                offsets[value] = @(constant_bytes);
                constant_bytes += (value.length + 255) & ~(NSUInteger)255;
            }
        }
        bank->constants = [dev newBufferWithLength:MAX(constant_bytes,256) options:MTLResourceStorageModeShared];
        if (!bank->constants) return false;
        for (NSData *value in offsets) memcpy((char *)bank->constants.contents+[offsets[value] unsignedIntegerValue],
                                             value.bytes,value.length);
        MTLIndirectCommandBufferDescriptor *desc = [[MTLIndirectCommandBufferDescriptor new] autorelease];
        desc.commandTypes = MTLIndirectCommandTypeConcurrentDispatch;
        desc.inheritBuffers = NO; desc.inheritPipelineState = NO; desc.maxKernelBufferBindCount = 31;
        bank->list = [dev newIndirectCommandBufferWithDescriptor:desc maxCommandCount:n options:0];
        if (!bank->list) return false;
        NSMutableDictionary *windows = [NSMutableDictionary dictionary];
        NSUInteger cursor = 0, index = 0;
        for (NSArray *tape in bank->tapes) {
            if (!index) bank->prefix_count = tape.count;
            else { p->ranges[index-1][0] = (uint32_t)cursor; p->ranges[index-1][1] = (uint32_t)tape.count; }
            ++index;
            bool barrier_before = true;
            for (GGMLRouterCommand *op in tape) {
                id<MTLIndirectComputeCommand> cmd = [bank->list indirectComputeCommandAtIndex:cursor++];
                [cmd setComputePipelineState:op->pipeline];
                uint32_t mask = ggml_metal_router_buffer_mask(op->pipeline);
                if (!mask) return false;
                for (NSNumber *key in op->buffers) {
                    if (!(mask & (1u << key.unsignedIntValue))) continue;
                    NSArray *pair = op->buffers[key];
                    id<MTLBuffer> buffer = pair[0]; NSUInteger offset = [pair[1] unsignedIntegerValue];
                    // Indirect buffer offsets have a narrower range than the
                    // ordinary encoder's offsets. Alias large shared weight shards.
                    const NSUInteger span = 1ull<<30;
                    if (offset >= span && buffer.length > 4*span) {
                        if (buffer.storageMode != MTLStorageModeShared) return false;
                        NSUInteger base = offset/span*span;
                        NSArray *identifier = @[buffer,@(base)];
                        id<MTLBuffer> view = windows[identifier];
                        if (!view) {
                            view = [dev newBufferWithBytesNoCopy:(char *)buffer.contents+base
                                    length:MIN(buffer.length-base,2*span) options:MTLResourceStorageModeShared deallocator:nil];
                            if (!view) return false;
                            windows[identifier] = view; [view release];
                        }
                        buffer = view; offset -= base;
                    }
                    [cmd setKernelBuffer:buffer offset:offset atIndex:key.unsignedIntegerValue];
                    [bank->resources addObject:buffer];
                }
                for (NSNumber *key in op->bytes) {
                    if (!(mask & (1u << key.unsignedIntValue)) || op->buffers[key]) continue;
                    [cmd setKernelBuffer:bank->constants offset:[offsets[op->bytes[key]] unsignedIntegerValue]
                                atIndex:key.unsignedIntegerValue];
                }
                for (NSNumber *key in op->lengths) [cmd setThreadgroupMemoryLength:[op->lengths[key] unsignedIntegerValue] atIndex:key.unsignedIntegerValue];
                [cmd concurrentDispatchThreadgroups:op->grid threadsPerThreadgroup:op->threads];
                // The ordinary encoder inserts a fence between dispatches. An
                // indirect command carries the dependency on its consumer.
                if (barrier_before) [cmd setBarrier];
                barrier_before = op->barrier;
            }
        }
        [bank->resources addObject:bank->constants];
        bank->resource_count = bank->resources.count;
        bank->resource_array = calloc(bank->resource_count,sizeof(*bank->resource_array));
        [bank->resources.allObjects getObjects:bank->resource_array range:NSMakeRange(0,bank->resource_count)];
#if __has_include(<Metal/MTLResidencySet.h>)
        if (@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, *)) {
            if (windows.count) {
                MTLResidencySetDescriptor *rd = [[MTLResidencySetDescriptor new] autorelease];
                rd.initialCapacity = bank->resource_count + 1;
                NSError *error = nil;
                bank->residency = [dev newResidencySetWithDescriptor:rd error:&error];
                if (bank->residency) {
                    [bank->residency addAllocations:bank->resource_array count:bank->resource_count];
                    [bank->residency addAllocation:bank->list];
                    [bank->residency commit];
                    [ggml_metal_device_get_queue(bank->ctx->dev) addResidencySet:bank->residency];
                }
            }
        }
#endif
        [bank->tapes removeAllObjects];
        return true;
    }
}

enum ggml_status ggml_metal_router_execute(struct ggml_router_bank *bank, uint32_t budget, const float *values) {
    @autoreleasepool {
        struct ggml_metal_router_params *p = bank->parameters.contents;
        p->budget = values ? (budget >= GGML_ROUTER_PREFIX_EXTENSION ? budget : UINT32_MAX)
                           : MIN(budget, GGML_ROUTER_PREFIX_EXTENSION - 1);
        if (values) memcpy(p->values,values,p->offered*sizeof(*values));
        memset(bank->choice.contents,0,16);
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(bank->ctx->dev);
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (!enc) return GGML_STATUS_FAILED;
        [enc useResources:bank->resource_array count:bank->resource_count usage:MTLResourceUsageRead|MTLResourceUsageWrite];
        [enc executeCommandsInBuffer:bank->list withRange:NSMakeRange(0,bank->prefix_count)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc executeCommandsInBuffer:bank->list indirectBuffer:bank->choice indirectBufferOffset:0];
        [enc endEncoding];
        [cb commit];
        [bank->ctx->cmd_bufs_ext addObject:cb]; bank->ctx->cmd_buf_last = [cb retain];
        return GGML_STATUS_SUCCESS;
    }
}
int ggml_metal_router_finish(const struct ggml_router_bank *bank, int *extra) {
    const uint32_t *choice = bank->choice.contents;
    *extra = choice[3];
    return choice[2];
}
void ggml_metal_router_destroy(struct ggml_router_bank *bank) {
    if (!bank) return;
#if __has_include(<Metal/MTLResidencySet.h>)
    if (@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, *)) {
        if (bank->residency) {
            [ggml_metal_device_get_queue(bank->ctx->dev) removeResidencySet:bank->residency];
            [bank->residency release];
        }
    }
#endif
    [bank->list release]; [bank->parameters release]; [bank->choice release]; [bank->constants release];
    [bank->selector release]; [bank->resources release]; [bank->tapes release];
    free(bank->resource_array); free(bank);
}
