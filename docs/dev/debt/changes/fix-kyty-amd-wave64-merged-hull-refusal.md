# kyty

## add Functional

- [Merged hull draws](../../../core/kyty/graphics/host_gpu/renderer/pipeline/pipelineCache.cpp) on the AMD proprietary Vulkan driver with a reported 64-lane host subgroup are refused: two RDNA2 Windows devices produced zero pixels where the same synthetic draw passed on NVIDIA. The guard does not establish whether subgroup width or cross-invocation output reads cause the failure. The split hull path remains available. Closes when: a corrected merged lowering passes the draw fixture on those AMD devices and on another wave64 driver with validation enabled.
