// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// A one-time startup check. Argument generation and both indirect kernels must
// execute on the GPU in the same submission; no CPU-known grid is dispatched.

[shader("compute")]
[numthreads(1, 1, 1)]
void prepareIndirectProbe(
    RWStructuredBuffer<uint> dispatch_args,
    RWStructuredBuffer<uint> result)
{
    for (uint i = 0; i < 40; ++i) result[i] = 0u;
    dispatch_args[0] = 0u;
    dispatch_args[1] = 0u;
    dispatch_args[2] = 0u;
    dispatch_args[3] = 3u;
    dispatch_args[4] = 2u;
    dispatch_args[5] = 1u;
    dispatch_args[6] = 2u;
    dispatch_args[7] = 1u;
    dispatch_args[8] = 2u;
}

[shader("compute")]
[numthreads(4, 1, 1)]
void writeIndirectProbe(uint3 tid : SV_DispatchThreadID, RWStructuredBuffer<uint> result)
{
    // 3 x 2 x 1 groups => 12 x 2 x 1 threads.
    if (tid.x >= 12u || tid.y >= 2u || tid.z != 0u) return;
    uint index = tid.x + 12u * tid.y;
    result[index] = 0x1357u + 17u * index;
}

[shader("compute")]
[numthreads(4, 1, 1)]
void finishIndirectProbe(uint3 tid : SV_DispatchThreadID, RWStructuredBuffer<uint> result)
{
    // 2 x 1 x 2 groups => 8 x 1 x 2 threads. This also checks the preceding write.
    if (tid.x >= 8u || tid.y != 0u || tid.z >= 2u) return;
    uint index = tid.x + 8u * tid.z;
    result[24u + index] = result[index] ^ 0x5A5Au;
}
