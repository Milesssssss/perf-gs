// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

#ifndef TRAINER_FIXED_POINT_SLANG
#define TRAINER_FIXED_POINT_SLANG

// The optional int32 path matches upstream's fixed-point scales. It trades
// gradient resolution and range for 32-bit storage and native 32-bit atomics.
// Native Metal keeps the full-range int64 path unless explicitly requested.
#ifndef FIXED_POINT_INT32
#define FIXED_POINT_INT32 0
#endif
#if FIXED_POINT_INT32
typealias fixed_t = int;
static const float FIXED_SCALE = 4096.0;
// Removal scores are squared RGB energy, with a scale independent of gradients.
static const float REMOVAL_COST_SCALE = 16384.0;
#else
typealias fixed_t = int64_t;
static const float FIXED_SCALE = 65536.0;
static const float REMOVAL_COST_SCALE = 1073741824.0;
#endif
static const float FIXED_INV_SCALE = 1.0 / FIXED_SCALE;
// Eta maxima use uint32 InterlockedMax in both modes; do not change their units.
static const float ETA_FIXED_SCALE = 65536.0;

fixed_t toFixed(float value) { return fixed_t(value * FIXED_SCALE); }
float fromFixed(fixed_t value) { return float(value) * FIXED_INV_SCALE; }

// int64 atomic add. Vulkan and D3D12 keep a single InterlockedAdd. Metal has no 64-bit
// atomic add on any Apple GPU (only min/max on M3+), so the sum is two little-endian
// 32-bit atomic adds with the carry taken from each add's returned low word. Integer
// addition is associative, and that carry identity matches a native int64 add, including
// a negative addend's two's-complement high half. Callers never read the accumulator in
// the same dispatch, so the split update is not observed half-written.
[ForceInline]
void atomicAddFixed(RWStructuredBuffer<fixed_t> buf, uint index, fixed_t delta)
{
#if FIXED_POINT_INT32
    InterlockedAdd(buf[index], delta);
#else
    __target_switch
    {
    case metal:
        __intrinsic_asm R"(
        do {
            device atomic_uint* p = ((device atomic_uint*)($0)) + ((uint)($1) * 2u);
            ulong bits = as_type<ulong>((long)($2));
            uint lo = (uint)bits;
            uint hi = (uint)(bits >> 32);
            uint old = atomic_fetch_add_explicit(p, lo, memory_order_relaxed);
            uint carry = (old + lo < old) ? 1u : 0u;
            atomic_fetch_add_explicit(p + 1, hi + carry, memory_order_relaxed);
        } while (0)
        )";
    default:
        InterlockedAdd(buf[index], delta);
    }
#endif
}

#endif // TRAINER_FIXED_POINT_SLANG
