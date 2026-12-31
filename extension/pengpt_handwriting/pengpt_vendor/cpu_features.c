// Convert to Handwriting, Apache-2.0.
// Compile for baseline x86-64. Never execute an AVX instruction to probe for it.
#include <cpuid.h>
#include <immintrin.h>
#include <stdint.h>

__attribute__((target("xsave")))
static uint64_t enabled_state(void) {
    return _xgetbv(0);
}

// Bit 0: PenGPT AVX2/FMA. Bit 1: InkSight AVX-512 BF16.
__declspec(dllexport) unsigned pengpt_cpu_features(void) {
    unsigned a, b, c, d;
    if (__get_cpuid_max(0, 0) < 7) return 0;
    __cpuid(1, a, b, c, d);
    const unsigned required = bit_FMA | bit_OSXSAVE | bit_AVX;
    if ((c & required) != required) return 0;
    uint64_t state = enabled_state();
    if ((state & 0x6) != 0x6) return 0;  // XMM, YMM
    __cpuid_count(7, 0, a, b, c, d);
    if (!(b & bit_AVX2)) return 0;
    const unsigned wide = bit_AVX512F | bit_AVX512BW | bit_AVX512VL | bit_AVX512DQ | bit_AVX512CD;
    if (a < 1 || (b & wide) != wide || (state & 0xe6) != 0xe6) return 1;  // opmask, ZMM
    __cpuid_count(7, 1, a, b, c, d);
    return (a & (1u << 5)) ? 3 : 1;  // AVX512_BF16
}
