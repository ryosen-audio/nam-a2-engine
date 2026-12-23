/*
 * Helion A7 extension engine: A2-Full, caller-owned instances.
 *
 * This is the fork extension's C API, mirroring the upstream engines' API
 * style and symbols (nam_a2full_*) without touching the official
 * engines/{simd,cortex-a76,cortex-m7} implementations. Internally it wraps
 * the C++20 backend in nam_a2_helion.hpp:
 *
 *   - f32 path: Helion's portable scalar / ARMv7 NEON kernels;
 *   - INT16 hybrid precision and dual-core layer pipeline are available
 *     through the optional C++ extension API (nam_a2_helion.hpp).
 *
 * Memory: the caller places weights, instance and ring state. Zero heap
 * allocation; process is real-time safe.
 */
#ifndef NAM_A2HELION_A2FULL_H
#define NAM_A2HELION_A2FULL_H

#include <stdint.h>

#include "nam_a2_helion_geometry.h"

#ifdef __cplusplus
extern "C" {
#endif

#define NAM_A2FULL_API_VERSION 2

#ifndef NAM_A2FULL_MAX_BUFFER_SIZE
#define NAM_A2FULL_MAX_BUFFER_SIZE 64
#endif

#ifndef NAM_WEIGHTS
#define NAM_WEIGHTS
#endif
#ifndef NAM_ALIGNED
  #if defined(__GNUC__) || defined(__clang__)
    #define NAM_ALIGNED(n) __attribute__((aligned(n)))
  #else
    #define NAM_ALIGNED(n)
  #endif
#endif

#define NAM_A2FULL_IN_CHANNELS 1
#define NAM_A2FULL_OUT_CHANNELS 1
#define NAM_A2FULL_SAMPLE_RATE 48000.0f
#define NAM_A2FULL_PREWARM_SAMPLES 6347

/* Raw capture weights in .namb / NeuralAmpModelerCore set_weights_ order. */
typedef struct NAM_ALIGNED(32) nam_a2full_weights_t {
    float raw[NAM_A2HELION_FULL_RAW_WEIGHTS];
} nam_a2full_weights_t;

/* Backend arena (rings + packed weights + head); opaque to C callers. */
typedef struct NAM_ALIGNED(32) nam_a2full_state_t {
    unsigned char opaque[NAM_A2HELION_FULL_STATE_BYTES(NAM_A2FULL_MAX_BUFFER_SIZE)];
} nam_a2full_state_t;

/* One running engine. Fields are private. */
typedef struct NAM_ALIGNED(32) nam_a2full_t {
    unsigned char opaque[NAM_A2HELION_FULL_INST_BYTES];
} nam_a2full_t;

/* Bind an instance to a capture and a state, and reset it. */
void nam_a2full_init(nam_a2full_t* inst, const nam_a2full_weights_t* weights,
                     nam_a2full_state_t* state);

/* Switch the capture an instance uses; call reset and prewarm afterwards. */
void nam_a2full_set_weights(nam_a2full_t* inst, const nam_a2full_weights_t* weights);

/* Clear the instance's signal state (rings and head history). */
void nam_a2full_reset(nam_a2full_t* inst);

/* Run NAM_A2FULL_PREWARM_SAMPLES of silence through the instance. */
void nam_a2full_prewarm(nam_a2full_t* inst);

/* Process num_frames (<= NAM_A2FULL_MAX_BUFFER_SIZE) mono samples. */
void nam_a2full_process(nam_a2full_t* inst, const float* const* input,
                        float* const* output, int num_frames);

/* Copy a flat weight array (set_weights_ order). Returns 0, or -1 on a wrong
 * weight count with dst untouched. */
int nam_a2full_load_weights(nam_a2full_weights_t* dst, const float* weights, int num_weights);

#ifdef __cplusplus
}
#endif

#endif /* NAM_A2HELION_A2FULL_H */
