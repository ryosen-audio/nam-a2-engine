/* SPDX-License-Identifier: MPL-2.0
 *
 * nam-a2-engine / extensions/helion-a7 — isolated C API: A2-Full.
 *
 * The API style and constant naming conventions mirror the upstream
 * nam-a2-engine engine headers (MIT License, Copyright (c) 2026 TONE3000),
 * but all types, macros and functions here are isolated under the
 * nam_a2_helion_* / NAM_A2_HELION_* prefix with this extension's own opaque
 * layouts. It is NOT API/ABI-compatible with the official engines under
 * engines/{simd,cortex-a76,cortex-m7}; do not mix their headers or objects.
 *
 * Provided: load_weights, init, set_weights, reset, prewarm, process.
 * Intentionally NOT provided: prewarm_constant (HAS_PREWARM_CONSTANT is not
 * defined) and baked/builtin weights. INT16 hybrid precision and the dual-core
 * layer pipeline are exposed by the C++20 extension API nam_a2_helion.hpp.
 *
 * Memory: the caller places weights, instance and ring state. Zero heap
 * allocation; process is real-time safe.
 */
#ifndef NAM_A2_HELION_FULL_H
#define NAM_A2_HELION_FULL_H

#include <stdint.h>

#include "nam_a2_helion_geometry.h"

#ifdef __cplusplus
extern "C" {
#endif

#define NAM_A2_HELION_FULL_API_VERSION 1

#ifndef NAM_A2_HELION_FULL_MAX_BUFFER_SIZE
#define NAM_A2_HELION_FULL_MAX_BUFFER_SIZE 64
#endif

#if defined(__GNUC__) || defined(__clang__)
#define NAM_A2_HELION_ALIGNED(n) __attribute__((aligned(n)))
#else
#define NAM_A2_HELION_ALIGNED(n)
#endif

#define NAM_A2_HELION_FULL_IN_CHANNELS 1
#define NAM_A2_HELION_FULL_OUT_CHANNELS 1
#define NAM_A2_HELION_FULL_SAMPLE_RATE 48000.0f
#define NAM_A2_HELION_FULL_PREWARM_SAMPLES 6347

/* Raw capture weights in .namb / NeuralAmpModelerCore set_weights_ order. */
typedef struct NAM_A2_HELION_ALIGNED(32) nam_a2_helion_full_weights_t {
    float raw[NAM_A2_HELION_FULL_RAW_WEIGHTS];
} nam_a2_helion_full_weights_t;

/* Extension backend arena (rings + packed weights + head); opaque to C. */
typedef struct NAM_A2_HELION_ALIGNED(32) nam_a2_helion_full_state_t {
    unsigned char opaque[NAM_A2_HELION_FULL_STATE_BYTES(NAM_A2_HELION_FULL_MAX_BUFFER_SIZE)];
} nam_a2_helion_full_state_t;

/* One running engine. Fields are private. */
typedef struct NAM_A2_HELION_ALIGNED(32) nam_a2_helion_full_t {
    unsigned char opaque[NAM_A2_HELION_FULL_INST_BYTES];
} nam_a2_helion_full_t;

/* Bind an instance to a capture and a state, and reset it. */
void nam_a2_helion_full_init(nam_a2_helion_full_t* inst,
                             const nam_a2_helion_full_weights_t* weights,
                             nam_a2_helion_full_state_t* state);

/* Switch the capture an instance uses; call reset and prewarm afterwards. */
void nam_a2_helion_full_set_weights(nam_a2_helion_full_t* inst,
                                    const nam_a2_helion_full_weights_t* weights);

/* Clear the instance's signal state (rings and head history). */
void nam_a2_helion_full_reset(nam_a2_helion_full_t* inst);

/* Run NAM_A2_HELION_FULL_PREWARM_SAMPLES of silence through the instance. */
void nam_a2_helion_full_prewarm(nam_a2_helion_full_t* inst);

/* Process num_frames (<= NAM_A2_HELION_FULL_MAX_BUFFER_SIZE) mono samples. */
void nam_a2_helion_full_process(nam_a2_helion_full_t* inst,
                                const float* const* input,
                                float* const* output, int num_frames);

/* Copy a flat weight array (set_weights_ order). Returns 0, or -1 on a wrong
 * weight count with dst untouched. */
int nam_a2_helion_full_load_weights(nam_a2_helion_full_weights_t* dst,
                                    const float* weights, int num_weights);

#ifdef __cplusplus
}
#endif

#endif /* NAM_A2_HELION_FULL_H */
