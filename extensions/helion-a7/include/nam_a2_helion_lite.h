/* SPDX-License-Identifier: MPL-2.0
 *
 * nam-a2-engine / extensions/helion-a7 — isolated C API: A2-Lite.
 *
 * Same isolated API conventions as nam_a2_helion_full.h: the API shape is
 * adapted from the upstream nam-a2-engine headers (MIT License, Copyright
 * (c) 2026 TONE3000), but symbols/types/macros are prefixed nam_a2_helion_*
 * / NAM_A2_HELION_* and are NOT ABI-compatible with the official engines.
 *
 * Provided: load_weights, init, set_weights, reset, prewarm, process.
 * Not provided: prewarm_constant (HAS_PREWARM_CONSTANT undefined) and
 * baked/builtin weights.
 */
#ifndef NAM_A2_HELION_LITE_H
#define NAM_A2_HELION_LITE_H

#include <stdint.h>

#include "nam_a2_helion_geometry.h"

#ifdef __cplusplus
extern "C" {
#endif

#define NAM_A2_HELION_LITE_API_VERSION 1

#ifndef NAM_A2_HELION_LITE_MAX_BUFFER_SIZE
#define NAM_A2_HELION_LITE_MAX_BUFFER_SIZE 64
#endif

#if defined(__GNUC__) || defined(__clang__)
#define NAM_A2_HELION_ALIGNED(n) __attribute__((aligned(n)))
#else
#define NAM_A2_HELION_ALIGNED(n)
#endif

#define NAM_A2_HELION_LITE_IN_CHANNELS 1
#define NAM_A2_HELION_LITE_OUT_CHANNELS 1
#define NAM_A2_HELION_LITE_SAMPLE_RATE 48000.0f
#define NAM_A2_HELION_LITE_PREWARM_SAMPLES 6347

/* Raw capture weights in .namb / NeuralAmpModelerCore set_weights_ order. */
typedef struct NAM_A2_HELION_ALIGNED(32) nam_a2_helion_lite_weights_t {
    float raw[NAM_A2_HELION_LITE_RAW_WEIGHTS];
} nam_a2_helion_lite_weights_t;

/* Extension backend arena (rings + packed weights + head); opaque to C. */
typedef struct NAM_A2_HELION_ALIGNED(32) nam_a2_helion_lite_state_t {
    unsigned char opaque[NAM_A2_HELION_LITE_STATE_BYTES(NAM_A2_HELION_LITE_MAX_BUFFER_SIZE)];
} nam_a2_helion_lite_state_t;

/* One running engine. Fields are private. */
typedef struct NAM_A2_HELION_ALIGNED(32) nam_a2_helion_lite_t {
    unsigned char opaque[NAM_A2_HELION_LITE_INST_BYTES];
} nam_a2_helion_lite_t;

/* Bind an instance to a capture and a state, and reset it. */
void nam_a2_helion_lite_init(nam_a2_helion_lite_t* inst,
                             const nam_a2_helion_lite_weights_t* weights,
                             nam_a2_helion_lite_state_t* state);

/* Switch the capture an instance uses; call reset and prewarm afterwards. */
void nam_a2_helion_lite_set_weights(nam_a2_helion_lite_t* inst,
                                    const nam_a2_helion_lite_weights_t* weights);

/* Clear the instance's signal state (rings and head history). */
void nam_a2_helion_lite_reset(nam_a2_helion_lite_t* inst);

/* Run NAM_A2_HELION_LITE_PREWARM_SAMPLES of silence through the instance. */
void nam_a2_helion_lite_prewarm(nam_a2_helion_lite_t* inst);

/* Process num_frames (<= NAM_A2_HELION_LITE_MAX_BUFFER_SIZE) mono samples. */
void nam_a2_helion_lite_process(nam_a2_helion_lite_t* inst,
                                const float* const* input,
                                float* const* output, int num_frames);

/* Copy a flat weight array (set_weights_ order). Returns 0, or -1 on a wrong
 * weight count with dst untouched. */
int nam_a2_helion_lite_load_weights(nam_a2_helion_lite_weights_t* dst,
                                    const float* weights, int num_weights);

#ifdef __cplusplus
}
#endif

#endif /* NAM_A2_HELION_LITE_H */
