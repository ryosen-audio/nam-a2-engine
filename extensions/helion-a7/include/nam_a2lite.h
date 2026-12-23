/*
 * Helion A7 extension engine: A2-Lite, caller-owned instances.
 *
 * Same API style as the upstream engines and the A2-Full header in this
 * directory; see nam_a2full.h and extensions/helion-a7/README.md.
 */
#ifndef NAM_A2HELION_A2LITE_H
#define NAM_A2HELION_A2LITE_H

#include <stdint.h>

#include "nam_a2_helion_geometry.h"

#ifdef __cplusplus
extern "C" {
#endif

#define NAM_A2LITE_API_VERSION 2

#ifndef NAM_A2LITE_MAX_BUFFER_SIZE
#define NAM_A2LITE_MAX_BUFFER_SIZE 64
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

#define NAM_A2LITE_IN_CHANNELS 1
#define NAM_A2LITE_OUT_CHANNELS 1
#define NAM_A2LITE_SAMPLE_RATE 48000.0f
#define NAM_A2LITE_PREWARM_SAMPLES 6347

/* Raw capture weights in .namb / NeuralAmpModelerCore set_weights_ order. */
typedef struct NAM_ALIGNED(32) nam_a2lite_weights_t {
    float raw[NAM_A2HELION_LITE_RAW_WEIGHTS];
} nam_a2lite_weights_t;

/* Backend arena (rings + packed weights + head); opaque to C callers. */
typedef struct NAM_ALIGNED(32) nam_a2lite_state_t {
    unsigned char opaque[NAM_A2HELION_LITE_STATE_BYTES(NAM_A2LITE_MAX_BUFFER_SIZE)];
} nam_a2lite_state_t;

/* One running engine. Fields are private. */
typedef struct NAM_ALIGNED(32) nam_a2lite_t {
    unsigned char opaque[NAM_A2HELION_LITE_INST_BYTES];
} nam_a2lite_t;

/* Bind an instance to a capture and a state, and reset it. */
void nam_a2lite_init(nam_a2lite_t* inst, const nam_a2lite_weights_t* weights,
                     nam_a2lite_state_t* state);

/* Switch the capture an instance uses; call reset and prewarm afterwards. */
void nam_a2lite_set_weights(nam_a2lite_t* inst, const nam_a2lite_weights_t* weights);

/* Clear the instance's signal state (rings and head history). */
void nam_a2lite_reset(nam_a2lite_t* inst);

/* Run NAM_A2LITE_PREWARM_SAMPLES of silence through the instance. */
void nam_a2lite_prewarm(nam_a2lite_t* inst);

/* Process num_frames (<= NAM_A2LITE_MAX_BUFFER_SIZE) mono samples. */
void nam_a2lite_process(nam_a2lite_t* inst, const float* const* input,
                        float* const* output, int num_frames);

/* Copy a flat weight array (set_weights_ order). Returns 0, or -1 on a wrong
 * weight count with dst untouched. */
int nam_a2lite_load_weights(nam_a2lite_weights_t* dst, const float* weights, int num_weights);

#ifdef __cplusplus
}
#endif

#endif /* NAM_A2HELION_A2LITE_H */
