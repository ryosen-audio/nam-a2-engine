/* SPDX-License-Identifier: MPL-2.0
 *
 * Test-only compatibility shim for upstream test/accuracy/accuracy.c
 * (MIT License, Copyright (c) 2026 TONE3000). Maps the official engine
 * names used by that harness onto the isolated nam_a2_helion_lite_* C API.
 * Not part of the public extension API; HAS_PREWARM_CONSTANT is absent.
 */
#ifndef NAM_A2_HELION_TEST_COMPAT_LITE_H
#define NAM_A2_HELION_TEST_COMPAT_LITE_H

#include "nam_a2_helion_lite.h"

#define NAM_A2LITE_MAX_BUFFER_SIZE NAM_A2_HELION_LITE_MAX_BUFFER_SIZE
#define NAM_A2LITE_IN_CHANNELS NAM_A2_HELION_LITE_IN_CHANNELS
#define NAM_A2LITE_OUT_CHANNELS NAM_A2_HELION_LITE_OUT_CHANNELS
#define NAM_A2LITE_SAMPLE_RATE NAM_A2_HELION_LITE_SAMPLE_RATE
#define NAM_A2LITE_PREWARM_SAMPLES NAM_A2_HELION_LITE_PREWARM_SAMPLES

typedef nam_a2_helion_lite_t nam_a2lite_t;
typedef nam_a2_helion_lite_weights_t nam_a2lite_weights_t;
typedef nam_a2_helion_lite_state_t nam_a2lite_state_t;

#define nam_a2lite_init nam_a2_helion_lite_init
#define nam_a2lite_set_weights nam_a2_helion_lite_set_weights
#define nam_a2lite_reset nam_a2_helion_lite_reset
#define nam_a2lite_prewarm nam_a2_helion_lite_prewarm
#define nam_a2lite_process nam_a2_helion_lite_process
#define nam_a2lite_load_weights nam_a2_helion_lite_load_weights

#endif /* NAM_A2_HELION_TEST_COMPAT_LITE_H */
