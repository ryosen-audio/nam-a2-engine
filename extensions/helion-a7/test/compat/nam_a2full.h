/* SPDX-License-Identifier: MPL-2.0
 *
 * Test-only compatibility shim for upstream test/accuracy/accuracy.c
 * (MIT License, Copyright (c) 2026 TONE3000). Maps the official engine
 * names used by that harness onto the isolated nam_a2_helion_full_* C API.
 * This shim is NOT part of the public extension API, does not define the
 * official layout/version macros, and must not be installed or included by
 * product code. HAS_PREWARM_CONSTANT is intentionally not defined.
 */
#ifndef NAM_A2_HELION_TEST_COMPAT_FULL_H
#define NAM_A2_HELION_TEST_COMPAT_FULL_H

#include "nam_a2_helion_full.h"

#define NAM_A2FULL_MAX_BUFFER_SIZE NAM_A2_HELION_FULL_MAX_BUFFER_SIZE
#define NAM_A2FULL_IN_CHANNELS NAM_A2_HELION_FULL_IN_CHANNELS
#define NAM_A2FULL_OUT_CHANNELS NAM_A2_HELION_FULL_OUT_CHANNELS
#define NAM_A2FULL_SAMPLE_RATE NAM_A2_HELION_FULL_SAMPLE_RATE
#define NAM_A2FULL_PREWARM_SAMPLES NAM_A2_HELION_FULL_PREWARM_SAMPLES

typedef nam_a2_helion_full_t nam_a2full_t;
typedef nam_a2_helion_full_weights_t nam_a2full_weights_t;
typedef nam_a2_helion_full_state_t nam_a2full_state_t;

#define nam_a2full_init nam_a2_helion_full_init
#define nam_a2full_set_weights nam_a2_helion_full_set_weights
#define nam_a2full_reset nam_a2_helion_full_reset
#define nam_a2full_prewarm nam_a2_helion_full_prewarm
#define nam_a2full_process nam_a2_helion_full_process
#define nam_a2full_load_weights nam_a2_helion_full_load_weights

#endif /* NAM_A2_HELION_TEST_COMPAT_FULL_H */
