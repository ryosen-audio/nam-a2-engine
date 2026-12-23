/* SPDX-License-Identifier: MPL-2.0
 *
 * nam-a2_helion_geometry.h — C 头文件里的 A2 环形几何/状态尺寸宏。
 *
 * Geometry follows the Helion-derived extension layout (not the upstream
 * nam-a2-engine engine struct layout; upstream API style is MIT, Copyright
 * (c) 2026 TONE3000). 与 src/nam_a2_helion_detail.hpp 的 ring_cols /
 * ring_stride / A2Weights 保持逐项一致；c_api.cpp 用 static_assert 校验宏值
 * 与 C++ arena_bytes 相等。
 */
#ifndef NAM_A2_HELION_GEOMETRY_H
#define NAM_A2_HELION_GEOMETRY_H

#define NAM_A2_HELION_ALIGN_U(x, a) ((((x) + (a) - 1u) / (a)) * (a))
#define NAM_A2_HELION_RING_COLS(lb, m) NAM_A2_HELION_ALIGN_U((lb) + (m), 8u)
#define NAM_A2_HELION_RS_RAW(lb, m) \
    NAM_A2_HELION_ALIGN_U(NAM_A2_HELION_RING_COLS(lb, m) + (m), 8u)
#define NAM_A2_HELION_RING_STRIDE(lb, m) \
    ((NAM_A2_HELION_RS_RAW(lb, m) % 1024u) == 0u \
         ? (NAM_A2_HELION_RS_RAW(lb, m) + 8u) : NAM_A2_HELION_RS_RAW(lb, m))

/* (kernel - 1) * dilation，按 A2 的 23 层顺序。 */
#define NAM_A2_HELION_RING_SUM(m) ( \
    NAM_A2_HELION_RING_STRIDE(5, m) +    NAM_A2_HELION_RING_STRIDE(15, m) +   \
    NAM_A2_HELION_RING_STRIDE(35, m) +   NAM_A2_HELION_RING_STRIDE(85, m) +   \
    NAM_A2_HELION_RING_STRIDE(205, m) +  NAM_A2_HELION_RING_STRIDE(505, m) +  \
    NAM_A2_HELION_RING_STRIDE(1195, m) + NAM_A2_HELION_RING_STRIDE(5, m) +    \
    NAM_A2_HELION_RING_STRIDE(15, m) +   NAM_A2_HELION_RING_STRIDE(35, m) +   \
    NAM_A2_HELION_RING_STRIDE(85, m) +   NAM_A2_HELION_RING_STRIDE(205, m) +  \
    NAM_A2_HELION_RING_STRIDE(505, m) +  NAM_A2_HELION_RING_STRIDE(1195, m) + \
    NAM_A2_HELION_RING_STRIDE(14, m) +   NAM_A2_HELION_RING_STRIDE(182, m) +  \
    NAM_A2_HELION_RING_STRIDE(5, m) +    NAM_A2_HELION_RING_STRIDE(15, m) +   \
    NAM_A2_HELION_RING_STRIDE(35, m) +   NAM_A2_HELION_RING_STRIDE(85, m) +   \
    NAM_A2_HELION_RING_STRIDE(205, m) +  NAM_A2_HELION_RING_STRIDE(505, m) +  \
    NAM_A2_HELION_RING_STRIDE(1195, m))

/* 打包权重 float 数（A2Weights<C>::kPackedWeights，含对齐 padding）。 */
#define NAM_A2_HELION_FULL_PACKED_WEIGHTS 12144u
#define NAM_A2_HELION_LITE_PACKED_WEIGHTS 2504u

/* 一次 Model::arena_bytes(m) 的字节数：三段 alloc_aligned 各预留 +31 B。 */
#define NAM_A2_HELION_FULL_STATE_BYTES(m) \
    (NAM_A2_HELION_FULL_PACKED_WEIGHTS * 4u + \
     (8u * NAM_A2_HELION_RING_SUM(m)) * 4u + \
     (8u * (15u + (m))) * 4u + 93u)
#define NAM_A2_HELION_LITE_STATE_BYTES(m) \
    (NAM_A2_HELION_LITE_PACKED_WEIGHTS * 4u + \
     (3u * NAM_A2_HELION_RING_SUM(m)) * 4u + \
     (3u * (15u + (m))) * 4u + 93u)

/* C API 实例结构的不透明存储；c_api.cpp 用 static_assert 校验足够。 */
#define NAM_A2_HELION_FULL_INST_BYTES 2048u
#define NAM_A2_HELION_LITE_INST_BYTES 2048u

/* 权重原始流（.namb / set_weights_ 顺序）的 float 数。 */
#define NAM_A2_HELION_FULL_RAW_WEIGHTS 12146u
#define NAM_A2_HELION_LITE_RAW_WEIGHTS 1871u

#endif /* NAM_A2_HELION_GEOMETRY_H */
