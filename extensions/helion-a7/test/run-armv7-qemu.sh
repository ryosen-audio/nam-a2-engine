#!/bin/sh
# SPDX-License-Identifier: MPL-2.0
#
# nam-a2-engine / extensions/helion-a7 — ARMv7 Cortex-A7 NEON QEMU test runner.
#
# Builds the extension for ARMv7 NEON and for the scalar reference path
# (-DNAM_A2_HELION_SCALAR=1), runs the FULL self-test suite under qemu-arm in
# both builds, then emits golden-input outputs and checks length + explicit
# numeric thresholds (Full NEON vs scalar is not bitwise; Lite happened to be
# bitwise but is held to the same threshold). Any failed check exits non-zero.
#
# Environment overrides:
#   HELION_BR_SYSROOT  ARMv7 musl sysroot (default: Helion Buildroot path)
#   HELION_BR_GCC      GCC runtime dir for clang --gcc-install-dir
#   BUILD_ROOT         build directory parent (default: /tmp/nam-a2-helion-arm)
#   QEMU               qemu-arm command (default: "qemu-arm -cpu cortex-a7")
set -eu

HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
ROOT=$(CDPATH= cd -- "$HERE/../../.." && pwd)
SYSROOT=${HELION_BR_SYSROOT:-"$HOME/Projects/helion-buildroot/buildroot-2026.08.2/output/host/arm-buildroot-linux-musleabihf/sysroot"}
GCCDIR=${HELION_BR_GCC:-"$HOME/Projects/helion-buildroot/buildroot-2026.08.2/output/host/lib/gcc/arm-buildroot-linux-musleabihf/15.3.0"}
BUILD_ROOT=${BUILD_ROOT:-/tmp/nam-a2-helion-arm}
QEMU=${QEMU:-"qemu-arm -cpu cortex-a7"}

if [ ! -d "$SYSROOT" ] || [ ! -d "$GCCDIR" ]; then
    echo "missing ARMv7 sysroot/GCC runtime: $SYSROOT / $GCCDIR" >&2
    echo "set HELION_BR_SYSROOT and HELION_BR_GCC" >&2
    exit 2
fi

BASE_FLAGS="-mcpu=cortex-a7 -mfpu=neon-vfpv4 -mfloat-abi=hard --sysroot=$SYSROOT --gcc-install-dir=$GCCDIR"

configure_and_build() {
    build="$1"
    extra="$2"
    rm -rf "$build"
    cmake -S "$ROOT" -B "$build" -G Ninja -DNAM_A2_HELION_A7=ON \
        -DCMAKE_SYSTEM_NAME=Linux -DCMAKE_SYSTEM_PROCESSOR=arm \
        -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
        -DCMAKE_C_COMPILER_TARGET=arm-linux-musleabihf \
        -DCMAKE_CXX_COMPILER_TARGET=arm-linux-musleabihf \
        -DCMAKE_C_FLAGS="$BASE_FLAGS $extra" \
        -DCMAKE_CXX_FLAGS="$BASE_FLAGS $extra" \
        -DCMAKE_EXE_LINKER_FLAGS="-fuse-ld=lld -static" \
        -DCMAKE_CROSSCOMPILING_EMULATOR="$QEMU" >/dev/null
    cmake --build "$build" >/dev/null
}

echo "== ARMv7 NEON build =="
configure_and_build "$BUILD_ROOT/neon" ""
echo "== ARMv7 NEON tests (qemu-arm) =="
# shellcheck disable=SC2086
$QEMU "$BUILD_ROOT/neon/extensions/helion-a7/nam_a2_helion_tests"

echo "== ARMv7 scalar build (-DNAM_A2_HELION_SCALAR=1) =="
configure_and_build "$BUILD_ROOT/scalar" "-DNAM_A2_HELION_SCALAR=1"
echo "== ARMv7 scalar tests (qemu-arm) =="
# shellcheck disable=SC2086
$QEMU "$BUILD_ROOT/scalar/extensions/helion-a7/nam_a2_helion_tests"

# shellcheck disable=SC2086
$QEMU "$BUILD_ROOT/neon/extensions/helion-a7/nam_a2_helion_tests" \
    --emit "$ROOT/weights/a2full.namb" "$ROOT/test/golden_input.raw" "$BUILD_ROOT/neon_full.raw" 64
# shellcheck disable=SC2086
$QEMU "$BUILD_ROOT/scalar/extensions/helion-a7/nam_a2_helion_tests" \
    --emit "$ROOT/weights/a2full.namb" "$ROOT/test/golden_input.raw" "$BUILD_ROOT/scalar_full.raw" 64
# shellcheck disable=SC2086
$QEMU "$BUILD_ROOT/neon/extensions/helion-a7/nam_a2_helion_tests" \
    --emit "$ROOT/weights/a2lite.namb" "$ROOT/test/golden_input.raw" "$BUILD_ROOT/neon_lite.raw" 64
# shellcheck disable=SC2086
$QEMU "$BUILD_ROOT/scalar/extensions/helion-a7/nam_a2_helion_tests" \
    --emit "$ROOT/weights/a2lite.namb" "$ROOT/test/golden_input.raw" "$BUILD_ROOT/scalar_lite.raw" 64

python3 - "$BUILD_ROOT" "$ROOT" <<'PY'
import math
import struct
import sys

base, root = sys.argv[1], sys.argv[2]
MAX_ABS_TOL = 1e-5   # Full NEON vs scalar observed 3.6e-7; golden <= 2.4e-7
MIN_ESR_DB = -120.0  # observed <= -133 dB
failures = []


def read_f32(path):
    with open(path, "rb") as f:
        data = f.read()
    if len(data) == 0 or len(data) % 4 != 0:
        sys.exit(f"FAIL: {path}: length {len(data)} is not a non-empty float32 stream")
    return struct.unpack("<%df" % (len(data) // 4), data)


def metric(got, ref):
    if len(got) != len(ref):
        sys.exit(f"FAIL: length mismatch: {len(got)} vs {len(ref)}")
    err = 0.0
    sig = 0.0
    max_abs = 0.0
    for a, b in zip(got, ref):
        if not (math.isfinite(a) and math.isfinite(b)):
            sys.exit("FAIL: non-finite sample in comparison")
        d = a - b
        err += d * d
        sig += b * b
        if abs(d) > max_abs:
            max_abs = abs(d)
    esr = 10.0 * math.log10((err + 1e-300) / (sig + 1e-300))
    return max_abs, esr


def require(label, got, ref):
    max_abs, esr = metric(got, ref)
    ok = math.isfinite(max_abs) and math.isfinite(esr) and max_abs <= MAX_ABS_TOL and esr <= MIN_ESR_DB
    print(f"{label}: max_abs={max_abs:.3e} ESR={esr:.1f} dB -> {'PASS' if ok else 'FAIL'}")
    if not ok:
        failures.append(label)


for model, golden_rel in (("full", "test/golden_a2full_output.raw"),
                          ("lite", "test/golden_a2lite_output.raw")):
    neon = read_f32(f"{base}/neon_{model}.raw")
    scalar = read_f32(f"{base}/scalar_{model}.raw")
    gold = read_f32(f"{root}/{golden_rel}")
    if not (len(neon) == len(scalar) == len(gold)):
        sys.exit(f"FAIL: {model}: length mismatch neon={len(neon)} scalar={len(scalar)} gold={len(gold)}")
    print(f"{model}: NEON vs scalar bitwise={neon == scalar}")
    require(f"{model} NEON vs scalar", neon, scalar)
    require(f"{model} NEON vs golden", neon, gold)
    require(f"{model} scalar vs golden", scalar, gold)

if failures:
    print("FAIL: " + ", ".join(failures), file=sys.stderr)
    sys.exit(1)
print("python compare: PASS (length checked; max_abs <= %.0e, ESR <= %.1f dB)" %
      (MAX_ABS_TOL, MIN_ESR_DB))
PY

echo "run-armv7-qemu: PASS"
