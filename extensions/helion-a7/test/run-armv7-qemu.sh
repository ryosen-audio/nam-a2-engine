#!/bin/sh
# Build the helion-a7 extension for ARMv7 Cortex-A7 NEON and run the tests
# under qemu-arm, including a scalar-path vs NEON-path output comparison.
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
import math, struct, sys
base, root = sys.argv[1], sys.argv[2]
def rd(p):
    b = open(p, 'rb').read()
    return struct.unpack('<%df' % (len(b) // 4), b)
def metric(x, ref):
    err = sum((a - b) ** 2 for a, b in zip(x, ref))
    sig = sum(b * b for b in ref)
    mx = max(abs(a - b) for a, b in zip(x, ref))
    return mx, 10.0 * math.log10((err + 1e-300) / (sig + 1e-300))
for model, golden in [('full', 'test/golden_a2full_output.raw'),
                      ('lite', 'test/golden_a2lite_output.raw')]:
    neon = rd(f'{base}/neon_{model}.raw')
    scalar = rd(f'{base}/scalar_{model}.raw')
    gold = rd(f'{root}/{golden}')
    mx, esr = metric(neon, scalar)
    print(f'{model}: NEON vs scalar max_abs={mx:.3e} ESR={esr:.1f} dB bitwise={neon == scalar}')
    mx, esr = metric(neon, gold)
    print(f'{model}: NEON vs golden   max_abs={mx:.3e} ESR={esr:.1f} dB')
    mx, esr = metric(scalar, gold)
    print(f'{model}: scalar vs golden max_abs={mx:.3e} ESR={esr:.1f} dB')
PY

echo "run-armv7-qemu: PASS"
