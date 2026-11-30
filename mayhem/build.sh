#!/usr/bin/env bash
# mayhem/build.sh — build the nvidia-vaapi-driver decode fuzzers (one per codec) and the trace
# binaries mayhem/test.sh runs. The driver's sources are compiled straight into each harness (the
# codec tables register through the nvd_codecs linker section, so they must be linked as objects).
# CUDA/NVDEC and the DMA-BUF export backend are stubbed in mayhem/fuzz/nv_decode_fuzzer.c; the
# dlopen/dlsym/dlclose redirection below is what routes ffnvcodec's loader to those stubs.
set -euo pipefail
[ -n "${SOURCE_DATE_EPOCH:-}" ] || unset SOURCE_DATE_EPOCH
: "${SANITIZER_FLAGS=-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer}"
: "${DEBUG_FLAGS:=-g -gdwarf-3}"
: "${CC:=clang}" ; : "${LIB_FUZZING_ENGINE:=-fsanitize=fuzzer}"
: "${MAYHEM_JOBS:=$(nproc)}"
: "${COVERAGE_FLAGS=}"
: "${SRC:=/mayhem}"
cd "$SRC"

OUT="$SRC/mayhem/out"          # gitignored (mayhem/.gitignore); recreated on every run
mkdir -p "$OUT/obj-fuzz" "$OUT/obj-test"

PKGS="libva libdrm egl gstreamer-codecparsers-1.0"
PKG_CFLAGS="$(pkg-config --cflags $PKGS)"
PKG_LIBS="$(pkg-config --libs $PKGS) -ldl -lm -lpthread"
COMMON="-std=gnu11 -Invidia-include -Isrc $PKG_CFLAGS -Ddlopen=nvfuzz_dlopen -Ddlsym=nvfuzz_dlsym -Ddlclose=nvfuzz_dlclose -Wno-unused-parameter"
DRIVER_SRCS="av1 backend-common h264 hevc jpeg kernels list mpeg2 mpeg4 stats vabackend vc1 vp8 vp9"
CODECS="jpeg vc1 av1 hevc vp9 vp8 h264 mpeg2"

# compile <objdir> <flags...>: the driver sources, in parallel
compile_driver() {
  local dir="$1"; shift
  printf '%s\n' $DRIVER_SRCS | xargs -P "$MAYHEM_JOBS" -I{} \
    $CC $COMMON "$@" -c "src/{}.c" -o "$dir/{}.o"
}

# 1) sanitized driver + harnesses (fuzzer and standalone reproducer per codec)
# -fsanitize=fuzzer-no-link: SanCov on the driver itself (unconditional, also when SANITIZER_FLAGS is empty)
FUZZ_FLAGS="$SANITIZER_FLAGS $DEBUG_FLAGS -fsanitize=fuzzer-no-link"
compile_driver "$OUT/obj-fuzz" -O1 $FUZZ_FLAGS
DRV_FUZZ=""; for s in $DRIVER_SRCS; do DRV_FUZZ="$DRV_FUZZ $OUT/obj-fuzz/$s.o"; done
$CC $SANITIZER_FLAGS $DEBUG_FLAGS -c mayhem/lsan_off.c -o "$OUT/obj-fuzz/lsan_off.o"
$CC $SANITIZER_FLAGS $DEBUG_FLAGS -c "$STANDALONE_FUZZ_MAIN" -o "$OUT/obj-fuzz/standalone_main.o"
for c in $CODECS; do
  C=$(echo "$c" | tr a-z A-Z)
  $CC $COMMON -O1 $FUZZ_FLAGS -DNVFUZZ_CODEC_$C -c mayhem/fuzz/nv_decode_fuzzer.c \
      -o "$OUT/obj-fuzz/harness_$c.o"
  $CC $SANITIZER_FLAGS $DEBUG_FLAGS $LIB_FUZZING_ENGINE "$OUT/obj-fuzz/harness_$c.o" $DRV_FUZZ \
      "$OUT/obj-fuzz/lsan_off.o" $PKG_LIBS -o "$SRC/mayhem/nv_decode_${c}_fuzzer"
  $CC $FUZZ_FLAGS "$OUT/obj-fuzz/harness_$c.o" "$OUT/obj-fuzz/standalone_main.o" $DRV_FUZZ \
      "$OUT/obj-fuzz/lsan_off.o" $PKG_LIBS -o "$SRC/mayhem/nv_decode_${c}_fuzzer-standalone"
done

# 2) test build: same harness, NORMAL flags (no sanitizers), run once per seed by mayhem/test.sh with
#    NVFUZZ_TRACE=1 — it prints what the driver hands NVDEC, compared against golden output.
compile_driver "$OUT/obj-test" -O2 $COVERAGE_FLAGS
DRV_TEST=""; for s in $DRIVER_SRCS; do DRV_TEST="$DRV_TEST $OUT/obj-test/$s.o"; done
$CC -O2 $COVERAGE_FLAGS -c "$STANDALONE_FUZZ_MAIN" -o "$OUT/obj-test/standalone_main.o"
for c in $CODECS; do
  C=$(echo "$c" | tr a-z A-Z)
  $CC $COMMON -O2 $COVERAGE_FLAGS -DNVFUZZ_CODEC_$C -c mayhem/fuzz/nv_decode_fuzzer.c -o "$OUT/obj-test/harness_$c.o"
  $CC $COVERAGE_FLAGS "$OUT/obj-test/harness_$c.o" "$OUT/obj-test/standalone_main.o" $DRV_TEST $PKG_LIBS \
      -o "$OUT/nv_trace_$c"
done
echo "build.sh: done"
