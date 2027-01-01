#!/usr/bin/env bash
# Builds the package for Windows x64 on Linux with LLVM-MinGW, without an internet connection. GMP, curl,
# nlohmann/json and the OpenCL headers come from the archives in .deps/downloads.
# Optional argument: a readable label for the name of the package, for example sieve-bucket-3
set -euo pipefail
label="${1:-}"
[[ -z "$label" || "$label" =~ ^[A-Za-z0-9._-]+$ ]] || { echo "Label must use letters, digits, '.', '_' or '-'" >&2; exit 1; }
root="$(cd "$(dirname "$0")/.." && pwd)"
export LLVM_MINGW_ROOT="${LLVM_MINGW_ROOT:-/opt/llvm-mingw/20260616-ucrt}"
jobs="${BUILD_JOBS:-$(nproc)}"
downloads="$root/.deps/downloads" sources="$root/.deps/src" prefix="$root/.deps/windows"
build="$root/build/windows"
name="waveMiner-windows-x64-${label:+$label-}$(git -C "$root" describe --always --dirty 2>/dev/null || echo source)"
package="$root/dist/$name"
toolchain="$root/cmake/windows-llvm-mingw.cmake"

[[ -x "$LLVM_MINGW_ROOT/bin/x86_64-w64-mingw32-clang" ]] || { echo "LLVM-MinGW not found at $LLVM_MINGW_ROOT" >&2; exit 1; }
mkdir -p "$sources"
for archive in gmp-6.3.0.tar.xz curl-8.14.1.tar.xz json-3.12.0.tar.xz opencl-headers-2024.10.24.tar.gz; do
    [[ -f "$downloads/$archive" ]] || { echo "Missing $downloads/$archive" >&2; exit 1; }
done
[[ -d "$sources/gmp-6.3.0" ]] || tar -xf "$downloads/gmp-6.3.0.tar.xz" -C "$sources"
[[ -d "$sources/curl-8.14.1" ]] || tar -xf "$downloads/curl-8.14.1.tar.xz" -C "$sources"
[[ -d "$sources/json" ]] || tar -xf "$downloads/json-3.12.0.tar.xz" -C "$sources"
[[ -d "$sources/OpenCL-Headers-2024.10.24" ]] || tar -xf "$downloads/opencl-headers-2024.10.24.tar.gz" -C "$sources"

# Builds GMP with its assembly code for all x86-64 CPUs. GMP selects the code at run time (--enable-fat). The CPU
# miner uses GMP for the Fermat test if the CPU has no AVX-512 IFMA. The assembly code is about 3 times faster than
# the C code of GMP at 1152 bits.
# By default, a build for all CPUs uses the fast redc_1 assembly code only below 15 limbs, and slower C code from
# there on. The settings of GMP for single CPUs change to this code at 24 to 77 limbs, so this build uses 33. The
# marker file shows that GMP has this threshold. Without the file, the script builds GMP again.
# With -ffile-prefix-map, the assertion messages of GMP do not contain the build folder.
if [[ ! -s "$prefix/lib/libgmpxx.dll.a" || ! -f "$prefix/gmp-redc" ]]; then
    rm -rf "$build-deps/gmp"
    mkdir -p "$build-deps/gmp"
    (cd "$build-deps/gmp" && "$sources/gmp-6.3.0/configure" --host=x86_64-w64-mingw32 --prefix="$prefix" \
        --enable-cxx --enable-shared --disable-static --enable-fat \
        CC="$LLVM_MINGW_ROOT/bin/x86_64-w64-mingw32-clang" CXX="$LLVM_MINGW_ROOT/bin/x86_64-w64-mingw32-clang++" \
        AR="$LLVM_MINGW_ROOT/bin/llvm-ar" RANLIB="$LLVM_MINGW_ROOT/bin/llvm-ranlib" \
        CPPFLAGS="-ffile-prefix-map=$root/= -DREDC_1_TO_REDC_2_THRESHOLD=33" LDFLAGS='-static-libgcc -static-libstdc++')
    # Without this, the libtool of GMP does not link the static compiler-rt library of Clang.
    builtins="-Wl,$("$LLVM_MINGW_ROOT/bin/x86_64-w64-mingw32-clang" -print-libgcc-file-name)"
    make -C "$build-deps/gmp" -j "$jobs" LIBS="$builtins"
    make -C "$build-deps/gmp" install LIBS="$builtins"
    touch "$prefix/gmp-redc"
fi
if [[ ! -s "$prefix/lib/libcurl.a" ]]; then
    cmake -S "$sources/curl-8.14.1" -B "$build-deps/curl" -G Ninja -DCMAKE_TOOLCHAIN_FILE="$toolchain" \
        -DCMAKE_INSTALL_PREFIX="$prefix" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DBUILD_CURL_EXE=OFF \
        -DBUILD_TESTING=OFF -DCURL_USE_SCHANNEL=ON -DCURL_USE_OPENSSL=OFF -DHTTP_ONLY=ON -DCURL_USE_LIBPSL=OFF \
        -DUSE_LIBIDN2=OFF -DCURL_ZLIB=OFF -DCURL_BROTLI=OFF -DCURL_ZSTD=OFF -DUSE_NGHTTP2=OFF -DCURL_USE_LIBSSH2=OFF
    cmake --build "$build-deps/curl" --parallel "$jobs"
    cmake --install "$build-deps/curl"
fi

cmake -S "$root" -B "$build" -G Ninja -DCMAKE_TOOLCHAIN_FILE="$toolchain" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_PREFIX_PATH="$prefix" -DGMP_INCLUDE_DIR="$prefix/include" \
    -DGMP_LIBRARY="$prefix/lib/libgmp.dll.a" -DGMPXX_LIBRARY="$prefix/lib/libgmpxx.dll.a" \
    -DOPENCL_INCLUDE_DIR="$sources/OpenCL-Headers-2024.10.24" -DJSON_INCLUDE_DIR="$sources/json/include"
cmake --build "$build" --parallel "$jobs"
rm -rf "$package" "$package.zip"
cmake --install "$build" --prefix "$package"
cp "$prefix/bin/libgmp-10.dll" "$prefix/bin/libgmpxx-4.dll" \
   "$LLVM_MINGW_ROOT/x86_64-w64-mingw32/bin/libc++.dll" "$LLVM_MINGW_ROOT/x86_64-w64-mingw32/bin/libunwind.dll" "$package/"
(cd "$root/dist" && cmake -E tar cf "$name.zip" --format=zip "$name")
echo "Windows package: $package.zip"
