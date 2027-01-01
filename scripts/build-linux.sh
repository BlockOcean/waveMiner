#!/usr/bin/env bash
# Builds the package for Linux x64 without an internet connection. GMP, curl, mbedTLS, nlohmann/json and the OpenCL
# headers come from the archives in .deps/downloads, as in build-windows.sh.
# waveMiner contains curl, and mbedTLS for TLS connections to pools. The license of mbedTLS (Apache-2.0) is in the
# package as LICENSE.mbedtls. waveMiner searches for the certificates of the system when it runs.
# GMP is in the package as libgmp.so.10, next to waveMiner (RUNPATH $ORIGIN). The user can replace this file, as the LGPL
# requires. waveMiner contains the C++ part of GMP and the C++ runtime, so that the process has only one C++ runtime.
# waveMiner then only needs glibc, and the OpenCL library of the GPU driver (libOpenCL.so.1), which it loads at run time.
# clang uses the headers and the libraries of Ubuntu 20.04, so that waveMiner runs with glibc 2.31 and newer. Their
# packages (archive.ubuntu.com, focal-updates) are in .deps/downloads/ubuntu-20.04.
# Optional argument: a readable label for the name of the package, for example sieve-bucket-3
set -euo pipefail
label="${1:-}"
[[ -z "$label" || "$label" =~ ^[A-Za-z0-9._-]+$ ]] || { echo "Label must use letters, digits, '.', '_' or '-'" >&2; exit 1; }
root="$(cd "$(dirname "$0")/.." && pwd)"
jobs="${BUILD_JOBS:-$(nproc)}"
downloads="$root/.deps/downloads" sources="$root/.deps/src" prefix="$root/.deps/linux-ubuntu-20.04"
sysroot="$sources/ubuntu-20.04"
export CC=clang-18 CXX=clang++-18
flags="--sysroot=$sysroot --gcc-install-dir=$sysroot/usr/lib/gcc/x86_64-linux-gnu/10 -ffile-prefix-map=$root/="
build="$root/build/linux-package"
name="waveMiner-linux-x64-${label:+$label-}$(git -C "$root" describe --always --dirty 2>/dev/null || echo source)"
package="$root/dist/$name"

mkdir -p "$sources"
for archive in gmp-6.3.0.tar.xz curl-8.14.1.tar.xz mbedtls-3.6.8.tar.bz2 json-3.12.0.tar.xz opencl-headers-2024.10.24.tar.gz; do
    [[ -f "$downloads/$archive" ]] || { echo "Missing $downloads/$archive" >&2; exit 1; }
done
if [[ ! -d "$sysroot" ]]; then
    mkdir "$sysroot.new"
    for deb in gcc-10-base libgcc-s1 libgcc-10-dev libstdc++-10-dev libc6 libc6-dev linux-libc-dev; do
        dpkg-deb -x "$downloads/ubuntu-20.04/${deb}_"*_amd64.deb "$sysroot.new"
    done
    find "$sysroot.new" -type l -lname '/*' | while read -r link; do ln -sfnr "$sysroot.new$(readlink "$link")" "$link"; done
    mv "$sysroot.new" "$sysroot"
fi
[[ -d "$sources/gmp-6.3.0" ]] || tar -xf "$downloads/gmp-6.3.0.tar.xz" -C "$sources"
[[ -d "$sources/curl-8.14.1" ]] || tar -xf "$downloads/curl-8.14.1.tar.xz" -C "$sources"
[[ -d "$sources/mbedtls-3.6.8" ]] || tar -xf "$downloads/mbedtls-3.6.8.tar.bz2" -C "$sources"
[[ -d "$sources/json" ]] || tar -xf "$downloads/json-3.12.0.tar.xz" -C "$sources"
[[ -d "$sources/OpenCL-Headers-2024.10.24" ]] || tar -xf "$downloads/opencl-headers-2024.10.24.tar.gz" -C "$sources"

# The marker file gmp-redc shows that GMP has the redc_1 threshold of build-windows.sh.
if [[ ! -s "$prefix/lib/libgmpxx.a" || ! -f "$prefix/gmp-redc" ]]; then
    rm -rf "$build-deps/gmp"
    # With --enable-fat, GMP selects its assembly code for the CPU at run time. The general x86_64 values for build
    # and host are necessary for the rest of GMP. Without them, the compiler uses the instructions of the CPU of this
    # PC, which older CPUs do not have.
    mkdir -p "$build-deps/gmp"
    (cd "$build-deps/gmp" && "$sources/gmp-6.3.0/configure" --build=x86_64-pc-linux-gnu --host=x86_64-pc-linux-gnu \
        --prefix="$prefix" --enable-cxx --enable-shared \
        --enable-static --with-pic --enable-fat CC="$CC $flags" CXX="$CXX $flags" \
        CPPFLAGS=-DREDC_1_TO_REDC_2_THRESHOLD=33)
    if grep -q '^CFLAGS.*-march' "$build-deps/gmp/Makefile"; then echo "GMP would need this machine's CPU" >&2; exit 1; fi
    make -C "$build-deps/gmp" -j "$jobs"
    make -C "$build-deps/gmp" install
    touch "$prefix/gmp-redc"
fi
if [[ ! -s "$prefix/lib/libmbedtls.a" ]]; then
    cmake -S "$sources/mbedtls-3.6.8" -B "$build-deps/mbedtls" -G Ninja -DCMAKE_INSTALL_PREFIX="$prefix" \
        -DCMAKE_BUILD_TYPE=Release -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DENABLE_PROGRAMS=OFF -DENABLE_TESTING=OFF \
        -DUSE_SHARED_MBEDTLS_LIBRARY=OFF -DUSE_STATIC_MBEDTLS_LIBRARY=ON -DCMAKE_C_FLAGS="$flags"
    cmake --build "$build-deps/mbedtls" --parallel "$jobs"
    cmake --install "$build-deps/mbedtls"
fi
# The marker file curl-mbedtls.stamp shows that curl has mbedTLS.
if [[ ! -s "$prefix/lib/libcurl.a" || ! -e "$prefix/curl-mbedtls.stamp" ]]; then
    rm -rf "$build-deps/curl"
    cmake -S "$sources/curl-8.14.1" -B "$build-deps/curl" -G Ninja -DCMAKE_INSTALL_PREFIX="$prefix" \
        -DCMAKE_BUILD_TYPE=Release -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DBUILD_SHARED_LIBS=OFF -DBUILD_CURL_EXE=OFF \
        -DBUILD_TESTING=OFF -DCURL_USE_MBEDTLS=ON -DCURL_USE_OPENSSL=OFF -DMBEDTLS_INCLUDE_DIR="$prefix/include" \
        -DMBEDTLS_LIBRARY="$prefix/lib/libmbedtls.a" -DMBEDX509_LIBRARY="$prefix/lib/libmbedx509.a" \
        -DMBEDCRYPTO_LIBRARY="$prefix/lib/libmbedcrypto.a" -DCURL_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt -DCURL_CA_PATH=none \
        -DHTTP_ONLY=ON -DCURL_USE_LIBPSL=OFF -DUSE_LIBIDN2=OFF \
        -DCURL_ZLIB=OFF -DCURL_BROTLI=OFF -DCURL_ZSTD=OFF -DUSE_NGHTTP2=OFF -DCURL_USE_LIBSSH2=OFF \
        -DCURL_USE_LIBSSH=OFF -DCURL_USE_GSSAPI=OFF -DENABLE_ARES=OFF -DCMAKE_C_FLAGS="$flags"
    cmake --build "$build-deps/curl" --parallel "$jobs"
    cmake --install "$build-deps/curl"
    touch "$prefix/curl-mbedtls.stamp"
fi

cmake -S "$root" -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF \
    -DCMAKE_PREFIX_PATH="$prefix" -DCMAKE_FIND_PACKAGE_PREFER_CONFIG=ON -DGMP_INCLUDE_DIR="$prefix/include" \
    -DGMP_LIBRARY="$prefix/lib/libgmp.so" -DGMPXX_LIBRARY="$prefix/lib/libgmpxx.a" \
    -DOPENCL_INCLUDE_DIR="$sources/OpenCL-Headers-2024.10.24" -DJSON_INCLUDE_DIR="$sources/json/include" \
    -DCMAKE_CXX_FLAGS="$flags" -DCMAKE_EXE_LINKER_FLAGS='-static-libstdc++ -static-libgcc' \
    -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON -DCMAKE_INSTALL_RPATH='$ORIGIN'
cmake --build "$build" --parallel "$jobs" --target waveMiner
rm -rf "$package" "$package.tar.gz"
mkdir -p "$package"
cp "$build/waveMiner" "$package/"
cp -L "$prefix/lib/libgmp.so.10" "$package/"
cp "$root/LICENSE" "$root/COPYRIGHT" "$package/"
cp "$sources/mbedtls-3.6.8/LICENSE" "$package/LICENSE.mbedtls"
cp -r "$root/examples" "$package/"
(cd "$root/dist" && tar -czf "$name.tar.gz" "$name")
echo "Libraries waveMiner needs:"
readelf -d "$package/waveMiner" | grep -E 'NEEDED|RUNPATH|RPATH'
glibc="$(objdump -T "$package/waveMiner" "$package/libgmp.so.10" | grep -o 'GLIBC_[0-9.]*' | sort -uV | tail -1)"
echo "Newest glibc symbol version: $glibc"
[[ "$(printf '%s\n' "$glibc" GLIBC_2.31 | sort -V | tail -1)" == GLIBC_2.31 ]] || { echo "It would need a newer glibc than 2.31" >&2; exit 1; }
echo "Linux package: $package.tar.gz"
