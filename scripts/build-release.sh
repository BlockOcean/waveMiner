#!/usr/bin/env bash
# Builds the release packages from the last commit: dist/waveMiner-<version>-windows-x64.zip,
# dist/waveMiner-<version>-linux-x64.tar.gz and the HiveOS package dist/waveminer-<version>.tar.gz (build-hiveos.sh).
# The Windows and Linux packages contain the README, the examples and all licenses, but not the test programs. The
# script also writes dist/SHA256SUMS.txt.
# It does not need an internet connection. The archives for build-windows.sh and build-linux.sh must be in
# .deps/downloads.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLVM_MINGW_ROOT="${LLVM_MINGW_ROOT:-/opt/llvm-mingw/20260616-ucrt}"
[[ -z "$(git -C "$root" status --porcelain --untracked-files=no)" ]] || { echo "Commit or set aside the changes first" >&2; exit 1; }
version="$(sed -n 's/^set(WAVEMINER_VERSION \([0-9.]*\))$/\1/p' "$root/CMakeLists.txt")"
[[ -n "$version" ]] || { echo "No WAVEMINER_VERSION in CMakeLists.txt" >&2; exit 1; }
commit="$(git -C "$root" describe --always)"
sources="$root/.deps/src" dist="$root/dist"
"$root/scripts/build-windows.sh" release
"$root/scripts/build-linux.sh" release

# package <windows|linux> <files of the built package...>
# Creates the folder of one release package.
package() {
    local system="$1" name="waveMiner-$version-$1-x64" licences file
    shift
    rm -rf "${dist:?}/$name"
    licences="$dist/$name/third-party-licenses"
    mkdir -p "$licences"
    for file in "$@" LICENSE COPYRIGHT examples; do cp -r "$dist/waveMiner-$system-x64-release-$commit/$file" "$dist/$name/"; done
    cp "$root/examples/blockocean.conf" "$dist/$name/waveMiner.conf" # The settings that the miner reads by default
    cp "$root/README.md" "$root/API.md" "$dist/$name/"
    cp "$root/third-party-licenses/README-$system.txt" "$licences/README.txt"
    cp "$root/third-party-licenses/AMD-ADL-SDK-LICENSE.txt" "$licences/"
    for file in COPYING.LESSERv3 COPYINGv3 COPYINGv2; do cp "$sources/gmp-6.3.0/$file" "$licences/GMP-$file.txt"; done
    cp "$sources/curl-8.14.1/COPYING" "$licences/curl-COPYING.txt"
    cp "$sources/json/LICENSE.MIT" "$licences/nlohmann-json-LICENSE.MIT.txt"
    cp "$sources/OpenCL-Headers-2024.10.24/LICENSE" "$licences/OpenCL-Headers-LICENSE.txt"
    if [[ "$system" == windows ]]; then
        cp "$LLVM_MINGW_ROOT/LICENSE.TXT" "$licences/LLVM-LICENSE.txt"
        cp "$root/third-party-licenses/MinGW-w64-runtime-COPYING.txt" "$licences/"
    else
        cp "$sources/mbedtls-3.6.8/LICENSE" "$licences/MbedTLS-LICENSE.txt"
        cp "$root/third-party-licenses/GCC-runtime-copyright.txt" "$licences/"
    fi
}
package windows waveMiner.exe libgmp-10.dll libgmpxx-4.dll libc++.dll libunwind.dll
package linux waveMiner libgmp.so.10
cd "$dist"
rm -f "waveMiner-$version-windows-x64.zip" "waveMiner-$version-linux-x64.tar.gz"
cmake -E tar cf "waveMiner-$version-windows-x64.zip" --format=zip "waveMiner-$version-windows-x64"
tar -czf "waveMiner-$version-linux-x64.tar.gz" --owner=0 --group=0 "waveMiner-$version-linux-x64"
sha256sum "waveMiner-$version-windows-x64.zip" "waveMiner-$version-linux-x64.tar.gz" > SHA256SUMS.txt
"$root/scripts/build-hiveos.sh" # It checks the Linux package against SHA256SUMS.txt
hiveos="$(source "$root/hiveos/h-manifest.conf" && echo "$CUSTOM_NAME-$version.tar.gz")"
sha256sum "$hiveos" >> SHA256SUMS.txt
cat SHA256SUMS.txt
