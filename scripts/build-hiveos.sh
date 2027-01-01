#!/usr/bin/env bash
# (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT
# Builds the HiveOS package dist/<CUSTOM_NAME>-<version>.tar.gz from the released Linux package in dist, so that
# HiveOS runs the same program. The script first checks the released package against dist/SHA256SUMS.txt.
# The version comes from CMakeLists.txt, as in build-release.sh. HiveOS takes the miner name from the name of the
# archive, and the archive contains one folder with this name (CUSTOM_NAME in h-manifest.conf).
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
source "$root/hiveos/h-manifest.conf"
version="$(sed -n 's/^set(WAVEMINER_VERSION \([0-9.]*\))$/\1/p' "$root/CMakeLists.txt")"
[[ -n "$version" ]] || { echo "No WAVEMINER_VERSION in CMakeLists.txt" >&2; exit 1; }
release="waveMiner-$version-linux-x64"
archive="$root/dist/$CUSTOM_NAME-$version.tar.gz"

(cd "$root/dist" && awk -v file="$release.tar.gz" '$2 == file' SHA256SUMS.txt | sha256sum -c -)
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
tar -xzf "$root/dist/$release.tar.gz" -C "$work"
mkdir "$work/$CUSTOM_NAME"
cp -a "$work/$release/"{waveMiner,libgmp.so.10,LICENSE,COPYRIGHT,README.md,third-party-licenses} "$work/$CUSTOM_NAME/"
install -m 644 "$root/hiveos/h-manifest.conf" "$work/$CUSTOM_NAME/"
install -m 755 "$root/hiveos/"{h-config.sh,h-run.sh,h-stats.sh} "$work/$CUSTOM_NAME/"
tar -czf "$archive" --sort=name --owner=0 --group=0 --numeric-owner -C "$work" "$CUSTOM_NAME"
tar -tzvf "$archive"
