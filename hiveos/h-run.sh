#!/usr/bin/env bash
# (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT
# HiveOS runs this script to start the miner. When the miner stops, HiveOS runs the script again after a few seconds.
cd "$(dirname "$0")" || exit 1
. ./h-manifest.conf
mkdir -p "$(dirname "$CUSTOM_LOG_BASENAME")"
# h-stats.sh finds the PCI bus of each GPU in this list.
./waveMiner --list-opencl-devices < /dev/null > opencl-devices.txt 2>&1
# After an error, the miner waits for Enter. Without input, it stops instead, and HiveOS can start it again.
# tee ignores the Ctrl+C of "miner stop". Thus the last lines of the miner also go into the log.
./waveMiner "$CUSTOM_CONFIG_FILENAME" < /dev/null 2>&1 | tee -ai "$CUSTOM_LOG_BASENAME.log"
