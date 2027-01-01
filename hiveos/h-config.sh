#!/usr/bin/env bash
# (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT
# HiveOS sources this script before each start of the miner. The script writes the settings file from the flight sheet.
# The lines of "Extra config arguments" come last, because a later setting replaces an earlier one.

if [[ -z $CUSTOM_TEMPLATE ]]; then
	echo "The flight sheet has no wallet and worker template. Enter %WAL%.%WORKER_NAME% in the settings of the custom miner."
	return 1 2>/dev/null || exit 1
fi
# Each pool URL after the first one is a backup pool with the same login.
read -r -d '' -a pools <<< "$CUSTOM_URL"
[[ ${#pools[@]} -gt 0 ]] || pools=(stratum+ssl://stratum.blockocean.com:28336)
{
	echo "Mode = Pool"
	echo "Host = ${pools[0]}"
	echo "Username = $CUSTOM_TEMPLATE"
	echo "Password = ${CUSTOM_PASS:-x}"
	for pool in "${pools[@]:1}"; do echo "Host = $pool"; done
	# HiveOS keeps the output of the miner in its log. A debug file would fill the flash drive.
	echo "RawOutput = Yes"
	echo "LogDebug = No"
	# h-stats.sh reads the statistics from the API. By default, only this PC can connect to the API.
	echo "APIPort = 2001"
	echo "APIPassword = $(od -An -N16 -tx1 /dev/urandom | tr -d ' \n')"
	# One setting on each line, as Key = Value, without spaces at the start and at the end
	sed -e 's/\r$//' -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//' -e '/^$/d' \
		-e 's/^\([^#=]*[^#=[:space:]]\)[[:space:]]*=[[:space:]]*/\1 = /' <<< "$CUSTOM_USER_CONFIG"
} > "$CUSTOM_CONFIG_FILENAME"
chmod 600 "$CUSTOM_CONFIG_FILENAME"
