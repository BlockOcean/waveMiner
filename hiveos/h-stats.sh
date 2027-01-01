#!/usr/bin/env bash
# (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT
# The agent of HiveOS sources this script every 10 seconds. The script reads the statistics from the API of the miner.
# It sets khs, the total speed in kH/s, and stats, the JSON for HiveOS. The speed is in candidates per second, which
# HiveOS shows as H/s.
dir="$(dirname "${BASH_SOURCE[0]}")"
. "$dir/h-manifest.conf"
port=$(sed -n 's/^APIPort = //p' "$CUSTOM_CONFIG_FILENAME" | tail -n 1)
password=$(sed -n 's/^APIPassword = //p' "$CUSTOM_CONFIG_FILENAME" | tail -n 1)
answer=$(curl -s -m 5 -u "hiveos:$password" "http://127.0.0.1:$port/stats")
# The PCI bus number of each GPU number, from the list of h-run.sh. For example, PCI 0a:00.0 has the bus number 10.
pci='^GPU ([0-9]+): .*, PCI ([0-9a-f]+:)?([0-9a-f]+):[0-9a-f]+\.[0-9a-f]+,'
buses=
while IFS= read -r line; do
	[[ $line =~ $pci ]] && buses+="${buses:+,}\"${BASH_REMATCH[1]}\":$((16#${BASH_REMATCH[3]}))"
done < "$dir/opencl-devices.txt"
khs=$(jq '.candidates_per_second / 1000' <<< "$answer" 2>/dev/null)
[[ -n $khs ]] || khs=0
# Stale shares are not invalid. Thus HiveOS shows only the invalid shares as rejected shares.
stats=$(jq -c --argjson bus "{$buses}" '{
	hs: [.gpus[].candidates_per_second],
	hs_units: "hs",
	temp: [.gpus[].temperature.edge_celsius],
	fan: [.gpus[].fan_percent],
	uptime: (.uptime_seconds // 0 | floor),
	ver: (.miner | ltrimstr("waveMiner ")),
	ar: [.shares.accepted, .shares.rejected],
	algo: "riecoin",
	bus_numbers: [.gpus[] | $bus[.gpu | tostring]]
}' <<< "$answer" 2>/dev/null)
