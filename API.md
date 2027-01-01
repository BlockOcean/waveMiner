# API reference

With the API, other programs can read the statistics of the miner. They can also pause, restart or change the miner
while it mines. The API works in Pool mode and in Solo mode. It is disabled by default.

[Enable the API](#enable-the-api) · [Send a request](#send-a-request) · [Statistics](#statistics) ·
[Prometheus](#prometheus) · [Commands](#commands) · [Errors](#errors)

| Request | Description |
| --- | --- |
| [`GET /stats`](#statistics) | Shows all statistics as JSON. |
| [`GET /metrics`](#prometheus) | Shows the same numbers for Prometheus. |
| [`GET /settings`](#read-the-settings) | Shows the GPU settings that you can change while the miner mines. |
| [`POST /settings`](#change-the-settings) | Changes GPU settings. |
| [`POST /pause`](#pause-and-resume) | Pauses mining, or only one GPU. |
| [`POST /resume`](#pause-and-resume) | Starts mining again after a pause. |
| [`POST /restart`](#restart) | Restarts mining, also on GPUs that stopped after errors. |

## Enable the API

Specify a port and a password in your settings file. Then start the miner.

```ini
APIPort = 2001
APIPassword = choose-a-long-password
APINetworks = 192.168.1.0/24, 10.0.5.7
```

| Setting | Description |
| --- | --- |
| `APIPort` | The port of the API. The default is `0`, which disables the API. |
| `APIPassword` | The password of the API. The API does not start without a password. |
| `APINetworks` | The networks and addresses that can connect, with commas between them. By default, only the PC that runs the miner can connect. That PC can always connect. |

To connect from a different PC, also open the port in the firewall of the PC that runs the miner.

**Caution:** Do not forward the port of the API to the internet. The password and the answers are not encrypted.

Use the API only on a network that you trust, or through a VPN or an SSH tunnel.

## Send a request

The API uses HTTP with a user name and a password (Basic authentication). The password is `APIPassword`. You can use
any user name. The examples in this file use `curl`:

```sh
curl -u miner:choose-a-long-password http://192.168.1.50:2001/stats
```

- The API supports IPv4. It does not support IPv6 or HTTPS.
- The maximum size of a request is 8,192 bytes.
- You can open the address of `/stats` in a browser. But scripts in other web pages cannot access the API.
- The answers do not contain your user names, passwords or payout address.

## Statistics

`GET /stats` shows the statistics as JSON. The miner updates the speeds and the sensors in the interval that
`RefreshInterval` sets. If the miner or the GPU does not have a value, it is `null`.

### General

| Name | Meaning |
| --- | --- |
| `miner` | The name and the version of the miner. |
| `mode` | `Pool` or `Solo`. |
| `status` | The current state of the miner: `connecting`, `starting`, `mining`, `dev fee`, `retuning`, `paused` or `reconnecting`. |
| `mining` | `true` if the miner mines now. This includes the dev fee and a retune. |
| `paused` | `true` if you paused all GPUs. |
| `uptime_seconds` | The time since the start of the miner. |
| `connected_seconds` | In Pool mode, the time since the connection to the pool. During the dev fee, it is the time on the pool of the developer. It is `null` in Solo mode, during a pause and without a connection. |
| `height` | The height of the block that the miner searches. |
| `difficulty` | The difficulty. |
| `primorial` | The primorial that the miner uses. |
| `candidates_per_second` | The speed in candidates per second, in the last interval. It is 0 while the miner does not mine. |
| `prime_tests_per_second` | The Fermat tests per second. It is 0 while the miner does not mine. |
| `blocks_per_day` | The estimated blocks per day, from the speed in the last 10 minutes. This number includes the dev fee. It is 0 while the miner does not mine. |
| `coins_per_day` | The estimated RIC per day that you receive after the dev fee. It is 0 while the miner does not mine. |
| `r` | The average number of tests that the miner needs to find a prime, since the start. |
| `expected_r` | The r that is normal for the difficulty and the sieve depth. If `r` is much higher, a GPU possibly has errors. |

### Shares and blocks

The numbers count from the start of the miner.

| Name | Meaning |
| --- | --- |
| `shares.accepted` | The shares that the pool accepted (only in Pool mode). |
| `shares.rejected` | The shares that the pool refused because they were invalid (only in Pool mode). |
| `shares.stale` | The shares for a job that was no longer valid (only in Pool mode). |
| `blocks.found` | The blocks that the miner found and that the pool or the node accepted. |
| `blocks.expected` | The estimated number of blocks for the speed of the miner in this time. |
| `blocks.orphaned` | The blocks that the network replaced with a different block (only in Solo mode). |
| `blocks.stale` | The blocks that the miner found too late (only in Solo mode). |
| `blocks.rejected` | The blocks that the node refused (only in Solo mode). |

### Pools and nodes

`servers` is a list of your pools or nodes, in the order of priority.

| Name | Meaning |
| --- | --- |
| `priority` | The position in the list. The first server has the number 1. |
| `server` | The address of the server. |
| `status` | `mining`, `connected`, `connecting`, `standby`, `login refused` or `failed`. In Solo mode, it is `mining`, `standby` or `failed`. |
| `mining` | `true` if the miner mines on this server now. |
| `up` | `true` if the miner has a connection to this server. In Solo mode, only the node that the miner uses has `true`. |

### Dev fee

| Name | Meaning |
| --- | --- |
| `dev_fee.percent` | The dev fee in percent. |
| `dev_fee.active` | `true` while the miner mines for the developer (only in Pool mode). |
| `dev_fee.seconds` | The total time for the dev fee since the start (only in Pool mode). |
| `dev_fee.stretches` | The number of dev fee periods since the start (only in Pool mode). |
| `dev_fee.skipped` | The number of dev fee periods that the miner skipped, because the pool of the developer was not available (only in Pool mode). |

### Members of the pattern

`members` is a list with the members of the pattern.

| Name | Meaning |
| --- | --- |
| `member` | The name of the member, for example `n` or `n+2`. |
| `r` | The average number of tests to find a prime for this member. |

### GPUs

`gpus` is a list of the GPUs that the miner uses.

| Name | Meaning |
| --- | --- |
| `gpu` | The number of the GPU, as in `--list-opencl-devices`. |
| `name` | The name of the GPU. |
| `mining` | `true` if this GPU mines now. |
| `paused` | `true` if you paused this GPU. |
| `stopped` | The reason why this GPU stopped, or `null` if it did not stop. |
| `candidates_per_second` | The speed of this GPU. It is 0 while the GPU does not mine. |
| `blocks_per_day` | The estimated blocks per day of this GPU. It is 0 while the GPU does not mine. |
| `r` | The r of this GPU since the start. |
| `shares.accepted`, `shares.rejected`, `shares.stale` | The shares of this GPU (only in Pool mode). A GPU with rejected shares possibly has errors. |
| `blocks` | The blocks that this GPU found. |
| `temperature.edge_celsius` | The temperature at the edge of the chip. |
| `temperature.hotspot_celsius` | The highest temperature in the chip. |
| `temperature.memory_celsius` | The temperature of the GPU memory. |
| `power_watts` | The power that the GPU uses. |
| `fan_percent`, `fan_rpm` | The speed of the fan. |
| `core_clock_mhz`, `memory_clock_mhz` | The clocks. |
| `memory_used_bytes` | The GPU memory in use. |

## Prometheus

`GET /metrics` shows the numbers of `/stats` in the format of Prometheus. You can use them for graphs and alerts in
Grafana. Add this to `scrape_configs`:

```yaml
- job_name: waveMiner
  basic_auth:
    username: miner
    password: choose-a-long-password
  static_configs:
    - targets: ["192.168.1.50:2001"]
```

The names come from the names in `/stats`:

- Each name starts with `waveminer_`. For example, `difficulty` becomes `waveminer_difficulty`.
- The parts of a name have `_` between them. For example, `shares.accepted` becomes `waveminer_shares_accepted`.
- The names for a GPU, a server and a member start with `waveminer_gpu_`, `waveminer_server_` and `waveminer_member_`. Labels
  show which one it is, for example `waveminer_gpu_power_watts{gpu="0",name="RX 5700 XT"}`.
- `true` is 1, and `false` is 0.
- A value that is `null` in `/stats` is not in `/metrics`. Texts are also not in `/metrics`. Only `waveminer_info` has the
  version and the mode as labels.

These alerts are useful:

| Alert | Meaning |
| --- | --- |
| `waveminer_mining == 0` | The miner does not mine. |
| `waveminer_gpu_mining == 0` | A GPU does not mine. |
| `waveminer_gpu_temperature_hotspot_celsius > 100` | A GPU is too hot. Use the limit that is correct for your GPU. |

If you pause the miner or a GPU yourself, `waveminer_paused` or `waveminer_gpu_paused` is 1.

## Commands

Send the commands with POST. The answer confirms the command, or it explains why the miner did not execute it. The miner
also logs each command with the address of the sender.

### Pause and resume

`POST /pause` pauses mining. The pause continues until you send `POST /resume`. The averages do not include the pause.

To pause or resume only one GPU, add its number:

```sh
curl -u miner:choose-a-long-password -X POST "http://192.168.1.50:2001/pause?gpu=1"
curl -u miner:choose-a-long-password -X POST "http://192.168.1.50:2001/resume?gpu=1"
```

### Restart

`POST /restart` restarts mining. It also starts the GPUs that stopped after errors. The statistics continue.

```sh
curl -u miner:choose-a-long-password -X POST http://192.168.1.50:2001/restart
```

### Read the settings

`GET /settings` shows the GPU settings that you can change while the miner mines. They have the same format as the
settings file.

```sh
curl -u miner:choose-a-long-password http://192.168.1.50:2001/settings
```

[examples/reference.conf](examples/reference.conf) explains these settings. They are in the sections "Settings for each
GPU" and "GPU tuning".

### Change the settings

`POST /settings` changes one or more of these settings. Enter each setting on its own line, as in the settings file. Specify
one value for all GPUs, or one value for each GPU.

```sh
curl -u miner:choose-a-long-password -d "GPUPowerLimit = -10" http://192.168.1.50:2001/settings
```

- `GPUPowerLimit`, `GPUCoreClockMax`, `GPUCoreClockOffset`, `GPUMemoryClockMax` and `GPUFan` take effect immediately.
- All other settings restart mining, which takes a few seconds.
- If no GPU can start with the new settings, the miner uses the previous settings again.
- If only some of the GPUs cannot start, the other GPUs continue to mine. `stopped` in `/stats` shows why a GPU stopped.
  To start it again, send valid settings.

The changes remain active until you stop the miner. To make them permanent, copy the lines from `GET /settings` into the settings
file.

You can change the pools, the logins, the payout address and the dev fee only in the settings file.

## Errors

If the API cannot process a request, the answer contains the reason and one of these HTTP status codes:

| Code | Meaning |
| --- | --- |
| 202 | The miner is busy. It will execute the command as soon as possible. |
| 400 | The request or a setting is invalid. |
| 401 | The password is missing or incorrect. |
| 403 | The request comes from a web page. |
| 404 | The address does not exist. |
| 405 | The method is incorrect. Use GET or POST, as the answer specifies. |
| 413 | The request is too large. |
| 503 | The miner is busy. Try again later. |

If you receive no answer, the address of your PC is not in `APINetworks`.
