# waveMiner

waveMiner is a Riecoin miner for AMD GPUs on Windows and Linux. You can
mine solo with Riecoin Core, or you can mine with a Stratum pool. The miner selects the
settings for each GPU automatically. Thus one miner can use different GPUs at the same time.

[Quick start](#quick-start) · [Pool mining](#pool-mining) · [Solo mining](#solo-mining) · [Dev fee](#dev-fee) ·
[Multiple GPUs](#multiple-gpus) · [HiveOS](#hiveos) · [Tuning](#tuning) · [Advanced tuning](#advanced-tuning) ·
[Troubleshooting](#troubleshooting) · [Build from source](#build-from-source) · [List of all settings](examples/reference.conf) ·
[API reference](API.md)

## Quick start

You need a 64-bit x86 PC with an AMD Vega GPU or an AMD RDNA GPU. We recommend GPUs
with 8 GB of memory or more. The miner calculates the largest possible prime table for each
GPU.

A typical PC needs about 2.5 GiB of free system memory. All GPUs use the same prime table in
system memory.

### Windows 10 and 11

| Radeon series | Driver |
| --- | --- |
| **RX 7000 and RX 9000** | Use **AMD Software: Adrenalin Edition 25.9.1** with **OpenCL 3652.0** for this release. |
| RX 6000 | We do not know which driver version is necessary. Before you change the driver, check the OpenCL version and the local memory in the device list. |
| RX 5000 | You can use any AMD driver with OpenCL support. |

If you have an RX 7000 or an RX 9000, check the device list (see [Run the benchmark](#run-the-benchmark)).
It must show `AMD-APP (3652.0)` and `64 KiB local memory`. Some newer drivers report only
32 KiB of local memory. The sieve then uses smaller slices, and mining can be slower.

### Linux

1. Install the ROCm OpenCL runtime from AMD.
2. Install the OpenCL loader (`libOpenCL.so.1`).
3. Verify that your user has access to the render device of the GPU.

The program in the package runs on Ubuntu 20.04, Debian 11 and newer systems (glibc 2.31
or newer). If your system is older, [build the miner from source](#build-from-source).

### Run the benchmark

You do not need a wallet or a pool account for the benchmark.

1. Unpack the package for your operating system. Keep all files together in one folder.
2. Open a terminal in this folder.
3. Run the first command below. It lists the GPUs.
4. Run the second command. It starts the benchmark, which takes 10 minutes.

**Windows PowerShell**

```powershell
.\waveMiner.exe --list-opencl-devices
.\waveMiner.exe .\examples\benchmark-network.conf
```

**Linux**

```sh
./waveMiner --list-opencl-devices
./waveMiner examples/benchmark-network.conf
```

You can use the files in [examples](examples/) with all supported AMD GPUs, because the miner
selects the settings for your GPU automatically. When you start the miner for the first time, it
builds the OpenCL programs. It saves them in the folder `opencl-cache`, next to the
miner.

## Pool mining

The package contains the settings file `waveMiner.conf`. The miner reads this file when you start it
without a file name. This file contains the settings for the BlockOcean pool.
To mine there, follow these steps:

1. Open `waveMiner.conf`.
2. Replace `YOUR_RIECOIN_ADDRESS` with your Riecoin address.
3. Save the file.
4. Start the miner with `.\waveMiner.exe` on Windows or `./waveMiner` on Linux.

```ini
Mode = Pool
Host = stratum+ssl://stratum.blockocean.com:28336
Username = YOUR_RIECOIN_ADDRESS
Password = x
```

If you do not want your address on the public pages of the pool, set `Password = hide`. The file
`waveMiner.conf` contains this line as a comment.

The same settings are in [the BlockOcean example](examples/blockocean.conf). To use another pool:

1. Copy [the pool example](examples/pool.conf) to the folder of the miner, and name the copy `waveMiner.conf`.
2. Replace the address, the username and the password with the data from your pool. Some pools
   use a worker name as the username, and other pools use a payout address.
3. Start the miner with `.\waveMiner.exe` on Windows or `./waveMiner` on Linux.
4. Check the dashboard. If it shows **accepted shares**, the pool credits your shares.

Set `Host` to the address that your pool shows. If you specify only the name of the pool,
specify the port number in `Port`.

### TLS

If your pool has a TLS port (also called SSL), use it. Enter `stratum+ssl://` or
`stratum+tls://` before the name of the pool:

```ini
Host = stratum+ssl://stratum.blockocean.com:28336
```

The miner checks the certificate of the pool. Thus nobody between you and the pool can steal
your hashrate.

The miner refuses a self-signed certificate. It then displays a line such as
`TLSPin = sha256//...`, which contains the key of the pool. To use this pool, follow these steps:

1. Ask the operator of the pool to confirm this key.
2. If the key is correct, add the line to your settings file, below the `Host` line of the pool.
3. Start the miner again.

The miner then trusts only this key.

`TLSVerify = No` disables these checks. We do not recommend it.

### Backup pools

You can specify more than one pool. List the pools in the order of their priority. Each `Host`
line starts a new pool, and the lines below it apply to that pool. If a pool has no
`Username` and no `Password`, the miner uses those of the pool before it.

```ini
Mode = Pool
Host = stratum+ssl://stratum.blockocean.com:28336
Username = YOUR_RIECOIN_ADDRESS
Password = x

Host = stratum+tcp://backup.example.net:3333
```

The miner uses the first pool that works. If the connection ends, the miner reconnects to the
same pool. If this fails, the miner switches to the next pool in a few seconds.

Every 30 seconds, the miner attempts to reconnect to the pools with a higher priority. When one of them
has worked for 2 minutes, the miner returns to it. If a pool refuses the login, the miner waits 5
minutes before the next attempt.

The miner always sends a share to the pool that sent the job.

You can also use your own Riecoin Core node as the last backup. The miner then mines solo when
no pool answers. When a pool works again, the miner returns to it. List the node after all
pools, with `http://` before its address, and add your `PayoutAddress` (see [Solo mining](#solo-mining)):

```ini
Host = http://127.0.0.1:28332
Cookie = /path/to/.cookie
PayoutAddress = YOUR_RIECOIN_ADDRESS
```

## Solo mining

1. Add the line `server=1` to the file `riecoin.conf` of Riecoin Core.
2. Start Riecoin Core, and wait until it is fully synchronized.
3. Copy [the solo example](examples/solo.conf) to the folder of the miner, and name the copy `waveMiner.conf`.
4. Specify the login for your node:
   - If the node uses a cookie file, replace `Username` and `Password` with `Cookie`. Set
     `Cookie` to the path of the file `.cookie` of the node.
   - If the node has an RPC user and password, set `Username` and `Password`. Do not set `Cookie`.
5. Set `PayoutAddress` to **your own Riecoin address**. It starts with `ric1p` or `ric1q`.
6. Start the miner with `.\waveMiner.exe` or `./waveMiner`.

```ini
Mode = Solo
Host = 127.0.0.1
Port = 28332
Cookie = /path/to/.cookie
PayoutAddress = YOUR_RIECOIN_ADDRESS
```

Before the miner starts to mine, it asks the node to read your payout address. If the node
reads a different address, or if the node is on a different network, the miner does not mine.

To stop the miner, press **Ctrl+C**.

You can use more than one node. Add a `Host` line for each node, with the login of that node
below it. The miner receives its jobs from the first node that works and has the newest block. It
submits each block that it finds to all nodes.

## Dev fee

The miner has a dev fee of 5% for its developer. The dev fee is enabled by default. The startup
messages show the recipient.

- **Pool mining:** For 5 minutes of every 100, the miner mines on the pool of the developer,
  `dev-stratum.blockocean.com:28336`, with TLS. Then it returns to your pool. During this
  time, the dashboard shows **DEV FEE**. If the miner cannot connect to this pool, it
  continues to mine for you. It does not recover the skipped minutes later.
- **Solo mining:** Each block that you find pays 5% of its reward to the address of the developer,
  `ric1qzlllpywuh3vwvpgykqg2jl6vxkaf3dp0qg44r6`. The same block pays the rest to your
  `PayoutAddress`.
- **Benchmark and Search:** There is no dev fee.

The number of blocks per day shows the full speed of your GPUs. The number of RIC per day shows your part
after the dev fee.

To change the dev fee, set `DevFee` to a percentage from 0 to 100. This line disables it:

```ini
DevFee = 0
```

## Multiple GPUs

By default, the miner uses all AMD GPUs (`OpenCLDevices = All`). To select only some of them,
specify their GPU numbers or their PCI addresses from `--list-opencl-devices`. If the order of
your GPUs can change, use the PCI addresses.

```ini
OpenCLDevices = 0, 2
PrimeTableLimit = Auto, 4294967295
```

In this example, the miner selects the sieve depth for GPU 0, and GPU 2 uses a fixed limit.

Many settings can have a different value for each GPU. One value applies to all selected GPUs.
A list must have one value for each GPU, in the order of `OpenCLDevices`. Other settings, such
as `SieveIterations`, always apply to all GPUs.

The GPUs can have different amounts of memory. With `PrimeTableLimit = Auto`, the miner
selects the largest sieve depth that fits in the free memory of each GPU.

If you specify numbers, enter one number for each GPU. Then a GPU with little memory does not
reduce the sieve depth of a GPU with more memory.

The startup messages show for each GPU the sieve depth, the memory that it needs and the
memory that is free. If a number needs more memory than the GPU has free, the miner shows a
warning.

## HiveOS

You can use waveMiner on HiveOS as a custom miner. HiveOS then shows the speed, the temperature
and the fan of each GPU, and the accepted and invalid shares. The speed is in candidates per
second, which HiveOS shows as H/s.

The miner needs a HiveOS image with Ubuntu 20.04 or newer. The images with Ubuntu 18.04
(HiveOS 0.6-222 and older) cannot run the miner, because their glibc is too old.

To mine with HiveOS, follow these steps:

1. In HiveOS, add a wallet with your Riecoin address.
2. Create a flight sheet with this wallet.
3. Select "Configure in miner" as the pool.
4. Select "Custom" as the miner.
5. Open the setup of the custom miner. Enter the values from the table below.
6. Save the flight sheet. Then apply it to your PC.

| Field | Value |
| --- | --- |
| Installation URL | `https://github.com/BlockOcean/waveMiner/releases/download/v1.0.0/waveminer-1.0.0.tar.gz` |
| Miner name | `waveminer` |
| Wallet and worker template | `%WAL%.%WORKER_NAME%` |
| Pool URL | For the BlockOcean pool, leave it empty. For a different pool, enter its address, for example `stratum+ssl://pool.example.org:3334`. |
| Pass | Leave it empty, or enter the password of your pool. On the BlockOcean pool, `hide` removes your address from the public pages of the pool. |
| Extra config arguments | More settings for the miner, with one `Key = Value` on each line, for example `OpenCLDevices = 0, 1`. |

At each start of the miner, HiveOS writes a new settings file from the flight sheet. Change the
settings in the flight sheet, not in the file. A setting in "Extra config arguments" replaces the
same setting from the flight sheet. To add backup pools, enter their addresses after the first pool
URL, with a space between them.

HiveOS reads the statistics from the API of the miner on port 2001. Only the PC itself can connect
to this port.

Set the clocks, the power limit and the fans in HiveOS. Do not also use the GPU tuning settings of
the miner, because they change the same values.

## CPU mining

The miner can also mine on the CPU instead of the GPUs. A CPU is much slower than a GPU. CPUs
with AVX-512 IFMA provide the best performance, for example AMD Zen 4 and newer. They test eight
numbers at the same time.

```ini
ComputeBackend = CPU
Threads = 0
```

With `Threads = 0`, the miner uses all CPU threads. It also selects the fastest code for your
CPU. To select it yourself, set `CPUFermat` and `CPUSieveISA`. The [list of all settings](examples/reference.conf)
shows their values.

On the CPU, the largest `PrimeTableLimit` is 4294967296. With the automatic value, the miner
needs several GiB of system memory. If your PC does not have enough memory, set a lower
`PrimeTableLimit`.

## Tuning

**Start with the automatic settings. Then compare the final average in `blocks/d`.**

A larger sieve depth removes more composite numbers before the GPU runs the Fermat tests
(PRP). This can reduce the candidates per second (`c/s`) but increase the estimated blocks
per day. The value `r` on the dashboard shows how many tests the GPU needs, on average, to find
a prime.

Do not use the number of blocks that you find to compare short runs. This number depends too
much on luck.

### Measure the automatic settings first

Use the [network benchmark](examples/benchmark-network.conf) from the quick start. It
sets `BenchmarkNetworkOffsets = Yes`. Then the benchmark uses the same primorial as real mining
at that difficulty. The file [benchmark.conf](examples/benchmark.conf) allows a larger
primorial. Thus it can show higher results at the same difficulty.

| GPU | Average candidates/s | Estimated blocks/day |
| --- | ---: | ---: |
| RX 5700 XT | 179,000 | 13.9 |
| RX 9070 XT | 410,000 | 31.9 |

These results are from runs of 600 seconds on Windows, with difficulty 1152, network offsets,
automatic GPU settings and AMD OpenCL 3652.0. For each comparison, use the same difficulty,
driver, GPUs and power settings.

### Compare one change at a time

You can specify settings after the name of the file. They override the settings in the file for
this run. This example compares two work sizes on GPU 0. In the second run, the GPU searches
twice as many positions before it receives the next range of positions (a reservation).

```powershell
.\waveMiner.exe .\examples\benchmark-network.conf OpenCLDevices=0
.\waveMiner.exe .\examples\benchmark-network.conf OpenCLDevices=0 SieveIterations=2048
```

On Linux, use `./waveMiner` and forward slashes. Then repeat the two runs in the opposite order,
and compare the averages. If the difference is smaller than the difference between two equal
runs, keep the default.

| Setting | What to test |
| --- | --- |
| `PrimeTableLimit` | The largest **prime** that the sieve uses. `Auto` selects the largest value that fits in the free memory of each GPU when the miner starts, up to `8589934591`. Before you start the miner, close other programs that use the GPU. If the sieve takes too long, test a lower number. |
| `OpenCLBigPrimeStart` | Changes how the sieve processes large primes. The sieve depth does not change. Set a fixed `PrimeTableLimit`, and compare `536870912`, `1073741824` and `2147483648`. The value must be lower than `PrimeTableLimit`. `0` disables the big-prime sieve. |
| `SieveIterations` | Compare `1024` (default) and `2048`. With larger reservations, the GPU prepares new work less frequently, but the primorial can become smaller. The startup messages show the primorial. |
| `OpenCLBatchSize` | Compare `65536` (default) and `32768`. Smaller batches become full sooner and use less memory, but the GPU starts them more frequently. |
| `OpenCLPipelineDepth` | The default is `2` independent queues for each GPU. To use less memory, test `1`. Do not change the batch size at the same time. |

With `Auto`, the big-prime sieve starts at `536870912` on RDNA 4 and at `2147483648` on other
GPUs. If `PrimeTableLimit` is lower, the miner disables this sieve. A `PrimeTableLimit` above 2³² requires
this sieve.
The largest `PrimeTableLimit` that you can set is `17179869183` (2³⁴ − 1). A larger prime
table can take more time than it saves, even if it fits in the GPU memory.

### Power, clocks and fans

`--list-opencl-devices` shows which of these settings the AMD driver supports for each GPU, and
their ranges. By default, the miner does not change them.

For example, to reduce the power limit by 10%, set `GPUPowerLimit = -10`. Then compare the
estimated blocks per day for each watt.

- **Core clock:** Use `GPUCoreClockMax` or `GPUCoreClockOffset`, in MHz. The list shows which of
  the two your driver supports.
- **Memory clock:** Use `GPUMemoryClockMax`. Check the units in the list first. Some drivers
  use half of the memory clock that Adrenalin shows. Windows and Linux can show different
  numbers for the same GPU.
- **Fan:** `GPUFan` sets a fixed speed in percent.

When you stop the miner, it restores the settings that the GPU had before. This includes
Ctrl+C and closing the window or the terminal. After a crash, the GPU can still have your
tuning. To reset it, run `.\waveMiner.exe --reset-gpu-tuning` (on Linux, `./waveMiner --reset-gpu-tuning`).
This command sets **all AMD GPUs** to the defaults of the driver.

Other programs can also control the GPU, for example a fan tool or a power tool. Such a program
can change your settings. The miner then shows a warning a few seconds after the start. When
the miner stops, it does not change the value of the other program, and it shows a message.

#### Enable tuning on Linux

On Linux, only root can change these settings. To grant access to your user, run these two
commands once in the folder of the miner. The first command allows the members of the group
`render` to change the settings. The second command adds you to this group.

```sh
sudo cp examples/90-waveminer-tuning.rules /etc/udev/rules.d/
sudo usermod -aG render $USER
```

These two commands enable the power limit. They also enable the fan setting for RX 6000 and
older GPUs.

The clocks require the overdrive function of the driver. The fan of the RX 7000 and the RX 9000
also requires it. To enable overdrive, run these two commands. On Fedora, use `sudo dracut -f` as
the second command.

```sh
echo "options amdgpu ppfeaturemask=0xfff7ffff" | sudo tee /etc/modprobe.d/amdgpu-overdrive.conf
sudo update-initramfs -u
```

Then restart the PC. This is also necessary if you used only the first two commands. If you still
cannot change a setting, `--list-opencl-devices` shows why.

| Setting | GPUs on Linux |
| --- | --- |
| `GPUPowerLimit` | All GPUs |
| `GPUFan` | GPUs with fans. The RX 7000 and the RX 9000 require Linux 6.7 or newer. |
| `GPUCoreClockMax` | Radeon VII, RX 5000, RX 6000 and RX 7000 |
| `GPUCoreClockOffset` | RX 9000, with Linux 6.14 or newer |
| `GPUMemoryClockMax` | The GPUs that have one of the two core clock settings |

**Caution:** When you first use the clock settings on Linux, monitor the GPU temperature in the
miner for a few minutes. This also applies to the fan of an RX 7000 or an RX 9000. These functions are
new, and we did not test them on every GPU. To see the clocks and the fan, run
`--list-opencl-devices` in a second terminal.

To disable overdrive again:

1. Delete `/etc/modprobe.d/amdgpu-overdrive.conf`.
2. Run the command `sudo update-initramfs -u` (on Fedora, `sudo dracut -f`) again.
3. Restart the PC.

## Advanced tuning

Use the [network benchmark](examples/benchmark-network.conf) with the `Difficulty` that
you will mine at. Then open the debug file `waveMiner_debug_*.log`, and find the line
`GPU kernel time`. The miner creates this file by default (`LogDebug = Yes`).

- If the sieve takes a larger part of the time when you increase `PrimeTableLimit`, start with
  [sieve windows](#sieve-windows-and-buckets).
- If the Fermat tests take most of the time, adjust the [settings for these tests](#fermat-tests).
- If the final summary shows large losses when the job changes, check the
  [survivor pools](#survivor-pools).

### Sieve windows and buckets

Set a fixed `PrimeTableLimit` before you test `OpenCLBigPrimeStart` or `OpenCLSieveFarSplit`.
These two settings change the memory requirement of the miner. Thus they can also change the limit
that `Auto` selects. The startup messages show this limit.

A window has `2^OpenCLSegmentBits × OpenCLSieveWindowSegments` positions. Compare the defaults
(`24` and `2`) with `23` and `4`. Both result in a window of 33,554,432 positions. If the GPU does not
have enough memory, the window can be smaller.

A bucket contains the sieve hits for one part of the window. The miner fills the near buckets in
each round. It can fill the far buckets for more than one round at a time. `Auto` uses these
values:

| GPU | `OpenCLBigPrimeStart` | `OpenCLSieveFarSplit` | `OpenCLSieveFarRounds` | `OpenCLPRPLocalSize` |
| --- | ---: | ---: | ---: | ---: |
| RX 9000 (RDNA 4) | 536870912 | 32 | 8 | 32 |
| RX 5000, 6000, 7000 | 2147483648 | 0 | 0 (up to 4 rounds) | 32 |
| Vega | 2147483648 | 0 | 0 (up to 4 rounds) | 64 |

- `OpenCLBigPrimeStart`: The big-prime sieve processes the primes above this value. If `PrimeTableLimit`
  is lower than this value, the miner disables the big-prime sieve.
- `OpenCLSieveFarRounds`: A higher value uses more memory for the buckets, but the sieve requires
  fewer passes. Compare `4` and `8`. With `1`, the sieve uses all bucket primes in each round.
- `OpenCLSieveFarSplit` and `OpenCLSieveNearSplit`: The sieve can sort the hits into groups
  before it writes them to the buckets. To enable the groups, set a power of two from `2` to `64`.
  To write directly to the buckets, set `0` or `1`. The default of `OpenCLSieveNearSplit` is `0`.
- `OpenCLSieveFarStage`: Each work-group can store hits in local memory before it writes them.
  `0` allows up to 4,096 hits. `1` disables this function.
- `OpenCLSieveDeadWords`: With `Yes`, the sieve ignores hits on groups of positions that the
  small primes already removed. Use it only if repeated benchmarks show that it is faster.

### Fermat tests

| Setting | How to test it |
| --- | --- |
| `OpenCLCommandWindow` | The number of commands that can wait in each queue. Compare `4` (default) and `8`. Do not change `OpenCLPipelineDepth` at the same time. |
| `OpenCLExponentBits` | The number of exponent bits in each launch. Start with `128`. Test `64` for shorter launches or `256` for fewer launches. |
| `OpenCLPRPLanes` | The number of work-items on the GPU that test one candidate together. `Auto` uses one for candidates of up to 1,794 bits and two from 1,795 bits. You can also set `1`, `2`, `4` or `8`. |
| `OpenCLPRPLanesFrom` | The size of a candidate, in bits, from which the GPU uses more than one lane. For smaller candidates, one work-item tests each candidate. If you set a number in `OpenCLPRPLanes`, `0` applies this number to all sizes. |
| `OpenCLPRPLanesReuse` | With more than one lane, compare `1` (default) and `2`. A higher value uses each digit that the GPU reads for more columns. The range is `1` to `8`. |
| `OpenCLPRPLocalSize` | The number of work-items in a work-group. Specify a multiple of the number of lanes. It must be within the limits of the kernel and the GPU. |
| `OpenCLPRPWaves` | The minimum number of waves for each SIMD unit. The AMD compiler uses it as a hint. Start with `Auto`. With `0`, the miner selects the value from the GPU and the size of the candidates. |

### Survivor pools

A candidate that passes one Fermat test waits in a buffer on the GPU for the next test. This
buffer is a survivor pool. The line `Pools waiting (avg dispatch)` in the debug file shows how
many candidates wait and how large the average batch is. The batches of the later members are
usually smaller.

A timer can start a batch before it is full. It never discards candidates. A batch can also start
early if the buffer is almost full, or at the end of a reservation.

| Setting | Default | Effect |
| --- | --- | --- |
| `OpenCLPoolCapacity` | `0` | The number of candidates that a survivor pool can hold. `0` uses two batches if `OpenCLPipelineDepth` is 1 or 2, and `depth + 1` batches if it is higher. The value must not be lower than the batch size or `OpenCLPoolTargetFill`. |
| `OpenCLPoolTargetFill` | `32768` | The test starts when this many candidates wait. `0` uses the batch size. Each launch tests one batch or less. |
| `OpenCLReservoirMaxAgeMs` | `250` | The longest time, in milliseconds, that new candidates wait for a full batch. |
| `OpenCLPoolMaxAgeMs` | `500` | The same time for the candidates in the survivor pools. |
| `OpenCLPoolLateMaxAgeMs` | `Auto` | The same time for the survivor pools from the third member on. `Auto` uses `OpenCLPoolMaxAgeMs`. If the miner discards many candidates when the job changes, test `100`. Then verify that the number of launches does not increase significantly. |

If you set `OpenCLReservoirMaxAgeMs` or `OpenCLPoolMaxAgeMs` to `0`, that timer is disabled. The value
`0` has a different effect in `OpenCLPoolLateMaxAgeMs`. The later survivor pools then do not wait.
To use the same time as `OpenCLPoolMaxAgeMs`, set `Auto`.

To compare two arrangements of the queues, add these lines to a copy of the benchmark file:

```ini
OpenCLPipelineDepth = 2
OpenCLBatchSize = 32768
OpenCLPoolCapacity = 131072
OpenCLPoolTargetFill = 32768
```

For the second run, set `OpenCLPipelineDepth = 4` and `OpenCLBatchSize = 16384`. In both runs, the
GPU can test 65,536 candidates at the same time, and the survivor pools have the same size. Each
additional queue needs its own buffers.

### Reservations and job changes

- **Size of a reservation:** `SieveBits` and `SieveIterations` set it for all GPUs. Each reservation
  has `2^SieveBits × SieveIterations` positions. If both settings are `0`, the miner uses `25` and
  `1024` for GPUs.
- **Primorial offsets:** `SieveWorkers` sets the number of primorial offsets for each job, usually
  two. To change the number of GPU queues, use `OpenCLPipelineDepth`.
- **Overlap:** With `OpenCLReservationOverlap = Yes`, the GPU starts the sieve of the next
  reservation during the last tests. Compare this with `No`.
- **Cost of job changes:** Compare `BenchmarkBlockInterval = 150` with `0`, which has no simulated
  blocks. Set `BenchmarkTimeLimit = 600` and `BenchmarkPrimeCountLimit = 0`, so that each run
  takes 10 minutes. For other comparisons, set `150` again.
- **Changes of the difficulty:** `RestartDifficultyFactor` controls when the miner retunes. The
  default is `1.03`. The solo example uses `1.005`, which follows the difficulty more closely.
  But each retune interrupts the mining for a short time.
- **Programs for a new difficulty:** Do not disable `OpenCLProgramCache` and `OpenCLProgramBuildAhead`.
  Then the miner prepares the programs for candidates that are a little larger or smaller, while
  it mines.

The [list of all settings](examples/reference.conf) explains every setting. The miner always
selects the size of the sieve slices, the size of the buckets and the chunk size of the big-prime
sieve.

## Monitoring and remote control

With the API, other programs can read the statistics of the miner. They can also pause, restart or change the miner
while it mines. The API works in Pool mode and in Solo mode. It is disabled by default. To enable it, specify a port and a
password:

```ini
APIPort = 2001
APIPassword = choose-a-long-password
APINetworks = 192.168.1.0/24
```

`APINetworks` lists the networks and addresses that can connect. Without it, only the PC that runs the miner can connect.

**Caution:** Do not forward the port of the API to the internet. The password and the answers are not encrypted.

To see the statistics, open `http://192.168.1.50:2001/stats` with the address of your PC. You can use any user name.
The [API reference](API.md) explains all statistics and commands, and how to use the miner with Prometheus and Grafana.

## Troubleshooting

- **The miner does not find an AMD GPU.** Run `--list-opencl-devices`. The list must contain a GPU.
  An OpenCL device of the type CPU is not sufficient. On Linux, verify that you have
  `libOpenCL.so.1`, the AMD runtime and access to `/dev/dri/render*`.
- **Mining is slower after an update of the Windows driver.** Refer to the [driver table](#windows-10-and-11).
  Then run the benchmark again before you change your tuning settings.
- **The miner shows "need about … GiB of GPU memory, but only … GiB are free".** The GPU can then
  use the memory of the PC, which is much slower. Close other programs that use the GPU. If this
  is not sufficient, set a lower `PrimeTableLimit` for this GPU, or set `Auto`.
- **A setting has no effect.** Check the startup messages. They list the settings that the miner
  ignores, and they show `(set)` or `(Auto)` after each GPU setting. Enter each `Key = Value` on
  its own line, with the same spelling as in the [list of all settings](examples/reference.conf).
  Enter comments on their own lines, with `#` at the start.
- **A GPU has many errors, or its r is unusually high.** Set the GPU to its standard clocks and
  power limit. Check its temperatures. Then run the benchmark on this GPU alone.

For plain text without the dashboard, set `RawOutput = Yes`. By default, the miner creates a debug
file `waveMiner_debug_*.log`. Before you share this file, remove your account and
connection data from it.

## Build from source

You need CMake 3.24 or newer, and Clang or GCC. On Debian or Ubuntu, use these commands in the
folder of the source code:

```sh
sudo apt install cmake ninja-build clang libgmp-dev libcurl4-openssl-dev nlohmann-json3-dev opencl-headers ocl-icd-libopencl1
CC=clang CXX=clang++ cmake -S . -B build/linux -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/linux --target waveMiner
./build/linux/waveMiner --list-opencl-devices
```

### Faster CPU mining

This section is only for CPU mining. It has no effect on the speed of your GPUs, because the
graphics driver builds the programs of the GPU.

A CPU without AVX-512 IFMA uses most of its time in the GMP library. The release packages contain a
fast version of GMP. The version from your Linux distribution can be much slower. Thus, first
build GMP for your own CPU:

```sh
sudo apt install curl m4 make xz-utils
curl -O https://gmplib.org/download/gmp/gmp-6.3.0.tar.xz
tar -xf gmp-6.3.0.tar.xz
(cd gmp-6.3.0 && ./configure CC=clang CXX=clang++ --enable-cxx --disable-shared --prefix="$PWD/../build/gmp" && make -j"$(nproc)" && make install)
```

Then build the miner with this GMP. Do not copy this miner to a PC with a different CPU, because
this GMP is only for the CPU of your PC.

```sh
CC=clang CXX=clang++ cmake -S . -B build/linux-gmp -G Ninja -DCMAKE_BUILD_TYPE=Release -DGMP_INCLUDE_DIR="$PWD/build/gmp/include" -DGMP_LIBRARY="$PWD/build/gmp/lib/libgmp.a" -DGMPXX_LIBRARY="$PWD/build/gmp/lib/libgmpxx.a"
cmake --build build/linux-gmp --target waveMiner
```

### Release packages

[build-release.sh](scripts/build-release.sh) builds the two release packages on Linux, with the fast
version of GMP. It uses two scripts:

- [build-windows.sh](scripts/build-windows.sh) uses LLVM-MinGW.
- [build-linux.sh](scripts/build-linux.sh) uses Clang 18 and the system files of Ubuntu 20.04.
  Thus the miner also runs on older Linux systems.

The two scripts require the archives that they list. Save these archives in `.deps/downloads/`.

## Credits and license

waveMiner is developed by ziiip and contributors. It started as a fork of
[rieMiner](https://github.com/RiecoinTeam/rieMiner) by Pttn and contributors, including Michael Bell.
Almost all of the code is now new, and the GPU code was never part of rieMiner. Some small parts
still come from rieMiner.

waveMiner is free software under the GNU General Public License, version 3
or any later version (GPLv3 or later). You may use, change and share it. If you share a
changed version, you must also share its source code under the same license.

[LICENSE](LICENSE) contains the license text. [COPYRIGHT](COPYRIGHT) contains the
copyright notices, including the MIT notice for the code that comes from rieMiner.
The release packages include the licenses of the bundled libraries in
`third-party-licenses/`.
