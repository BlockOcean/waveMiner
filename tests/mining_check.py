#!/usr/bin/env python3
# (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT
"""Tests waveMiner from its start to its exit code. The tests include the errors at the start, the Benchmark and Search
modes, retunes and pattern changes on a pool, and Ctrl+C. waveMiner uses the CPU backend. In the scenario gpus, it uses
OpenCL devices (two PoCL devices with POCL_DEVICES="cpu cpu").

Usage: mining_check.py <waveMiner> <scenario>. The scenarios are the run_* functions below."""
import asyncio
import os
import random
import re
import signal
import struct
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import clients_check
from clients_check import COMMON, PATTERNS, FakeCards, Miner, Pool, now, pool_options, require, until

OFFLINE = COMMON + ['LogDebug=Yes', 'Difficulty=320', 'BenchmarkPrimeCountLimit=0']


async def finish(miner, options, code, limit=120, environment=None):
    """Runs waveMiner until it stops without a signal, and verifies its exit code."""
    await miner.start(options, environment)
    try:
        await asyncio.wait_for(miner.process.wait(), limit)
    except asyncio.TimeoutError:
        require(False, 'waveMiner still runs after %d s' % limit)
    await miner.reading
    require(miner.process.returncode == code, 'exit code %s, expected %d' % (miner.process.returncode, code))


def expect(miner, *texts):  # Requires lines with these texts (regular expressions), in this order
    lines = iter(text for _, text in miner.lines)
    for text in texts:
        require(any(re.search(text, line) for line in lines), 'no line (in this order) with: ' + text)


def debug_file(miner):
    logs = sorted(f for f in os.listdir(miner.folder) if f.startswith('waveMiner_debug_'))
    require(len(logs) == 1, 'debug files: %s' % logs)
    with open(os.path.join(miner.folder, logs[0]), errors='replace') as log:
        return log.read()


async def run_start(context):
    """Errors and commands that stop waveMiner before it mines, with their messages and exit codes. Also the prime table
    file."""
    path, folder = context.miner.path, context.folder
    solo = ['Mode=Solo', 'ComputeBackend=CPU', 'LogDebug=No']
    for options, code, text in [
            (solo, 0, 'PayoutAddress is not set'),
            (solo + ['PayoutAddress=ric1qwrong'], 0, 'The payout address is invalid'),
            (['Mode=Pool', 'Host=http://127.0.0.1:1', 'LogDebug=No'], 0, 'PayoutAddress is not set'),
            (['Mode=Benchmark', 'OpenCLDevices=77', 'LogDebug=No'], 2, 'There is no GPU 77 for OpenCLDevices'),
            (['Mode=Benchmark', 'OpenCLDevices=0', 'GPUFan=x', 'LogDebug=No'], 2, 'GPUFan'),
            (OFFLINE + ['ConstellationPattern=0, 1'], 1, 'cannot start mining')]:
        context.miner = Miner(path, folder)
        await finish(context.miner, options, code, environment={'WAVEMINER_TEST_CPU_DEVICES': '1'})
        expect(context.miner, text)
    for arguments, code, text in [(['help'], 0, b'Usage: waveMiner'), (['missing.conf'], 2, b'cannot read the settings file missing.conf'), ([], 2, b'cannot read the settings file waveMiner.conf')]:
        process = await asyncio.create_subprocess_exec(path, *arguments, stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE, cwd=folder)
        out = (await process.communicate())[0]
        require(process.returncode == code and text in out, '%s: exit code %s, %s' % (arguments, process.returncode, out.decode()))
    context.miner = Miner(path, folder)
    await finish(context.miner, ['GeneratePrimeTableFileUpTo=100', 'LogDebug=No'], 0)
    with open(os.path.join(folder, 'PrimeTable64.bin'), 'rb') as table:
        primes = [p for p, in struct.iter_unpack('<Q', table.read())]
    require(primes == clients_check.first_primes(100), 'the prime table file: %s' % primes)
    return 'start: every refusal with its message and exit code, the prime table file'


async def run_benchmark(context):
    """A benchmark shows simulated blocks, rates and averages. At the time limit, it shows the results and stops with
    exit code 0. A second benchmark stops at a number of primes."""
    miner = context.miner
    await finish(miner, OFFLINE + ['Mode=Benchmark', 'BenchmarkTimeLimit=12', 'BenchmarkBlockInterval=4'], 0)  # The averages (every 5 s) never coincide with a new block
    expect(miner, 'Benchmark Mode at difficulty 320', 'Block interval: 4 s', 'Time limit: 12 s', r'Stats: rates over the last 1 s, averages since the start every 5 s',
           'Parameters:', r'Started Benchmark, difficulty 320\.000000', r'Block 2, difficulty 320\.000000', r'Average over .* c/s.* \| tuples ', 'Blocks found ', r'Block 3, ',
           r'Benchmark finished after 12\.\d+ s\.', r'candidates/s, ratio .* block\(s\)/day', '^Average: ', '^Tuples found: ', '^Tuples per s: ', '^Tuple ratios: ')
    require(miner.count(' | difficulty 320') >= 8, 'a line of rates per second')
    log = debug_file(miner)
    require('Riecoin' in log and 'Initialization details:' in log and 'Host: CPU ' in log and 'At exit: ' in log, 'the debug file')
    context.miner = Miner(miner.path, context.folder)
    await finish(context.miner, OFFLINE + ['Mode=Benchmark', 'BenchmarkTimeLimit=0', 'BenchmarkPrimeCountLimit=100', 'BenchmarkNetworkOffsets=Yes', 'RefreshInterval=0', 'LogDebug=No'], 0)
    expect(context.miner, r'Prime \(1-tuple\) count limit: 100', 'Offsets: network width', 'Benchmark finished after ')
    require(context.miner.count(' | difficulty 320') == 0, 'no rates with RefreshInterval = 0')
    return 'benchmark: blocks, rates, averages and results, ended by the time limit and by the prime count'


async def run_gpus(context):
    """The benchmark uses the OpenCL devices as GPUs. Each GPU has its own settings and its own prime table. The miner
    shows the rates and the averages of each GPU, applies the GPU tuning and restores the previous values at exit."""
    miner = context.miner
    await finish(miner, ['Mode=Benchmark', 'OpenCLSegmentBits=16', 'PrimeTableLimit=1000000, 500000', 'OpenCLBigPrimeStart=0', 'OpenCLBatchSize=256', 'OpenCLPoolTargetFill=256', 'SieveBits=18',
                         'SieveIterations=8', 'Difficulty=320', 'BenchmarkTimeLimit=0', 'BenchmarkPrimeCountLimit=2000', 'RefreshInterval=1', 'StatsAverageInterval=2', 'RawOutput=Yes',
                         'GPUPowerLimit=-10, 5', 'GPUFan=Auto, 60'], 0, 500, (cards := FakeCards(context.folder)).environment)
    expect(miner, r'The miner uses 2 GPUs:', 'GPU 0: ', r'PrimeTableLimit 1000000 \(set\)', r'Memory: The miner needs about .* GiB\. The GPU has ', 'GPU 1: ',
           r'PrimeTableLimit 500000 \(set\)', 'GPU 0 sensors: ', 'GPU 1 sensors: ', r'GPU tuning \(amdgpu\)\. The miner restores the previous values when it stops:',
           'GPU 0: GPUPowerLimit 0 % -> -10 %', 'GPU 1: GPUPowerLimit 0 % -> 5 %, GPUFan automatic -> 60 %', 'Started Benchmark',
           r'GPU 0 .* c/s.* \| GPU 1 .* c/s', 'Average over ', 'GPU 0 average: ', 'GPU 1 average: ', 'Benchmark finished', '^Average: ', '^GPU kernel time: ', '^r per member', 'GPU 0 average: ',
           'GPU 1 average: ', '^Tuples found: ', 'GPU 0 tuning restored: GPUPowerLimit -10 % -> 0 %', 'GPU 1 tuning restored: GPUPowerLimit 5 % -> 0 %, GPUFan 60 % -> automatic')
    require(cards.files() == cards.before, 'the cards as before: %s' % cards.files())
    log = debug_file(miner)
    require(' | GPU init: GPU 0 ' in log and 'Pools waiting' in log, 'the debug file')
    require('entries, to 1000000\n' in log and 'entries, to 500000\n' in log, "each GPU's own prime table")
    return 'gpus: both mined, with their rates and averages'


async def run_search(context):
    """A search stops at the first complete tuple and writes it to the file. With KeepRunning, it continues."""
    options = OFFLINE + ['Mode=Search', 'ConstellationPattern=0, 2, 4', 'TuplesFile=found.txt']
    miner = context.miner
    await finish(miner, options, 0)
    expect(miner, r'Search Mode at difficulty 320 \(numbers around 2\.13599\*10\^96\)', 'Started Search', '3-tuple found by worker thread ', 'Base prime: ', r'Search finished after .* tuples\.', 'Estimated average time between finds')
    lines = [text for _, text in miner.lines]
    base = int(lines[lines.index(miner.find('3-tuple found by')[1]) + 1].split()[-1])
    require(clients_check.prime_count(base, [0, 2, 4]) == 3, 'three primes from %d' % base)
    with open(os.path.join(context.folder, 'found.txt')) as found:
        require(str(base) in found.read(), 'the tuple in found.txt')
    context.miner = Miner(miner.path, context.folder)
    await context.miner.start(options + ['KeepRunning=Yes'])
    await until(lambda: context.miner.count('3-tuple found by') >= 3, 120, context.miner)
    await context.miner.stop()
    require(context.miner.find('Search finished') is None and context.miner.process.returncode == 0, 'KeepRunning')
    return 'search: ended at the first tuple, went on with KeepRunning'


def average_seconds(miner, since=''):  # The durations of the averages, from the first line with `since`
    texts = [text for _, text in miner.lines]
    first = next((i for i, text in enumerate(texts) if since in text), len(texts))
    averages = (re.search(r'Average over ([\d.]+) (s|min): ', text) for text in texts[first:])
    return [float(a.group(1)) * (60 if a.group(2) == 'min' else 1) for a in averages if a]


async def run_retune(context):
    """The miner retunes if the difficulty changes by more than RestartDifficultyFactor, and the averages continue. It
    does not retune after a small change. If the pool no longer accepts the pattern, the miner starts to mine again,
    with new averages."""
    pool = Pool('user', bits=0x16000)  # Difficulty 352
    await pool.start()
    miner = context.miner
    await miner.start(pool_options(pool))
    await until(lambda: len(pool.accepted()) >= 1 and miner.find('Average over ') is not None, 120, miner)
    pool.bits = 0x16100
    await pool.new_block()
    await until(lambda: pool.accepted(pool.job.id), now() + 120, miner)
    require(miner.find('Retuned in ') is None, 'no retune for a small change')
    pool.bits = 0x17000
    await pool.new_block()
    await until(lambda: pool.accepted(pool.job.id) and average_seconds(miner, 'Retuned in '), now() + 120, miner)
    require(average_seconds(miner) == sorted(average_seconds(miner)), 'the averages go on: %s' % average_seconds(miner))
    expect(miner, 'Started mining at block 2700000, difficulty 352', r'Block 2700001, average .* s, difficulty 353', r'Block 2700002, ', r'Retuned in .* s at block 2700002: difficulty 352\.000 -> 368\.000, primorial ')
    accepted, mined = PATTERNS[:], re.search(r'n \+ \(([\d, ]+)\)', miner.find('Constellation pattern: ')[1]).group(1)
    kept = [p for p in accepted if ', '.join(str(sum(p[:i + 1])) for i in range(len(p))) != mined]
    require(len(kept) == 1, 'the pattern mined: ' + mined)
    PATTERNS[:] = kept
    anew = 'Started mining at block 2700003'  # The averages above this line are for the previous pattern
    try:
        await pool.new_block()
        await until(lambda: pool.accepted(pool.job.id) and average_seconds(miner, anew), now() + 120, miner)
    finally:
        PATTERNS[:] = accepted
    await miner.stop()
    expect(miner, 'Retuned in ', 'The server does not accept the pattern now', 'Parameters:', anew)
    averages = average_seconds(miner)
    first = len(averages) - len(average_seconds(miner, anew))
    require(averages[first] < averages[first - 1] and averages[first:] == sorted(averages[first:]), 'new averages with the new pattern: %s' % average_seconds(miner))
    wrong = [s for s in pool.shares if not s.accepted and s.error[0] != 21]
    require(not wrong and len(pool.connections) == 1, 'shares the pool refused: %s, %d connections' % ([s.error for s in wrong], len(pool.connections)))
    return 'retune: averages %s' % average_seconds(miner)


async def interrupt(path, folder):
    miner = Miner(path, folder)
    await miner.start(OFFLINE + ['Mode=Search', 'KeepRunning=Yes', 'ConstellationPattern=0, 2, 4', 'TupleLengthMin=1'])
    await until(lambda: miner.count('-tuple found by') >= 3, now() + 30, miner)
    await asyncio.sleep(random.random() * 0.3)
    await miner.stop()
    require(miner.process.returncode == 0, 'Ctrl+C while results came: exit code %s' % miner.process.returncode)


async def run_signals(context):
    """Ctrl+C stops waveMiner immediately with exit code 0, while it connects and while it mines. SIGTERM and SIGHUP also
    stop it, but SIGPIPE does not."""
    path = context.miner.path
    miner = context.miner
    await miner.start(['Mode=Pool', 'Host=127.0.0.1:1'] + COMMON)
    await until(lambda: miner.find('Connecting to ') is not None, 30, miner)
    await miner.stop()
    require(miner.process.returncode == 0 and miner.find('Signal 2 received. waveMiner stops now.') is not None, 'while connecting: exit code %s' % miner.process.returncode)
    context.miner = miner = Miner(path, context.folder)
    await miner.start(OFFLINE + ['Mode=Benchmark', 'BenchmarkTimeLimit=0'])
    await until(lambda: miner.count(' | difficulty 320') >= 2, 120, miner)
    miner.process.send_signal(signal.SIGPIPE)
    rates = miner.count(' | difficulty 320')
    await until(lambda: miner.count(' | difficulty 320') >= rates + 2, now() + 30, miner)
    start = now()
    await miner.stop()
    require(miner.process.returncode == 0 and miner.find('Signal 2 received') is not None and now() < start + 5, 'while mining: exit code %s after %.1f s' % (miner.process.returncode, now() - start))
    require('At exit: ' in debug_file(miner), 'the exit in the debug file')
    ended = now() - start
    for sent in (signal.SIGTERM, signal.SIGHUP):  # The kill command, and a closed terminal
        context.miner = miner = Miner(path, context.folder)
        await miner.start(OFFLINE + ['Mode=Benchmark', 'BenchmarkTimeLimit=0'])
        await until(lambda: miner.count(' | difficulty 320') >= 1, now() + 120, miner)
        miner.process.send_signal(sent)
        await asyncio.wait_for(miner.process.wait(), 10)
        await miner.reading
        require(miner.process.returncode == 0 and miner.find('Signal %d received' % sent) is not None, 'signal %d: exit code %s' % (sent, miner.process.returncode))
    for _ in range(6):  # Ctrl+C at random moments while the miner shows many results
        await asyncio.gather(*(interrupt(path, context.folder) for _ in range(4)))
    return 'signals: ended while connecting, %.1f s after Ctrl+C while mining, and 24 times while results came fast' % ended


if __name__ == '__main__':
    clients_check.__doc__ = __doc__
    vars(clients_check).update({name: run for name, run in globals().items() if name.startswith('run_')})
    sys.exit(asyncio.run(clients_check.main(sys.argv)))
