#!/usr/bin/env python3
# (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT
"""Tests the API of a waveMiner that mines on local test pools. The tests verify the values that the API shows and the
effects of its commands.

Usage: api_miner_check.py <waveMiner> <scenario> [riecoind]
The scenarios are the run_* functions below. The solo scenarios need riecoind, and are skipped (exit code 77) without
it."""
import asyncio
import base64
import json
import os
import re
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import clients_check
from clients_check import COMMON, FAST, REGTEST_PAYOUT, Fail, FakeCards, Pool, free_port, node_options, now, pool_options, require, two_pools, until

PASSWORD = 'open sesame'
SECRETS = [PASSWORD, 'secret', 'user.worker']  # The last two are the pool login in clients_check


class Api:
    def __init__(self):
        self.port, self.answers = free_port(), []
        self.options = ['APIPort=%d' % self.port, 'APIPassword=' + PASSWORD]

    async def ask(self, method, path, body='', password=PASSWORD):
        reader, writer = await asyncio.open_connection('127.0.0.1', self.port)
        login = base64.b64encode(('any:' + password).encode()).decode()
        writer.write(('%s %s HTTP/1.1\r\nHost: miner\r\nAuthorization: Basic %s\r\nContent-Length: %d\r\n\r\n%s' % (method, path, login, len(body), body)).encode())
        answer = (await reader.read()).decode()
        writer.close()
        require(answer, 'no answer to %s %s' % (method, path))
        self.answers.append(answer)
        head, text = answer.split('\r\n\r\n', 1)
        return int(head.split()[1]), text

    async def stats(self):
        status, text = await self.ask('GET', '/stats')
        require(status == 200, '/stats: %d %s' % (status, text))
        return json.loads(text)

    async def until(self, condition, limit, miner):  # Returns the stats when they meet the condition
        end = now() + limit
        while True:
            require(miner.running(), 'waveMiner ended early')
            if miner.find('The API is active on port'):
                stats = await self.stats()
                if condition(stats):
                    return stats
                require(now() < end, 'time out, last stats: ' + json.dumps(stats))
            await asyncio.sleep(0.1)

    async def expect(self, method, path, status, text, body=''):
        got = await self.ask(method, path, body)
        require(got[0] == status and text in got[1], '%s %s %s: %s, expected %d %s' % (method, path, body, got, status, text))

    def no_secrets(self, *more):
        for secret in SECRETS + list(more):
            require(not any(secret in answer for answer in self.answers), 'an answer has "%s"' % secret)


async def run_pools(context):
    """Uses two pools. The speed, the shares and the current pool in the API must agree with the pools. This also
    applies after a restart and after a change to the second pool."""
    first, second = Pool('first', first_id=0x100), Pool('second', first_id=0x900)
    await first.start()
    await second.start()
    miner, api = context.miner, Api()
    await miner.start(two_pools(first, second) + api.options, FAST)
    await until(lambda: len(first.accepted()) >= 3, now() + 60, miner)
    stats = await api.until(lambda s: s['shares']['accepted'] >= 3 and s['candidates_per_second'], 20, miner)
    require(stats['mode'] == 'Pool' and stats['status'] == 'mining' and stats['height'] == first.job.height and stats['gpus'] == [] and stats['connected_seconds'] > 0, 'the stats: %s' % stats)
    names = ['127.0.0.1:%d' % pool.port for pool in (first, second)]
    require([(s['server'], s['status'], s['mining']) for s in stats['servers']] == [(names[0], 'mining', True), (names[1], 'standby', False)], 'the pools: %s' % stats['servers'])
    status, metrics = await api.ask('GET', '/metrics')
    require(status == 200 and re.search(r'^waveminer_mining 1$', metrics, re.M) and re.search(r'^waveminer_candidates_per_second [\d.e+]+$', metrics, re.M)
            and 'waveminer_server_mining{priority="1",server="%s"} 1\n' % names[0] in metrics, 'the metrics: ' + metrics)
    await api.expect('POST', '/settings', 400, 'The miner does not use a GPU', 'OpenCLBatchSize = 4096')
    await api.expect('POST', '/pause?gpu=0', 400, 'does not use GPU 0')
    paused = now()
    await api.expect('POST', '/pause', 200, 'Mining paused')
    stats = await api.until(lambda s: s['status'] == 'paused', 10, miner)
    require(stats['paused'] and not stats['mining'] and stats['candidates_per_second'] == 0 and stats['servers'][0]['up'], 'paused, the pool kept: %s' % stats)
    await asyncio.sleep(2)
    accepted, lines = len(first.shares), len(miner.lines)
    await asyncio.sleep(6)
    require(len(first.shares) == accepted and len(miner.lines) == lines, 'nothing happens while paused')
    await api.expect('POST', '/restart', 200, 'when you resume it')
    require((await api.stats())['paused'], 'still paused')
    await api.expect('POST', '/resume', 200, 'Mining resumed')
    await until(lambda: len(first.accepted()) >= accepted + 2 and miner.find('Resumed after'), now() + 60, miner)
    pause = next(time for time, line in miner.lines if 'Resumed after' in line) - paused
    await until(lambda: any(' Average over ' in line for time, line in miner.lines if time > paused + pause), now() + 30, miner)
    time, line = [(time, line) for time, line in miner.lines if ' Average over ' in line][-1]
    average = float(re.search(r'Average over ([\d.]+) s', line).group(1))
    require(average <= time - pause and not miner.find('Reconnected after') and miner.find(', 0 reconnections'), 'an average over %.1f s, %.1f s after the start with a pause of %.1f s' % (average, time, pause))
    accepted = len(first.accepted())
    await api.expect('POST', '/restart', 200, 'Mining restarts')
    await until(lambda: len(first.accepted()) >= accepted + 2 and miner.find('Retuned in'), now() + 60, miner)
    stats = await api.until(lambda s: s['mining'], 20, miner)
    require(stats['shares']['accepted'] > accepted, 'the shares continue after a restart')
    await first.stop()
    stats = await api.until(lambda s: s['mining'] and s['servers'][1]['mining'], 60, miner)
    require(stats['servers'][0]['status'] in ('failed', 'connecting'), 'the first pool is down: %s' % stats['servers'])
    await second.stop()
    stats = await api.until(lambda s: not s['mining'], 60, miner)
    require(stats['candidates_per_second'] == 0 and stats['status'] == 'reconnecting', 'no pool: %s' % stats)
    await api.expect('POST', '/restart', 200, 'Mining restarts')  # The API also answers while no pool works
    api.no_secrets()
    await miner.stop()
    return 'API with two pools: %d shares, a restart and a failover shown' % accepted


async def run_gpus(context):
    """Uses two OpenCL devices of PoCL as GPUs. Verifies the values of each GPU, and changes their settings while
    they mine. The miner must refuse invalid settings, or use the previous settings again."""
    pool = Pool('user')
    await pool.start()
    miner, api, cards = context.miner, Api(), FakeCards(context.folder)
    options = [o for o in pool_options(pool) if not o.startswith(('ComputeBackend', 'SieveBits'))]
    await miner.start(options + ['ComputeBackend=OpenCL', 'SieveBits=18', 'OpenCLSegmentBits=16', 'OpenCLBatchSize=256', 'OpenCLPoolTargetFill=256'] + api.options,
                      # With more threads, the cache of PoCL 5 can abort.
                      dict(cards.environment, POCL_DEVICES='cpu cpu', POCL_MAX_PTHREAD_COUNT='1'))
    stats = await api.until(lambda s: s['mining'] and all(g['candidates_per_second'] for g in s['gpus']), 240, miner)
    require([(g['gpu'], g['mining'], g['stopped'], g['temperature']['edge_celsius']) for g in stats['gpus']] == [(0, True, None, None), (1, True, None, None)], 'the GPUs: %s' % stats['gpus'])
    await api.until(lambda s: all(g['r'] and g['r'] > 1 for g in s['gpus']), 120, miner)  # Each GPU has its own r
    await api.expect('GET', '/settings', 200, 'OpenCLBatchSize = 256\n')
    await api.expect('POST', '/settings', 400, 'OpenCLBatchSize', 'OpenCLBatchSize = x')
    await api.expect('POST', '/settings', 400, 'OpenCLBatchSize', 'OpenCLBatchSize = 256, 256, 256')
    await api.expect('POST', '/settings', 400, "GPU 1: GPUPowerLimit -60 % is not in the range of this GPU (-50..15 %)\nThe miner did not change the settings", 'GPUPowerLimit = -10, -60')
    await api.expect('GET', '/settings', 200, 'GPUPowerLimit = Auto\n')
    require(cards.files() == cards.before, 'refused tuning changes no card')
    await api.expect('POST', '/settings', 200, 'GPU 1: GPUPowerLimit 0 % -> -10 %, GPUFan automatic -> 60 %', 'GPUPowerLimit = Auto, -10\nGPUFan = Auto, 60')
    require(cards.files()[0] == cards.before[0] and cards.get(1, 'power1_cap') == '198000000' and cards.get(1, 'pwm1') == '153', 'GPU 1 alone is tuned: %s' % cards.files())
    cards.put(1, 'power1_cap', 209000000)
    await until(lambda: miner.find('GPU 1: Another program changed GPUPowerLimit to -5 %. waveMiner set it to -10 % before'), now() + 30, miner)
    cards.put(1, 'power1_cap', 198000000)
    await api.expect('POST', '/settings', 200, 'Mining restarts', 'OpenCLBatchSize = 256, 128\nOpenCLPoolMaxAgeMs = 300')
    await api.until(lambda s: s['mining'] and miner.count('Retuned in') == 1, 120, miner)
    await api.expect('GET', '/settings', 200, 'OpenCLBatchSize = 256, 128\n')
    # The survivor pools cannot hold this number of candidates. The miner detects this only when it starts again.
    await api.expect('POST', '/settings', 200, 'Mining restarts', 'OpenCLPoolTargetFill = 1000000')
    await api.until(lambda s: s['mining'] and miner.count('Retuned in') == 2 and miner.find('uses the previous settings again'), 120, miner)
    await api.expect('GET', '/settings', 200, 'OpenCLPoolTargetFill = 256\n')
    # The value is invalid only for GPU 1, thus only this GPU stops.
    await api.expect('POST', '/settings', 200, 'Mining restarts', 'OpenCLPoolTargetFill = 256, 1000000')
    stats = await api.until(lambda s: s['mining'] and s['gpus'][1]['stopped'] and s['gpus'][0]['mining'], 120, miner)
    require('OpenCL initialization failed' in stats['gpus'][1]['stopped'] or 'OpenCLPoolCapacity' in stats['gpus'][1]['stopped'], 'why GPU 1 stopped: %s' % stats['gpus'][1])
    await api.expect('POST', '/settings', 200, 'Mining restarts', 'OpenCLPoolTargetFill = 256')
    await api.until(lambda s: s['mining'] and all(g['mining'] and g['candidates_per_second'] for g in s['gpus']), 120, miner)
    retuned = miner.count('Retuned in')
    await api.expect('POST', '/pause?gpu=2', 400, 'does not use GPU 2')
    await api.expect('POST', '/pause?gpu=1', 200, 'GPU 1 paused')
    first, second = (await api.until(lambda s: s['gpus'][1]['paused'] and s['gpus'][0]['mining'], 5, miner))['gpus']
    require(not second['mining'] and second['stopped'] is None and second['candidates_per_second'] == 0 and not first['paused'], 'GPU 1 paused: %s' % second)
    # The GPU stays paused after a restart.
    await api.expect('POST', '/settings', 200, 'Mining restarts', 'OpenCLPoolMaxAgeMs = 400')
    await api.until(lambda s: s['mining'] and miner.count('Retuned in') == retuned + 1 and s['gpus'][0]['mining'] and not s['gpus'][1]['mining'], 120, miner)
    await until(lambda: miner.lines[-1][1].count('GPU 1 ') and ' paused' in miner.lines[-1][1], now() + 20, miner)
    await api.expect('POST', '/pause?gpu=0', 200, 'GPU 0 paused')
    await api.until(lambda s: s['status'] == 'paused', 10, miner)
    await api.expect('POST', '/resume?gpu=1', 200, 'GPU 1 resumed')
    await api.until(lambda s: s['mining'] and s['gpus'][1]['mining'] and s['gpus'][1]['candidates_per_second'] and not s['gpus'][0]['mining'], 60, miner)
    for _ in range(20):  # Pauses and resumes the GPU in less time than one run needs
        await api.expect('POST', '/pause?gpu=1', 200, 'GPU 1 paused')
        await api.expect('POST', '/resume', 200, 'Mining resumed')
    await api.until(lambda s: s['mining'] and all(g['mining'] and g['candidates_per_second'] for g in s['gpus']), 60, miner)
    accepted = len(pool.accepted())
    # Accepted shares depend on chance. There are a few in a minute, and fewer on a busy PC.
    await until(lambda: len(pool.accepted()) > accepted, now() + 300, miner)
    require(miner.count(' stopped: ') == 1 and not miner.find('data error'), 'no other GPU fails')
    api.no_secrets()
    require(cards.get(1, 'power1_cap') == '198000000' and miner.count('Another program') == 1, 'still tuned after the restarts')
    cards.put(1, 'power1_cap', 187000000)
    await miner.stop()  # Sends the same signal as Ctrl+C
    require(miner.find('GPU 1 tuning restored: GPUFan 60 % -> automatic. GPUPowerLimit stays at -15 %, because another program changed it from -10 %'), 'what is left is told')
    require(cards.files()[0] == cards.before[0] and cards.files()[1] == dict(cards.before[1], power1_cap='187000000'), 'the cards as before, but for the other program: %s' % cards.files())
    return 'API with two GPUs: settings and tuning changed, refused and taken back, a stopped GPU back, each one paused and resumed'


async def run_solo(context):
    """Mines solo with two nodes, and the second node is not available. The API must show the blocks and the nodes,
    but never the login or the payout address."""
    node = context.node('node1')
    node.start()
    miner, api = context.miner, Api()
    await miner.start(['Mode=Solo', 'PayoutAddress=' + REGTEST_PAYOUT, 'DifficultyOffset=3'] + node_options(node) + ['Host=127.0.0.1:%d' % free_port()] + COMMON + api.options)
    stats = await api.until(lambda s: s['mining'] and s['blocks']['found'] >= 2 and s['candidates_per_second'], 100, miner)
    require(stats['mode'] == 'Solo' and 'shares' not in stats and stats['dev_fee'] == {'percent': 5.0}
            and set(stats['blocks']) == {'found', 'expected', 'orphaned', 'stale', 'rejected'}, 'the stats: %s' % stats)
    require([s['mining'] for s in stats['servers']] == [True, False] and stats['servers'][0]['server'].endswith(':%d' % node.rpc_port), 'the nodes: %s' % stats['servers'])
    await api.expect('GET', '/metrics', 200, '\nwaveminer_blocks_orphaned ')
    api.no_secrets(node.password, REGTEST_PAYOUT)
    await miner.stop()
    return 'API in solo mode: %d blocks shown' % stats['blocks']['found']


async def run_solo_quiet(context):
    """The chain has no new blocks for some time. While the miner waits for a block, the node must continue to answer
    other requests, here with only 2 threads for requests."""
    node = context.node('node1')
    node.start(options=['-rpcthreads=2'])
    miner, api = context.miner, Api()
    await miner.start(['Mode=Solo', 'PayoutAddress=' + REGTEST_PAYOUT, 'DifficultyOffset=3'] + node_options(node) + COMMON + api.options)
    await api.until(lambda s: s['mining'] and s['blocks']['found'] >= 2, 100, miner)
    await api.expect('POST', '/pause', 200, 'Mining paused')
    slowest, end = 0, now() + 75
    while now() < end:
        asked = now()
        try:
            height = await asyncio.to_thread(node.rpc, 'getblockcount')
        except OSError as e:
            raise Fail('the node no longer answers: %s' % e)
        slowest = max(slowest, now() - asked)
        await asyncio.sleep(1)
    require(slowest < 3, 'the node took %.1f s to answer' % slowest)
    await api.expect('POST', '/resume', 200, 'Mining resumed')
    await until(lambda: node.rpc('getblockcount') >= height + 2, now() + 30, miner)
    await miner.stop()
    return 'solo on a quiet chain: the node answered within %.2f s, and took the next blocks' % slowest


async def run_off(context):
    """Without a password, the API stays disabled. The miner must report this and must mine."""
    pool = Pool('user')
    await pool.start()
    miner, api = context.miner, Api()
    await miner.start(pool_options(pool) + api.options[:1])
    await until(lambda: pool.accepted(), now() + 60, miner)
    require(miner.find('The API is disabled because no password is set'), 'why the API is off')
    try:
        await api.ask('GET', '/stats')
        require(False, 'an API without a password')
    except ConnectionRefusedError:
        pass
    await miner.stop()
    return 'API without a password: off'


if __name__ == '__main__':
    clients_check.__dict__.update({name: run for name, run in globals().items() if name.startswith('run_')})
    sys.exit(asyncio.run(clients_check.main(sys.argv)))
