#!/usr/bin/env python3
# (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT
"""Tests the pool client and the solo client with a complete waveMiner that mines on the CPU. It mines on local test pools
and on local Riecoin Core nodes in regtest mode. The test pools verify every share as Riecoin pools do. They calculate
the header, the PoW target, the offset and the primes of each share again. For this, they use the rules of Riecoin Core
(pow.cpp) and the share rule of StellaPool, and not the code of the miner.

Usage: clients_check.py <waveMiner> <scenario> [riecoind] [more waveMiner settings]
The scenarios are the run_* functions below. The solo scenarios need riecoind, and are skipped (exit code 77) without
it."""
import asyncio
import base64
import hashlib
import json
import os
import random
import shutil
import signal
import socket
import ssl
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request

START = time.monotonic()
SKIP = 77


def now():
    return time.monotonic() - START


class Fail(Exception):
    pass


def require(ok, message):
    if not ok:
        raise Fail(message)


# The proof of work of Riecoin. It follows CheckProofOfWork of Riecoin Core for PoW version 1, and the share rule of
# StellaPool.

def sha256d(data):
    return hashlib.sha256(hashlib.sha256(data).digest()).digest()


def first_primes(limit):
    sieve = bytearray([1]) * (limit + 1)
    sieve[0:2] = b'\0\0'
    for i in range(2, int(limit ** .5) + 1):
        if sieve[i]:
            sieve[i * i::i] = bytearray(len(range(i * i, limit + 1, i)))
    return [i for i, p in enumerate(sieve) if p]


PRIMES = first_primes(821641)  # The 65536 primes that Riecoin Core uses for the primorial


def is_prime(n, rounds=24):
    if n < 2:
        return False
    for p in PRIMES[:60]:
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while d % 2 == 0:
        d, s = d // 2, s + 1
    draw = random.Random(n)
    for _ in range(rounds):
        x = pow(draw.randrange(2, n - 1), d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def pow_result(header80, bits, offset):
    """Returns the number n = target + offset for a header (its first 80 bytes), nBits and nOffset (32 bytes, as in
    the header). Returns None if the offset is invalid."""
    low16 = int.from_bytes(offset[0:2], 'little')
    if low16 & 31 != 2:
        return None
    trailing = (min(bits + ((low16 & 65504) << 8), 2 ** 32 - 1) >> 8) + 1 - 265
    if trailing < 0:
        return None
    df = bits & 255
    target = 256 + ((10 * df ** 3 + 7383 * df ** 2 + 5840720 * df + 3997440) >> 23)
    target = ((target << 256) + int.from_bytes(sha256d(header80), 'little')) << trailing
    limit, primorial = 1 << trailing, 1
    for p in PRIMES[:int.from_bytes(offset[30:32], 'little')]:
        primorial *= p
        if primorial > limit:
            return None
    value = primorial - target % primorial + int.from_bytes(offset[14:30], 'little') * primorial + int.from_bytes(offset[2:14], 'little')
    return target + value if value < limit else None


def prime_count(n, pattern):
    """Returns the number of members of the pattern that are prime, as StellaPool counts them. The result is 0 if n
    or n + 2 is not prime."""
    count = 0
    for gap in pattern:
        n += gap
        if is_prime(n):
            count += 1
        elif count < 2:
            return 0
    return count


# A test Stratum pool, plain or with TLS. Its mining.notify has the format of Riecoin, with the PoW version and the
# accepted patterns.

PATTERNS = [[0, 2, 4, 2, 4, 6, 2], [0, 2, 6, 4, 2, 4, 2]]
EXTRA_NONCE_2_LENGTH = 4


def word_swapped(data):
    return b''.join(data[i:i + 4][::-1] for i in range(0, len(data), 4))


class Job:
    def __init__(self, ident, height, bits):
        self.id, self.height, self.bits, self.version = '%x' % ident, height, bits, 0x20000000
        self.curtime = int(time.time()) - 5
        self.prev = os.urandom(32)  # In the byte order of the header
        self.branches = [os.urandom(32) for _ in range(2)]
        signature = b'/test pool/'
        # The coinbase as StellaPool creates it. It has the height (BIP 34), then the extra nonces 1 and 2, then the
        # signature of the pool.
        self.coinbase1 = (struct.pack('<IB', 1, 1) + bytes(32) + b'\xff' * 4 + bytes([4 + 4 + EXTRA_NONCE_2_LENGTH + len(signature)])
                          + b'\x03' + height.to_bytes(3, 'little'))
        script = bytes.fromhex('5120') + os.urandom(32)
        self.coinbase2 = signature + b'\xff' * 4 + b'\x01' + struct.pack('<Q', 625000000) + bytes([len(script)]) + script + bytes(4)

    def notify(self, clean):
        return {'id': None, 'method': 'mining.notify', 'params': [
            self.id, word_swapped(self.prev).hex(), self.coinbase1.hex(), self.coinbase2.hex(), [b.hex() for b in self.branches],
            '%08x' % self.version, '%08x' % self.bits, '%08x' % self.curtime, clean, 1, PATTERNS]}

    def primes(self, extra_nonce_1, extra_nonce_2, offset_hex):
        root = sha256d(self.coinbase1 + extra_nonce_1 + extra_nonce_2 + self.coinbase2)
        for branch in self.branches:
            root = sha256d(root + branch)
        header = struct.pack('<I', self.version) + self.prev + root + struct.pack('<QI', self.curtime, self.bits)
        n = pow_result(header, self.bits, bytes.fromhex(offset_hex)[::-1])
        if n is not None and n.bit_length() > 4096:  # Not a share of this job. Refused without a long test
            print('Share with a %d-bit number, nOffset %s' % (n.bit_length(), offset_hex), file=sys.stderr)
            return 0
        return 0 if n is None else max(prime_count(n, pattern) for pattern in PATTERNS)


class Connection:
    def __init__(self, reader, writer):
        self.reader, self.writer = reader, writer
        self.opened, self.authorized, self.closed = now(), None, None
        self.username = self.password = None
        self.extra_nonce_1 = os.urandom(4)


class Share:
    def __init__(self, time_, connection, username, job, primes, error):
        self.time, self.connection, self.username, self.job, self.primes, self.error = time_, connection, username, job, primes, error

    @property
    def accepted(self):
        return self.error is None


class Pool:
    def __init__(self, name, tls=None, bits=0x19000, first_id=1):
        self.name, self.tls, self.bits = name, tls, bits
        self.port, self.server = None, None
        self.connections, self.shares, self.offsets = [], [], set()
        self.height, self.next_id, self.jobs, self.job = 2700000, first_id, {}, None
        self.refuse_login = False
        self.close_on_login = False
        self.silent = False  # Accepts connections, but never answers
        self.split = False  # Sends each message in pieces of 1 to 7 bytes, with 2 ms between them
        self.close_after = None  # Closes a connection this number of seconds after its login
        self.long_message = 0  # Sends a client.show_message with this number of characters before the first job
        self.reconnect_to = None  # (host, port) for a client.reconnect after the second accepted share
        self.new_job()

    def new_job(self):
        self.job = Job(self.next_id, self.height, self.bits)
        self.next_id += 1
        self.jobs = {self.job.id: self.job}

    async def start(self, port=0):
        self.server = await asyncio.start_server(self.serve, '127.0.0.1', port, ssl=self.tls, limit=1 << 20)
        self.port = self.server.sockets[0].getsockname()[1]
        self.repeating = asyncio.ensure_future(self.repeat_job())

    async def stop(self):  # Closes the server and all connections, as when the pool is down
        self.repeating.cancel()
        self.server.close()
        for c in self.connections:
            self.close(c)
        self.server = None

    async def new_block(self):
        self.height += 1
        self.new_job()
        await self.send_job(True)

    # Sends the job again, as real pools do. If a pool sends nothing for 120 s, the miner ends the connection.
    async def repeat_job(self):
        while True:
            await asyncio.sleep(30)
            if not self.silent:
                await self.send_job(False)

    async def send_job(self, clean):
        for c in self.connections:
            if c.authorized is not None and c.closed is None:
                await self.send(c, self.job.notify(clean))

    async def send(self, c, message):
        data = (json.dumps(message) + '\n').encode()
        try:
            if not self.split:
                c.writer.write(data)
                await c.writer.drain()
                return
            i = 0
            while i < len(data):
                step = random.randint(1, 7)
                c.writer.write(data[i:i + step])
                await c.writer.drain()
                await asyncio.sleep(0.002)
                i += step
        except (ConnectionError, RuntimeError):
            pass

    async def serve(self, reader, writer):
        c = Connection(reader, writer)
        self.connections.append(c)
        closer = asyncio.create_task(self.close_later(c))
        try:
            while True:
                line = await reader.readline()
                if not line:
                    break
                if not self.silent and line.strip():
                    await self.message(c, json.loads(line))
        except (ConnectionError, ssl.SSLError, ValueError):
            pass
        finally:
            closer.cancel()
            self.close(c)

    async def close_later(self, c):
        while self.close_after is None or c.authorized is None or now() < c.authorized + self.close_after:
            await asyncio.sleep(0.05)
        self.close(c)

    def close(self, c):
        if c.closed is None:
            c.closed = now()
            c.writer.close()

    async def message(self, c, message):
        method, ident, params = message.get('method'), message.get('id'), message.get('params', [])
        if method == 'mining.subscribe':
            await self.send(c, {'id': ident, 'result': [[['mining.notify', '00']], c.extra_nonce_1.hex(), EXTRA_NONCE_2_LENGTH], 'error': None})
        elif method == 'mining.authorize' and self.close_on_login:  # As VeinPool does when it refuses a username
            c.username = params[0]
            self.close(c)
        elif method == 'mining.authorize' and self.refuse_login:
            c.username = params[0]
            await self.send(c, {'id': ident, 'result': False, 'error': [24, 'Unauthorized worker', None]})
        elif method == 'mining.authorize':
            c.username, c.password, c.authorized = params[0], params[1], now()
            await self.send(c, {'id': ident, 'result': True, 'error': None})
            if self.long_message:
                await self.send(c, {'id': None, 'method': 'client.show_message', 'params': ['x' * self.long_message]})
            await self.send(c, self.job.notify(True))
        elif method == 'mining.submit':
            error = self.judge(c, params)
            await self.send(c, {'id': ident, 'result': error is None, 'error': error})
            if self.reconnect_to and len([s for s in self.accepted() if s.connection is c]) == 2:
                await self.send(c, {'id': None, 'method': 'client.reconnect', 'params': [self.reconnect_to[0], self.reconnect_to[1], 0]})

    def judge(self, c, params):
        """Verifies a share and answers as StellaPool does. A valid share must have 5 primes or more (for patterns
        with 7 members)."""
        share = Share(now(), c, params[0] if params else None, params[1] if len(params) > 1 else None, 0, None)
        self.shares.append(share)
        if c.authorized is None:
            share.error = [24, 'Unauthorized worker', None]
        elif len(params) != 5 or params[0] != c.username:
            share.error = [20, 'Invalid params or wrong username', None]
        elif params[1] not in self.jobs:
            share.error = [21, 'Job not found', None]
        else:
            job, extra_nonce_2, ntime, offset = self.jobs[params[1]], params[2], params[3], params[4]
            if len(extra_nonce_2) != 2 * EXTRA_NONCE_2_LENGTH or len(offset) != 64:
                share.error = [20, 'Invalid extra nonce 2 or nOffset', None]
            elif int(ntime, 16) != job.curtime:
                share.error = [20, 'nTime is not the job\'s', None]
            elif offset in self.offsets:
                share.error = [22, 'Duplicate share', None]
            else:
                share.primes = job.primes(c.extra_nonce_1, bytes.fromhex(extra_nonce_2), offset)
                if share.primes < 5:
                    share.error = [23, 'Received a %d-share, 5-shares or better expected' % share.primes, None]
                else:
                    self.offsets.add(offset)
        return share.error

    def accepted(self, job=None):
        return [s for s in self.shares if s.accepted and (job is None or s.job == job)]


# The miner, which uses its CPU backend.

COMMON = ['ComputeBackend=CPU', 'Threads=2', 'SieveBits=20', 'SieveIterations=8', 'PrimeTableLimit=1000000', 'RefreshInterval=1',
          'StatsAverageInterval=5', 'RawOutput=Yes', 'LogDebug=No']


class FakeCards:
    """The files that the amdgpu driver on Linux has for the tuning of two GPUs. The test GPUs of the miner use them
    (WAVEMINER_TEST_SYSFS)."""
    def __init__(self, folder):
        self.root = os.path.join(folder, 'sys')
        self.environment = {'WAVEMINER_TEST_CPU_DEVICES': '1', 'WAVEMINER_TEST_SYSFS': self.root}
        for gpu in range(2):
            os.makedirs(self.path(gpu, ''))
            for name, value in [('name', 'amdgpu'), ('power1_cap', 220000000), ('power1_cap_min', 110000000), ('power1_cap_max', 253000000), ('power1_cap_default', 220000000),
                                ('pwm1_enable', 2), ('pwm1', 90)]:
                with open(self.path(gpu, name), 'w') as file:
                    file.write('%s\n' % value)
        self.before = self.files()

    def path(self, gpu, name):
        return os.path.join(self.root, 'bus/pci/devices/0000:%02x:00.0/hwmon/hwmon%d' % (gpu + 1, gpu), name)

    def get(self, gpu, name):
        with open(self.path(gpu, name)) as file:
            return file.read().strip()

    def put(self, gpu, name, value):  # Writes a value as another program does
        with open(self.path(gpu, name), 'w') as file:
            file.write('%s\n' % value)

    def files(self):  # Without the fan speed while the driver controls the fan
        return [{name: self.get(gpu, name) for name in os.listdir(self.path(gpu, '')) if name != 'pwm1' or self.get(gpu, 'pwm1_enable') != '2'} for gpu in range(2)]


class Miner:
    def __init__(self, path, folder):
        self.path, self.folder, self.lines, self.process = path, folder, [], None

    async def start(self, options, environment=None):
        self.process = await asyncio.create_subprocess_exec(self.path, 'dummy', *options, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                                            stderr=subprocess.STDOUT, cwd=self.folder, env=dict(os.environ, **(environment or {})), limit=1 << 22)
        self.reading = asyncio.create_task(self.read())

    async def read(self):
        while True:
            line = await self.process.stdout.readline()
            if not line:
                return
            self.lines.append((now(), line.decode(errors='replace').rstrip()))

    def find(self, text):
        return next((line for line in self.lines if text in line[1]), None)

    def count(self, text):
        return sum(text in line[1] for line in self.lines)

    def running(self):
        return self.process is not None and self.process.returncode is None

    async def stop(self):
        if not self.running():
            return
        self.process.send_signal(signal.SIGINT)
        try:
            await asyncio.wait_for(self.process.wait(), 10)
        except asyncio.TimeoutError:
            self.process.kill()
            await self.process.wait()
        await self.reading

    def dump(self):
        return ''.join('%7.2f %s\n' % line for line in self.lines)


async def until(condition, limit, miner):
    while not condition():
        require(now() < limit, 'time out')
        require(miner.running(), 'waveMiner ended early')
        await asyncio.sleep(0.05)


# Riecoin Core in regtest mode. The node has a new data folder and a random RPC password, and uses only 127.0.0.1.

def free_port():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


class Node:
    def __init__(self, riecoind, folder, name):
        self.riecoind, self.folder = riecoind, os.path.join(folder, name)
        self.rpc_port, self.p2p_port, self.password, self.process = free_port(), free_port(), os.urandom(12).hex(), None
        os.makedirs(self.folder)

    def start(self, peers=(), options=()):
        self.peers = getattr(self, 'peers', peers) or peers
        arguments = [self.riecoind, '-regtest', '-datadir=' + self.folder, '-server', '-rpcuser=test', '-rpcpassword=' + self.password,
                     '-rpcbind=127.0.0.1', '-rpcallowip=127.0.0.1', '-rpcport=%d' % self.rpc_port, '-bind=127.0.0.1:%d' % self.p2p_port,
                     '-dnsseed=0', '-fixedseeds=0', '-discover=0', '-printtoconsole=0']
        arguments += ['-addnode=127.0.0.1:%d' % peer.p2p_port for peer in self.peers] + list(options)
        self.process = subprocess.Popen(arguments, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        limit = time.monotonic() + 30
        while True:
            try:
                self.rpc('getblockchaininfo')
                return
            except (OSError, Fail):
                require(time.monotonic() < limit and self.process.poll() is None, 'riecoind did not start')
                time.sleep(0.2)

    def rpc(self, method, *params):
        credentials = base64.b64encode(('test:' + self.password).encode()).decode()
        request = urllib.request.Request('http://127.0.0.1:%d/' % self.rpc_port, json.dumps({'jsonrpc': '2.0', 'id': 0, 'method': method, 'params': list(params)}).encode(),
                                         {'Content-Type': 'application/json', 'Authorization': 'Basic ' + credentials})
        try:
            with urllib.request.urlopen(request, timeout=30) as answer:
                reply = json.loads(answer.read())
        except urllib.error.HTTPError as e:
            body = e.read()
            reply = json.loads(body) if body else {'error': 'HTTP %d' % e.code}
        if reply.get('error') or 'result' not in reply:
            raise Fail('%s: %s' % (method, reply.get('error')))
        return reply['result']

    def stop(self):
        if self.process is None or self.process.poll() is not None:
            return
        try:
            self.rpc('stop')
            self.process.wait(30)
        except (OSError, Fail, subprocess.TimeoutExpired):
            self.process.kill()
            self.process.wait()


# The certificates for the TLS pools, which openssl creates. There is a test authority, a pool certificate for 127.0.0.1
# that this authority signs, and a self-signed certificate. A pin is sha256//<base64> of the public key, as curl
# calculates it.

def openssl(*arguments, data=None):
    return subprocess.run(['openssl'] + list(arguments), input=data, capture_output=True, check=True).stdout


def certificates(folder):
    if shutil.which('openssl') is None:
        raise SystemExit(SKIP)
    path = lambda name: os.path.join(folder, name)
    subject = ['-subj', '/CN=127.0.0.1', '-addext', 'subjectAltName=IP:127.0.0.1']
    openssl('req', '-x509', '-newkey', 'rsa:2048', '-nodes', '-keyout', path('ca.key'), '-out', path('ca.pem'), '-days', '2', '-subj', '/CN=Test authority')
    openssl('req', '-newkey', 'rsa:2048', '-nodes', '-keyout', path('pool.key'), '-out', path('pool.csr'), *subject)
    with open(path('san.cnf'), 'w') as f:
        f.write('subjectAltName=IP:127.0.0.1\n')
    openssl('x509', '-req', '-in', path('pool.csr'), '-CA', path('ca.pem'), '-CAkey', path('ca.key'), '-CAcreateserial', '-out', path('pool.pem'), '-days', '2', '-extfile', path('san.cnf'))
    openssl('req', '-x509', '-newkey', 'rsa:2048', '-nodes', '-keyout', path('self.key'), '-out', path('self.pem'), '-days', '2', *subject)

    def pin(certificate):
        key = openssl('x509', '-in', certificate, '-pubkey', '-noout')
        der = openssl('pkey', '-pubin', '-outform', 'der', data=key)
        return 'sha256//' + base64.b64encode(hashlib.sha256(der).digest()).decode()

    def context(name):
        tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        tls.load_cert_chain(path(name + '.pem'), path(name + '.key'))
        return tls
    return {'ca': path('ca.pem'), 'signed': context('pool'), 'self': context('self'), 'self_pin': pin(path('self.pem')), 'signed_pin': pin(path('pool.pem'))}


DEV_SCRIPT = '001417fff091dcbc58e60504b010a97f4c35ba98b42f'
# From key_io_valid.json of Riecoin Core.
REGTEST_PAYOUT = 'rric1p8yg9vpvk35afvwqpz266zre6z8ns3hz5z2pnc3at0smg5gdealssjp6p9k'


def fee_of(reward, percent):  # As DevFee::split. Rounded down, and 0 below the dust limit
    points = round(percent * 100)
    fee = (reward // 10000) * points + (reward % 10000) * points // 10000
    return fee if fee >= 294 else 0


# Scenarios

async def run_pool_shares(context):
    """Mines on a plain pool, which verifies each share here. No share may be invalid, but a share can be stale.
    After a new block, the miner must send shares for the new job."""
    pool = Pool('user')
    await pool.start()
    miner = context.miner
    await miner.start(['Mode=Pool', 'Host=127.0.0.1', 'Port=%d' % pool.port, 'Username=user.worker', 'Password=secret', 'DevFee=0'] + COMMON + ['LogDebug=Yes'] + context.more)
    await until(lambda: len(pool.accepted()) >= 4, 90, miner)
    await pool.new_block()
    await until(lambda: len(pool.accepted(pool.job.id)) >= 4, 150, miner)
    await miner.stop()
    wrong = [s for s in pool.shares if not s.accepted and s.error[0] != 21]
    require(not wrong, 'shares the pool refused: %s' % [s.error for s in wrong])
    require(all(s.username == 'user.worker' for s in pool.shares), 'shares sent as another user')
    require(len(pool.connections) == 1, '%d connections' % len(pool.connections))
    logs = [os.path.join(miner.folder, f) for f in os.listdir(miner.folder) if f.startswith('waveMiner_debug_')]
    require(logs and all('secret' not in open(log, errors='replace').read() for log in logs), 'the debug file without the pool password')
    stale = len(pool.shares) - len(pool.accepted())
    return 'pool shares: %d accepted (%s primes), %d stale, on 2 jobs' % (len(pool.accepted()), sorted(set(s.primes for s in pool.accepted())), stale)


async def run_solo_regtest(context):
    """Mines solo on a regtest node. The node must accept the blocks, and each coinbase must pay the payout address
    and the dev fee."""
    node = context.node('node1')
    node.start()
    script = node.rpc('validateaddress', REGTEST_PAYOUT)['scriptPubKey']
    miner = context.miner
    await miner.start(['Mode=Solo', 'Host=127.0.0.1', 'Port=%d' % node.rpc_port, 'Username=test', 'Password=' + node.password,
                       'PayoutAddress=' + REGTEST_PAYOUT, 'DifficultyOffset=3', 'DevFee=5'] + COMMON + context.more)
    await until(lambda: node.rpc('getblockcount') >= 10, 120, miner)
    await miner.stop()
    height = node.rpc('getblockcount')
    for h in range(1, height + 1):
        coinbase = node.rpc('getblock', node.rpc('getblockhash', h), 2)['tx'][0]
        outputs = [(round(o['value'] * 100000000), o['scriptPubKey']['hex']) for o in coinbase['vout']]
        reward = sum(value for value, _ in outputs)
        require(len(outputs) == 3 and outputs[0][1] == script and outputs[1][1] == DEV_SCRIPT and outputs[2][0] == 0
                and outputs[2][1].startswith('6a24aa21a9ed'), 'block %d coinbase outputs: %s' % (h, outputs))
        require(outputs[1][0] == fee_of(reward, 5.), 'block %d dev fee %d of %d' % (h, outputs[1][0], reward))
    accepted = miner.count(' accepted by ')
    require(accepted >= height, '%d blocks in the chain, %d accepted lines' % (height, accepted))
    return 'solo regtest: %d blocks in the chain, each paying the payout address and 5%% dev fee' % height


# Without a scheme, the options have the older format with separate Host and Port settings, which the miner must accept.
def pool_options(pool, scheme='', more=()):
    host = ['Host=%s127.0.0.1:%d' % (scheme, pool.port)] if scheme else ['Host=127.0.0.1', 'Port=%d' % pool.port]
    return ['Mode=Pool'] + host + ['Username=user.worker', 'Password=secret', 'DevFee=0'] + list(more) + COMMON


async def mine_on(pool, context, count, options, environment=None, limit=120):
    """Mines on `pool` until this pool has accepted `count` shares. All shares that the pool refused must be stale."""
    await context.miner.start(options + context.more, environment)
    await until(lambda: len(pool.accepted()) >= count, limit, context.miner)
    await context.miner.stop()
    wrong = [s for s in pool.shares if not s.accepted and s.error[0] != 21]
    require(not wrong, 'shares the pool refused: %s' % [s.error for s in wrong])


async def run_pool_split(context):
    """Each message of the pool arrives in pieces of 1 to 7 bytes. The miner must keep an incomplete line, and must
    not connect again."""
    pool = Pool('user')
    pool.split = True
    await pool.start()
    await mine_on(pool, context, 4, pool_options(pool))
    require(len(pool.connections) == 1, '%d connections' % len(pool.connections))
    return 'pool split: %d shares accepted over one connection, every message in pieces' % len(pool.accepted())


async def run_pool_long_line(context):
    """The pool sends a message of 300 kB. The miner must read the complete message, and must not connect again."""
    pool = Pool('user')
    pool.long_message = 300000
    await pool.start()
    await mine_on(pool, context, 3, pool_options(pool))
    require(len(pool.connections) == 1, '%d connections' % len(pool.connections))
    require(context.miner.find('Message from the pool: "xxxx') is not None, 'the long message shown')
    return 'pool long line: a 300 kB message, then %d shares accepted over one connection' % len(pool.accepted())


async def run_pool_tls(context):
    """The certificate of the pool comes from a trusted authority (the authority of the test). The miner must verify
    it, and the pool must accept the shares."""
    made = certificates(context.folder)
    pool = Pool('user', tls=made['signed'])
    await pool.start()
    await mine_on(pool, context, 3, pool_options(pool, 'stratum+ssl://'), {'WAVEMINER_TEST_CA_FILE': made['ca']})
    require(context.miner.find('TLS, certificate verified') is not None, 'the connection line says TLS, certificate verified')
    return 'pool tls: certificate verified, %d shares accepted' % len(pool.accepted())


async def run_pool_tls_refused(context):
    """The pool has a self-signed certificate, and there is no pin. The miner must refuse the certificate before it
    sends anything, and must show the key for TLSPin."""
    made = certificates(context.folder)
    pool = Pool('user', tls=made['self'])
    await pool.start()
    await context.miner.start(pool_options(pool, 'stratum+tls://') + context.more, {'WAVEMINER_TEST_CA_FILE': made['ca']})
    await until(lambda: context.miner.find('TLSPin = ') is not None, 30, context.miner)
    await context.miner.stop()
    line = context.miner.find('TLSPin = ')[1]
    require('certificate refused' in line and line.rstrip().endswith('TLSPin = ' + made['self_pin']), 'the pin shown: %s, expected %s' % (line, made['self_pin']))
    require(not pool.shares and all(c.authorized is None and c.username is None for c in pool.connections), 'nothing sent to the pool')
    return 'pool tls refused: self-signed certificate refused, pin shown (%s)' % made['self_pin']


async def run_pool_tls_pinned(context):
    """TLSPin contains the key of the self-signed certificate. The pool must accept the shares."""
    made = certificates(context.folder)
    pool = Pool('user', tls=made['self'])
    await pool.start()
    await mine_on(pool, context, 3, pool_options(pool, 'stratum+ssl://', ['TLSPin=' + made['self_pin']]))
    require(context.miner.find('TLS, pinned key') is not None, 'the connection line says pinned key')
    return 'pool tls pinned: %d shares accepted with the pinned key' % len(pool.accepted())


async def run_pool_tls_wrong_pin(context):
    """TLSPin contains a different key than the key of the pool. The miner must refuse the certificate and send
    nothing."""
    made = certificates(context.folder)
    pool = Pool('user', tls=made['self'])
    await pool.start()
    await context.miner.start(pool_options(pool, 'stratum+ssl://', ['TLSPin=' + made['signed_pin']]) + context.more)
    await until(lambda: context.miner.find('certificate refused') is not None, 30, context.miner)
    await context.miner.stop()
    require(not pool.shares and all(c.username is None for c in pool.connections), 'nothing sent to the pool')
    return 'pool tls wrong pin: refused'


async def run_pool_tls_unchecked(context):
    """With TLSVerify = No, the miner must accept any certificate and show a warning."""
    made = certificates(context.folder)
    pool = Pool('user', tls=made['self'])
    await pool.start()
    await mine_on(pool, context, 3, pool_options(pool, 'stratum+ssl://', ['TLSVerify=No']))
    require(context.miner.find('certificate NOT checked') is not None, 'the connection line warns')
    return 'pool tls unchecked: %d shares accepted, warned' % len(pool.accepted())


async def run_pool_reconnect(context):
    """The pool sends client.reconnect with a different port of the same host. The miner must connect there and send
    its shares to the new server."""
    second = Pool('second')
    await second.start()
    first = Pool('first')
    first.reconnect_to = ('127.0.0.1', second.port)
    await first.start()
    await context.miner.start(pool_options(first) + context.more)
    await until(lambda: len(second.accepted()) >= 2, 120, context.miner)
    await context.miner.stop()
    require(len(first.accepted()) >= 2 and context.miner.find('The pool asked the miner to connect to 127.0.0.1:%d' % second.port) is not None, 'the reconnection')
    require(all(s.username == 'user.worker' for s in second.shares), 'the login on the new server')
    return 'pool reconnect: followed to 127.0.0.1:%d, %d shares there' % (second.port, len(second.accepted()))


# The times of the pool list for these tests. The miner returns to a pool that is higher in the list after this pool has
# worked for 8 s. It tries a pool again after 2 s, or after 6 s if the pool refused the login. It closes the connection
# to a pool 1 s after it leaves this pool.
FAST = {'WAVEMINER_TEST_POOLS': '8 2 6 1'}


def two_pools(first, second):
    return ['Mode=Pool', 'Host=127.0.0.1:%d' % first.port, 'Username=user.worker', 'Password=secret', 'Host=127.0.0.1:%d' % second.port, 'DevFee=0'] + COMMON


def foreign_shares(pool):  # Shares for a job that this pool never sent
    return [s for s in pool.shares if s.error is not None and s.error[0] == 21]


async def run_pool_failover(context):
    """The first pool goes down. The miner tries to connect once more, and then uses the second pool. It must not
    send shares for jobs of the first pool to the second pool."""
    first, second = Pool('first', first_id=0x100), Pool('second', first_id=0x900)
    await first.start()
    await second.start()
    miner = context.miner
    await miner.start(two_pools(first, second) + context.more, FAST)
    await until(lambda: len(first.accepted()) >= 2, 120, miner)
    down = now()
    await first.stop()
    await until(lambda: len(second.accepted()) >= 3, down + 120, miner)
    await miner.stop()
    require(not foreign_shares(second), 'shares of the first pool\'s jobs sent to the second: %d' % len(foreign_shares(second)))
    require(miner.find('The connection ended: pool 1 of 2') is not None and miner.find('The miner uses pool 2 of 2') is not None, 'the failover lines')
    switched = second.accepted()[0].time - down
    return 'pool failover: first pool down at %.1f s, first share on the second %.1f s later, none of the first pool\'s jobs sent there' % (down, switched)


async def run_pool_restart(context):
    """The only pool restarts and is down for 12 s. With the normal times of the miner, mining must continue about 10
    s after the pool returns."""
    pool = Pool('user', first_id=0x100)
    await pool.start()
    await context.miner.start(pool_options(pool) + context.more)
    await until(lambda: len(pool.accepted()) >= 2, 120, context.miner)
    port = pool.port
    await pool.stop()
    await asyncio.sleep(12)
    await pool.start(port)
    up = now()
    await until(lambda: [s for s in pool.accepted() if s.time > up], up + 120, context.miner)
    await context.miner.stop()
    back = [s for s in pool.accepted() if s.time > up][0].time - up
    require(back < 15, 'mining back %.1f s after the pool' % back)
    return 'pool restart: a share %.1f s after the pool came back' % back


async def run_pool_failback(context):
    """The first pool is down at the start and works later. The miner must return to it after it has worked for some
    time (8 s here). The miner must close the connection to the second pool after the last answers of this pool."""
    first, second = Pool('first', first_id=0x100), Pool('second', first_id=0x900)
    port = free_port()
    await second.start()
    miner = context.miner
    first.port = port
    await miner.start(two_pools(first, second) + context.more, FAST)
    await until(lambda: len(second.accepted()) >= 2, 120, miner)
    up = now()
    await first.start(port)
    await until(lambda: len(first.accepted()) >= 2, up + 120, miner)
    await miner.stop()
    back = miner.find('The miner returns to pool 1 of 2')
    require(back is not None, 'the failback line')
    require(back[0] >= up + 8, 'back after the first pool was up 8 s: %.1f s' % (back[0] - up))
    require(second.connections and all(c.closed is not None and c.closed < back[0] + 5 for c in second.connections), 'the second pool closed after the switch')
    require(not foreign_shares(first) and not foreign_shares(second), 'shares sent to the wrong pool')
    return 'pool failback: first pool up at %.1f s, back to it %.1f s later; second pool closed' % (up, back[0] - up)


async def run_pool_login_refused(context):
    """The first pool refuses the login. The miner must mine on the second pool. It must try the first pool again
    only after some time (6 s here), and not continuously."""
    first, second = Pool('first', first_id=0x100), Pool('second', first_id=0x900)
    first.refuse_login = True
    await first.start()
    await second.start()
    miner = context.miner
    await miner.start(two_pools(first, second) + context.more, FAST)
    start = now()
    await until(lambda: len(second.accepted()) >= 3 and now() > start + 15, 120, miner)
    await miner.stop()
    attempts = len(first.connections)
    require(miner.find('refused the login as user.worker') is not None, 'the refused login line')
    require(2 <= attempts <= (now() - start)/6 + 2, '%d login attempts on the first pool in %.0f s (one per 6 s at most)' % (attempts, now() - start))
    return 'pool login refused: mined on the second pool, %d attempts on the first in %.0f s' % (attempts, now() - start)


async def run_pool_login_closed(context):
    """The first pool closes the connection at the login, without an answer. The miner must handle this as a refused
    login. It must mine on the second pool, and try the first pool again after some time (6 s here)."""
    first, second = Pool('first', first_id=0x100), Pool('second', first_id=0x900)
    first.close_on_login = True
    await first.start()
    await second.start()
    miner = context.miner
    await miner.start(two_pools(first, second) + context.more, FAST)
    start = now()
    await until(lambda: len(second.accepted()) >= 3 and now() > start + 15, 120, miner)
    await miner.stop()
    attempts = len(first.connections)
    require(miner.find('The pool closed the connection at the login as user.worker') is not None, 'the login line')
    require(2 <= attempts <= (now() - start)/6 + 2, '%d attempts on the first pool in %.0f s (one per 6 s at most)' % (attempts, now() - start))
    return 'pool login closed: mined on the second pool, %d attempts on the first in %.0f s' % (attempts, now() - start)


async def run_pool_silent_failover(context):
    """The first pool accepts the connection but never answers. After 15 s without a job, the miner must use the
    second pool."""
    first, second = Pool('first', first_id=0x100), Pool('second', first_id=0x900)
    first.silent = True
    await first.start()
    await second.start()
    await context.miner.start(two_pools(first, second) + context.more, FAST)
    await until(lambda: len(second.accepted()) >= 2, 120, context.miner)
    await context.miner.stop()
    require(context.miner.find('The pool sent no job in the first 15 s') is not None, 'the time-out line')
    return 'pool silent failover: %d shares on the second pool after the first one\'s 15 s time-out' % len(second.accepted())


async def run_pool_all_down(context):
    """No pool answers at the start. The miner must wait, and must mine on the second pool when this pool works."""
    first, second = Pool('first', first_id=0x100), Pool('second', first_id=0x900)
    first.port, second.port = free_port(), free_port()
    await context.miner.start(two_pools(first, second) + context.more, FAST)
    await asyncio.sleep(6)
    require(context.miner.running(), 'waveMiner ended')
    await second.start(second.port)
    await until(lambda: len(second.accepted()) >= 2, 120, context.miner)
    await context.miner.stop()
    return 'pool all down: mining on the second pool %.1f s after it came up' % (second.accepted()[0].time - 6)


# A proxy in front of the RPC server of a node. It can drop the submitblock calls, and then closes the connection
# without an answer.

class RpcProxy:
    def __init__(self, node):
        self.node, self.drop_submits, self.dropped, self.port = node, False, 0, None

    async def start(self):
        self.server = await asyncio.start_server(self.serve, '127.0.0.1', 0)
        self.port = self.server.sockets[0].getsockname()[1]

    def forward(self, body, authorization):
        request = urllib.request.Request('http://127.0.0.1:%d/' % self.node.rpc_port, body, {'Content-Type': 'application/json', 'Authorization': authorization})
        try:
            with urllib.request.urlopen(request, timeout=60) as answer:
                return answer.status, answer.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()
        except OSError:
            return None, b''

    async def serve(self, reader, writer):
        try:
            while True:
                line = await reader.readline()
                if not line:
                    break
                headers = {}
                while True:
                    header = (await reader.readline()).decode().strip()
                    if not header:
                        break
                    key, _, value = header.partition(':')
                    headers[key.strip().lower()] = value.strip()
                body = await reader.readexactly(int(headers.get('content-length', '0')))
                if self.drop_submits and json.loads(body).get('method') == 'submitblock':
                    self.dropped += 1
                    break
                status, reply = await asyncio.get_running_loop().run_in_executor(None, self.forward, body, headers.get('authorization', ''))
                if status is None:
                    break
                writer.write(b'HTTP/1.1 %d OK\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n' % (status, len(reply)) + reply)
                await writer.drain()
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
        finally:
            writer.close()


SOLO = ['Mode=Solo', 'PayoutAddress=' + REGTEST_PAYOUT, 'DifficultyOffset=3', 'DevFee=0'] + COMMON
FAST_SOLO = {'WAVEMINER_TEST_SOLO': '2 1'}  # Checks the other nodes every 2 s. Tries a failed node again after 1 s


def node_options(node, port=None):
    return ['Host=127.0.0.1', 'Port=%d' % (port or node.rpc_port), 'Username=test', 'Password=' + node.password]


def height_of(node):
    try:
        return node.rpc('getblockcount')
    except (OSError, Fail):
        return -1


async def run_solo_two_nodes(context):
    """Uses two nodes. The miner must send each block to both nodes, and the chains of the nodes must agree."""
    first, second = context.node('node1'), context.node('node2')
    first.start()
    second.start([first])
    miner = context.miner
    await miner.start(node_options(first) + node_options(second) + SOLO + context.more, FAST_SOLO)
    await until(lambda: height_of(first) >= 6, 120, miner)
    await miner.stop()
    lines = [line for _, line in miner.lines if ' accepted by ' in line]
    both = [line for line in lines if '127.0.0.1:%d' % first.rpc_port in line and '127.0.0.1:%d' % second.rpc_port in line]
    require(lines and len(both) == len(lines), 'blocks accepted by both nodes: %d of %d' % (len(both), len(lines)))
    limit = time.monotonic() + 30
    while second.rpc('getbestblockhash') != first.rpc('getbestblockhash'):
        require(time.monotonic() < limit, 'the two nodes\' chains differ')
        time.sleep(0.2)
    return 'solo two nodes: %d blocks, each accepted by both nodes, chains agree at height %d' % (len(lines), height_of(first))


async def run_solo_node_failover(context):
    """The first node stops. The miner must receive block templates from the second node, and this node must accept
    the blocks. After the first node restarts and has all blocks, the miner must return to it."""
    first, second = context.node('node1'), context.node('node2')
    first.start()
    second.start([first])
    first.peers = [second]
    miner = context.miner
    await miner.start(node_options(first) + node_options(second) + SOLO + context.more, FAST_SOLO)
    await until(lambda: height_of(first) >= 3, 120, miner)
    first.stop()
    stopped, height = now(), height_of(second)
    await until(lambda: height_of(second) >= height + 3, stopped + 120, miner)
    require(miner.find('Block templates from node 127.0.0.1:%d' % second.rpc_port) is not None, 'the switch to the second node')
    first.start()
    restarted = now()
    await until(lambda: [line for t, line in miner.lines if t > restarted and 'Block templates from node 127.0.0.1:%d' % first.rpc_port in line], restarted + 120, miner)
    back = height_of(first)
    await until(lambda: height_of(first) >= back + 2, now() + 120, miner)
    await miner.stop()
    return 'solo node failover: second node used %.1f s after the first stopped, back to the first after its restart, height %d' % (
        next(t for t, line in miner.lines if 'Block templates from node 127.0.0.1:%d' % second.rpc_port in line) - stopped, height_of(first))


async def run_solo_unanswered(context):
    """No node answers when the miner sends a block, because the proxy drops submitblock. The miner must not count
    the block as accepted, and must send it again every second. When the node answers again, it must accept the
    block."""
    node = context.node('node1')
    node.start()
    proxy = RpcProxy(node)
    await proxy.start()
    miner = context.miner
    await miner.start(node_options(node, proxy.port) + SOLO + context.more)
    await until(lambda: height_of(node) >= 2, 120, miner)
    proxy.drop_submits = True
    dropped_at = now()
    await until(lambda: miner.find('but no node answered. The miner sends it again every second') is not None, dropped_at + 120, miner)
    await asyncio.sleep(3)
    height = height_of(node)
    proxy.drop_submits = False
    answered_at = now()
    await until(lambda: height_of(node) > height, answered_at + 60, miner)
    await asyncio.sleep(1)
    await miner.stop()
    early = [line for t, line in miner.lines if dropped_at + 0.5 < t < answered_at and ' accepted by ' in line]
    require(not early, 'blocks shown as accepted while no node answered: %s' % early)
    require(proxy.dropped >= 3, 'the block sent again: %d tries dropped' % proxy.dropped)
    require(any(' accepted by ' in line for t, line in miner.lines if t >= answered_at), 'accepted once the node answers')
    return 'solo unanswered: %d sends dropped, none counted, accepted once the node answered' % proxy.dropped


async def run_solo_wrong_network(context):
    """The payout address is for the mainnet, but the node uses regtest. The miner must not use the node, and must
    not mine a block."""
    node = context.node('node1')
    node.start()
    miner = context.miner
    options = [o for o in SOLO if not o.startswith('PayoutAddress=')] + ['PayoutAddress=ric1p3cu2757hcnrquwkjpr89qejyzqmwnuv3uzm4qd480aj7964yw5jq2ey4mw']
    await miner.start(node_options(node) + options + context.more)
    await until(lambda: miner.find('is not used, because it is on a different network') is not None, 60, miner)
    await asyncio.sleep(3)
    await miner.stop()
    require(height_of(node) == 0, 'blocks mined: %d' % height_of(node))
    return 'solo wrong network: the regtest node refused for a ric1p address, nothing mined'


async def run_pool_solo_fallback(context):
    """The only pool goes down. The miner must then mine solo on the node of the user (Host = http://...), and the
    blocks must pay the payout address. After the pool has worked again for some time, the miner must return to it
    and stop solo mining."""
    node = context.node('node1')
    node.start()
    pool = Pool('user', bits=0x12000, first_id=0x100)
    await pool.start()
    script = node.rpc('validateaddress', REGTEST_PAYOUT)['scriptPubKey']
    miner = context.miner
    await miner.start(['Mode=Pool', 'Host=127.0.0.1', 'Port=%d' % pool.port, 'Username=user.worker', 'Password=secret', 'Host=http://127.0.0.1:%d' % node.rpc_port,
                       'Username=test', 'Password=' + node.password, 'PayoutAddress=' + REGTEST_PAYOUT, 'DifficultyOffset=3', 'DevFee=0'] + COMMON + context.more, FAST)
    await until(lambda: len(pool.accepted()) >= 2, 120, miner)
    port = pool.port
    await pool.stop()
    down = now()
    await until(lambda: height_of(node) >= 3, down + 120, miner)
    require(miner.find('The miner uses your node http://127.0.0.1:%d' % node.rpc_port) is not None, 'the solo fallback line')
    await pool.start(port)
    up = now()
    await until(lambda: [s for s in pool.accepted() if s.time > up], up + 120, miner)
    back = miner.find('The miner returns to pool 1 of 1')
    require(back is not None and back[0] >= up + 8, 'back to the pool once up 8 s')
    await asyncio.sleep(3)
    height = height_of(node)
    await asyncio.sleep(3)
    await miner.stop()
    require(height_of(node) == height, 'solo mining stopped after the switch back: height %d then %d' % (height, height_of(node)))
    wrong = [s for s in pool.shares if not s.accepted and s.error[0] != 21]
    require(not wrong, 'shares the pool refused: %s' % [s.error for s in wrong][:5])
    for h in range(1, height + 1):
        outputs = [o['scriptPubKey']['hex'] for o in node.rpc('getblock', node.rpc('getblockhash', h), 2)['tx'][0]['vout']]
        require(outputs[0] == script, 'block %d pays %s' % (h, outputs[0]))
    return 'pool solo fallback: %d blocks on the node while the pool was down, back to the pool %.1f s after it came up' % (height, back[0] - up)


class Context:
    def __init__(self, miner_path, riecoind, more, folder):
        self.miner = Miner(miner_path, folder)
        self.riecoind, self.more, self.folder, self.nodes = riecoind, more, folder, []

    def node(self, name):
        if not self.riecoind:
            raise SystemExit(SKIP)
        node = Node(self.riecoind, self.folder, name)
        self.nodes.append(node)
        return node


async def main(argv):
    if len(argv) < 3:
        print(__doc__)
        return 2
    scenario = globals().get('run_' + argv[2].replace('-', '_'))
    if scenario is None:
        print('Unknown scenario ' + argv[2])
        return 2
    riecoind = argv[3] if len(argv) > 3 and not '=' in argv[3] else None
    more = argv[4:] if riecoind else argv[3:]
    if riecoind is not None and not os.path.isfile(riecoind):
        riecoind = None
    folder = tempfile.mkdtemp(prefix='clients-check-', dir=os.getcwd())
    context = Context(os.path.abspath(argv[1]), riecoind and os.path.abspath(riecoind), more, folder)
    try:
        result = await scenario(context)
        print('PASS ' + result)
        if os.environ.get('CLIENTS_CHECK_DUMP'):  # Prints the output of the miner also after a pass
            print(context.miner.dump())
        return 0
    except Fail as e:
        await context.miner.stop()
        print('FAIL %s: %s\n%s' % (argv[2], e, context.miner.dump()))
        return 1
    finally:
        await context.miner.stop()
        for node in context.nodes:
            node.stop()
        shutil.rmtree(folder, ignore_errors=True)


if __name__ == '__main__':
    try:
        loop = asyncio.new_event_loop()
        loop.set_exception_handler(lambda loop, context: None)  # Refused TLS handshakes are expected
        sys.exit(loop.run_until_complete(main(sys.argv)))
    except SystemExit as e:
        sys.exit(e.code)
