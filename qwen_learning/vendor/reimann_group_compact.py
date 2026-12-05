"""Compact approved priorities and exact bounded prime-factor search.

Only export_artifact imports the old implementation, lazily, to validate the
full donor artifact once. Deployment uses this module and the standard library.
It retains 168 bounded positive counts, without training-number identities or
unused context matrices. Source/donor/training digests identify provenance,
not authentication or a runtime reconstruction of the approved training history.
A deployment caller must check its trusted file hash before loading weights.
Without an expected identity, validate checks self-consistency only.

weighted and uniform use IDENTICAL Huffman construction, child order, root
shortcuts and smallest-prime-factor (SPF) lookup. Their only difference is leaf
weights: approved positive count+1 versus 1. Neither guarantees a learning gain.
lookup_scan uses the same SPF shortcut, then ascending trials on larger GCDs.
screen_lookup first tests eligible 2,3,5 exactly once, then excludes them from
the product and fallback. gcd_scan retains the old direct root/prime shortcuts
and ascending scan, without an SPF table. frequency/ascending are individual
trial controls. Unlearned modes require no artifact, and build only used data.

For n<=10**6 all eligible primes are <=1000. The eligible primorial GCD is
squarefree. One proves prime; a known prime returns immediately in ALL grouped
modes. Only a COMPOSITE GCD <=1000 uses SPF. Larger GCDs use the tree or scan.
In particular, for n=m*m, its squarefree radical is <=m<=1000. This is elementary
arithmetic, NOT a Reimann lift theorem: the native lift consumes known seed
coordinates and supplies no hidden-factor information to this search.

Every GCD, remainder and logical SPF read consumes one allocation token and has
a SEPARATE counter. They are unequal-cost operations, not timing equivalents.
Root-prime membership, index bounds, isqrt, branches and quotient extraction are
overhead included by whole-call timing. A logical SPF read fetches two octets
from an immutable little-endian table; there is no cached per-query answer.
Zero budget always returns unresolved, including 2 and 3.

Compile counts separately include product multiplications; tree node/product
slot bits; SPF working-array initializations, reads (including packing), writes
and square multiplications; and packed SPF payload bytes. Tuple/heap allocation,
sorting, packing and validation also cost time and must be included in actual
startup timing. Product bits and SPF payload bytes are NOT total process memory.
There is no cross-call product/SPF cache and no compile work at module import.
"""
from bisect import bisect_right
from hashlib import sha256
import json
from math import gcd, isqrt


with open(__file__, 'rb') as _source:
    SOURCE_SHA256 = sha256(_source.read()).hexdigest()
del _source

DONOR_SOURCE_SHA256 = '8397a0777aa9b7408a44bec1deffe0256f92db1c53317fc051b06bd0b25acfb4'
PRIMES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59,
          61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113, 127, 131,
          137, 139, 149, 151, 157, 163, 167, 173, 179, 181, 191, 193, 197, 199,
          211, 223, 227, 229, 233, 239, 241, 251, 257, 263, 269, 271, 277, 281,
          283, 293, 307, 311, 313, 317, 331, 337, 347, 349, 353, 359, 367, 373,
          379, 383, 389, 397, 401, 409, 419, 421, 431, 433, 439, 443, 449, 457,
          461, 463, 467, 479, 487, 491, 499, 503, 509, 521, 523, 541, 547, 557,
          563, 569, 571, 577, 587, 593, 599, 601, 607, 613, 617, 619, 631, 641,
          643, 647, 653, 659, 661, 673, 677, 683, 691, 701, 709, 719, 727, 733,
          739, 743, 751, 757, 761, 769, 773, 787, 797, 809, 811, 821, 823, 827,
          829, 839, 853, 857, 859, 863, 877, 881, 883, 887, 907, 911, 919, 929,
          937, 941, 947, 953, 967, 971, 977, 983, 991, 997)
PRIME_SET = frozenset(PRIMES)
MODES = ('weighted', 'uniform', 'lookup_scan', 'screen_lookup', 'gcd_scan', 'frequency', 'ascending')
GROUP_MODES = MODES[:5]
LOOKUP_MODES = MODES[:4]
UNLEARNED_MODES = ('uniform', 'lookup_scan', 'screen_lookup', 'gcd_scan', 'ascending')
MAX_BYTES = 16384


def canonical(value):
    try:
        return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('ascii')
    except (ValueError, TypeError, OverflowError, RecursionError) as exc:
        raise ValueError('finite JSON required') from exc


def digest(value):
    return sha256(canonical(value)).hexdigest()


def _integer(value, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ValueError('invalid exact integer or bound')


def _hash(value):
    if type(value) is not str or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
        raise ValueError('invalid SHA256')


def export_artifact(old_group_artifact, expected_sha256=None):
    """Offline migration only: fully validate the frozen donor, never fit."""
    from . import group_rank as donor
    if donor.SOURCE_SHA256 != DONOR_SOURCE_SHA256:
        raise ValueError('donor implementation changed')
    old = donor.validate(old_group_artifact, expected_sha256)
    rank = old['rank_artifact']
    artifact = {'version': 1, 'kind': 'compact-prime-group-prior', 'source_sha256': SOURCE_SHA256,
                'formula': 'positive-plus-one-huffman-spf1000',
                'positive_counts': list(rank['counts']['positive']),
                'origin': {'source_sha256': DONOR_SOURCE_SHA256, 'artifact_sha256': old['sha256'],
                           'training_sha256': rank['training']['unique_sha256'],
                           'unique_rows': rank['training']['unique_rows'],
                           'positive_total': sum(rank['counts']['positive'])}}
    artifact['sha256'] = digest(artifact)
    return validate(artifact)


def validate(artifact, expected_sha256=None):
    keys = {'version', 'kind', 'source_sha256', 'formula', 'positive_counts', 'origin', 'sha256'}
    if type(artifact) is not dict or set(artifact) != keys:
        raise ValueError('invalid compact artifact schema')
    _integer(artifact['version'], 1, 1)
    if (artifact['kind'] != 'compact-prime-group-prior' or artifact['source_sha256'] != SOURCE_SHA256
            or artifact['formula'] != 'positive-plus-one-huffman-spf1000'):
        raise ValueError('compact source or semantics mismatch')
    positive, origin = artifact['positive_counts'], artifact['origin']
    if type(positive) is not list or len(positive) != 168:
        raise ValueError('expected 168 positive counts')
    for count in positive:
        _integer(count, 0, 512)
    if type(origin) is not dict or set(origin) != {'source_sha256', 'artifact_sha256',
                                                  'training_sha256', 'unique_rows', 'positive_total'}:
        raise ValueError('invalid origin schema')
    for key in ('source_sha256', 'artifact_sha256', 'training_sha256'):
        _hash(origin[key])
    if origin['source_sha256'] != DONOR_SOURCE_SHA256:
        raise ValueError('wrong donor source')
    _integer(origin['unique_rows'], 0, 8192)
    _integer(origin['positive_total'], 0, origin['unique_rows'])
    if origin['positive_total'] != sum(positive):
        raise ValueError('positive count total mismatch')
    _hash(artifact['sha256'])
    if artifact['sha256'] != digest({k: v for k, v in artifact.items() if k != 'sha256'}):
        raise ValueError('compact checksum mismatch')
    if expected_sha256 is not None:
        _hash(expected_sha256)
        if artifact['sha256'] != expected_sha256:
            raise ValueError('unexpected compact artifact identity')
    if len(canonical(artifact)) > MAX_BYTES:
        raise ValueError('compact artifact byte cap')
    return {**artifact, 'positive_counts': list(positive), 'origin': dict(origin)}


class _Frozen:
    __slots__ = ()

    def __setattr__(self, name, value):
        raise AttributeError('compiled objects are immutable')

    def __delattr__(self, name):
        raise AttributeError('compiled objects are immutable')


class _Node(_Frozen):
    __slots__ = ('product', 'weight', 'minimum', 'left', 'right')

    def __init__(self, product, weight, minimum, left=None, right=None):
        for name, value in zip(self.__slots__, (product, weight, minimum, left, right)):
            object.__setattr__(self, name, value)


def _product(a, b):
    return a * b


def _spf_read(table, index):
    return table[index]


def _spf_write(table, index, value):
    table[index] = value


def _spf_square(value):
    return value * value


def _build_spf():
    table = [0] * 1001
    probes = writes = muls = 0
    for p in range(2, 1001):
        entry = _spf_read(table, p)
        probes += 1
        if entry == 0:
            _spf_write(table, p, p)
            writes += 1
            if p <= 31:
                square = _spf_square(p)
                muls += 1
                for multiple in range(square, 1001, p):
                    entry = _spf_read(table, multiple)
                    probes += 1
                    if entry == 0:
                        _spf_write(table, multiple, p)
                        writes += 1
    packed = []
    for index in range(1001):
        entry = _spf_read(table, index)
        probes += 1
        packed.append(entry.to_bytes(2, 'little'))
    return b''.join(packed), (1001, probes, writes, muls)


def _huffman(positive):
    from heapq import heapify, heappop, heappush
    nodes = [_Node(p, c + 1, p) for p, c in zip(PRIMES, positive)]
    heap = [(node.weight, node.minimum, node) for node in nodes]
    heapify(heap)
    while len(heap) > 1:
        left, right = heappop(heap)[2], heappop(heap)[2]
        if (-right.weight, right.minimum) < (-left.weight, left.minimum):
            left, right = right, left
        node = _Node(_product(left.product, right.product), left.weight + right.weight,
                     min(left.minimum, right.minimum), left, right)
        nodes.append(node)
        heappush(heap, (node.weight, node.minimum, node))
    return heap[0][2], len(nodes), sum(node.product.bit_length() for node in nodes)


class Compiled(_Frozen):
    __slots__ = ('mode', 'artifact_sha256', 'positive', 'prefix', 'root', 'order', 'tables', 'spf', '_cost')

    def __init__(self, mode, artifact_sha256, positive):
        if type(mode) is not str or mode not in MODES:
            raise ValueError('invalid compact mode')
        if type(positive) is not tuple or len(positive) != 168:
            raise ValueError('invalid compiled counts')
        for value in positive:
            _integer(value, 0, 512)
        if artifact_sha256 is None:
            if mode not in UNLEARNED_MODES or any(positive):
                raise ValueError('learned mode needs an artifact')
        else:
            _hash(artifact_sha256)
        prefix, root, order, tables, spf = (), None, (), (), b''
        product_muls = product_bits = node_count = 0
        spf_cost = (0, 0, 0, 0)
        if mode in GROUP_MODES:
            products = [1]
            for p in PRIMES:
                if mode == 'screen_lookup' and p <= 5:
                    products.append(products[-1])
                else:
                    products.append(_product(products[-1], p))
                    product_muls += 1
            prefix = tuple(products)
            product_bits = sum(p.bit_length() for p in prefix)
            if mode in ('weighted', 'uniform'):
                root, node_count, tree_bits = _huffman(positive if mode == 'weighted' else (0,) * 168)
                product_muls += 167
                product_bits += tree_bits
            if mode in LOOKUP_MODES:
                spf, spf_cost = _build_spf()
        else:
            order = (PRIMES if mode == 'ascending' else
                     tuple(p for _, p in sorted(zip(positive, PRIMES), key=lambda row: (-row[0], row[1]))))
            tables = ((),) + tuple(tuple(p for p in order if p <= bound) for bound in PRIMES)
        values = (mode, artifact_sha256, positive, prefix, root, order, tables, spf,
                  (product_muls, product_bits, node_count, *spf_cost, len(spf)))
        for name, value in zip(self.__slots__, values):
            object.__setattr__(self, name, value)

    @property
    def compile_work(self):
        return dict(zip(('product_muls', 'product_bits', 'node_count', 'spf_init_slots',
                         'spf_probes', 'spf_writes', 'spf_muls', 'spf_table_bytes'), self._cost))


def compile_artifact(artifact, mode='weighted', expected_sha256=None):
    if artifact is None:
        if type(mode) is not str or mode not in UNLEARNED_MODES or expected_sha256 is not None:
            raise ValueError('unlearned mode without expected weight identity required')
        return Compiled(mode, None, (0,) * 168)
    if mode in ('weighted', 'frequency') and expected_sha256 is None:
        raise ValueError('learned deployment requires a trusted expected artifact identity')
    checked = validate(artifact, expected_sha256)
    return Compiled(mode, checked['sha256'], tuple(checked['positive_counts']))


def _gcd(a, b):
    return gcd(a, b)


def _remainder(a, b):
    return a % b


def _lookup(table, index):
    return table[2 * index] | (table[2 * index + 1] << 8)


def find_factor(n, max_checks=168, compiled=None):
    _integer(n, 2, 1000000)
    _integer(max_checks, 0, 168)
    if type(compiled) is not Compiled:
        raise ValueError('validated immutable Compiled required')
    count = bisect_right(PRIMES, isqrt(n))
    work = {'used': 0, 'limit': max_checks, 'gcd_calls': 0, 'root_gcd_calls': 0,
            'branch_gcd_calls': 0, 'remainder_checks': 0, 'spf_lookups': 0}
    result = {'n': n, 'status': 'unresolved', 'divisor': None, 'cofactor': None,
              'candidate_count': count, 'checked': 0, 'work': work, 'used_learning': False}
    if max_checks == 0:
        return result

    def charge(kind):
        result['checked'] += 1
        work['used'] += 1
        work[kind] += 1

    def found(p):
        result.update(status='factor', divisor=p, cofactor=n // p)
        return result

    skip = 0
    if compiled.mode == 'screen_lookup':
        skip = min(3, count)
        for p in PRIMES[:skip]:
            if work['used'] == max_checks:
                return result
            remainder = _remainder(n, p)
            charge('remainder_checks')
            if remainder == 0:
                return found(p)
        if count == skip:
            result['status'] = 'prime'
            return result

    if compiled.mode in GROUP_MODES:
        if work['used'] == max_checks:
            return result
        value = _gcd(n, compiled.prefix[count])
        charge('gcd_calls')
        work['root_gcd_calls'] = 1
        if value == 1:
            result['status'] = 'prime'
            return result
        if value in PRIME_SET:
            return found(value)
        node = compiled.root
        while True:
            if work['used'] == max_checks:
                return result
            if value <= 1000 and compiled.spf:
                p = _lookup(compiled.spf, value)
                charge('spf_lookups')
                return found(p)
            if node is None:
                break
            part = _gcd(value, node.left.product)
            charge('gcd_calls')
            work['branch_gcd_calls'] += 1
            result['used_learning'] = compiled.mode == 'weighted'
            if part == 1:
                node = node.right
            else:
                value, node = part, node.left
            if value in PRIME_SET:
                return found(value)
        candidates = PRIMES[skip:bisect_right(PRIMES, isqrt(value))]
    else:
        value = n
        candidates = compiled.tables[count]

    for p in candidates:
        if work['used'] == max_checks:
            return result
        remainder = _remainder(value, p)
        charge('remainder_checks')
        result['used_learning'] = compiled.mode == 'frequency'
        if remainder == 0:
            return found(p)
    if compiled.mode in GROUP_MODES:
        raise AssertionError('composite GCD must have an eligible prime divisor')
    result['status'] = 'prime'
    return result
