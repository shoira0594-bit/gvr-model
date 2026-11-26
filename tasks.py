"""Reference modules, test suites and oracles for the real-task experiment (Sect. 5.3).

Every reference implementation uses bounded loops only, so that no mutant can
run forever.  Each task provides
  * SRC      - source code of the reference module (mutated by run_all.py),
  * NAME     - name of the function under test,
  * WEAK     - weak test suite: three docstring-style examples,
  * MEDIUM   - weak suite plus three boundary cases,
  * oracle_inputs(rng) - 3,000 random inputs plus all boundary cases.
Inputs are tuples of positional arguments.
"""

IS_PRIME = '''
def is_prime(n):
    if n < 2:
        return False
    if n < 4:
        return True
    if n % 2 == 0:
        return False
    for d in range(3, int(n ** 0.5) + 1, 2):
        if n % d == 0:
            return False
    return True
'''

GCD = '''
def gcd(a, b):
    for _ in range(200):
        if b == 0:
            return a
        a, b = b, a % b
    return a
'''

BINARY_SEARCH = '''
def binary_search(xs, x):
    lo, hi = 0, len(xs) - 1
    for _ in range(64):
        if lo > hi:
            return -1
        mid = (lo + hi) // 2
        if xs[mid] == x:
            return mid
        if xs[mid] < x:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1
'''

MAX_SUBARRAY = '''
def max_subarray(xs):
    best = xs[0]
    cur = xs[0]
    for v in xs[1:]:
        cur = max(v, cur + v)
        best = max(best, cur)
    return best
'''

LEAP_YEAR = '''
def is_leap(y):
    if y % 400 == 0:
        return True
    if y % 100 == 0:
        return False
    return y % 4 == 0
'''

RLE = '''
def rle(s):
    if len(s) == 0:
        return ''
    out = []
    prev = s[0]
    cnt = 1
    for ch in s[1:]:
        if ch == prev:
            cnt = cnt + 1
        else:
            out.append(prev + str(cnt))
            prev = ch
            cnt = 1
    out.append(prev + str(cnt))
    return ''.join(out)
'''

MEDIAN = '''
def median(xs):
    s = sorted(xs)
    n = len(s)
    m = n // 2
    if n % 2 == 1:
        return s[m]
    return (s[m - 1] + s[m]) / 2
'''


def _prime_inputs(rng):
    xs = [(int(v),) for v in rng.integers(-10, 2001, 3000)]
    return xs + [(v,) for v in range(-2, 40)]


def _gcd_inputs(rng):
    xs = [(int(a), int(b)) for a, b in rng.integers(0, 10**6, (3000, 2))]
    small = [(a, b) for a in range(0, 7) for b in range(0, 7)]
    return xs + small


def _bs_inputs(rng):
    out = []
    for _ in range(3000):
        n = int(rng.integers(0, 20))
        xs = sorted(set(int(v) for v in rng.integers(-50, 50, n)))
        x = int(rng.integers(-55, 55)) if rng.random() < 0.5 or not xs else xs[int(rng.integers(0, len(xs)))]
        out.append((xs, x))
    base = [1, 3, 5, 7, 9]
    for k in range(0, 6):
        xs = base[:k]
        for x in [0, 1, 2, 3, 5, 7, 9, 10]:
            out.append((xs, x))
    return out


def _ms_inputs(rng):
    out = []
    for _ in range(3000):
        n = int(rng.integers(1, 15))
        out.append(([int(v) for v in rng.integers(-20, 21, n)],))
    out += [([v],) for v in (-5, 0, 5)] + [([-3, -1, -2],), ([0, 0],), ([2, -1, 2],)]
    return out


def _leap_inputs(rng):
    xs = [(int(v),) for v in rng.integers(1, 4001, 3000)]
    return xs + [(y,) for y in (1, 4, 100, 400, 1600, 1700, 1800, 1900, 2000, 2100, 2400)]


def _rle_inputs(rng):
    out = []
    for _ in range(3000):
        n = int(rng.integers(0, 12))
        out.append((''.join(rng.choice(list('abc'), n)) if n else '',))
    return out + [('',), ('a',), ('aa',), ('ab',), ('aaab',), ('abbb',)]


def _median_inputs(rng):
    out = []
    for _ in range(3000):
        n = int(rng.integers(1, 12))
        out.append(([int(v) for v in rng.integers(-20, 21, n)],))
    return out + [([1],), ([1, 2],), ([2, 1],), ([3, 3, 3],), ([5, 1, 3, 2],)]


TASKS = {
    'is prime': dict(SRC=IS_PRIME, NAME='is_prime',
                     WEAK=[((2,), True), ((15,), False), ((17,), True)],
                     EXTRA=[((0,), False), ((1,), False), ((9,), False)],
                     oracle_inputs=_prime_inputs),
    'gcd': dict(SRC=GCD, NAME='gcd',
                WEAK=[((12, 18), 6), ((7, 5), 1), ((100, 75), 25)],
                EXTRA=[((0, 5), 5), ((5, 0), 5), ((0, 0), 0)],
                oracle_inputs=_gcd_inputs),
    'binary search': dict(SRC=BINARY_SEARCH, NAME='binary_search',
                          WEAK=[(([1, 3, 5, 7], 5), 2), (([1, 3, 5, 7], 4), -1), (([2, 4, 6, 8, 10], 10), 4)],
                          EXTRA=[(([], 1), -1), (([5], 5), 0), (([1, 3, 5, 7], 1), 0)],
                          oracle_inputs=_bs_inputs),
    'max subarray': dict(SRC=MAX_SUBARRAY, NAME='max_subarray',
                         WEAK=[(([-2, 1, -3, 4, -1, 2, 1, -5, 4],), 6), (([1, 2, 3],), 6), (([5, -1, 5],), 9)],
                         EXTRA=[(([-3],), -3), (([-5, -2, -8],), -2), (([0, 0],), 0)],
                         oracle_inputs=_ms_inputs),
    'leap year': dict(SRC=LEAP_YEAR, NAME='is_leap',
                      WEAK=[((2024,), True), ((2023,), False), ((2000,), True)],
                      EXTRA=[((1900,), False), ((2100,), False), ((1600,), True)],
                      oracle_inputs=_leap_inputs),
    'rle': dict(SRC=RLE, NAME='rle',
                WEAK=[(('aaabb',), 'a3b2'), (('abc',), 'a1b1c1'), (('aabccc',), 'a2b1c3')],
                EXTRA=[(('',), ''), (('a',), 'a1'), (('aaaa',), 'a4')],
                oracle_inputs=_rle_inputs),
    'median': dict(SRC=MEDIAN, NAME='median',
                   WEAK=[(([3, 1, 2],), 2), (([1, 2, 3, 4],), 2.5), (([5, 9, 1, 7, 3],), 5)],
                   EXTRA=[(([7],), 7), (([1, 2],), 1.5), (([4, 4],), 4)],
                   oracle_inputs=_median_inputs),
}
