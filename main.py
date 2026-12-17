"""Exact divisor sums sigma(X) for up to 128 integers below 2^62.

Strategy: strip small prime factors by trial division, test the rest
with a deterministic Miller-Rabin for < 2^64, and split stubborn
composites with Pollard-Brent (batched gcd, deterministic restarts).
sigma is then rebuilt from the prime exponents, so results stay exact
even when sigma(X) exceeds 2^64.
"""

import os
from math import gcd, isqrt

# Deterministic Miller-Rabin bases, valid for every n < 2^64.
BASES = (2, 325, 9375, 28178, 450775, 9780504, 1795265022)


def small_primes(limit=100):
    """All primes up to limit, via a plain bytearray sieve.

    Only tiny factors are stripped this way: trial-dividing every
    input by thousands of primes costs more than letting Pollard-Brent
    find a medium factor, which it does in about sqrt(p) steps.
    """
    sieve = bytearray(b"\x01") * (limit + 1)
    sieve[0:2] = b"\x00\x00"
    for i in range(2, isqrt(limit) + 1):
        if sieve[i]:
            step = i
            start = i * i
            sieve[start:limit + 1:step] = b"\x00" * ((limit - start) // step + 1)
    return [i for i, ok in enumerate(sieve) if ok]


PRIMES = small_primes()


def is_prime(n):
    """Deterministic primality test for n < 2^64."""
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0:
            return n == p
    d = n - 1
    s = (d & -d).bit_length() - 1
    d >>= s
    for a in BASES:
        a %= n
        if a == 0:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def pollard_brent(n):
    """Return a nontrivial factor of composite n.

    Brent's cycle search with the gcd batched over blocks of steps.
    The polynomial x^2 + c with start 2 occasionally cycles without
    splitting n (gcd comes out as n even after backtracking), so c
    and the start value advance deterministically until one works.
    """
    if n % 2 == 0:
        return 2
    if n % 3 == 0:
        return 3
    c = 1
    while True:
        y = 2 + c
        g = 1
        r = 1
        q = 1  # fresh per attempt: a failed attempt can leave q == 0 (mod n)
        x = ys = y
        while g == 1:
            x = y
            for _ in range(r):
                y = (y * y + c) % n
            k = 0
            while k < r and g == 1:
                ys = y
                # Reduce q only every 8 steps: the product stays under
                # ~500 bits, and skipping most modular reductions is
                # measurably faster than reducing after every step.
                for i in range(min(256, r - k)):
                    y = (y * y + c) % n
                    q *= x - y
                    if i & 7 == 7:
                        q %= n
                q %= n
                g = gcd(q, n)
                k += 256
            r <<= 1
            if r > (1 << 22):  # far past any factor below 2^62; restart
                break
        if g == n:
            # The batch swallowed both factors; replay it step by step.
            g = 1
            while g == 1:
                ys = (ys * ys + c) % n
                g = gcd(x - ys, n)
        if 1 < g < n:
            return g
        c += 1


def factor(n, out):
    """Add the prime factorization of n into dict out (prime -> exp)."""
    if n == 1:
        return
    if is_prime(n):
        out[n] = out.get(n, 0) + 1
        return
    root = isqrt(n)
    if root * root == n:
        # Square of a composite/prime: factor the root once, double it.
        sub = {}
        factor(root, sub)
        for p, e in sub.items():
            out[p] = out.get(p, 0) + 2 * e
        return
    d = pollard_brent(n)
    factor(d, out)
    factor(n // d, out)


def sigma(x):
    """Sum of all positive divisors of x, exact."""
    n = x
    fac = {}
    for p in PRIMES:
        if p * p > n:
            break
        if n % p == 0:
            e = 0
            while n % p == 0:
                n //= p
                e += 1
            fac[p] = e
        if n == 1:
            break
    if n > 1:
        factor(n, fac)
    total = 1
    for p, e in fac.items():
        total *= (pow(p, e + 1) - 1) // (p - 1)
    return total


def main():
    names = sorted(os.listdir("/input"))
    name = next((f for f in names if f.endswith(".in")), names[0])
    with open(os.path.join("/input", name), "rb") as fh:
        data = fh.read().split()
    count = int(data[0])
    cache = {}
    lines = []
    for token in data[1:1 + count]:
        x = int(token)
        if x not in cache:
            cache[x] = sigma(x)
        lines.append(str(cache[x]))
    os.makedirs("/output", exist_ok=True)
    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    with open(os.path.join("/output", out_name), "w") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
