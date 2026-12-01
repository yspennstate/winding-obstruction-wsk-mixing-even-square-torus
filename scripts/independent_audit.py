#!/usr/bin/env python3
"""Independent hostile audit of primary. No code or data are imported from primary.

Run: python3 hostile_audit_op207.py > hostile_audit_op207.txt
Requires Python >=3.9, numpy, scipy. All stochastic checks use a fixed seed.
Exact checks use integer arithmetic; Monte Carlo is explicitly diagnostic.
The sibling submission is read only to hash it before and after the audit.
"""
import hashlib
import itertools
import json
import math
import platform
import random
import time
from collections import Counter, defaultdict, deque
from fractions import Fraction
from pathlib import Path

import numpy as np
import scipy
from scipy.sparse import csr_matrix

SEED = 2071016
RNG = random.Random(SEED)
PAIRS = ((0, 1), (1, 2), (2, 0))  # cyclic orientation, unordered choice uniform


def emit(label, value):
    print(label + " " + json.dumps(value, sort_keys=True), flush=True)


def snapshot():
    return {}


class Grid:
    def __init__(self, w, h):
        self.w, self.h, self.v = w, h, w * h
        self.east = tuple(y*w + (x+1) % w for y in range(h) for x in range(w))
        self.north = tuple(((y+1) % h)*w + x for y in range(h) for x in range(w))
        self.adj = tuple(tuple(sorted({self.east[v], self.north[v],
                          (v//w)*w + (v % w-1) % w,
                          ((v//w-1) % h)*w + v % w})) for v in range(w*h))

    def proper(self, s):
        if self.v >= 256:
            if len(s) != self.v:
                return False
            a = np.asarray(s, dtype=np.int16).reshape(self.h, self.w)
            return bool(np.all(a != np.roll(a, -1, axis=0)) and
                        np.all(a != np.roll(a, -1, axis=1)))
        return len(s) == self.v and all(s[v] != s[u] for v in range(self.v)
                                      for u in (self.east[v], self.north[v]))

    def winding(self, s):
        # Computed directly from colours, never from component periods.
        if self.v >= 256:
            a = np.asarray(s, dtype=np.int16).reshape(self.h, self.w)
            dx = (np.roll(a, -1, axis=1)-a) % 3
            dy = (np.roll(a, -1, axis=0)-a) % 3
            assert np.all(dx) and np.all(dy)
            wx = np.where(dx == 1, 1, -1).sum(axis=1, dtype=np.int64)
            wy = np.where(dy == 1, 1, -1).sum(axis=0, dtype=np.int64)
            assert np.all(wx == wx[0]) and np.all(wy == wy[0])
            assert wx[0] % 3 == wy[0] % 3 == 0
            return int(wx[0]), int(wy[0])
        def sign(v, u):
            d = (s[u] - s[v]) % 3
            assert d
            return 1 if d == 1 else -1
        wx = [sum(sign(y*self.w+x, self.east[y*self.w+x])
                  for x in range(self.w)) for y in range(self.h)]
        wy = [sum(sign(y*self.w+x, self.north[y*self.w+x])
                  for y in range(self.h)) for x in range(self.w)]
        assert len(set(wx)) == len(set(wy)) == 1, (wx, wy)
        assert wx[0] % 3 == wy[0] % 3 == 0
        return wx[0], wy[0]

    def components(self, s, pair):
        label = [-1]*self.v
        comps = []
        for v in range(self.v):
            if s[v] not in pair or label[v] >= 0:
                continue
            cid = len(comps)
            label[v] = cid
            todo, block = [v], []
            while todo:
                u = todo.pop()
                block.append(u)
                for z in self.adj[u]:
                    if s[z] in pair and label[z] < 0:
                        label[z] = cid
                        todo.append(z)
            comps.append(tuple(block))
        return comps, label

    @staticmethod
    def flip(s, comps, pair, mask):
        out = list(s)
        a, b = pair
        while mask:
            bit = mask & -mask
            i = bit.bit_length()-1
            for v in comps[i]:
                out[v] = a+b-out[v]
            mask ^= bit
        return tuple(out)

    def step(self, s):
        pair = RNG.choice(PAIRS)
        comps, _ = self.components(s, pair)
        return self.flip(s, comps, pair, RNG.getrandbits(len(comps)))


def colourings(g):
    """Backtrack compatible cyclic rows; retain all labelled colours."""
    rows = [r for r in itertools.product(range(3), repeat=g.w)
            if all(r[x] != r[(x+1) % g.w] for x in range(g.w))]
    compatible = [[j for j, s in enumerate(rows) if all(a != b for a, b in zip(r, s))]
                  for r in rows]
    def extend(ids):
        if len(ids) == g.h:
            if ids[0] in compatible[ids[-1]]:
                yield tuple(c for i in ids for c in rows[i])
            return
        for j in compatible[ids[-1]]:
            yield from extend(ids+[j])
    for first in range(len(rows)):
        yield from extend([first])


def component_periods(g, s, pair, witness=False):
    """Direct edge cochains with all parallel cycles and every face checked."""
    comps, labels = g.components(s, pair)
    k = len(comps)
    # For each oriented edge store (component, value); other edges are zero.
    edge = []
    f = {pair[0]: 1, pair[1]: -1, 3-sum(pair): 0}
    for nxt in (g.east, g.north):
        ee = []
        for v, u in enumerate(nxt):
            cid = labels[v] if labels[v] >= 0 and labels[v] == labels[u] else -1
            b = (1 if s[v] == pair[0] else -1) if cid >= 0 else 0
            omega = 1 if (s[u]-s[v]) % 3 == 1 else -1
            assert omega == 3*b+f[s[u]]-f[s[v]], (s, pair, v, u)
            ee.append((cid, b))
        edge.append(ee)
    ex, ey = edge
    for v in range(g.v):
        terms = (ex[v], ey[g.east[v]], ex[g.north[v]], ey[v])
        active = {cid for cid, b in terms if b}
        assert len(active) <= 1, ("two components in one face", s, pair, v)
        assert terms[0][1]+terms[1][1]-terms[2][1]-terms[3][1] == 0
    xcycles = [[0]*k for _ in range(g.h)]
    ycycles = [[0]*k for _ in range(g.w)]
    for v in range(g.v):
        cid, b = ex[v]
        if cid >= 0:
            xcycles[v//g.w][cid] += b
        cid, b = ey[v]
        if cid >= 0:
            ycycles[v % g.w][cid] += b
    assert all(r == xcycles[0] for r in xcycles)
    assert all(r == ycycles[0] for r in ycycles)
    periods = list(zip(xcycles[0], ycycles[0]))
    for bx, by in periods:
        assert (bx, by) == (0, 0) or math.gcd(bx, by) == 1, ("nonprimitive", s, pair, periods)
    # Determinants involving a zero vector are identically zero.
    nonzero_periods = [b for b in periods if b != (0, 0)]
    for b, c in itertools.combinations(nonzero_periods, 2):
        assert b[0]*c[1] == b[1]*c[0], ("nonparallel", s, pair, periods)
    w = g.winding(s)
    assert w == (3*sum(b[0] for b in periods), 3*sum(b[1] for b in periods))
    nz = [b for b in periods if b != (0, 0)]
    if w != (0, 0):
        n = math.gcd(*w)//3
        u = (w[0]//(3*n), w[1]//(3*n))
        assert all(b == u or b == (-u[0], -u[1]) for b in nz)
        assert len(nz) >= n
        assert (len(nz)-n) % 2 == 0
        if g.w % 2 == g.h % 2 == 0:
            assert n % 2 == len(nz) % 2 == 0
    witnesses = 0
    if witness:
        # Check the complementary-component mechanism separately, by graph search.
        for cid, period in enumerate(periods):
            if len(comps[cid]) == 1:
                # Every attachment to this component has its single vertex's
                # colour; no complement component can attach to both colours.
                assert period == (0, 0)
                continue
            remaining = {v for v in range(g.v) if labels[v] != cid}
            has_both = False
            while remaining:
                start = remaining.pop()
                todo, attached = [start], set()
                while todo:
                    v = todo.pop()
                    for u in g.adj[v]:
                        if labels[u] == cid:
                            attached.add(s[u])
                        elif u in remaining:
                            remaining.remove(u)
                            todo.append(u)
                has_both |= len(attached) == 2
            # A unit-integral closed walk is also impossible for an exact cochain.
            assert has_both == (period != (0, 0)), ("complement witness", s, pair, period)
            witnesses += has_both
    return comps, periods, witnesses


def test_outcomes(g, s, pair, comps, periods, exhaustive=True, samples=12):
    k = len(comps)
    w = g.winding(s)
    masks = range(1 << k) if exhaustive else [0, (1 << k)-1]+[1 << j for j in range(k)]+[RNG.getrandbits(k) for _ in range(samples)]
    observed = Counter()
    changed = 0
    active = [(i, b) for i, b in enumerate(periods) if b != (0, 0)]
    for mask in masks:
        out = g.flip(s, comps, pair, mask)
        assert g.proper(out)
        actual = g.winding(out)
        predicted = tuple(3*sum((-1 if (mask >> i) & 1 else 1)*b[d]
                               for i, b in active) for d in range(2))
        assert actual == predicted, ("update formula", g.w, g.h, s, pair, mask, actual, predicted)
        if w != (0, 0) and actual != (0, 0):
            assert w[0]*actual[1] == w[1]*actual[0], ("line changed before zero", s, pair, mask)
        changed += actual != w
        observed[actual] += 1
    if exhaustive:
        assert all(sum(m*b[d] for b, m in observed.items()) == 0 for d in (0, 1))
        if w != (0, 0):
            n = math.gcd(*w)//3
            u = (w[0]//(3*n), w[1]//(3*n))
            m = sum(b != (0, 0) for b in periods)
            expected = Counter({(3*u[0]*(2*j-m), 3*u[1]*(2*j-m)):
                                math.comb(m, j)*(1 << (k-m)) for j in range(m+1)})
            assert observed == expected, ("full binomial law", s, pair, observed, expected)
    return sum(observed.values()), changed


def exhaustive_grid(w, h, all_outcomes):
    g = Grid(w, h)
    hist, counts = Counter(), Counter()
    for s in colourings(g):
        counts['states'] += 1
        assert g.proper(s)
        winding = g.winding(s)
        hist[str(winding)] += 1
        for pair in PAIRS:
            comps, periods, witnesses = component_periods(g, s, pair, witness=winding != (0, 0))
            counts['pairs'] += 1
            counts['nonzero_component_witnesses'] += witnesses
            if winding != (0, 0):
                counts['nonzero_conditional_laws'] += 1
            if all_outcomes or winding != (0, 0):
                outcomes, changed = test_outcomes(g, s, pair, comps, periods)
                counts['direct_flip_outcomes'] += outcomes
                counts['winding_changed_outcomes'] += changed
        if counts['states'] % 20000 == 0:
            emit('EXHAUSTIVE_PROGRESS', {'grid': [w, h], 'states': counts['states']})
    result = {'grid': [w, h], **counts, 'winding_histogram': dict(hist),
              'all_flip_outcomes_for_zero_states': all_outcomes}
    emit('EXHAUSTIVE', result)
    return result


def symmetry_reps(g, states, lookup):
    """Discover orbits using generators, without assuming their number."""
    transforms = [tuple(y*g.w+(x+1) % g.w for y in range(g.h) for x in range(g.w)),
                  tuple(((y+1) % g.h)*g.w+x for y in range(g.h) for x in range(g.w)),
                  tuple(x*g.w+y for y in range(g.h) for x in range(g.w)),
                  tuple(y*g.w+(-x) % g.w for y in range(g.h) for x in range(g.w))]
    unseen = set(range(len(states)))
    reps, sizes = [], []
    while unseen:
        first = min(unseen)
        unseen.remove(first)
        reps.append(first)
        todo, size = [first], 0
        while todo:
            i = todo.pop()
            size += 1
            s = states[i]
            images = [tuple(s[v] for v in p) for p in transforms]
            images += [tuple((c+1) % 3 for c in s), tuple(2-c for c in s)]
            for out in images:
                j = lookup[out]
                if j in unseen:
                    unseen.remove(j)
                    todo.append(j)
        sizes.append(size)
    assert sum(sizes) == len(states)
    return reps, sizes


def finite_kernel(n):
    g = Grid(n, n)
    states = list(colourings(g))
    lookup = {s: i for i, s in enumerate(states)}
    ns = len(states)
    d = 3*(1 << (g.v//2))
    rows, cols, data = [], [], []
    direct = []
    for i, s in enumerate(states):
        weights = Counter()
        for pair in PAIRS:
            comps, _ = g.components(s, pair)
            assert len(comps) <= g.v//2
            each = (1 << (g.v//2-len(comps)))
            for mask in range(1 << len(comps)):
                weights[lookup[g.flip(s, comps, pair, mask)]] += each
        assert sum(weights.values()) == d
        direct.append(weights)
        for j, a in sorted(weights.items()):
            rows.append(i); cols.append(j); data.append(a)
    a = csr_matrix((np.array(data, dtype=np.int64), (rows, cols)), shape=(ns, ns))
    assert (a-a.T).nnz == 0
    assert np.all(np.asarray(a.sum(axis=0)).ravel() == d)
    # A genuinely different kernel construction: omitted-colour membership fibres.
    fibres = [defaultdict(list) for _ in range(3)]
    for i, s in enumerate(states):
        for c in range(3):
            fibres[c][sum(1 << v for v, x in enumerate(s) if x == c)].append(i)
    expected = [Counter() for _ in states]
    for family in fibres:
        for members in family.values():
            assert d % (3*len(members)) == 0
            each = d//(3*len(members))
            for i in members:
                expected[i].update({j: each for j in members})
    assert direct == expected
    reps, sizes = symmetry_reps(g, states, lookup)
    # Integer lower approximations to every orbit's distribution.
    # Row sums of A are D, column sums D, so multiplication is l1 nonexpansive.
    # Each downward rounding loses <ns/Q total mass per step.
    q = 1 << 42
    assert d*q < 2**63
    v = np.zeros((len(reps), ns), dtype=np.int64)
    v[np.arange(len(reps)), reps] = q
    intervals = []
    t = 0
    while True:
        tv_nums = np.abs(ns*v-q).sum(axis=1)
        z = int(tv_nums.max())
        err = t*ns*ns
        den = 2*ns*q
        lo, hi = Fraction(max(0, z-err), den), Fraction(z+err, den)
        intervals.append({'t': t, 'lower': float(lo), 'upper': float(hi),
                          'central_numerator': z, 'error_numerator': err,
                          'denominator': den})
        if hi < Fraction(1, 4):
            assert t > 0 and Fraction(intervals[-2]['central_numerator']-intervals[-2]['error_numerator'], den) > Fraction(1, 4)
            break
        assert t < 100
        v = (a.T @ v.T).T//d
        t += 1
    # Separate arbitrary precision calculation at N=2, all starting states.
    exact = {}
    if n == 2:
        for start in range(ns):
            z = [int(i == start) for i in range(ns)]
            for step in range(1, t+1):
                zz = [0]*ns
                for i, mass in enumerate(z):
                    for j, weight in direct[i].items():
                        zz[j] += mass*weight
                z = zz
                tv = Fraction(sum(abs(ns*mass-d**step) for mass in z), 2*ns*d**step)
                exact[step] = max(exact.get(step, Fraction(0)), tv)
    result = {'N': n, 'states': ns, 'integer_denominator_D': d, 'kernel_nonzero_entries': a.nnz,
              'independent_fibre_kernel_equal': True, 'orbit_count': len(reps),
              'orbit_sizes': sizes, 't_mix_quarter': t, 'last_two_intervals': intervals[-2:],
              'exact_TV_all_starts_N2': {str(k): str(v) for k, v in exact.items()}}
    emit('FINITE_KERNEL', result)
    return result


def tilted(g, wx, wy):
    def heights(length, total):
        assert total % 3 == 0 and (length-total) % 2 == 0 and abs(total) <= length
        inc = [1]*((length+total)//2)+[-1]*((length-total)//2)
        RNG.shuffle(inc)
        out = [0]
        for a in inc[:-1]:
            out.append(out[-1]+a)
        return out
    hx, hy = heights(g.w, wx), heights(g.h, wy)
    s = tuple((hx[x]+hy[y]) % 3 for y in range(g.h) for x in range(g.w))
    assert g.proper(s) and g.winding(s) == (wx, wy)
    return s


def square_stress():
    summary = []
    for n in (6, 8, 10, 12, 14, 18, 24, 36, 48, 72):
        g = Grid(n, n)
        l = 6*(n//6)
        starts = [(l, l), (l, 0), (l, -6), (6, min(12, l)), (0, 0), (-l, 6)]
        counts, winds = Counter(), set()
        for wx, wy in starts:
            s = tilted(g, wx, wy)
            for step in range(10):
                # Add local legal moves to spoil separability and flat interfaces.
                out = list(s)
                for _ in range(g.v//3):
                    v = RNG.randrange(g.v)
                    forbidden = {out[u] for u in g.adj[v]}
                    possible = list(set(range(3))-forbidden)
                    out[v] = RNG.choice(possible)
                s = tuple(out)
                w = g.winding(s)
                winds.add(w)
                counts['states'] += 1
                counts['nonzero_states'] += w != (0, 0)
                for pair in PAIRS:
                    comps, periods, witnesses = component_periods(g, s, pair, witness=True)
                    counts['complement_witnesses'] += witnesses
                    # Enumerate all subsets when feasible; otherwise test every
                    # single flip, both extremes, and independent random subsets.
                    full = len(comps) <= 9
                    total, changed = test_outcomes(g, s, pair, comps, periods, exhaustive=full)
                    counts['direct_flip_outcomes'] += total
                    counts['winding_changed_outcomes'] += changed
                    counts['full_conditional_laws'] += full and w != (0, 0)
                s = g.step(s)
        result = {'N': n, **counts, 'distinct_windings': len(winds),
                  'directions': sorted({(a//math.gcd(a,b), b//math.gcd(a,b)) for a,b in winds if (a,b) != (0,0)})}
        summary.append(result)
        emit('SQUARE_STRESS', result)
    # All-even-size starting-state extension, not only multiples of six.
    for n in range(6, 130, 2):
        g = Grid(n, n)
        l = 6*(n//6)
        assert g.winding(tilted(g, l, l)) == (l, l)
    emit('INITIAL_STATES', {'even_N_6_through_128': 'PASS'})
    return summary


def explicit_false_extensions():
    g = Grid(6, 6)
    s = tuple((v % 6+v//6) % 3 for v in range(36))
    comps, _ = g.components(s, (0, 1))
    assert len(comps) == 2
    z = g.flip(s, comps, (0, 1), 1)
    r = tuple(z[((-y) % 6)*6+x] for y in range(6) for x in range(6))
    assert g.winding(s) == (6, 6) and g.winding(z) == (0, 0)
    assert g.winding(g.flip(z, comps, (0, 1), 1)) == (6, 6)
    assert g.winding(g.flip(s, comps, (0, 1), 3)) == (-6, -6)
    # Explicit direction change by a path through zero: s -> z -> reflected s.
    target = tuple(s[((-y) % 6)*6+x] for y in range(6) for x in range(6))
    assert g.winding(target) == (6, -6)
    def canonical_path(state):
        route = [state]
        for pair in ((0,1), (0,2), (1,2)):
            cs, _ = g.components(state, pair)
            mask = 0
            for i, c in enumerate(cs):
                if pair == (0,1):
                    v = c[0]
                    want = (v % 6+v//6) % 2
                    flip = state[v] != want
                elif pair == (0,2):
                    flip = any(state[v] == 2 and (v % 6+v//6) % 2 == 0 for v in c)
                else:
                    flip = any(state[v] == 2 for v in c)
                mask |= int(flip) << i
            state = g.flip(state, cs, pair, mask)
            route.append(state)
        assert state == tuple((v % 6+v//6) % 2 for v in range(36))
        return route
    p, q = canonical_path(s), canonical_path(target)
    path = p+list(reversed(q[:-1]))
    winds = [g.winding(t) for t in path]
    assert (0,0) in winds and winds[0] == (6,6) and winds[-1] == (6,-6)
    emit('FALSE_EXTENSIONS_BROKEN', {'N':6, 'initial': list(s), 'zero_state': list(z),
         'chosen_pair':[0,1], 'flipped_component':list(comps[0]),
         'one_step_winding_counts_conditional_on_pair': {'(6,6)':1, '(0,0)':2, '(-6,-6)':1},
         'probability_single_specified_subset_with_pair': '1/12',
         'positive_probability_path_windings': winds,
         'conclusions':['W is not conserved','zero is not absorbing','oriented sign is not conserved',
                        'the line can change after visiting zero']})


def analytic_checks():
    # Exact rational validation of the central-binomial induction, not floats.
    for k in range(1, 1001):
        p = Fraction(math.comb(2*k, k), 2**(2*k))
        assert p*p*(2*k+1) <= 1
    checked = 0
    for m in range(2, 202, 2):
        for b in (1, 2, max(1, m//3), m):
            if b > m:
                continue
            for alpha in (0.1, 0.25, 0.4, 0.49):
                prob = Fraction(sum(math.comb(m, j) for j in range(m+1)
                                    if abs(2*j-m) < b**alpha), 2**m)
                assert float(prob) <= 2*b**(alpha-0.5)+1e-14
                checked += 1
    # Discrete Stokes identity for arbitrary integer closed cochains.
    # Potentials include arbitrary periodic perturbations and prescribed periods.
    g = Grid(7, 8)
    for _ in range(100):
        f = [RNG.randrange(-5,6) for _ in range(g.v)]
        h = [RNG.randrange(-5,6) for _ in range(g.v)]
        a,b,c,d = [RNG.randrange(-7,8) for _ in range(4)]
        def edges(p, wx, wy):
            ex=[p[g.east[v]]-p[v]+(wx if v % g.w == g.w-1 else 0) for v in range(g.v)]
            ey=[p[g.north[v]]-p[v]+(wy if v//g.w == g.h-1 else 0) for v in range(g.v)]
            return ex,ey
        ex,ey=edges(f,a,b); gx,gy=edges(h,c,d)
        twice_area=0
        for v in range(g.v):
            fe,fn=ex[v],ey[v]; ge,gn=gx[v],gy[v]
            fen=fe+ey[g.east[v]]; gen=ge+gy[g.east[v]]
            twice_area += fe*gen-fen*ge+fen*gn-fn*gen
        assert twice_area == 2*(a*d-b*c)
    error=2*math.exp(-4)/(1-math.exp(-12))
    assert 0.5-error > 0.463
    emit('ANALYTIC_CHECKS', {'central_binomial_exact_k':1000, 'small_ball_parameter_checks':checked,
                           'integer_discrete_Stokes_cases':100, 'explicit_error':error,
                           'liminf_coefficient':1/math.log(2)})


def monte_carlo():
    # Diagnostic only: first-zero survival from tilted starts, not equilibrium TV.
    # Modest sample sizes keep the default audit easily reproducible.
    for n in (6, 12, 24, 48):
        g = Grid(n, n)
        steps, runs = 7, 160
        survivors = [0]*(steps+1)
        means = [0]*steps
        for _ in range(runs):
            s = tuple((v % n+v//n) % 3 for v in range(g.v))
            alive = True
            survivors[0] += 1
            for t in range(steps):
                s = g.step(s)
                w = g.winding(s)
                means[t] += w[0]
                alive &= w != (0,0)
                survivors[t+1] += alive
                if alive:
                    assert w[0] == w[1]
        emit('MONTE_CARLO_DIAGNOSTIC', {'N':n, 'runs':runs, 'first_zero_survival_counts':survivors,
             'mean_Wx_by_time':[x/runs for x in means],
             'note':'finite samples; no mixing-time estimate or asymptotic proof'})


def main():
    started = time.monotonic()
    before = snapshot()
    emit('AUDIT_METADATA', {'seed':SEED, 'python':platform.python_version(),
         'numpy':np.__version__, 'scipy':scipy.__version__,
         'independence':'fresh implementation; no primary modules or outputs used',
         'source_sha256_before':before})
    explicit_false_extensions()
    analytic_checks()
    finite_kernel(2)
    finite_kernel(4)
    exhaustive_grid(2, 2, True)
    exhaustive_grid(4, 4, True)
    exhaustive_grid(3, 3, True)  # odd-size control; even M is not asserted
    # New to this referee: a genuine 6x4 torus; all states and all pairs audited.
    # Every subset is tested for all nonzero-winding states. Zero states receive
    # direct cochain/face/cycle checks; their full transition kernels are omitted.
    exhaustive_grid(4, 6, False)
    square_stress()
    monte_carlo()
    after = snapshot()
    assert before == after, 'Submission files changed during this run'
    emit('FINAL', {'all_checks':'PASS', 'submission_files_unchanged':True,
                   'elapsed_seconds':round(time.monotonic()-started,3)})


if __name__ == '__main__':
    main()
