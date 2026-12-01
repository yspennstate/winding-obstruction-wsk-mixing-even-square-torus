#!/usr/bin/env python3
"""Reproducible WSK enumeration and winding-law audits. No inferred asymptotic data."""
import argparse, itertools, json, math, random, time
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
import numpy as np
from scipy import sparse

PAIRS = ((0,1),(0,2),(1,2))

def torus(n):
    return [sorted({((x+dx)%n)*n+(y+dy)%n for dx,dy in ((1,0),(-1,0),(0,1),(0,-1))})
            for x in range(n) for y in range(n)]

def proper(s, adj):
    return all(s[v]!=s[w] for v in range(len(s)) for w in adj[v])

def components(s, adj, pair):
    left = {v for v,c in enumerate(s) if c in pair}
    out=[]
    while left:
        seed=min(left); left.remove(seed); todo=[seed]; comp=[seed]
        while todo:
            v=todo.pop()
            for w in adj[v]:
                if w in left:
                    left.remove(w); todo.append(w); comp.append(w)
        out.append(tuple(comp))
    return out

def flip(s, comps, pair, mask):
    z=list(s); a,b=pair
    for i,comp in enumerate(comps):
        if mask>>i&1:
            for v in comp: z[v]=a+b-z[v]
    return tuple(z)

def step(s, adj, rng):
    pair=rng.choice(PAIRS); cs=components(s,adj,pair)
    return flip(s,cs,pair,rng.getrandbits(len(cs)))

def inc(a,b):
    assert a!=b
    return 1 if (b-a)%3==1 else -1

def winding(s,n):
    wx=sum(inc(s[x*n],s[((x+1)%n)*n]) for x in range(n))
    wy=sum(inc(s[y],s[(y+1)%n]) for y in range(n))
    return wx,wy

def winding_all_lines(s,n):
    xs=[sum(inc(s[x*n+y],s[((x+1)%n)*n+y]) for x in range(n)) for y in range(n)]
    ys=[sum(inc(s[x*n+y],s[x*n+(y+1)%n]) for y in range(n)) for x in range(n)]
    assert len(set(xs))==len(set(ys))==1
    assert xs[0]%6==ys[0]%6==0
    return xs[0],ys[0]

def enumerate_states(n):
    rows=[r for r in itertools.product(range(3),repeat=n) if all(r[i]!=r[(i+1)%n] for i in range(n))]
    compatible={r:[z for z in rows if all(a!=b for a,b in zip(r,z))] for r in rows}
    out=[]
    def visit(stack):
        if len(stack)==n:
            if all(a!=b for a,b in zip(stack[-1],stack[0])):
                out.append(tuple(c for r in stack for c in r))
            return
        for r in compatible[stack[-1]]: visit(stack+[r])
    for r in rows: visit([r])
    return out

def coefficients(s,n,adj,pair):
    cs=components(s,adj,pair); w=winding(s,n)
    vals=[]
    for k in range(len(cs)):
        z=flip(s,cs,pair,1<<k); wz=winding(z,n)
        assert all((w[i]-wz[i])%2==0 for i in (0,1))
        vals.append(tuple((w[i]-wz[i])//2 for i in (0,1)))
    assert tuple(sum(v[i] for v in vals) for i in (0,1))==w
    g=math.gcd(*w)
    if g:
        u=(w[0]//g,w[1]//g)
        assert all(v in ((0,0),(3*u[0],3*u[1]),(-3*u[0],-3*u[1])) for v in vals), (n,w,vals)
        active=sum(v!=(0,0) for v in vals)
        assert active>=g//3 and active%2==0
    return cs,vals

def sym_representatives(states,n):
    remaining=set(states); reps=[]
    perms=list(itertools.permutations(range(3)))
    while remaining:
        s=min(remaining); reps.append(s)
        for swap in (False,True):
            for sx,sy in itertools.product((-1,1),repeat=2):
                for tx,ty in itertools.product(range(n),repeat=2):
                    z=tuple(s[((sx*(y if swap else x)+tx)%n)*n+(sy*(x if swap else y)+ty)%n] for x in range(n) for y in range(n))
                    for p in perms: remaining.discard(tuple(p[c] for c in z))
    return reps

def exact_kernel(n):
    states=enumerate_states(n); index={s:i for i,s in enumerate(states)}; adj=torus(n)
    rr=[]; cc=[]; dd=[]; maxk=0
    for i,s in enumerate(states):
        for pair in PAIRS:
            cs=components(s,adj,pair); maxk=max(maxk,len(cs))
            p=1/(3*2**len(cs))
            for mask in range(1<<len(cs)):
                z=flip(s,cs,pair,mask); rr.append(i); cc.append(index[z]); dd.append(p)
    P=sparse.coo_matrix((dd,(rr,cc)),shape=(len(states),len(states))).tocsr()
    assert np.max(abs(np.asarray(P.sum(axis=1)).ravel()-1))<1e-12
    D=P-P.T
    assert not D.nnz or np.max(abs(D.data))<1e-12
    reps=sym_representatives(states,n)
    v=np.zeros((len(reps),len(states)))
    for i,s in enumerate(reps): v[i,index[s]]=1
    ds=[]
    for t in range(20):
        distances=np.abs(v-1/len(states)).sum(axis=1)/2
        ds.append(float(distances.max()))
        if ds[-1]<=.25: break
        v=(P.T@v.T).T
    eig=sparse.linalg.eigsh(P,k=3,which='LA',return_eigenvectors=False)
    result={'N':n,'states':len(states),'symmetry_orbits':len(reps),'nonzero_entries':P.nnz,
            'max_components':maxk,'worst_TV':ds,'t_mix_quarter':len(ds)-1,
            'largest_eigenvalues':list(map(float,sorted(eig,reverse=True)))}
    if n==2:
        # Independent brute-force state list, exact fractions, no sparse machinery.
        brute=[s for s in itertools.product(range(3),repeat=4) if proper(s,adj)]
        assert set(brute)==set(states)
        Q=[]
        for s in brute:
            row=defaultdict(Fraction)
            for pair in PAIRS:
                cs=components(s,adj,pair)
                for mask in range(1<<len(cs)): row[flip(s,cs,pair,mask)]+=Fraction(1,3*2**len(cs))
            Q.append([row[z] for z in brute])
        V=[[Fraction(i==j) for j in range(len(brute))] for i in range(len(brute))]
        distances=[]
        for t in range(len(ds)):
            distances.append(max(sum(abs(x-Fraction(1,len(brute))) for x in row)/2 for row in V))
            V=[[sum(V[i][k]*Q[k][j] for k in range(len(brute))) for j in range(len(brute))] for i in range(len(brute))]
        result['exact_worst_TV']=[str(x) for x in distances]
        assert all(abs(float(x)-y)<1e-12 for x,y in zip(distances,ds))
    return result,states,P

def audit(samples=100):
    rng=random.Random(207); report={'seed':207,'samples_per_size':samples,'sizes':[]}
    for n in (2,4,6,8,12,18,24):
        adj=torus(n)
        initial=[tuple((x+y)%2 for x in range(n) for y in range(n))]
        if n%3==0:
            initial += [tuple((x+y)%3 for x in range(n) for y in range(n)),tuple((x-y)%3 for x in range(n) for y in range(n))]
        tested=0; nonzero=0
        for s in initial:
            for t in range(samples):
                assert proper(s,adj)
                w=winding_all_lines(s,n); nonzero+=w!=(0,0)
                for pair in PAIRS:
                    cs,vals=coefficients(s,n,adj,pair)
                    mask=rng.getrandbits(len(cs)); z=flip(s,cs,pair,mask)
                    pred=tuple(sum((-1 if mask>>k&1 else 1)*v[i] for k,v in enumerate(vals)) for i in (0,1))
                    assert pred==winding(z,n)
                tested+=1; s=step(s,adj,rng)
        report['sizes'].append({'N':n,'configurations':tested,'nonzero_winding':nonzero})
    return report

def run():
    ap=argparse.ArgumentParser(); ap.add_argument('--full',action='store_true'); args=ap.parse_args()
    out={'exact':[]}
    for n in (2,4):
        start=time.monotonic(); result,states,P=exact_kernel(n); result['seconds']=time.monotonic()-start
        out['exact'].append(result); print(json.dumps(result),flush=True)
        if n==4:
            for s in states:
                for pair in PAIRS: coefficients(s,n,torus(n),pair)
            out['all_N4_winding_audit']=len(states)*3
    out['winding_audit']=audit(100 if args.full else 20)
    Path('computation.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out['winding_audit']),flush=True)

if __name__=='__main__': run()
