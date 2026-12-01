#!/usr/bin/env python3
"""Exhaustive tests with nonzero winding; independent union-find implementation."""
import itertools, json, math
from collections import Counter, defaultdict
from pathlib import Path


def audit_rectangle(L,H):
    size=L*H
    edges=sorted({tuple(sorted((x*H+y,((x+dx)%L)*H+(y+dy)%H)))
                  for x in range(L) for y in range(H) for dx,dy in ((1,0),(0,1))})
    states=[s for s in itertools.product(range(3),repeat=size) if all(s[u]!=s[v] for u,v in edges)]
    def d(a,b): return 1 if (b-a)%3==1 else -1
    def winding(s):
        return (sum(d(s[x*H],s[((x+1)%L)*H]) for x in range(L)),
                sum(d(s[y],s[(y+1)%H]) for y in range(H)))
    counts=Counter(); transitions=0; distribution_tests=0
    for s in states:
        W=winding(s); counts[W]+=1
        for a,b in ((0,1),(1,2),(2,0)):
            parent=list(range(size))
            def root(v):
                while v!=parent[v]:
                    parent[v]=parent[parent[v]]; v=parent[v]
                return v
            for u,v in edges:
                if s[u] in (a,b) and s[v] in (a,b): parent[root(u)]=root(v)
            dd=defaultdict(list)
            for u in range(size):
                if s[u] in (a,b): dd[root(u)].append(u)
            cs=list(dd.values()); loc={v:k for k,c in enumerate(cs) for v in c}
            B=[[0,0] for _ in cs]
            for k,cyc in enumerate(([x*H for x in range(L)],list(range(H)))):
                for j,u in enumerate(cyc):
                    v=cyc[(j+1)%len(cyc)]
                    if s[u]==a and s[v]==b: B[loc[u]][k]+=1
                    elif s[u]==b and s[v]==a: B[loc[u]][k]-=1
            assert tuple(3*sum(z[k] for z in B) for k in (0,1))==W
            assert all(z==[0,0] or math.gcd(*z)==1 for z in B)
            assert all(p[0]*q[1]==p[1]*q[0] for p in B for q in B)
            observed=Counter()
            for mask in range(1<<len(cs)):
                z=list(s)
                for k,c in enumerate(cs):
                    if mask>>k&1:
                        for v in c: z[v]=a+b-z[v]
                Wz=winding(z)
                expected=tuple(3*sum((-1 if mask>>j&1 else 1)*p[k] for j,p in enumerate(B)) for k in (0,1))
                assert Wz==expected
                observed[Wz]+=1; transitions+=1
            # Exact integer check: the winding observable is killed by one update,
            # including from zero winding and on the odd diagnostic torus.
            assert all(sum(Wz[k]*multiplicity for Wz,multiplicity in observed.items())==0 for k in (0,1))
            if W!=(0,0):
                g=math.gcd(*W); u=(W[0]//g,W[1]//g); M=sum(z!=[0,0] for z in B)
                predicted=Counter({(3*(2*k-M)*u[0],3*(2*k-M)*u[1]): math.comb(M,k)*2**(len(cs)-M) for k in range(M+1)})
                assert observed==predicted
                distribution_tests+=1
    return {'L':L,'H':H,'states':len(states),'winding_histogram':{str(k):v for k,v in sorted(counts.items())},
            'flip_outcomes_checked':transitions,'nonzero_conditional_laws_checked':distribution_tests,
            'conditional_zero_mean_checks':3*len(states)}

if __name__=='__main__':
    out=[audit_rectangle(6,2),audit_rectangle(3,3)]
    Path('strip_audit.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))
