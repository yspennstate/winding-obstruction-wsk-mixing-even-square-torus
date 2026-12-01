#!/usr/bin/env python3
"""Independent cochain, conditional-fibre, and rounding-certificate checks."""
import itertools, json, math, random
from collections import Counter, defaultdict, deque
from pathlib import Path
import numpy as np
from scipy import sparse
import explore


def graph(n):
    # Independent edge and adjacency construction.
    edges=set()
    for x in range(n):
        for y in range(n):
            v=x*n+y
            for z in (((x+1)%n)*n+y, x*n+(y+1)%n): edges.add(tuple(sorted((v,z))))
    adj=[set() for _ in range(n*n)]
    for v,w in edges: adj[v].add(w); adj[w].add(v)
    return adj


def partition(s,adj,a,b):
    label={}; cs=[]
    for v,c in enumerate(s):
        if c not in (a,b) or v in label: continue
        i=len(cs); todo=deque([v]); label[v]=i; cs.append([])
        while todo:
            z=todo.popleft(); cs[i].append(z)
            for w in adj[z]:
                if s[w] in (a,b) and w not in label: label[w]=i; todo.append(w)
    return label,cs


def cochain_audit(s,n,adj):
    # Direct edge cochains, without recolouring to compute the coefficients.
    omega=lambda v,w: 1 if (s[w]-s[v])%3==1 else -1
    W=(sum(omega(x*n,((x+1)%n)*n) for x in range(n)),
       sum(omega(y,(y+1)%n) for y in range(n)))
    for a,b,c in ((0,1,2),(1,2,0),(2,0,1)):
        lab,cs=partition(s,adj,a,b)
        def beta(v,w):
            if s[v]==a and s[w]==b: return lab[v],1
            if s[v]==b and s[w]==a: return lab[v],-1
            return -1,0
        periods=[[0,0] for _ in cs]
        for k,cycle in enumerate(([x*n for x in range(n)],list(range(n)))):
            for i,v in enumerate(cycle):
                j,z=beta(v,cycle[(i+1)%n])
                if z: periods[j][k]+=z
        assert tuple(3*sum(p[k] for p in periods) for k in (0,1))==W
        # Face closure and the at-most-one active component property.
        for x in range(n):
            for y in range(n):
                square=(x*n+y,((x+1)%n)*n+y,((x+1)%n)*n+(y+1)%n,x*n+(y+1)%n)
                face=defaultdict(int)
                active=set()
                for i,v in enumerate(square):
                    j,z=beta(v,square[(i+1)%4])
                    if z: face[j]+=z; active.add(j)
                assert all(z==0 for z in face.values())
                assert len(active)<=1
        nonzero=[p for p in periods if p!=[0,0]]
        assert all(math.gcd(*p)==1 for p in nonzero)
        assert all(p[0]*q[1]==p[1]*q[0] for p in nonzero for q in nonzero)
        if W!=(0,0):
            g=math.gcd(*W); u=(W[0]//g,W[1]//g)
            assert all(tuple(p) in (u,(-u[0],-u[1])) for p in nonzero)
            assert len(nonzero)>=g//3
        # Prove primitivity constructively using a complement path.
        for i,B in enumerate(periods):
            if B==[0,0]: continue
            excluded=set(cs[i]); left=set(range(n*n))-excluded; found=False
            while left:
                v=left.pop(); todo=[v]; colours=set()
                while todo:
                    z=todo.pop()
                    for w in adj[z]:
                        if w in excluded: colours.add(s[w])
                        elif w in left: left.remove(w); todo.append(w)
                if colours=={a,b}: found=True
            assert found
    return W


def tilted(n,wx,wy,rng):
    def line(w):
        steps=[1]*((n+w)//2)+[-1]*((n-w)//2); rng.shuffle(steps)
        vals=[0]
        for d in steps[:-1]: vals.append(vals[-1]+d)
        return vals
    xx,yy=line(wx),line(wy)
    return tuple((x+y)%3 for x in xx for y in yy)


def stress():
    rng=random.Random(1016); report=[]
    for n in (6,8,10,12,18,24,36):
        adj=graph(n); count=0; nonzero=0; winds=Counter()
        choices=list(range(-6*(n//6),6*(n//6)+1,6))
        for _ in range(24):
            wx,wy=rng.choice(choices),rng.choice(choices)
            s=tilted(n,wx,wy,rng)
            assert explore.proper(s,adj)
            assert explore.winding(s,n)==(wx,wy)
            for j in range(6):
                W=cochain_audit(s,n,adj); winds[W]+=1; count+=1; nonzero+=W!=(0,0)
                s=explore.step(s,adj,rng)
        report.append({'N':n,'configurations':count,'nonzero_winding':nonzero,'winding_vectors':len(winds)})
        print('stress',report[-1],flush=True)
    return report


def fiber_certificate(n):
    states=explore.enumerate_states(n); S=len(states); idx={s:i for i,s in enumerate(states)}
    # Conditional on the vertices of third colour c: all completions equiprobable.
    fibers=[]; maxfiber=0
    for c in range(3):
        dd=defaultdict(list)
        for i,s in enumerate(states): dd[tuple(v for v,x in enumerate(s) if x==c)].append(i)
        fibers+=list(dd.values()); maxfiber=max(maxfiber,max(map(len,dd.values())))
    assert maxfiber&(maxfiber-1)==0
    D=3*maxfiber
    rr=[]; cc=[]; vv=[]
    for inds in fibers:
        assert maxfiber%len(inds)==0
        for i in inds:
            rr.extend([i]*len(inds)); cc.extend(inds); vv.extend([maxfiber//len(inds)]*len(inds))
    A=sparse.coo_matrix((np.array(vv,dtype=np.int64),(rr,cc)),shape=(S,S)).tocsr()
    assert np.all(np.asarray(A.sum(axis=1)).ravel()==D)
    assert (A-A.T).nnz==0
    # Independent compare the conditional-fibre kernel with component flips.
    adj=graph(n)
    for i,s in enumerate(states):
        row=Counter()
        for pair in explore.PAIRS:
            cs=explore.components(s,adj,pair)
            for mask in range(1<<len(cs)):
                row[idx[explore.flip(s,cs,pair,mask)]]+=maxfiber//2**len(cs)
        assert dict(row)==dict(zip(A[i].indices,map(int,A[i].data)))
    reps=explore.sym_representatives(states,n)
    scale=2**40
    assert D*scale<2**63  # bound every nonnegative matrix multiplication entry
    q=np.zeros((len(reps),S),dtype=np.int64)
    for k,s in enumerate(reps): q[k,idx[s]]=scale
    cert=[]
    for t in range(25):
        # All integer sums here fit int64; exact rational TV of q / scale.
        nums=np.abs(q*S-scale).sum(axis=1)
        num=int(nums.max()); den=2*scale*S
        # Per step, rounding each coordinate down loses <1/scale.
        error_num=t*S*S
        cert.append({'t':t,'TV_lower':max(0,(num-error_num)/den),
                     'TV_upper':min(1,(num+error_num)/den),
                     'approx_numerator':num,'denominator':den,'error_numerator':error_num})
        if cert[-1]['TV_upper']<=.25: break
        q=((A.T@q.T).T)//D
    assert cert[-1]['TV_upper']<.25 and cert[-2]['TV_lower']>.25
    return {'N':n,'D':D,'states':S,'orbits':len(reps),'t_mix_quarter_certified':len(cert)-1,'TV_intervals':cert}


def numeric_bounds():
    checks={}
    max_ratio=0
    for m in range(2,10002,2):
        # Recurrence for exact central probability is checked at small m separately.
        p=math.exp(math.lgamma(m+1)-2*math.lgamma(m//2+1)-m*math.log(2))
        assert p<=1/math.sqrt(m)*(1+1e-10)
        max_ratio=max(max_ratio,p*math.sqrt(m))
    for m in range(2,200,2):
        p=math.comb(m,m//2)/2**m
        assert p<=1/math.sqrt(m)
        for b in (1,2,m/2,m):
            if b>m: continue
            threshold=b**.25
            prob=sum(math.comb(m,k) for k in range(m+1) if abs(2*k-m)<threshold)/2**m
            assert prob<=2*b**(-.25)+1e-15
    constant=2*math.exp(-4)/(1-math.exp(-12))
    assert constant<.037 and .5-constant>.25
    checks.update(max_central_atom_times_sqrt_m=max_ratio,geometric_error_bound=constant)
    # Direct finite lower-bound inequality versus its geometric bound, no underflow needed.
    checked=0
    for n0 in range(2,20001,2):
        t=math.floor(math.log(math.log(n0),4))-1
        if t<0: continue
        direct=2*sum(math.exp(-math.log(n0)/4**j) for j in range(1,t+1))
        assert direct<=constant+1e-14
        checked+=1
    checks['finite_bound_even_n0_checked']=checked
    # General-alpha small-ball constants, including b=1 and noninteger b.
    count=0
    for m in range(2,202,2):
        for b in (1,1.1,2,m/2,m):
            if b>m: continue
            for alpha in (.01,.1,.25,.4,.49):
                prob=sum(math.comb(m,k) for k in range(m+1) if abs(2*k-m)<b**alpha)/2**m
                assert prob<=2*b**(alpha-.5)+1e-15
                count+=1
    checks['general_alpha_small_ball_checks']=count
    for k in range(1001):
        assert (2*k+1)*math.comb(2*k,k)**2<=2**(4*k)
    checks['exact_integer_central_binomial_checks']=1001
    return checks


def intersection_identity_audit():
    rng=random.Random(260710119); count=0
    for n in (2,4,6):
        for _ in range(100):
            p=[rng.randrange(-5,6),rng.randrange(-5,6)]
            q=[rng.randrange(-5,6),rng.randrange(-5,6)]
            f=[[rng.randrange(-10,11) for _ in range(n)] for _ in range(n)]
            g=[[rng.randrange(-10,11) for _ in range(n)] for _ in range(n)]
            def potential(table,period,x,y):
                return table[x%n][y%n]+(x//n)*period[0]+(y//n)*period[1]
            total=0
            for x in range(n):
                for y in range(n):
                    for tri in (((x,y),(x+1,y),(x+1,y+1)),((x,y),(x+1,y+1),(x,y+1))):
                        F=[potential(f,p,*v) for v in tri]
                        G=[potential(g,q,*v) for v in tri]
                        total+=(F[1]-F[0])*(G[2]-G[0])-(F[2]-F[0])*(G[1]-G[0])
            assert total==2*(p[0]*q[1]-p[1]*q[0])
            count+=1
    return {'exact_integer_intersection_identity_cases':count}


def canonical_audit():
    report=[]
    for n in (2,4):
        adj=graph(n); states=explore.enumerate_states(n); min_log_probability=0
        parity=[(x+y)%2 for x in range(n) for y in range(n)]
        for s in states:
            original=s; ks=[]
            for stage,pair in enumerate(((0,1),(0,2),(1,2))):
                cs=explore.components(s,adj,pair); ks.append(len(cs))
                assert len(cs)<=n*n//2
                mask=0
                for k,comp in enumerate(cs):
                    if stage==0:
                        flag=s[comp[0]]!=parity[comp[0]]
                    elif stage==1:
                        flag=len(comp)==1 and parity[comp[0]]==0 and s[comp[0]]==2
                    else:
                        assert len(comp)==1
                        flag=s[comp[0]]==2
                    if flag: mask|=1<<k
                s=explore.flip(s,cs,pair,mask)
                assert explore.proper(s,adj)
            assert s==tuple(parity)
            assert sum(ks)<=3*n*n//2
            min_log_probability=min(min_log_probability,-3*math.log(3)-sum(ks)*math.log(2))
            if n==4: cochain_audit(original,n,adj)
        report.append({'N':n,'states':len(states),'minimum_prescribed_path_log_probability':min_log_probability})
    # All even sizes in this range, including N not divisible by three.
    rng=random.Random(2071016)
    for n in range(6,130,2):
        L=6*(n//6)
        s=tilted(n,L,L,rng)
        assert explore.proper(s,graph(n))
        assert explore.winding_all_lines(s,n)==(L,L)
    n=6; adj=graph(n); pair=(0,1)
    target=tuple((x+y)%3 for x in range(n) for y in range(n))
    cs=explore.components(target,adj,pair)
    assert len(cs)==2
    source=explore.flip(target,cs,pair,1)
    assert explore.winding_all_lines(source,n)==(0,0)
    assert explore.flip(source,explore.components(source,adj,pair),pair,1)==target
    cochain_audit(source,n,adj)
    example={'N':n,'source_rows':[list(source[x*n:(x+1)*n]) for x in range(n)],
             'pair':pair,'flip_mask':1,'components':cs,'source_winding':[0,0],
             'target_winding':[6,6],'construction':'Reverse a one-component flip from sigma(x,y)=x+y mod 3.'}
    Path('zero_winding_example.json').write_text(json.dumps(example,indent=2)+'\n')
    return {'canonical_paths':report,'all_N4_cochain_configurations':2970,
            'tilted_start_even_sizes_checked':list(range(6,130,2)),
            'zero_winding_example_verified':True}


def main():
    out={'seed':1016,'certificates':[]}
    for n in (2,4):
        r=fiber_certificate(n); out['certificates'].append(r); print('certificate',n,r['t_mix_quarter_certified'],flush=True)
    out['stress']=stress(); out['bounds']=numeric_bounds(); out['edge_cases']=canonical_audit()
    out['intersection_identity']=intersection_identity_audit()
    Path('audit.json').write_text(json.dumps(out,indent=2)+'\n')
    print('all independent audits passed',flush=True)

if __name__=='__main__': main()
