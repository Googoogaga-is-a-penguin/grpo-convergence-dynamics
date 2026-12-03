import numpy as np, itertools, math
rng=np.random.default_rng(7)
S=A=2; H=2
P=np.array([[[0.8,0.2],[0.3,0.7]],[[0.5,0.5],[0.1,0.9]]])  # P[s,a,s']
f=np.array([[1.0,-0.5],[0.2,0.7]])  # terminal f[s1,a1]
theta=rng.normal(size=(S,A))
def softmax(z):
    z=z-z.max(); e=np.exp(z); return e/e.sum()
def policy(th): return np.array([softmax(th[s]) for s in range(S)])
def traj_dist(th):
    pi=policy(th); dist={}
    for s0 in range(S):
        if s0!=0: continue
        for a0 in range(A):
            for s1 in range(S):
                for a1 in range(A):
                    pr=pi[s0,a0]*P[s0,a0,s1]*pi[s1,a1]
                    dist[(s0,a0,s1,a1)]=pr
    return dist,pi
def J_grad(th):
    dist,pi=traj_dist(th); J=0; g=np.zeros_like(th)
    for (s0,a0,s1,a1),pr in dist.items():
        J+=pr*f[s1,a1]
        # score
        sc=np.zeros_like(th); sc[s0,a0]+=1; sc[s0,:]-=pi[s0]; sc[s1,a1]+=1; sc[s1,:]-=pi[s1]
        g+=pr*f[s1,a1]*sc
    return J,g,dist,pi
J,g,dist,pi=J_grad(theta)
print('J',J); print('g',g)
for G in [2,3]:
    Eg=np.zeros_like(theta)
    keys=list(dist.keys())
    for tup in itertools.product(keys,repeat=G):
        pr=np.prod([dist[k] for k in tup])
        if pr==0: continue
        R=np.array([f[k[2],k[3]] for k in tup]); m=R.mean(); Aadv=R-m
        for i,k in enumerate(tup):
            s0,a0,s1,a1=k
            sc=np.zeros_like(theta); sc[s0,a0]+=1; sc[s0,:]-=pi[s0]; sc[s1,a1]+=1; sc[s1,:]-=pi[s1]
            Eg += pr*(1/G)*Aadv[i]*sc
    print('G',G,'Eg',Eg,'(1-1/G)g',(1-1/G)*g,'maxerr',np.max(np.abs(Eg-(1-1/G)*g)))
