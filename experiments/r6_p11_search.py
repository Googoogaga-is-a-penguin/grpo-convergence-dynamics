import numpy as np
rng=np.random.default_rng(11)
G=np.linspace(0.005,0.995,241)
B=20000
mu=rng.dirichlet([1,1,1],size=B); D=rng.uniform(-3,3,size=(B,3,2))
def hh(mu,D,y):
    A=D[:,:,0]**2*y + D[:,:,1]**2*(1-y); s=np.sqrt(A)
    return (2/3)*np.sum(mu*D[:,:,0]/s,axis=1),(2/3)*np.sum(mu*D[:,:,1]/s,axis=1)
def hh1(mu,D,y):
    A=D[:,0]**2*y + D[:,1]**2*(1-y); s=np.sqrt(A)
    return (2/3)*np.sum(mu*D[:,0]/s),(2/3)*np.sum(mu*D[:,1]/s)
h1,h2=hh(mu,D,0.75)
yd=np.full(B,0.5)
hb=0.75*h1+0.25*h2
Psi=yd*hb+0.75**2*h1+0.25**2*(-h2)
Lam=1.75*0.75*h1+1.25*0.25*h2
ph=-0.75*0.25*(0.75*h1-0.25*h2)
cand=np.where((np.abs(ph)<0.05)&(Lam>0.05))[0]
print("candidates with |phi(3/4)|<0.05 and Lambda>0.05 :",len(cand))
def phif(mu,D,y):
    a,b=hh1(mu,D,y); return -y*(1-y)*(y*a-(1-y)*b)
def PsiA(mu,D,y,dl):
    a,b=hh1(mu,D,y)
    hb=y*a+(1-y)*b; yd=y*dl[0]+(1-y)*dl[1]
    return yd*hb + y*y*dl[0]*a + (1-y)**2*dl[1]*b
found=0
for i in cand[:2500]:
    mu_i,D_i=mu[i],D[i]
    dl=(1.0,-1.0)
    P=[PsiA(mu_i,D_i,y,dl) for y in G]
    if min(P) < -1e-10: continue
    # locate equilibrium near 3/4
    ys=G; vs=np.array([phif(mu_i,D_i,y) for y in ys])
    lo=None
    for k in range(len(ys)-1):
        if vs[k]*vs[k+1]<0 and abs(ys[k]-0.75)<0.06: lo=(ys[k],ys[k+1])
    if lo is None: continue
    a,b=lo
    for _ in range(80):
        m=(a+b)/2
        if phif(mu_i,D_i,a)*phif(mu_i,D_i,m)<=0: b=m
        else: a=m
    yst=(a+b)/2
    d=(phif(mu_i,D_i,yst+1e-6)-phif(mu_i,D_i,yst-1e-6))/2e-6
    A=Lam  # recompute at yst
    h1s,h2s=hh1(mu_i,D_i,yst); Ls=(1+yst)*yst*h1s+(1-yst)*(2-yst)*h2s
    if d<0 and Ls>0:
        found+=1
        if found<=3:
            print("  CANDIDATE #%d: y*=%.4f  phi'=%.4f  Lambda=%.4f  min Psi0=%.2e"%(i,yst,d,Ls,min(P)))
print("total candidates with min Psi0>=0, stable equilibrium near 3/4, Lambda>0 :",found)
