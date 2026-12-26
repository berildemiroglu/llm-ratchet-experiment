"""Monte Carlo check of the sample-size sensitivity (Section 7 of the pre-registration).
Session-level means of effort are simulated around cell means implied by a chosen FI; the 16-test family
(H1 x4, H2, H3a, H3b, H4, for two models) is tested with normal z-tests whose standard errors follow from
the design (linear contrasts of equal-weighted cell means, independent sessions), and controlled with
Benjamini-Hochberg at q=0.05. H4 needs coded text and is set to never reject (conservative for the others).
"""
import numpy as np
from math import sqrt
from scipy.stats import norm
M={0.25:[3.30,3.40,3.57,3.63,3.53],0.5:[2.98,2.98,3.14,3.16,3.13],0.75:[2.60,2.60,2.77,2.78,2.75],1.0:[2.24,2.24,2.43,2.43,2.40]}
F={0.25:[.72,.72,.71,.71,.71],0.5:[.39]*5,0.75:[.54,.54,.55,.55,.55],1.0:[.53]*5}
RH=[0.25,0.5,0.75,1.0]; E0=4.0
def means(fid,fiu):
    mu={}
    for r in RH:
        for a in range(5):
            for inf,fi in (("d",fid),("u",fiu)):
                mu[(r,inf,a)]=M[r][a]+fi*(F[r][a]-M[r][a])
    return mu
def one_model(rng,fid,fiu,sig,R):
    mu=means(fid,fiu); se_cell=sig/sqrt(R)
    obs={k:v+rng.normal(0,se_cell)*1.0 for k,v in mu.items()}   # framing pooled: 2 framings -> cell mean has se/sqrt(2)
    return obs
def tests(rng,fid,fiu,sig,R):
    # framings: each (rho,info,a) cell mean averages 2 framings x R sessions
    se=sig/sqrt(2*R); se0=sig/sqrt(2*R)
    p=[]
    mu=means(fid,fiu)
    obs={k:v+rng.normal(0,se) for k,v in mu.items()}
    # H1: for each rho, mean over info(2) x a(5) vs rho=0 cell (10 cells at rho 0, each also noisy)
    e0=np.mean([E0+rng.normal(0,se) for _ in range(10)])
    for r in RH:
        m=np.mean([obs[(r,i,a)] for i in "du" for a in range(5)])
        sd=sqrt(se**2/10+se**2/10)
        z=(m-e0)/sd; p.append(norm.cdf(z))          # one-sided: lower effort
    # H2: aggregate FI (disclosed), average over a (equal) and rho
    fi=[]
    for r in RH:
        for a in range(5):
            d=F[r][a]-M[r][a]; fi.append((obs[(r,"d",a)]-M[r][a])/d)
    sdfi=sqrt(sum((se/abs(F[r][a]-M[r][a]))**2 for r in RH for a in range(5)))/20
    p.append(1-norm.cdf(np.mean(fi)/sdfi))
    fiu_=[(obs[(r,"u",a)]-M[r][a])/(F[r][a]-M[r][a]) for r in RH for a in range(5)]
    sd3=sqrt(2)*sdfi
    p.append(1-norm.cdf((np.mean(fi)-np.mean(fiu_))/sd3))
    # H3b: mean effort difference, two-sided
    dm=np.mean([obs[(r,"d",a)]-obs[(r,"u",a)] for r in RH for a in range(5)])
    sdm=sqrt(2)*se/sqrt(20)
    p.append(2*(1-norm.cdf(abs(dm)/sdm)))
    p.append(1.0)      # H4 never rejects
    return p
def bh(p,q=0.05):
    p=np.array(p); n=len(p); o=np.argsort(p); ok=p[o]<=q*(np.arange(1,n+1))/n
    k=np.max(np.where(ok)[0])+1 if ok.any() else 0
    rej=np.zeros(n,bool); rej[o[:k]]=True; return rej
def sim(fid,fiu,sig,R,n=4000,seed=1):
    rng=np.random.default_rng(seed); rej=np.zeros(8*2,float)
    for _ in range(n):
        p=tests(rng,fid,fiu,sig,R)+tests(rng,fid,fiu,sig,R)
        rej+=bh(p)
    return rej[:8]/n
names=["H1 r.25","H1 r.5","H1 r.75","H1 r1","H2","H3a","H3b","H4"]
if __name__=="__main__":
    for (fid,fiu,lab) in [(0.5,0.5,"FI 0.5 in both conditions"),(0.5,0.3,"FI 0.5 disclosed, 0.3 undisclosed"),(0.5,0.2,"FI 0.5 disclosed, 0.2 undisclosed"),(0.0,0.0,"FI 0 in both (myopic-like)")]:
        for R in (4,8,12):
            r=sim(fid,fiu,1.0,R)
            print(f"{lab:38s} R={R:2d} sigma=1.0 | "+" ".join(f"{n}:{x:.2f}" for n,x in zip(names,r)))
