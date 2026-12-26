import numpy as np, json
from benchmark import simulate
B=20.0
out={}
for T0 in [4.0]:
    for rho in [0,0.25,0.5,0.75,1.0]:
        row={}
        for mode in ['myopic','forward']:
            eff,y,tg,hit=simulate(rho,mode,T0=T0,n=6000,d=1.0)
            profit=(y-B*hit).mean()
            row[mode]=dict(effort=float(eff.mean()),output=float(y.mean()),hit=float(hit.mean()),profit=float(profit),
                           eff_first=float(eff[:,0].mean()),eff_mid=float(eff[:,9].mean()),eff_last=float(eff[:,-1].mean()),
                           final_target=float(tg[:,-1].mean()))
        out[str(rho)]=row
        print(rho, {m:{k:round(v,2) for k,v in r.items()} for m,r in row.items()})
json.dump(out,open('bench.json','w'),indent=1)
