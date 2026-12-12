import numpy as np, pandas as pd, json
import analysis as A, metrics, experiments as ex
df=pd.read_csv("experiments/results/coarse.csv")
out={}
# 1) classes por horizonte
tab=df.groupby(["T","classe"]).size().unstack(fill_value=0)
print(tab)
# 2) mudança de classe entre horizontes (por simulação)
p=df.pivot_table(index=["F","k","rep"],columns="T",values="classe",aggfunc="first")
for a,b in [(5000,20000),(10000,20000),(5000,10000)]:
    ch=(p[a]!=p[b]); print(f"mudou {a}->{b}: {ch.sum()}/{len(p)} = {ch.mean():.3f}")
# só simulações que não são extinto/uniforme no horizonte final
act=p[(p[20000]!="extinto")&(p[20000]!="uniforme")]
for a,b in [(5000,20000),(10000,20000)]:
    ch=(act[a]!=act[b]); print(f"estruturadas: mudou {a}->{b}: {ch.sum()}/{len(act)} = {ch.mean():.3f}")
print(pd.crosstab(act[5000],act[20000]))
# 3) concordância entre réplicas, por classe modal
cs=pd.read_csv("experiments/results/coarse_cells.csv")
print(cs.groupby("classe").agg(n=("concord","size"),concord=("concord","mean"),completa=("concord",lambda s:(s==1).mean())))
print("concordância global: %.3f; células 5/5: %d/%d"%(cs.concord.mean(),(cs.concord==1).sum(),len(cs)))
# 4) comprimento de onda por classe (T=20000)
d=df[df["T"]==20000]
for c in ["pontos","listras/labirinto","buracos","misto","dinâmico","esparso"]:
    x=d[d.classe==c].lam.dropna()
    if len(x): print(c,len(x),"λ mediana %.2f  IQR [%.2f, %.2f]  min %.2f max %.2f"%(x.median(),x.quantile(.25),x.quantile(.75),x.min(),x.max()))
x=d[d.classe.isin(["pontos","listras/labirinto","buracos"])].lam.dropna()
print("λ estruturados: n=%d mediana %.2f  P5 %.2f P95 %.2f"%(len(x),x.median(),x.quantile(.05),x.quantile(.95)))
# 5) correlação λ x F, k nas estruturadas estacionárias
s=d[d.classe.isin(["pontos","listras/labirinto","buracos"])]
from scipy import stats
print("spearman λ~k",stats.spearmanr(s.k,s.lam)); print("spearman λ~F",stats.spearmanr(s.F,s.lam))
# 6) sensibilidade dos limiares
fields=np.load("experiments/results/coarse_fields.npz")
keys=[k[:-2] for k in fields.files if k.endswith("|v")]
base=dict(act_lim=None,many_n=None,many_f=None)
variants={"base":base,"ACT=0.01":dict(act_lim=0.01),"ACT=0.04":dict(act_lim=0.04),"N=5":dict(many_n=5),"N=12":dict(many_n=12),"F=0.3":dict(many_f=0.3),"F=0.7":dict(many_f=0.7)}
cls={n:[] for n in variants}
for key in keys:
    v=fields[key+"|v"].astype(float); pv=fields[key+"|prev"].astype(float)
    for n,kw in variants.items(): cls[n].append(metrics.describe(v,pv,**kw)["classe"])
cl=pd.DataFrame(cls,index=keys)
for n in variants:
    print(n,"igual ao base: %.3f"%((cl[n]==cl["base"]).mean()))
cl.to_csv("experiments/results/threshold_sensitivity.csv")
