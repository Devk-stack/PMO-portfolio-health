"""Generates SIMULATED PMO data (200 projects, monthly earned-value reports, ~150k timesheet rows). Seeded and reproducible."""
import numpy as np, pandas as pd, os
H=os.path.dirname(os.path.abspath(__file__)); rng=np.random.default_rng(7)
prog=['Digital Health','Clinical Operations','Finance Transformation','Infrastructure','Commercial Analytics']
N=200; P=pd.DataFrame({'project_id':[f"PRJ-{i:03d}" for i in range(1,N+1)],'program':rng.choice(prog,N),'complexity':rng.integers(1,6,N),'vendor_dependent':rng.integers(0,2,N),'team_size':rng.integers(4,41,N),'scope_changes_q1':rng.poisson(1.2,N),'duration_months':rng.integers(9,19,N)})
P['pm']=[f"PM-{x:02d}" for x in rng.integers(1,21,N)]; P['bac_k']=(P.team_size*P.duration_months*rng.uniform(14,22,N)).round(0)
f=0.97+0.04*(P.complexity-3)+0.06*P.vendor_dependent+0.003*(P.team_size-20)+0.025*P.scope_changes_q1+rng.normal(0,.05,N); P['_f']=f.clip(.9,1.6)
slip=np.clip(1-0.03*(P.complexity-3)-0.04*P.vendor_dependent-0.02*P.scope_changes_q1+rng.normal(0,.04,N),.6,1.1)
rows=[]
for i,p in P.iterrows():
    T=12
    for t in range(1,T+1):
        x=t/p.duration_months; s=lambda z:np.clip(3*z**2-2*z**3,0,1); pv=p.bac_k*s(x); ev=p.bac_k*s(x*slip[i]); ac=ev*(1+(p._f-1)*min(1,t/6))*rng.normal(1,.01)
        rows.append((p.project_id,t,round(pv,1),round(ev,1),round(ac,1)))
E=pd.DataFrame(rows,columns=['project_id','month','pv_k','ev_k','ac_k'])
# timesheets: 1,200 staff, 78 weeks, each staff on 1-3 projects per week
staff=pd.DataFrame({'employee':[f"E{i:03d}" for i in range(1,1201)],'role':rng.choice(['Analyst','Engineer','Project Manager','Designer','Clinical SME'],1200,p=[.3,.3,.15,.1,.15])})
pid=P.project_id.values; ts=[]
for _,s in staff.iterrows():
    mine=rng.choice(pid,3,replace=False); w=np.arange(1,79)
    for k,pr in enumerate(mine):
        keep=w[rng.random(len(w))<[.9,.5,.2][k]]; hrs=np.clip(rng.normal([26,12,6][k],4,len(keep)),1,45).round(1)
        ts+= [(s.employee,s.role,pr,int(wk),h) for wk,h in zip(keep,hrs)]
T=pd.DataFrame(ts,columns=['employee','role','project_id','week','hours'])
P.drop(columns='_f').to_csv(os.path.join(H,'data','projects.csv'),index=False); E.to_csv(os.path.join(H,'data','evm_monthly.csv'),index=False); T.to_csv(os.path.join(H,'data','timesheets.csv'),index=False)
print(len(P),len(E),len(T))
