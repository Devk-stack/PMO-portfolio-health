"""P08 - PMO portfolio health: SQL earned-value rollups, RAG status, early-warning ML (SIMULATED data)."""
import sys, os, numpy as np, pandas as pd, duckdb
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib.pyplot as plt, plotly.graph_objects as go
from kit import theme, dash, xl, readme
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
HERE=os.path.dirname(os.path.abspath(__file__)); dd=lambda n:os.path.join(HERE,'data',n); SRC="SIMULATED PMO data: 200 projects, 2,400 monthly earned-value reports, ~150k timesheet rows (generate_data.py, seed 7)"
con=duckdb.connect(); con.execute(f"CREATE VIEW projects AS SELECT * FROM read_csv('{dd('projects.csv')}')"); con.execute(f"CREATE VIEW evm AS SELECT * FROM read_csv('{dd('evm_monthly.csv')}')"); con.execute(f"CREATE VIEW timesheets AS SELECT * FROM read_csv('{dd('timesheets.csv')}')")
Q={b.split('\n')[0].strip():b.split('\n',1)[1] for b in open(os.path.join(HERE,'queries.sql')).read().split('-- name: ')[1:]}
snap=con.sql(Q['latest_snapshot']).df(); con.register('snap',snap); early=con.sql(Q['early_signals']).df(); prog=con.sql(Q['program_rollup']).df(); over=con.sql(Q['overallocation']).df(); eff=con.sql(Q['effort_by_project']).df()
nT=con.sql("select count(*) from timesheets").fetchall()[0][0]; print("timesheet rows",nT)
tot_bac=snap.bac_k.sum()/1000; tot_over=snap.forecast_overrun_k.sum()/1000; rag=snap.rag.value_counts().reindex(['Red','Amber','Green']).fillna(0).astype(int); print(rag.to_dict(),tot_bac,tot_over)
# ML: month-3 early warning of final overrun >10%
D=snap.merge(early,on='project_id'); D['overrun']=(D.eac_k/D.bac_k>1.10).astype(int); feats=['cpi_m3','spi_m3','complexity','vendor_dependent','team_size','scope_changes_q1']
rf=RandomForestClassifier(300,min_samples_leaf=3,random_state=0); cv=StratifiedKFold(5,shuffle=True,random_state=0)
D['risk_score']=cross_val_predict(rf,D[feats],D.overrun,cv=cv,method='predict_proba')[:,1]; auc=roc_auc_score(D.overrun,D.risk_score); auc_naive=roc_auc_score(D.overrun,-D.cpi_m3)
top=D.nlargest(int(len(D)*.2),'risk_score'); capture=top.overrun.sum()/D.overrun.sum(); base=D.overrun.mean()
imp=pd.Series(rf.fit(D[feats],D.overrun).feature_importances_,index=feats).sort_values(ascending=False); print(f"AUC {auc:.3f} naive CPI {auc_naive:.3f}; top20% captures {capture:.0%} of overruns (base rate {base:.0%})"); print(imp.round(3))
for n,x in dict(portfolio_snapshot=snap,early_warning_scores=D[['project_id','program','cpi_m3','spi_m3','overrun','risk_score']].round(3),program_rollup=prog,overallocation=over,effort_by_project=eff,feature_importance=imp.round(4).rename('importance').reset_index().rename(columns={'index':'feature'})).items(): x.to_csv(dd(n+'.csv'),index=False)
rc={'Red':theme.RED,'Amber':theme.AMBER,'Green':theme.TEAL}; worst=snap.nlargest(10,'forecast_overrun_k')
# charts
fig,ax=plt.subplots(figsize=(8.5,4.8)); ax.bar(rag.index,rag.values,color=[rc[k] for k in rag.index]); [ax.text(i,v+2,int(v),ha='center') for i,v in enumerate(rag.values)]; ax.set_ylabel("Projects")
theme.titled(fig,f"{rag['Red']} of {len(snap)} projects are red and the portfolio forecasts a ${tot_over:.1f}M overrun on ${tot_bac:.0f}M of budget","Portfolio RAG status at month 12 (CPI < 0.90 or SPI < 0.85 = red)",SRC); theme.save(fig,os.path.join(HERE,'charts','01_rag_status.png'))
fig,ax=plt.subplots(figsize=(8.5,5)); ax.scatter(snap.spi,snap.cpi,s=snap.bac_k/40,c=[rc[r] for r in snap.rag],alpha=.6); ax.axhline(1,color=theme.GREY,ls=':'); ax.axvline(1,color=theme.GREY,ls=':'); ax.set_xlabel("Schedule performance index (SPI)"); ax.set_ylabel("Cost performance index (CPI)")
theme.titled(fig,"Cost and schedule problems travel together: most red projects are behind on both","Each bubble is a project, sized by budget; below 1.0 = behind plan",SRC); theme.save(fig,os.path.join(HERE,'charts','02_cpi_spi.png'))
fig,ax=plt.subplots(figsize=(8.5,4.8)); pp=prog.iloc[::-1]; ax.barh(pp.program,pp.forecast_overrun_m,color=theme.NAVY); [ax.text(v+.03,i,f"${v:.1f}M",va='center') for i,v in enumerate(pp.forecast_overrun_m)]; ax.set_xlabel("Forecast overrun, $M (budget / CPI - budget)")
theme.titled(fig,f"{prog.iloc[0].program} carries the largest forecast overrun at ${prog.iloc[0].forecast_overrun_m:.1f}M","Forecast cost overrun by program",SRC); theme.save(fig,os.path.join(HERE,'charts','03_program_overrun.png'))
fig,ax=plt.subplots(figsize=(8.5,4.6)); ii=imp[::-1]; ax.barh(ii.index,ii.values,color=theme.BLUE); ax.set_xlabel("Importance in the early-warning model")
theme.titled(fig,f"By month 3, {imp.index[0].replace('_m3','').replace('_',' ')} and {imp.index[1].replace('_m3','').replace('_',' ')} are the strongest overrun signals","Random forest feature importance (relationships are built into the simulation)",SRC); theme.save(fig,os.path.join(HERE,'charts','04_early_warning_drivers.png'))
fig,ax=plt.subplots(figsize=(8.5,4.6)); oo=over.iloc[::-1]; ax.barh(oo.role,oo.over_50h_pct,color=theme.AMBER); [ax.text(v+.2,i,f"{v:.1f}%",va='center') for i,v in enumerate(oo.over_50h_pct)]; ax.set_xlabel("Staff-weeks above 50 hours (%)")
theme.titled(fig,f"{over.iloc[0].role}s are over-allocated most often: {over.iloc[0].over_50h_pct:.0f}% of staff-weeks exceed 50 hours","Share of staff-weeks above 50 hours, from timesheets",SRC); theme.save(fig,os.path.join(HERE,'charts','05_overallocation.png'))
# dashboard
f1=go.Figure(go.Bar(x=list(rag.index),y=rag.values,marker_color=[rc[k] for k in rag.index]))
f2=go.Figure(go.Scatter(x=snap.spi,y=snap.cpi,mode='markers',text=snap.project_id,marker=dict(size=snap.bac_k/150,color=[rc[r] for r in snap.rag],opacity=.6))); f2.update_xaxes(title="SPI"); f2.update_yaxes(title="CPI")
f3=go.Figure(go.Bar(y=prog.program,x=prog.forecast_overrun_m,orientation='h',marker_color=theme.NAVY)); f3.update_xaxes(title="Forecast overrun $M")
f4=go.Figure(go.Bar(y=worst.project_id,x=worst.forecast_overrun_k/1000,orientation='h',marker_color=theme.RED)); f4.update_xaxes(title="Forecast overrun $M")
dash.page(os.path.join(HERE,'dashboard.html'),"PMO Portfolio Health: Where Is the Money at Risk?",f"{rag['Red']} red, {rag['Amber']} amber and {rag['Green']} green projects; forecast overrun ${tot_over:.1f}M on ${tot_bac:.0f}M. (Simulated data.)",
 [("Portfolio budget",f"${tot_bac:.0f}M",f"{len(snap)} projects"),("Forecast overrun",f"${tot_over:.1f}M",f"{tot_over/tot_bac:.1%} of budget"),("Red projects",f"{rag['Red']}",f"{rag['Red']/len(snap):.0%}"),("Early-warning AUC",f"{auc:.2f}",f"top 20% flags {capture:.0%} of overruns")],
 [("RAG status",f1,1),("Cost vs schedule performance",f2,1),("Forecast overrun by program",f3,1),("Ten largest forecast overruns",f4,1)],
 ["Run recovery reviews on the ten largest forecast overruns first.","Use the month-3 early-warning list to intervene before overruns lock in.","Rebalance staffing where over-50-hour weeks are concentrated."],SRC)
n=len(snap); cols=['project_id','program','pm','bac_k','cpi','spi','eac_k','forecast_overrun_k','rag']
xl.build(os.path.join(HERE,'excel','P08_Executive_Dashboard.xlsx'),"PMO portfolio health (simulated)","Formula-driven KPIs over 200 simulated projects.",
 [("Projects",f"=COUNTA(Data!A2:A{n+1})","0"),("Budget ($K)",f"=SUM(Data!D2:D{n+1})","#,##0"),("Forecast overrun ($K)",f"=SUM(Data!H2:H{n+1})","#,##0"),("Red projects",f'=COUNTIF(Data!I2:I{n+1},"Red")',"0"),("Average CPI",f"=AVERAGE(Data!E2:E{n+1})","0.00")],
 {"Data":snap[cols],"Program_rollup":prog,"Worst_ten":worst[['project_id','program','forecast_overrun_k']]},
 [dict(table="Program_rollup",type="bar",cat="program",vals=["forecast_overrun_m"],title="Forecast overrun by program ($M)",anchor="B10",w=560,h=320),dict(table="Worst_ten",type="bar",cat="project_id",vals=["forecast_overrun_k"],title="Ten largest forecast overruns ($K)",anchor="J10",w=520,h=320)],
 ["Recovery reviews on the ten largest overruns.","Use month-3 early warning.","Rebalance over-allocated staff."],SRC)
xl.pivot_workbook(os.path.join(HERE,'excel','P08_Pivot_Analysis.xlsx'),snap[['program','rag','bac_k','forecast_overrun_k','cpi']],[
  dict(name="Projects by program and RAG",rows=["program"],cols=["rag"],data=[("bac_k","count")],row=0,col=0),
  dict(name="Forecast overrun $K by program and RAG",rows=["program"],cols=["rag"],data=[("forecast_overrun_k","sum")],row=12,col=0),
  dict(name="Average CPI by program and RAG",rows=["program"],cols=["rag"],data=[("cpi","avg")],row=24,col=0)])
readme.write(os.path.join(HERE,'README.md'),"PMO portfolio health: where is the money at risk?",
 f"**{rag['Red']} of {len(snap)} projects are red and the portfolio forecasts a ${tot_over:.1f}M cost overrun ({tot_over/tot_bac:.1%}) on ${tot_bac:.0f}M of budget.** {prog.iloc[0].program} carries the most overrun (${prog.iloc[0].forecast_overrun_m:.1f}M).",
 [f"**Status:** {rag['Red']} red, {rag['Amber']} amber, {rag['Green']} green (red = CPI < 0.90 or SPI < 0.85).",
  f"**Ten projects** account for ${worst.forecast_overrun_k.sum()/1000:.1f}M, {worst.forecast_overrun_k.sum()/snap.forecast_overrun_k.clip(lower=0).sum():.0%} of the positive forecast overrun.",
  f"**Early warning:** by month 3 the model reaches AUC {auc:.2f} versus {auc_naive:.2f} for the naive rule 'flag low CPI'; reviewing the top 20% of projects covers {capture:.0%} of eventual overruns ({base:.0%} of projects overrun by >10%). "+("The simple CPI rule is as good, so use the rule." if auc_naive>=auc-0.01 else "The model adds value beyond the simple rule."),
  f"**Capacity risk:** {over.iloc[0].role}s exceed 50 hours in {over.iloc[0].over_50h_pct:.0f}% of staff-weeks across {nT:,} timesheet rows."],
 ["Run recovery reviews on the ten largest forecast overruns first.","Use the month-3 early-warning list to intervene before overruns lock in.","Rebalance staffing where over-50-hour weeks concentrate."],
 "1. Generate a reproducible simulated portfolio (`generate_data.py`).\n2. Compute CPI, SPI, EAC and RAG per project with SQL window functions (DuckDB).\n3. Roll up by program and analyse timesheets for over-allocation.\n4. Train a random-forest early-warning model on month-3 signals with 5-fold CV (see `ML_EXPLAINED.md`).",
 SRC,[("generate_data.py","Builds the simulated data"),("analysis.py","Pipeline"),("queries.sql","SQL (EVM, rollups, over-allocation)"),("ML_EXPLAINED.md","Plain-English guide + interview Q&A"),("dashboard.html","Interactive dashboard"),("charts/","Five charts"),("excel/","Formula dashboard + native PivotTables"),("data/","Inputs and outputs")],
 "pip install pandas numpy scikit-learn matplotlib plotly xlsxwriter duckdb\npython generate_data.py && python analysis.py",synthetic=True,
 caveat="Simulated. Drivers of overrun were built into the generator, so the model result shows the method works, not what drives real overruns.")
print("DONE")
