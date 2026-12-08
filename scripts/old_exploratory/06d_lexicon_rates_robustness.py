import pandas as pd, numpy as np, re, warnings; warnings.filterwarnings('ignore')
pd.set_option('display.width',250)
d=pd.read_pickle('d3.pkl')
HU=['nvda_gtc23','nvda_gtc24','nvda_gtc25','nvda_gtcdc25','nvda_gtc26']
ORDER=HU+['oai_devday25','oai_devday26','meta_connect25','meta_connect26','anth_cwc25','msft_build25','msft_build26']
t=d.text_clean.str.lower()
lex={'you_address':r"\b(?:you|your|you're|you've)\b",
 'thanks':r"\bthank",
 'event_frame':r"\b(?:super bowl|pregame|pre game|welcome|keynote|this event|this conference)\b",
 'state_nation':r"\b(?:america|american|americans|country|countries|nation|national|sovereign|government|governments|president|policy|tariffs?)\b",
 'investors_market':r"\b(?:trillion|billion|revenues?|market|customers?|demand|dollars|growth|investment|investors?)\b",
 'work_labor':r"\b(?:workers?|jobs|labor|employees?|workforce|engineers|productiv\w+|assistants?|copilots?|replace\w*|displac\w*)\b",
 'risk_safety':r"\b(?:safe|safety|risks?|dangerous?|guardrails?|harms?|hallucinat\w+|trust|secure|security|privacy)\b"}
R=pd.DataFrame({k:d.assign(f=t.str.contains(p)).groupby('event_id').f.mean().mul(100) for k,p in lex.items()}).loc[ORDER].round(1)
R['n']=d.groupby('event_id').size().loc[ORDER]
print(R.to_string())
# removal check (lab3): drop big hardware clusters 5,7,11 and re-compute for Huang
keep=~d.cl.isin([5,7,11])
R2=pd.DataFrame({k:d[keep].assign(f=t[keep].str.contains(p)).groupby('event_id').f.mean().mul(100) for k,p in lex.items()}).loc[HU].round(1)
R2['n']=d[keep].groupby('event_id').size().loc[HU]; print('--- without hardware clusters'); print(R2.to_string())
# removal 2: drop first and last 5% of each keynote by time (openings/closings)
def trim(g):
    n=len(g); k=max(1,int(.05*n)); return g.sort_values('t_start').iloc[k:n-k]
dt=pd.concat([trim(g) for _,g in d.groupby('event_id')]); tt=dt.text_clean.str.lower()
R3=pd.DataFrame({k:dt.assign(f=tt.str.contains(p)).groupby('event_id').f.mean().mul(100) for k,p in lex.items()}).loc[HU].round(1)
print('--- without first/last 5%'); print(R3.to_string())
R.to_csv('lexicon_rates_all_events.csv'); R2.to_csv('lexicon_rates_no_hardware.csv'); R3.to_csv('lexicon_rates_trimmed.csv')
# huang cluster shares for fig
cl_names={1:'Narration & stage talk',2:'Models & ecosystem',3:'Omniverse, robots, digital twins',5:'Tokens & AI factories',7:'Accelerated computing, CUDA',11:'Chips: Blackwell, Rubin'}
S=pd.crosstab(d[d.hu].event_id,d[d.hu].cl,normalize='index').mul(100).loc[HU][list(cl_names)].round(1); S.columns=list(cl_names.values()); print(S.T.to_string()); S.to_csv('huang_cluster_shares.csv')
# labor KWIC check (excluding job idiom) for Huang
for e in HU:
    g=d[(d.event_id==e)&t.str.contains(r"\b(?:workers?|labor|workforce|replace\w*|displac\w*|productiv\w+)\b")]
    print(e,len(g),[f"{int(x//60)}:{int(x%60):02d}" for x in g.t_start])
d.to_pickle('d4.pkl')
