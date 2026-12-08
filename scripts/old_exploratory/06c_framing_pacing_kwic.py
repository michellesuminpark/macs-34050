import pandas as pd, numpy as np, re
from sklearn.preprocessing import normalize
pd.set_option('display.width',250); pd.set_option('display.max_colwidth',400)
d=pd.read_pickle('d2.pkl'); Z=np.load('Z.npy')
HU=['nvda_gtc23','nvda_gtc24','nvda_gtc25','nvda_gtcdc25','nvda_gtc26']
h=d[d.hu].copy()
t=h.text_clean.str.lower()
# framing / address vocabulary: share of segments containing (per event)
lex={'event_frame':r"\b(super bowl|pregame|pre game|welcome|keynote|gtc|this event|this conference|this stage|ceo)\b",
 'thanks':r"\bthank",
 'you_address':r"\b(you|your)\b",
 'we_nvidia':r"\b(we|our|nvidia)\b",
 'state_nation':r"\b(america|american|country|countries|nation|national|sovereign|government|president|policy)\b",
 'investors_market':r"\b(trillion|billion|revenue|revenues|market|customers|demand|dollars|growth|investment)\b",
 'worker_labor':r"\b(workers?|jobs?|labor|employees?|workforce|engineers?|productiv\w+|assistants?|copilots?)\b",
 'risk_harm':r"\b(safe|safety|risk|risks|danger\w*|guardrails?|harm|hallucinat\w+|trust|secure|security)\b",
 'future':r"\b(future|will be|going to|next|one day|soon|years)\b",
 'people_human':r"\b(human|humans|people|humanity|society|everyone|everybody)\b"}
out={}
for k,p in lex.items():
    out[k]=h.assign(f=t.str.contains(p)).groupby('event_id').f.mean().mul(100).round(1)
R=pd.DataFrame(out).loc[HU]; print(R.T.to_string())
print('counts per event of segments',h.groupby('event_id').size().loc[HU].tolist())
# America/American counts
for e in HU: print(e, t[h.event_id==e].str.count(r'\bamerica\w*').sum(), t[h.event_id==e].str.count(r'\bsuper bowl\b').sum(), t[h.event_id==e].str.count(r'\bthank\w*').sum())
# KWIC super bowl & labor-ish words in Huang
def kwic(p,df,n=60,w=110):
    for _,r in df.iterrows():
        for m in re.finditer(p,r.text_clean,flags=re.I):
            s=max(0,m.start()-w); print(f"{r.event_id} {r.t_start//60}:{r.t_start%60:02d} ...{r.text_clean[s:m.end()+w]}..."); n-=1
            if n<=0: return
print('--- KWIC super bowl'); kwic(r'super bowl',h)
print('--- KWIC jobs/workers/employees/engineers'); kwic(r'\b(jobs?|workers?|employees?|workforce)\b',h,n=40)
# pacing: cosine change between consecutive segments within event, mean
rows=[]
d['i']=range(len(d))
for e,g in d.groupby('event_id'):
    g=g.sort_values('t_start'); z=Z[g.i.values]
    ch=1-(z[1:]*z[:-1]).sum(1); rows.append((e,len(g),ch.mean().round(3)))
print(pd.DataFrame(rows,columns=['event','n','mean_change']).to_string(index=False))
# cluster representatives (central) for clusters 1,2 within Huang
from sklearn.cluster import KMeans
km=KMeans(12,n_init=20,random_state=0).fit(Z)
cent=km.cluster_centers_
d['sim']=(Z*cent[d.cl.values]).sum(1)
for c in [1,2,5]:
    g=d[(d.cl==c)&d.hu].sort_values('sim',ascending=False).head(3)
    print('=== cluster',c)
    for _,r in g.iterrows(): print(r.event_id, r.t_start//60, r.text_clean[:380],'\n')
d.to_pickle('d3.pkl')
