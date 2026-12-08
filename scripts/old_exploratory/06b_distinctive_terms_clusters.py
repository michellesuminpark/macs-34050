import pandas as pd, numpy as np, re
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer, ENGLISH_STOP_WORDS
from sklearn.decomposition import TruncatedSVD
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize
pd.set_option('display.width',250); pd.set_option('display.max_colwidth',120)
d=pd.read_pickle('d.pkl')
HU=['nvda_gtc23','nvda_gtc24','nvda_gtc25','nvda_gtcdc25','nvda_gtc26']
stop=list(set(ENGLISH_STOP_WORDS)|{'um','uh','yeah','okay','gonna','going','like','just','really','know','think','want','let','lets','say','thing','things','right','kind','said','got','able','oh','actually','able','people','make','look','little','lot','way','new'})
# ---- A: relative rate of terms (doc-presence per segment), lab2 style
cv=CountVectorizer(stop_words=stop,min_df=8,binary=True,token_pattern=r"[a-z][a-z']{2,}")
X=cv.fit_transform(d.text_clean.str.lower()); V=np.array(cv.get_feature_names_out())
def relrate(mask_in, mask_ref, minin=8, top=12):
    a=np.asarray(X[mask_in].sum(0)).ravel(); b=np.asarray(X[mask_ref].sum(0)).ravel()
    pin=a/mask_in.sum(); pref=b/mask_ref.sum()
    rr=pin/np.maximum(pref,1e-9)
    ok=a>=minin
    t=pd.DataFrame({'term':V,'in_n':a,'in_pct':100*pin,'ref_pct':100*pref,'rel':rr})[ok]
    return t.sort_values('rel',ascending=False).head(top)
print('=== A1 Huang event vs rest of Huang')
for e in HU:
    m=(d.event_id==e).values; r=(d.hu&~(d.event_id==e)).values
    print(e); print(relrate(m,r).round(1).to_string(index=False))
print('=== A2 Huang vs other CEOs')
print(relrate(d.hu.values,(~d.hu).values,top=20).round(1).to_string(index=False))
print('=== A3 others vs Huang')
print(relrate((~d.hu).values,d.hu.values,top=20).round(1).to_string(index=False))
# ---- B clusters
tf=TfidfVectorizer(stop_words=stop,min_df=5,max_df=0.5,sublinear_tf=True,token_pattern=r"[a-z][a-z']{2,}",ngram_range=(1,2),max_features=20000)
T=tf.fit_transform(d.text_clean.str.lower())
Z=normalize(TruncatedSVD(100,random_state=0).fit_transform(T))
np.save('Z.npy',Z)
k=12
km=KMeans(k,n_init=20,random_state=0).fit(Z); d['cl']=km.labels_
terms=np.array(tf.get_feature_names_out())
cent=normalize(np.asarray(T.T.dot(np.eye(1)) if False else 0)) if False else None
rows=[]
for c in range(k):
    idx=np.where(d.cl==c)[0]
    m=np.asarray(T[idx].mean(0)).ravel()
    top=terms[np.argsort(-m)[:10]]
    rows.append((c,len(idx),', '.join(top)))
for r in rows: print(r)
ct=pd.crosstab(d.event_id,d.cl,normalize='index').mul(100).round(0)
print(ct.to_string())
d.to_pickle('d2.pkl')
