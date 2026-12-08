import pandas as pd, numpy as np, re
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer, ENGLISH_STOP_WORDS
from sklearn.decomposition import TruncatedSVD
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize
d=pd.read_csv('/mnt/user-data/outputs/data/segments/segments_all.csv')
d['text_clean']=d.text_clean.fillna('')
print(d.event_id.unique())
d=d[d.n_words>=25].reset_index(drop=True)
print(d.groupby('event_id').size())
HU=['nvda_gtc23','nvda_gtc24','nvda_gtc25','nvda_gtcdc25','nvda_gtc26']
stop=set(ENGLISH_STOP_WORDS)|{'um','uh','yeah','okay','gonna','going','like','just','really','know','think','want','let','lets','say','thing','things','right','kind','said','got','able','oh','thank','thanks'}
# keep thanks out of stop for framing: handled separately
d['hu']=d.event_id.isin(HU)
d.to_pickle('d.pkl')  # working file
