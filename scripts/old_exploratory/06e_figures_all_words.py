import pandas as pd, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
HU=['nvda_gtc23','nvda_gtc24','nvda_gtc25','nvda_gtcdc25','nvda_gtc26']
lab=['GTC\n2023','GTC\n2024','GTC\n2025','GTC DC\n2025','GTC\n2026']
BLUE='#257de0'; INK='#222222'; GRID='#e3e3e3'
plt.rcParams.update({'font.family':'DejaVu Sans','axes.edgecolor':'#999999'})
def panels(df,cols,titles,fn,suptitle,sub,ncols=2,ymax=None):
    nrows=(len(cols)+ncols-1)//ncols
    fig,axs=plt.subplots(nrows,ncols,figsize=(9.5,3.1*nrows+0.9),sharex=True)
    for ax,c,t in zip(axs.flat,cols,titles):
        v=df.loc[HU,c].values
        b=ax.bar(range(5),v,color=BLUE,width=0.55)
        for i,x in enumerate(v): ax.text(i,x+max(df.loc[HU,cols].max())*0.02 if ymax else x+v.max()*0.03,f'{x:.0f}' if x>=10 else f'{x:.1f}',ha='center',va='bottom',fontsize=9,color=INK)
        ax.set_title(t,fontsize=10.5,loc='left',color=INK)
        ax.set_xticks(range(5)); ax.set_xticklabels(lab,fontsize=8.5)
        ax.set_ylim(0,(ymax or v.max()*1.25)); ax.yaxis.grid(True,color=GRID,lw=0.8); ax.set_axisbelow(True)
        for s in ['top','right']: ax.spines[s].set_visible(False)
        ax.tick_params(axis='y',labelsize=8.5)
    for ax in list(axs.flat)[len(cols):]: ax.axis('off')
    fig.suptitle(suptitle,x=0.01,ha='left',fontsize=13,color=INK,fontweight='bold')
    fig.text(0.01,0.935 if nrows==2 else 0.9,sub,ha='left',fontsize=9.5,color='#555555')
    fig.tight_layout(rect=[0,0,1,0.9]); fig.savefig(fn,dpi=200); plt.close()
R=pd.read_csv('lexicon_rates_all_events.csv',index_col=0)
panels(R,['you_address','state_nation','investors_market','ai_as_worker_helper'],
 ['"you / your" address','Nation / state / government','Market / customers / revenue','AI cast as worker / helper (candidate hits, unchecked)'],
 '/tmp/an/fig3_huang_address_vocab.png','Who Huang speaks to, and about what, changes by keynote',
 'Share of ~45-second segments (%) containing the vocabulary; all words coded, not only talk about AI. Pre-games excluded.',ymax=None)
S=pd.read_csv('huang_cluster_shares.csv',index_col=0)
panels(S,list(S.columns),list(S.columns),'/tmp/an/fig4_huang_topic_clusters.png','What each keynote is made of (topic clusters from all words)',
 'Share of segments (%) in each unsupervised cluster (TF-IDF + SVD + k-means, k=12; 6 Huang clusters shown). Cluster names are my reading of top terms.',ymax=50)
