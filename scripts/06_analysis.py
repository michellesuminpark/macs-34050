"""06_analysis.py -- all-words analysis of the keynote transcripts (one script, relative paths).

Run from anywhere:  python scripts/06_analysis.py
Reads : data/segments/segments_all.csv (made by 05_parse_segments.py), manifest/keynote_manifest.csv
Writes: data/results/*.csv, figures/*.png

Methods (course labs):  Lab 2 relative rates + distinctive terms; Lab 7 TF-IDF -> SVD(100) -> KMeans(12) with
central examples; Lab 3 one-element-removed robustness; Lab 6 similarity between consecutive segments (pacing).
Sentence embeddings were not available (model host unreachable), so TF-IDF + SVD stands in for them.
"""
import re, textwrap, warnings
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.decomposition import TruncatedSVD, PCA
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize
warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "data/results", ROOT / "figures"
RES.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
SEED, K, MIN_WORDS = 0, 12, 25

HU = ["nvda_gtc23", "nvda_gtc24", "nvda_gtc25", "nvda_gtcdc25", "nvda_gtc26"]
LABEL = {"nvda_gtc23": "GTC 2023*", "nvda_gtc24": "GTC 2024", "nvda_gtc25": "GTC 2025",
         "nvda_gtcdc25": "GTC D.C.\n2025", "nvda_gtc26": "GTC 2026",
         "oai_devday25": "OpenAI\nDevDay 25", "oai_devday26": "OpenAI\nDevDay 26",
         "meta_connect25": "Meta\nConnect 25", "meta_connect26": "Meta\nConnect 26",
         "anth_cwc25": "Anthropic\nCwC 25", "msft_build25": "Microsoft\nBuild 25", "msft_build26": "Microsoft\nBuild 26"}
LABEL = {k: v.replace("\n", " ") if k not in HU else v for k, v in LABEL.items()}
ORDER = HU + ["oai_devday25", "oai_devday26", "meta_connect25", "meta_connect26",
              "anth_cwc25", "msft_build25", "msft_build26"]
BLUE, GRAY = "#257de0", "#b8bec7"
OKABE = {"nvda_gtc23": "#0072B2", "nvda_gtc24": "#E69F00", "nvda_gtc25": "#009E73",
         "nvda_gtcdc25": "#D55E00", "nvda_gtc26": "#CC79A7"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#6b7280", "axes.labelcolor": "#374151",
                     "xtick.color": "#374151", "ytick.color": "#374151", "figure.dpi": 150})

def head(fig, title, sub, top=0.975):
    fig.text(0.012, top, title, fontsize=15, fontweight="bold", va="top", ha="left")
    fig.text(0.012, top - 0.062, sub, fontsize=10.5, color="#4b5563", va="top", ha="left")

def wilson(k, n, z=1.96):
    p = k / n; den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return 100 * (c - h), 100 * (c + h)

# ---------------------------------------------------------------- load + audit
raw = pd.read_csv(ROOT / "data/segments/segments_all.csv")
raw["text_clean"] = raw.text_clean.fillna("")
d = raw[raw.n_words >= MIN_WORDS].reset_index(drop=True)
d["hu"] = d.event_id.isin(HU)
t = d.text_clean.str.lower()

aud = []
for e, g in raw.groupby("event_id"):
    k = g[g.n_words >= MIN_WORDS]
    aud.append(dict(event_id=e, segments_total=len(g), segments_kept=len(k),
                    pct_dropped=round(100 * (1 - len(k) / len(g)), 1), words_kept=int(k.n_words.sum()),
                    punct_per_100_words=round(k.text.str.count(r"[.,?!]").sum() / k.n_words.sum() * 100, 1),
                    music_applause_tags=int(g.text.str.count(r"\[(?:Music|Applause|Laughter)\]").sum())))
aud = pd.DataFrame(aud).set_index("event_id").loc[ORDER]
aud["caption_type"] = np.where(aud.punct_per_100_words < 3, "raw auto-caption (no punctuation)", "punctuated")
aud.to_csv(RES / "data_audit.csv"); print(aud.to_string())

# ---------------------------------------------------------------- address lexicons (Lab 2) + Wilson CIs
lex = {"you_address": r"\b(?:you|your|you're|you've)\b",
       "state_nation": r"\b(?:america|american|americans|country|countries|nation|national|sovereign|government|governments|president|policy|tariffs?)\b",
       "investors_market": r"\b(?:trillion|billion|revenues?|market|customers?|demand|dollars|growth|investment|investors?)\b"}
def rates(df, tt):
    rows = []
    for e in ORDER:
        m = (df.event_id == e).values; n = int(m.sum())
        row = {"event_id": e, "n": n}
        for k, p in lex.items():
            hit = int(tt[m].str.contains(p).sum()); lo, hi = wilson(hit, n)
            row.update({k: round(100 * hit / n, 1), k + "_lo": round(lo, 1), k + "_hi": round(hi, 1)})
        rows.append(row)
    return pd.DataFrame(rows).set_index("event_id")
R = rates(d, t); R.to_csv(RES / "lexicon_rates_all_events.csv"); print(R[["n"] + list(lex)].to_string())

def fig_address(R):
    from matplotlib.patches import Patch
    titles = {"you_address": "you / your", "state_nation": "nation, state, government",
              "investors_market": "market, customers, revenue"}
    fig, axs = plt.subplots(1, 3, figsize=(16, 5.6), sharey=True)
    for j, (ax, k) in enumerate(zip(axs, lex)):
        r = R.loc[ORDER]; cols = [BLUE if e in HU else GRAY for e in ORDER]
        ax.bar(range(len(ORDER)), r[k], color=cols, width=0.7, zorder=2)
        ax.errorbar(range(len(ORDER)), r[k], yerr=[r[k] - r[k + "_lo"], r[k + "_hi"] - r[k]], fmt="none",
                    ecolor="#374151", capsize=2, lw=0.9, zorder=3)
        for i, v in enumerate(r[k]): ax.text(i, r[k + "_hi"].iloc[i] + 1.2, f"{v:.0f}", ha="center", fontsize=7.5)
        ax.set_xticks(range(len(ORDER))); ax.set_xticklabels([LABEL[e].replace("\n", " ") for e in ORDER], rotation=55, ha="right", fontsize=8)
        ax.set_title(titles[k], loc="left", fontsize=10.5, fontweight="bold")
        ax.set_ylim(0, 108); ax.set_yticks(range(0, 101, 20)); ax.grid(axis="y", color="#e5e7eb", zorder=0)
        if j == 0: ax.set_ylabel("% of segments containing a word from the list")
    head(fig, "Vocabulary shifts across major AI keynotes (2023\u20132026)",
         "Percentage of ~45-second transcript segments containing words from three target lists")
    fig.legend(handles=[Patch(color=BLUE, label="Huang (NVIDIA GTC keynotes)"), Patch(color=GRAY, label="Other CEOs\u2019 keynotes")],
               loc="upper left", bbox_to_anchor=(0.008, 0.865), ncol=2, frameon=False, fontsize=9.5)
    fig.text(0.012, 0.008, "Segments with \u226525 words; n = %d\u2013%d per keynote. Whiskers show 95%% Wilson intervals. *GTC 2023 was pre-recorded." % (R.n.min(), R.n.max()),
             fontsize=8, color="#6b7280")
    fig.tight_layout(rect=(0, 0.04, 1, 0.82)); fig.savefig(FIG / "fig_address.png"); plt.close(fig)
fig_address(R)

# ---------------------------------------------------------------- distinctive terms (Lab 2)
stop = list(set(ENGLISH_STOP_WORDS) | {"um", "uh", "yeah", "okay", "gonna", "going", "like", "just", "really", "know", "think",
        "want", "let", "lets", "say", "thing", "things", "right", "kind", "said", "got", "able", "oh", "actually", "people",
        "make", "look", "little", "lot", "way", "new", "thank", "thanks"})
cv = CountVectorizer(stop_words=stop, min_df=8, binary=True, token_pattern=r"[a-z][a-z']{2,}")
X = cv.fit_transform(t); V = np.array(cv.get_feature_names_out())
def relrate(mask_in, mask_ref, minin=8, top=10):
    a = np.asarray(X[mask_in].sum(0)).ravel(); b = np.asarray(X[mask_ref].sum(0)).ravel()
    pin, pref = a / mask_in.sum(), b / mask_ref.sum()
    rr = (pin + 0.5 / mask_in.sum()) / (pref + 0.5 / mask_ref.sum())
    out = pd.DataFrame({"term": V, "segments_in": a, "pct_in": 100 * pin, "pct_ref": 100 * pref, "rel": rr})[a >= minin]
    return out.sort_values("rel", ascending=False).head(top)
dist = []
for e in HU:
    m = (d.event_id == e).values; ref = (d.hu & (d.event_id != e)).values
    r = relrate(m, ref); r.insert(0, "event_id", e); dist.append(r)
dist = pd.concat(dist); dist.round(2).to_csv(RES / "distinctive_terms_huang.csv", index=False)
print(dist.round(1).to_string(index=False))

def fig_distinctive(dist):
    fig, axs = plt.subplots(1, 5, figsize=(15, 4.6), sharex=True)
    for ax, e in zip(axs, HU):
        r = dist[dist.event_id == e].sort_values("rel")
        ax.barh(r.term, np.log2(r.rel), color=BLUE, height=0.62, zorder=2)
        ax.set_title(LABEL[e].replace("\n", " ") + f"\nn={int((d.event_id == e).sum())} segments", loc="left", fontsize=10, fontweight="bold")
        ax.grid(axis="x", color="#e5e7eb", zorder=0); ax.tick_params(axis="y", labelsize=9)
    head(fig, "Distinctive vocabulary of each NVIDIA GTC keynote (2023\u20132026)", "Ten words most over-represented in each keynote relative to the other four, by share of ~45-second segments containing the word")
    fig.text(0.01, 0.005, "Words in ≥8 segments of the keynote; smoothed ratio of document frequencies. Captions for GTC 2024 and 2025 are raw auto-captions, "
             "so a few terms may be recognition errors.", fontsize=8, color="#6b7280")
    fig.supxlabel("log2 ratio: share of segments containing the word in this keynote \u00f7 share in the other four Huang keynotes", fontsize=9, y=0.06)
    fig.tight_layout(rect=(0, 0.08, 1, 0.84)); fig.savefig(FIG / "fig_distinctive_terms.png"); plt.close(fig)
fig_distinctive(dist)

# ---------------------------------------------------------------- clusters (Lab 7)
tf = TfidfVectorizer(stop_words=stop, min_df=5, max_df=0.5, sublinear_tf=True, token_pattern=r"[a-z][a-z']{2,}",
                     ngram_range=(1, 2), max_features=20000)
T = tf.fit_transform(t)
Z = normalize(TruncatedSVD(100, random_state=SEED).fit_transform(T))
km = KMeans(K, n_init=20, random_state=SEED).fit(Z); d["cl"] = km.labels_
terms = np.array(tf.get_feature_names_out())
d["sim_to_center"] = (Z * km.cluster_centers_[d.cl.values]).sum(1)
rows = []
for c in range(K):
    idx = np.where(d.cl == c)[0]
    top = terms[np.argsort(-np.asarray(T[idx].mean(0)).ravel())[:8]]
    g = d[(d.cl == c)].sort_values("sim_to_center", ascending=False).iloc[0]
    rows.append(dict(cluster=c, n=len(idx), n_huang=int(d.hu[idx].sum()), top_terms=", ".join(top),
                     central_segment=f"{g.event_id} {int(g.t_start // 60)}:{int(g.t_start % 60):02d}",
                     central_excerpt=" ".join(g.text_clean.split()[:35])))
cs = pd.DataFrame(rows); cs.to_csv(RES / "cluster_summary.csv", index=False); print(cs[["cluster", "n", "n_huang", "top_terms"]].to_string(index=False))
d[["seg_id", "event_id", "t_start", "cl"]].to_csv(RES / "segment_clusters_k12.csv", index=False)
share = pd.crosstab(d[d.hu].event_id, d[d.hu].cl, normalize="index").mul(100).round(1).loc[HU]
share.to_csv(RES / "huang_cluster_shares.csv")

# ---------------------------------------------------------------- pacing (Lab 6)
d["i"] = range(len(d)); rng = np.random.default_rng(SEED); pr = []
for e in ORDER:
    g = d[d.event_id == e].sort_values("t_start"); z = Z[g.i.values]; ch = 1 - (z[1:] * z[:-1]).sum(1)
    bs = [rng.choice(ch, len(ch)).mean() for _ in range(1000)]
    pr.append(dict(event_id=e, n_pairs=len(ch), mean_change=ch.mean(), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5)))
pr = pd.DataFrame(pr).set_index("event_id"); pr.round(3).to_csv(RES / "pacing.csv"); print(pr.round(3))

# ---------------------------------------------------------------- robustness (Lab 3): drop one element, recompute
def trim(g):
    n = len(g); k = max(1, int(.05 * n)); return g.sort_values("t_start").iloc[k:n - k]
dt = pd.concat([trim(g) for _, g in d.groupby("event_id")])
R_trim = rates(dt, dt.text_clean.str.lower()); R_trim.to_csv(RES / "lexicon_rates_trimmed.csv")

# ---------------------------------------------------------------- cluster names, map, shares
RULES = [("omniverse", "Omniverse, robots, digital twins"), ("accelerated", "Accelerated computing, CUDA"),
         ("blackwell", "Chips (Blackwell, Rubin)"), ("tokens", "Tokens and AI factories"), ("models", "Models and training"),
         ("it's", "Narration and stage talk"), ("open", "Open source and OpenClaw")]
def name_of(top):
    first = top.split(", ")[:3]
    for key, nm in RULES:
        if key in first: return nm
    return None
cs["name"] = cs.top_terms.map(name_of); cs.to_csv(RES / "cluster_summary.csv", index=False)
NAME = dict(zip(cs.cluster, cs.name)); d["cl_name"] = d.cl.map(NAME)
HUANG_CL = [c for c in cs.sort_values("n_huang", ascending=False).cluster if isinstance(NAME[c], str)]
share = pd.crosstab(d[d.hu].event_id, d[d.hu].cl, normalize="index").mul(100).loc[HU]
share = share[[c for c in HUANG_CL if c in share.columns]]; share.columns = [NAME[c] for c in share.columns]
share.round(1).to_csv(RES / "huang_cluster_shares.csv")

pc = PCA(2, random_state=SEED).fit_transform(Z)
fig, ax = plt.subplots(figsize=(10, 6.4))
oth = ~d.hu.values
ax.scatter(pc[oth, 0], pc[oth, 1], s=9, c=GRAY, alpha=0.55, label="other CEOs", zorder=1, lw=0)
for e in HU:
    m = (d.event_id == e).values
    ax.scatter(pc[m, 0], pc[m, 1], s=16, c=OKABE[e], alpha=0.85, label=LABEL[e].replace("\n", " "), zorder=2, lw=0)
lab = []
for c in range(K):
    if isinstance(NAME[c], str):
        m = (d.cl == c).values; lab.append([NAME[c], float(np.median(pc[m, 0])), float(np.median(pc[m, 1]))])
lab.sort(key=lambda r: r[2])
for i in range(1, len(lab)):
    if lab[i][2] - lab[i - 1][2] < 0.05: lab[i][2] = lab[i - 1][2] + 0.05
for nm, x, y in lab:
    ax.text(x, y, nm, fontsize=7.5, ha="center", fontweight="bold", bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#9ca3af", alpha=0.9), zorder=3)
ax.set_xlabel("first principal component of the TF-IDF/SVD space"); ax.set_ylabel("second principal component")
head(fig, "Topic map of major AI keynote segments (2023\u20132026)", "{:,} ~45-second segments on two principal components of TF-IDF/SVD space (Huang colored, other CEOs gray)".format(len(d)))
ax.legend(frameon=False, fontsize=8, loc="best"); ax.grid(color="#eef0f3", zorder=0)
fig.text(0.01, 0.005, "Each dot = one ~45 s segment (n={:,}). 12 KMeans clusters on 100-d SVD of TF-IDF; labels at cluster centers for clusters dominated by Huang." .format(len(d)), fontsize=7.5, color="#6b7280")
fig.tight_layout(rect=(0, 0.02, 1, 0.88)); fig.savefig(FIG / "fig_cluster_map.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(10.5, 4.2)); M = share.loc[HU].T
im = ax.imshow(M.values, cmap="Blues", vmin=0, vmax=45, aspect="auto")
ax.set_xticks(range(5)); ax.set_xticklabels([LABEL[e].replace("\n", " ") for e in HU]); ax.set_yticks(range(len(M))); ax.set_yticklabels(M.index)
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        v = M.values[i, j]; ax.text(j, i, f"{v:.0f}%", ha="center", va="center", fontsize=9, color="white" if v > 25 else "#111827")
head(fig, "Topic mix of NVIDIA GTC keynotes (2023\u20132026)", "Percentage of Huang\u2019s ~45-second segments in each of seven topic clusters")
cb = fig.colorbar(im, ax=ax, fraction=0.03); cb.set_label("% of the keynote's segments")
fig.text(0.01, 0.005, "Shares of Huang's segments in each cluster (rows sum to \u2264100%; small clusters omitted). *GTC 2023 was pre-recorded.", fontsize=7.5, color="#6b7280")
for sp in ax.spines.values(): sp.set_visible(False)
fig.tight_layout(rect=(0, 0.03, 1, 0.86)); fig.savefig(FIG / "fig_cluster_shares.png"); plt.close(fig)

# pacing figure
fig, ax = plt.subplots(figsize=(10, 4.8)); y = np.arange(len(ORDER))[::-1]
for yy, e in zip(y, ORDER):
    r = pr.loc[e]; col = BLUE if e in HU else GRAY
    ax.plot([r.lo, r.hi], [yy, yy], color=col, lw=2); ax.plot(r.mean_change, yy, "o", color=col, ms=6)
ax.set_yticks(y); ax.set_yticklabels([LABEL[e].replace("\n", " ") for e in ORDER]); ax.set_xlabel("mean change between consecutive segments (1 \u2212 cosine similarity)")
ax.grid(axis="x", color="#e5e7eb"); head(fig, "Topic pacing across major AI keynotes (2023\u20132026)", "Mean change in vocabulary between consecutive ~45-second segments (1 \u2212 cosine similarity), with 95% bootstrap intervals")
fig.text(0.01, 0.005, "Dot = mean over consecutive segment pairs; line = 95% bootstrap interval (1,000 resamples). TF-IDF/SVD space, not sentence embeddings.", fontsize=7.5, color="#6b7280")
fig.tight_layout(rect=(0, 0.02, 1, 0.86)); fig.savefig(FIG / "fig_pacing.png"); plt.close(fig)

# robustness: drop the hardware clusters (Lab 3)
hw = [c for c in range(K) if NAME[c] in ("Accelerated computing, CUDA", "Chips (Blackwell, Rubin)", "Tokens and AI factories")]
dn = d[~d.cl.isin(hw)]; R_nohw = rates(dn, dn.text_clean.str.lower()); R_nohw.to_csv(RES / "lexicon_rates_no_hardware.csv")
print("--- robustness: you/state/market, full vs no hardware clusters vs trimmed (Huang)")
cmp = pd.concat({"full": R.loc[HU, list(lex)], "no_hardware": R_nohw.loc[HU, list(lex)], "trimmed": R_trim.loc[HU, list(lex)]}, axis=1); print(cmp.to_string())
print(share.round(1).to_string()); print(cs[["cluster", "n", "n_huang", "name"]].to_string(index=False))
print("done")
