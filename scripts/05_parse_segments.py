"""Parse raw pasted YouTube transcripts into one segment table.
Input : data/raw_transcripts/<event_id>.txt  (lines: 'Chapter N: title' or '<time><duration words><text>')
Output: data/segments/lines_all.csv (one row per caption line), data/segments/segments_all.csv (~45 s segments)
Usage : python scripts/05_parse_segments.py [--raw DIR] [--out DIR] [--seg-sec 45]
"""
import argparse, csv, re, sys
from pathlib import Path

LINE = re.compile(r'^(\d+:\d{2}(?::\d{2})?)(\d+ (?:hours?|minutes?|seconds?)(?:, \d+ (?:hours?|minutes?|seconds?))*)(.*)$')
CHAP = re.compile(r'^Chapter (\d+): (.*)$')
TAG = re.compile(r'\[[^\]]*\]')

def to_sec(ts):
    p = [int(x) for x in ts.split(':')]
    s = 0
    for x in p: s = s * 60 + x
    return s

def parse_file(path):
    ev = path.stem
    rows, ch_n, ch_t, bad = [], 0, '', 0
    for raw in path.read_text(encoding='utf-8-sig').splitlines():
        ln = raw.strip()
        if not ln: continue
        m = CHAP.match(ln)
        if m:
            ch_n, ch_t = int(m.group(1)), m.group(2); continue
        m = LINE.match(ln)
        if not m:
            bad += 1
            if rows: rows[-1]['text'] += ' ' + ln   # continuation
            continue
        rows.append(dict(event_id=ev, chapter=ch_n, chapter_title=ch_t,
                         t_sec=to_sec(m.group(1)), text=m.group(3).strip()))
    return rows, bad

def segment(rows, seg_sec):
    segs, cur = [], None
    for r in rows:
        new = (cur is None or r['event_id'] != cur['event_id'] or r['chapter'] != cur['chapter']
               or r['t_sec'] - cur['t_start'] >= seg_sec)
        if new:
            if cur: segs.append(cur)
            cur = dict(event_id=r['event_id'], chapter=r['chapter'], chapter_title=r['chapter_title'],
                       t_start=r['t_sec'], t_end=r['t_sec'], text=r['text'])
        else:
            cur['text'] += ' ' + r['text']; cur['t_end'] = r['t_sec']
    if cur: segs.append(cur)
    return segs

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw', default='data/raw_transcripts'); ap.add_argument('--out', default='data/segments')
    ap.add_argument('--seg-sec', type=int, default=45)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    lines, segs = [], []
    for p in sorted(Path(a.raw).glob('*.txt')):
        rows, bad = parse_file(p)
        s = segment(rows, a.seg_sec)
        print(f'{p.stem}: {len(rows)} lines, {len(s)} segments, {bad} continuation lines', file=sys.stderr)
        lines += rows; segs += s
    for i, s in enumerate(segs): 
        s['seg_id'] = f"{s['event_id']}_{i:04d}"
        s['text_clean'] = re.sub(r'\s+', ' ', TAG.sub(' ', s['text'])).strip()
        s['n_words'] = len(s['text_clean'].split())
    with open(out / 'lines_all.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(lines[0].keys())); w.writeheader(); w.writerows(lines)
    keys = ['seg_id','event_id','chapter','chapter_title','t_start','t_end','n_words','text','text_clean']
    with open(out / 'segments_all.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(segs)

if __name__ == '__main__': main()
