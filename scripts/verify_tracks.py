import csv
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
BASE = ROOT / 'SIGGRAPH' / '2026'
INDEX = DATA / 'indexes' / 'SIGGRAPH_2026.html'
CACHE = DATA / 'crossref_cache.json'

records = []
soup = BeautifulSoup(INDEX.read_text(encoding='utf-8'), 'html.parser')
n = 0
for dt in soup.select('dt'):
    b = dt.find('b')
    if not b:
        continue
    title = re.sub(r'\s+', ' ', b.get_text(' ', strip=True))
    if not title:
        continue
    n += 1
    text = dt.get_text(' ', strip=True)
    m = re.search(r'\(\s*(SIG\s*/\s*TOG|SIG|TOG)\s*\)', text)
    track = m.group(1).replace(' ', '') if m else 'UNLABELED'
    doi = ''
    for a in dt.select('a[href]'):
        href = a['href']
        if 'doi.org/' in href:
            doi = href.split('doi.org/', 1)[1].strip('/')
            break
    dd = dt.find_next_sibling('dd')
    records.append({'id': f'{n:04d}', 'track': track, 'doi': doi, 'title': title,
                    'authors': re.sub(r'\s+', ' ', dd.get_text(' ', strip=True))[:400] if dd else ''})

local = {p.name.split('_')[0]: p for p in BASE.iterdir() if p.is_dir()}
cache = json.loads(CACHE.read_text(encoding='utf-8')) if CACHE.exists() else {}


def get_container(doi):
    if not doi:
        return ''
    if doi in cache:
        return cache[doi]
    for _ in range(2):
        try:
            r = requests.get(f'https://api.crossref.org/works/{doi}', timeout=25,
                             headers={'User-Agent': 'PersonalResearchArchive/1.0 (mailto:noreply@example.com)'})
            if r.status_code == 200:
                msg = r.json()['message']
                container = ' | '.join(msg.get('container-title') or [])
                cache[doi] = container
                return container
        except Exception:
            time.sleep(1)
    return ''


with ThreadPoolExecutor(max_workers=5) as pool:
    containers = list(pool.map(get_container, [r['doi'] for r in records]))
CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding='utf-8')

rows = []
for rec, container in zip(records, containers):
    d = local.get(rec['id'])
    pdfs = sorted(d.glob('*.pdf'), key=lambda p: -p.stat().st_size) if d else []
    rows.append([rec['id'], rec['track'], container, rec['doi'], rec['title'], str(d.relative_to(ROOT)) if d else '',
                 len(pdfs), '; '.join(p.name for p in pdfs[:4])])

with (DATA / 'sig2026_local_tracks.csv').open('w', newline='', encoding='utf-8-sig') as f:
    w = csv.writer(f)
    w.writerow(['id', 'index_track_label', 'crossref_container', 'doi', 'title', 'local_dir', 'pdf_count', 'pdf_files'])
    w.writerows(rows)

(DATA / 'sig2026_tracks.json').write_text(json.dumps(records, ensure_ascii=False, indent=1), encoding='utf-8')

print('INDEXED_PAPERS', len(records))
print('LOCAL_DIRS', len(local))
from collections import Counter
print('TRACKS', dict(Counter(r['track'] for r in records)))
print('CONTAINERS', dict(Counter(c if c else 'EMPTY' for c in containers)))
print('MISSING_LOCAL_DIR', [r['id'] for r in records if r['id'] not in local])
print('DIR_WITHOUT_INDEX', [k for k in local if k not in {r['id'] for r in records}])