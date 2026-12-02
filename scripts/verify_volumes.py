import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
recs = json.loads((DATA / 'sig2026_tracks.json').read_text(encoding='utf-8'))
HEAD = {'User-Agent': 'Archive/1.0 (mailto:noreply@example.com)'}


def meta(rec):
    doi = rec['doi']
    for _ in range(4):
        try:
            r = requests.get('https://api.crossref.org/works/' + doi, timeout=30, headers=HEAD)
            if r.status_code == 200:
                m = r.json()['message']
                return {'id': rec['id'], 'label': rec['track'], 'doi': doi,
                        'volume': m.get('volume'), 'issue': m.get('issue'),
                        'container': ' | '.join(m.get('container-title') or [])}
            time.sleep(2)
        except Exception:
            time.sleep(2)
    return {'id': rec['id'], 'label': rec['track'], 'doi': doi, 'volume': None, 'issue': None, 'container': ''}


with ThreadPoolExecutor(max_workers=4) as pool:
    out = list(pool.map(meta, recs))

(DATA / 'sig2026_crossref_meta.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')

from collections import Counter
print('LABEL_CONTAINER', dict(Counter((r['label'], 'TOG' if 'Transactions' in r['container'] else ('CONF' if 'Proceedings' in r['container'] else 'EMPTY')) for r in out)))
print('SIGTOG_VOLISSUE', dict(Counter((r['volume'], r['issue']) for r in out if r['label'] == 'SIG/TOG')))
print('TOG_VOLISSUE', dict(Counter((r['volume'], r['issue']) for r in out if r['label'] == 'TOG')))
print('SIG_VOLISSUE', dict(Counter((r['volume'], r['issue']) for r in out if r['label'] == 'SIG')))