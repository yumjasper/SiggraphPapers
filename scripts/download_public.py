import concurrent.futures as cf
import hashlib
import json
import re
import threading
import time
from pathlib import Path
from urllib.parse import urljoin, urlparse, unquote
import requests
from bs4 import BeautifulSoup
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
DATA.mkdir(exist_ok=True)
INDEX = DATA / 'indexes'
INDEX.mkdir(exist_ok=True)
LOCK = threading.Lock()
LOG = DATA / 'download_log.jsonl'
MAX_FILE = 1024 * 1024 * 1024
FILE_EXT = {'.pdf', '.mp4', '.mov', '.webm', '.zip', '.pptx', '.bib', '.tar', '.gz'}
HEADERS = {'User-Agent': 'Mozilla/5.0 (compatible; PersonalResearchArchive/1.0)'}

def record(obj):
    with LOCK:
        with LOG.open('a', encoding='utf-8') as f:
            f.write(json.dumps(obj, ensure_ascii=False) + '\n')

def safe(text):
    return re.sub(r'[^a-zA-Z0-9._ -]', '_', text).strip(' .')[:95] or 'resource'

def normalize(url):
    if 'arxiv.org/abs/' in url:
        return url.replace('/abs/', '/pdf/').split('#')[0]
    return url.split('#')[0]

def fetch_file(url, folder):
    url = normalize(url)
    suffix = Path(urlparse(url).path).suffix.lower()
    if 'arxiv.org/pdf/' in url:
        suffix = '.pdf'
    if suffix not in FILE_EXT:
        return False
    name = safe(unquote(Path(urlparse(url).path).name))
    if not name.lower().endswith(suffix):
        name += suffix
    target = folder / (hashlib.sha256(url.encode()).hexdigest()[:10] + '_' + name)
    if target.exists() and target.stat().st_size:
        record({'url': url, 'status': 'existing', 'path': str(target.relative_to(ROOT))})
        return True
    temp = target.with_suffix(target.suffix + '.part')
    try:
        start = time.monotonic()
        with requests.get(url, headers=HEADERS, timeout=(12, 25), stream=True) as r:
            r.raise_for_status()
            if any(x in r.headers.get('Content-Type', '').lower() for x in ('text/html', 'application/xhtml')):
                raise ValueError('HTML/login page instead of file')
            size = 0
            with temp.open('wb') as f:
                for chunk in r.iter_content(131072):
                    if not chunk:
                        continue
                    if size == 0 and suffix == '.pdf' and b'%PDF-' not in chunk[:1024]:
                        raise ValueError('Invalid PDF signature')
                    size += len(chunk)
                    if size > MAX_FILE or time.monotonic() - start > 180:
                        raise ValueError('Safety limit: 1 GiB per file / 180 seconds')
                    f.write(chunk)
            if size == 0:
                raise ValueError('Empty response')
        temp.replace(target)
        record({'url': url, 'status': 'downloaded', 'bytes': size, 'path': str(target.relative_to(ROOT))})
        return True
    except Exception as e:
        temp.unlink(missing_ok=True)
        record({'url': url, 'status': 'failed', 'reason': str(e)[:250], 'folder': str(folder.relative_to(ROOT))})
        return False

def process(paper):
    folder = ROOT / paper['conference'] / str(paper['year']) / (paper['id'] + '_' + safe(paper['title']))
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'links.json').write_text(json.dumps(paper, ensure_ascii=False, indent=2), encoding='utf-8')
    seen = set()
    downloaded = 0
    pages = []
    for item in paper['links']:
        u = normalize(item['url'])
        if u in seen:
            continue
        seen.add(u)
        if Path(urlparse(u).path).suffix.lower() in FILE_EXT or 'arxiv.org/pdf/' in u:
            downloaded += int(fetch_file(u, folder))
        elif 'acm.org' not in urlparse(u).netloc and 'youtube' not in u and 'youtu.be' not in u and 'github.com' not in u:
            pages.append(u)
    for u in pages[:4]:
        try:
            r = requests.get(u, headers=HEADERS, timeout=(10, 20))
            r.raise_for_status()
            if 'text/html' not in r.headers.get('Content-Type', ''):
                continue
            soup = BeautifulSoup(r.content, 'html.parser')
            page_id = hashlib.sha256(u.encode()).hexdigest()[:10]
            (folder / (page_id + '_page.html')).write_bytes(r.content)
            candidates = []
            for a in soup.select('a[href], video[src], source[src]'):
                link = normalize(urljoin(r.url, a.get('href') or a.get('src')))
                ext = Path(urlparse(link).path).suffix.lower()
                if link not in seen and (ext in FILE_EXT or 'arxiv.org/pdf/' in link):
                    seen.add(link)
                    candidates.append(link)
            for link in candidates[:15]:
                downloaded += int(fetch_file(link, folder))
        except Exception as e:
            record({'url': u, 'status': 'page_failed', 'reason': str(e)[:250], 'folder': str(folder.relative_to(ROOT))})
    record({'status': 'paper_processed', 'id': paper['id'], 'conference': paper['conference'], 'year': paper['year'], 'title': paper['title'], 'files_available': downloaded})
    return downloaded

def main():
    papers = []
    sources = []
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, channel='msedge')
        page = browser.new_page()
        home = 'https://kesen.realtimerendering.com/'
        page.goto(home, wait_until='domcontentloaded', timeout=60000)
        soup = BeautifulSoup(page.content(), 'html.parser')
        entries = []
        for a in soup.select('a[href]'):
            label = a.get_text(' ', strip=True)
            m = re.fullmatch(r'SIGGRAPH( Asia)? (2024|2025|2026)', label)
            if m:
                entries.append(('SIGGRAPH_Asia' if m.group(1) else 'SIGGRAPH', int(m.group(2)), urljoin(home, a['href'])))
        if len(entries) != 6:
            raise RuntimeError(f'Expected six edition links; found {len(entries)}')
        for conf, year, u in entries:
            u = u.replace('https://www.realtimerendering.com/kesen/', home)
            try:
                response = page.goto(u, wait_until='domcontentloaded', timeout=60000)
                if not response or response.status != 200:
                    raise ValueError('Index HTTP status not 200')
                html = page.content()
                (INDEX / f'{conf}_{year}.html').write_text(html, encoding='utf-8')
                soup = BeautifulSoup(html, 'html.parser')
                count = 0
                for dt in soup.select('dt'):
                    title_node = dt.find('b') or dt.find('strong')
                    if not title_node:
                        continue
                    title = title_node.get_text(' ', strip=True)
                    if not title or title.startswith('**'):
                        continue
                    count += 1
                    dd = dt.find_next_sibling('dd')
                    links = []
                    for a in dt.select('a[href]'):
                        if not a['href'].strip():
                            continue
                        img = a.find('img')
                        links.append({'kind': img.get('alt', '') if img else a.get_text(' ', strip=True), 'url': urljoin(u, a['href'])})
                    papers.append({'id': f'{count:04d}', 'conference': conf, 'year': year, 'title': title, 'authors': dd.get_text(' ', strip=True) if dd else '', 'index_url': u, 'links': links})
                sources.append({'conference': conf, 'year': year, 'url': u, 'indexed_papers': count, 'complete_official_inventory': False})
                print(f'INDEX {conf} {year}: {count}', flush=True)
            except Exception as e:
                sources.append({'conference': conf, 'year': year, 'url': u, 'error': str(e)})
        official = [('SA2026_submission', 'https://asia.siggraph.org/2026/submissions/technical-papers/'), ('SA2027_announcement', 'https://asia.siggraph.org/2026/about-the-event/siggraph-asia-2027/'), ('author_instructions', 'https://www.siggraph.org/learn/instructions-authors'), ('SIGGRAPH2027_submission', 'https://s2027.siggraph.org/submit-to-siggraph/')]
        for name, u in official:
            try:
                r = page.goto(u, wait_until='domcontentloaded', timeout=45000)
                if not r or r.status != 200:
                    raise ValueError('Blocked official page')
                (INDEX / (name + '.html')).write_text(page.content(), encoding='utf-8')
                (INDEX / (name + '.txt')).write_text(page.locator('body').inner_text(), encoding='utf-8')
                print('OFFICIAL', name, 'saved', flush=True)
            except Exception as e:
                record({'url': u, 'status': 'official_page_failed', 'reason': str(e)[:250]})
        browser.close()
    (DATA / 'papers.json').write_text(json.dumps(papers, ensure_ascii=False, indent=2), encoding='utf-8')
    (DATA / 'sources.json').write_text(json.dumps(sources, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'DOWNLOADING {len(papers)} indexed papers', flush=True)
    total = 0
    with cf.ThreadPoolExecutor(max_workers=8) as pool:
        for n, files in enumerate(pool.map(process, papers), 1):
            total += files
            if n % 20 == 0:
                print(f'PROGRESS {n}/{len(papers)}, files={total}', flush=True)
    summary = {'indexed_papers': len(papers), 'successful_file_links': total, 'status': 'finished_public_index_pass', 'all_conference_materials_downloaded': False, 'limitations': ['Third-party index is not an official exhaustive inventory', 'SIGGRAPH Asia 2026 index may be incomplete', 'Code hosting and streaming videos are links only', 'Files over 1 GiB and downloads over 180 seconds skipped', 'Courses, Art Papers, Posters and other programs not exhaustively crawled', 'No authentication, payment or access-control bypass']}
    (DATA / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False), flush=True)

if __name__ == '__main__':
    main()
