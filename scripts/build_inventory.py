import json
import re
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'

def key(title):
    return re.sub(r'[^a-z0-9]', '', title.lower())

def get_edition(args):
    conf, year = args
    slug = 'siggraph-asia' if conf == 'SIGGRAPH_Asia' else 'siggraph'
    url = f'https://jiongchen.github.io/{slug}-{year}-technical-papers'
    result = {'conference': conf, 'year': year, 'source': url, 'papers': []}
    try:
        r = requests.get(url, timeout=40)
        r.raise_for_status()
        (DATA / 'indexes' / f'{conf}_{year}_sessions.html').write_bytes(r.content)
        s = BeautifulSoup(r.content, 'html.parser')
        for a in s.select('a.conference-paper-title'):
            title = ''.join(str(x) for x in a.contents if isinstance(x, str)).strip()
            parent = a.find_parent('li')
            authors = parent.select_one('.conference-paper-authors')
            section = a.find_parent('section')
            heading = section.find('h3') if section else None
            result['papers'].append({'title': title, 'doi_url': a.get('href', ''), 'authors': authors.get_text(' ', strip=True) if authors else '', 'session': heading.get_text(' ', strip=True) if heading else ''})
    except Exception as e:
        result['error'] = str(e)
    return result

def main():
    downloaded_index = json.loads((DATA / 'papers.json').read_text(encoding='utf-8'))
    editions = [('SIGGRAPH', y) for y in (2024, 2025, 2026)] + [('SIGGRAPH_Asia', y) for y in (2024, 2025, 2026)]
    with ThreadPoolExecutor(max_workers=6) as pool:
        inventory = list(pool.map(get_edition, editions))
    by_edition = {}
    for p in downloaded_index:
        by_edition.setdefault((p['conference'], p['year']), {})[key(p['title'])] = p
    rows = ['# 2024–2026 SIGGRAPH / SIGGRAPH Asia 资料目录', '', '此目录是两个第三方来源的交叉清单，不代表官方全部节目或所有论文已经下载。', '', '|会议|年份|会话目录论文数|公开下载索引条目数|会话目录未匹配条目数|', '|---|---:|---:|---:|---:|']
    for edition in inventory:
        lookup = by_edition.get((edition['conference'], edition['year']), {})
        unmatched = 0
        for paper in edition['papers']:
            found = lookup.get(key(paper['title']))
            paper['public_index_match'] = found['id'] if found else None
            if not found:
                unmatched += 1
        rows.append(f"|{edition['conference']}|{edition['year']}|{len(edition['papers'])}|{len(lookup)}|{unmatched}|")
    rows += ['', '正文、附录和直接链接视频按会议/年份/论文存放。', '项目网页保存为 HTML 快照；这不保证网页图片和脚本可离线运行。', '代码仓库、流媒体视频、外部大型数据集保留在线链接，尚未完整镜像。', 'Courses、Art Papers、Posters、Talks 等其他节目尚未完成全量归档。', '超过 1 GiB 的单文件或超过 180 秒的下载被跳过。', '失败网址与原因见 download_log.jsonl；最终批次统计见 summary.json。', '再次运行 python download_public.py 可跳过已下载文件并重试失败项。', '', '## 会话目录', '']
    for edition in inventory:
        rows += [f"### {edition['conference']} {edition['year']}", '', f"来源：[{edition['source']}]({edition['source']})", '']
        for paper in edition['papers']:
            rows.append(f"- [{paper['title']}]({paper['doi_url']})，会话：{paper['session']}，公开索引匹配：{paper['public_index_match'] or '待补齐'}")
        rows.append('')
    (DATA / 'inventory.json').write_text(json.dumps(inventory, ensure_ascii=False, indent=2), encoding='utf-8')
    (DATA / 'ARCHIVE_STATUS.md').write_text('\n'.join(rows), encoding='utf-8')
    print('\n'.join(rows[:15]))

if __name__ == '__main__':
    main()
