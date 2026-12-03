import re, html

p = r'C:/Users/jasperyin/Documents/SiggraphPapers/SIGGRAPH/2026/0002_DreamActor-M2_ Universal Character Image Animation via Spatiotemporal In-Context Learning/paper_full.html'
s = open(p, encoding='utf-8').read()
s = re.sub(r'<script.*?</script>', ' ', s, flags=re.S)
s = re.sub(r'<style.*?</style>', ' ', s, flags=re.S)
s = re.sub(r'<math[^>]*?alttext="(.*?)"[^>]*?>.*?</math>', r' \1 ', s, flags=re.S)
s = re.sub(r'<[^>]+>', ' ', s)
s = html.unescape(s)
s = re.sub(r'[ \t]+', ' ', s)
s = re.sub(r'\n\s*\n+', '\n', s)
out = r'C:/Users/jasperyin/Documents/SiggraphPapers/SIGGRAPH/2026/0002_DreamActor-M2_ Universal Character Image Animation via Spatiotemporal In-Context Learning/paper_text.txt'
open(out, 'w', encoding='utf-8').write(s)
print('LEN=' + str(len(s)))
