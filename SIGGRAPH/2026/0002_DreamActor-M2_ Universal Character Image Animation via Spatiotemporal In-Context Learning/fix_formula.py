p = r'C:/Users/jasperyin/Documents/SiggraphPapers/SIGGRAPH/2026/0002_DreamActor-M2_ Universal Character Image Animation via Spatiotemporal In-Context Learning/DreamActor-M2_中文精读.md'
s = open(p, encoding='utf-8').read()

old = '```\nD = { (V_o, I_ref, V_src) }\n```'
new = ('$$\n'
       '\\mathcal{D}=\\left\\{\\left(\\mathbf{V}_o,I_{\\mathrm{ref}},'
       '\\mathbf{V}_{\\mathrm{src}}\\right)\\right\\}\n'
       '\\tag{4}\n'
       '$$')
print('found old:', old in s)
if old in s:
    s = s.replace(old, new, 1)

s = s.replace('模型优化：以 V_o 作驱动视频、I_ref = V_src[0] 作参考图，构成数据集',
              '模型优化：以 $\\mathbf{V}_o$ 作驱动视频、$I_{\\mathrm{ref}}=\\mathbf{V}_{\\mathrm{src}}[0]$ 作参考图，构成数据集（Eq. 4）：', 1)
s = s.replace('每个三元组监督模型从 (V_o, I_ref) 重建 V_src。',
              '每个三元组监督模型从 $(\\mathbf{V}_o,I_{\\mathrm{ref}})$ 重建 $\\mathbf{V}_{\\mathrm{src}}$。', 1)

open(p, 'w', encoding='utf-8').write(s)
print('done, length=', len(s))
