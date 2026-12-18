from pathlib import Path
import csv
import numpy as np
from PIL import Image, ImageDraw
import cv2

HERE = Path(__file__).resolve().parent
RF2 = HERE.parent/'studio/examples/rf2/reference/paper'
V1 = {'cbox', 'compose-scene', 'crystals', 'horse-and-heart'}
NAMES = ('cbox', 'compose-scene', 'crystals', 'horse-and-heart', 'transparent-torus', 'displacement-mapped-cornell-cube', 'three-teapots', 'cube-pile')


def ssim(x, y):
    def g(t):
        return cv2.GaussianBlur(t, (11, 11), 1.5)
    a, b = g(x), g(y)
    vx, vy, cov = g(x*x)-a*a, g(y*y)-b*b, g(x*y)-a*b
    c1, c2 = .01**2, .03**2
    m = (2*a*b+c1)*(2*cov+c2) / ((a*a+b*b+c1)*(vx+vy+c2))
    return float(m[5:-5, 5:-5].mean())


def image(p):
    return np.array(Image.open(p).convert('RGB'))


def compare():
    rows = []
    for name in NAMES:
        official = HERE/(name+'-official.png') if name in V1 else RF2/(name+'.jpg')
        local = HERE/name/(name+'_view_0.png') if name in V1 else HERE/(name+'-local.png')
        if not (official.is_file() and local.is_file()):
            continue
        a, b = image(official), image(local)
        assert a.shape == b.shape, (name, a.shape, b.shape)
        error = abs(a.astype('float32')-b)
        mse = float(np.mean((error/255)**2))
        psnr = float(-10*np.log10(mse)) if mse else float('inf')
        similarity = ssim(a.astype('float32')/255, b.astype('float32')/255)
        row = dict(scene=name, model='V1.1 Large' if name in V1 else 'V2 native 512', width=a.shape[1],
                   display_psnr_db=round(psnr, 4), display_ssim=round(similarity, 6),
                   mean_abs_8bit=round(float(error.mean()), 4), p95_abs_8bit=float(np.percentile(error, 95)))
        rows.append(row)
        print(row)
        canvas = Image.new('RGB', (1556, 596), (20, 22, 26))
        draw = ImageDraw.Draw(canvas)
        draw.text((6, 6), f'{name} | {row["model"]} | 512 x 512 | PSNR {psnr:.2f} dB | SSIM {similarity:.4f}', fill='white', font_size=22)
        diff = np.clip(error*5, 0, 255).astype('uint8')
        for i, (pixels, label) in enumerate(zip((a, b, diff), ('Official published image', 'Local checkpoint inference', 'Absolute difference x5'))):
            x = 4 + i*518
            draw.text((x, 39), label, fill='white', font_size=18)
            canvas.paste(Image.fromarray(pixels), (x, 74))
        canvas.save(HERE/(name+'-comparison.png'))
    if not rows:
        raise RuntimeError('No matched pairs')
    with (HERE/'metrics.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    compare()
