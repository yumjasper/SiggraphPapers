import csv
import json
import numpy as np
import cv2
from PIL import Image, ImageDraw
from scene import OUT, ROUGHNESS, BANDS, BOARD_Y, Z0, Z1, FOV, camera_matrix

LUMA = np.array([.2126,.7152,.0722], np.float32)
COLS = [('reference','Mitsuba reference'),('v1','RenderFormer V1 Base'),
        ('v2','RenderFormer V2 512'),('rfpp','RenderFormer++')]


def project(points, size):
    m = camera_matrix()
    q = (np.asarray(points) - m[:3,3]) @ m[:3,:3]
    tan = np.tan(np.deg2rad(FOV)*.5)
    return (q[...,:2] / (-q[...,2,None]*tan) * [1,-1] + 1) * (.5*size) - .5


def sampling_map(left, right, sign, image_size):
    x,z = np.meshgrid(np.linspace(left,right,384,endpoint=False)+(right-left)/768,
                      np.linspace(Z0+.03,Z1-.03,24))
    points = np.stack((x,np.full_like(x,BOARD_Y),z*sign),axis=-1)
    ij = project(points, image_size)
    return ij[:,:,0].astype(np.float32),ij[:,:,1].astype(np.float32)


def profile(img, maps):
    sample = cv2.remap(img @ LUMA, *maps, interpolation=cv2.INTER_LINEAR)
    return sample.mean(axis=0).astype(np.float64)


def stripe_levels(y, cycles):
    phase = (np.arange(y.size)+.5)*cycles/y.size % 1.
    white = (phase>.125) & (phase<.375)
    black = (phase>.625) & (phase<.875)
    return float(y[white].mean()), float(y[black].mean())


def tone(rgb, exposure):
    z = np.maximum(rgb*exposure,0.)
    z = z/(1+z)
    z = np.where(z<=.0031308,12.92*z,1.055*z**(1/2.4)-.055)
    return Image.fromarray(np.uint8(np.clip(z*255+.5,0,255)))


def crop_box(n,sign):
    xy = project([(x,BOARD_Y,z*sign) for x in (-.45,.45) for z in (Z0,Z1)],n)
    x0,y0 = np.floor(xy.min(axis=0)-4).astype(int)
    x1,y1 = np.ceil(xy.max(axis=0)+5).astype(int)
    return x0,y0,x1,y1


def run():
    rows, images = [], {}
    for rough in ROUGHNESS:
        template = OUT/f'r{rough:.2f}_reference.npy'
        ref = np.load(template)
        n = ref.shape[0]
        images[rough] = {}
        for key, label in COLS:
            path = OUT/f'r{rough:.2f}_{key}.npy'
            if not path.is_file():
                continue
            img = np.load(path)
            assert img.shape == ref.shape and np.isfinite(img).all()
            images[rough][key] = img
            for part, sign in (('direct',1),('reflection',-1)):
                for l,r,cycles in BANDS:
                    maps = sampling_map(l,r,sign,n)
                    ref_y, test_y = profile(ref,maps),profile(img,maps)
                    white, black = stripe_levels(test_y,cycles)
                    ref_white, ref_black = stripe_levels(ref_y,cycles)
                    amp, ref_amp = white-black, ref_white-ref_black
                    assert ref_amp > 0, (rough,part,cycles,ref_amp)
                    corr = float(np.corrcoef(ref_y,test_y)[0,1]) if test_y.std()>1e-12 else float('nan')
                    norm = (amp/(white+black))/(ref_amp/(ref_white+ref_black)) if white+black>1e-8 else float('nan')
                    rows.append(dict(roughness=rough,model=key,region=part,cycles=cycles,
                                     linear_delta=amp,reference_delta=ref_amp,
                                     retained_percent=100*amp/ref_amp,
                                     normalized_retained_percent=100*norm,profile_r=corr))
    with (OUT/'stripe_metrics.csv').open('w',encoding='utf-8',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    ex = 1.5/max(float(np.quantile(images[ROUGHNESS[0]]['reference'] @ LUMA,.92)), 1e-6)
    (OUT/'display.json').write_text(json.dumps(dict(multiplier=ex,tone='Reinhard then sRGB'),indent=2))
    for rough, models in images.items():
        for key,img in models.items():
            tone(img,ex).save(OUT/f'r{rough:.2f}_{key}.png')
        n = models['reference'].shape[0]
        direct, reflect = crop_box(n,1),crop_box(n,-1)
        cell, gap, top, nfull = 520, 14, 72, 500
        width = 20+len(COLS)*(cell+gap)
        board = Image.new('RGB',(width, 1190),(24,25,29))
        draw = ImageDraw.Draw(board)
        draw.text((16,12),f'Fine stripes in a floor mirror | roughness {rough:.2f} | 512 x 512 | identical exposure',fill='white',font_size=23)
        for i,(key,name) in enumerate(COLS):
            left = 16+i*(cell+gap)
            draw.text((left,47),name,fill='white',font_size=20)
            if key not in models:
                draw.text((left+18,105),'Not run: no public checkpoint found',fill=(198,198,198),font_size=17)
                continue
            im = tone(models[key],ex)
            board.paste(im.resize((nfull,nfull),Image.Resampling.LANCZOS),(left,top))
            for box,label,y in ((direct,'Direct view',top+nfull+13),(reflect,'Mirror view',top+nfull+300)):
                a = im.crop(box)
                scale = min(nfull/a.width,248/a.height)
                a = a.resize((round(a.width*scale),round(a.height*scale)),Image.Resampling.NEAREST)
                draw.text((left,y),label+'  (2 / 4 / 8 cycles)',fill='white',font_size=18)
                board.paste(a,(left,y+29))
        board.crop((0,0,width,1163)).save(OUT/f'r{rough:.2f}_comparison.png')
    for row in rows:
        print(f"{row['roughness']:.2f} {row['model']:9} {row['region']:10} {row['cycles']:2} cycles: {row['retained_percent']:6.1f}%   r={row['profile_r']:.2f}")


if __name__ == '__main__':
    run()
