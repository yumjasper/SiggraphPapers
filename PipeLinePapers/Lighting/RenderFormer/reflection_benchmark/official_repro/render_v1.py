import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
os.environ.setdefault('ATTN_IMPL', 'sdpa')
os.environ.setdefault('OPENCV_IO_ENABLE_OPENEXR', '1')
import torch

sys.path[:0] = [str(ROOT/'studio/src'), str(ROOT/'deps312')]
import mitsuba as mi
import numpy as np
from PIL import Image
from renderformer import RenderFormerPipeline
from renderformer.cli.infer import _tone_map


def main():
    torch.set_num_threads(4)
    assert torch.cuda.is_available(), torch.__version__
    mi.set_variant('scalar_rgb')
    pipe = RenderFormerPipeline.from_pretrained(ROOT/'weights/v1large', device='cuda', apply_fused_kernels=False)
    for name, tone in [('cbox', 'none'), ('compose-scene', 'none'), ('crystals', 'agx'), ('horse-and-heart', 'agx')]:
        path = HERE/(name+'.h5')
        scene = pipe.load_h5(path)
        out = pipe.render_scene(scene, resolution=512, precision='fp16', first_view_only=True)
        hdr = np.ascontiguousarray(out.hdr[0, 0].float().cpu().numpy())
        assert hdr.shape == (512, 512, 3) and np.isfinite(hdr).all()
        folder = HERE/name
        folder.mkdir(exist_ok=True)
        mi.Bitmap(hdr).write(str(folder/(name+'_view_0.exr')))
        Image.fromarray((_tone_map(hdr, tone)*255).clip(0, 255).astype('uint8')).save(folder/(name+'_view_0.png'))
        print(name, 'triangles', scene.num_triangles, 'min/max', hdr.min(), hdr.max(), flush=True)


if __name__ == '__main__':
    main()
