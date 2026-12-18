import argparse
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault('ATTN_IMPL', 'sdpa')
os.environ.setdefault('DISABLE_FLEX_COMPILE', '1')
os.environ.setdefault('OPENCV_IO_ENABLE_OPENEXR', '1')

from infer import masked_sdpa, verify_masked_sdpa
import mitsuba as mi
from diffusers import AutoencoderKLQwenImage
import numpy as np
from PIL import Image
from renderformer import RenderFormerV2Pipeline
from renderformer.cli.infer import _tone_map
from renderformer.models import attention
import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('h5', type=Path, nargs='+')
    args = parser.parse_args()
    torch.set_num_threads(4)
    mi.set_variant('scalar_rgb')
    verify_masked_sdpa()
    attention.flex_attention = masked_sdpa
    vae = AutoencoderKLQwenImage.from_pretrained(ROOT/'weights/qwen_vae', local_files_only=True).eval()
    pipe = RenderFormerV2Pipeline.from_pretrained(
        ROOT/'weights/v2', resolution=512, device='cuda', apply_fused_kernels=False,
        load_auxiliary_models=False, environment_encoder=vae, texture_encoder=vae,
        environment_encoder_is_video=True, texture_encoder_is_video=True,
        environment_encoder_dtype=torch.float32, texture_encoder_dtype=torch.float32,
    )
    for path in args.h5:
        name = path.stem if path.stem != 'v2_training_raw' else path.parent.name.split('-raw-')[0]
        scene = pipe.load_h5(path)
        out = pipe.render_scene(scene, resolution=512, precision='fp16', first_view_only=True, execution_profile='release')
        hdr = np.ascontiguousarray(out.hdr[0, 0].float().cpu().numpy())
        assert hdr.shape == (512, 512, 3) and np.isfinite(hdr).all()
        mi.Bitmap(hdr).write(str(HERE/(name+'-local.exr')))
        tone = 'pbr_neutral' if name == 'three-teapots' else 'none'
        Image.fromarray((_tone_map(hdr, tone)*255).clip(0, 255).astype('uint8')).save(HERE/(name+'-local.png'))
        print(name, 'triangles', scene.num_triangles, 'min/max', hdr.min(), hdr.max(), flush=True)


if __name__ == '__main__':
    main()
