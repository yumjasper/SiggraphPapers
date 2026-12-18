from pathlib import Path
import argparse
import os
import sys
import time
import json

os.environ.setdefault('ATTN_IMPL', 'sdpa')
os.environ.setdefault('DISABLE_FLEX_COMPILE', '1')
os.environ.setdefault('OPENCV_IO_ENABLE_OPENEXR', '1')
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'deps312'))
sys.path.insert(0, str(ROOT / 'studio' / 'src'))
import numpy as np
import h5py
import cv2
from scene import OUT, ROUGHNESS, geometry, material_arrays, camera_matrix, FOV


def masked_sdpa(q, k, v, block_mask):
    from torch.nn.attention.flex_attention import create_mask
    keep = create_mask(block_mask.mask_mod, q.shape[0], 1, q.shape[-2], k.shape[-2],
                       device=q.device)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=keep, dropout_p=0.)


def verify_masked_sdpa():
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention
    torch.manual_seed(5)
    def allowed(b, h, q, k):
        return (k == 0) | ((q-k).abs() <= 4)
    q, k, v = (torch.randn(1, 2, 32, 16) for _ in range(3))
    mask = create_block_mask(allowed, 1, None, 32, 32, device='cpu')
    eager = flex_attention(q, k, v, block_mask=mask)
    dense = masked_sdpa(q, k, v, mask)
    torch.testing.assert_close(eager, dense, atol=3e-6, rtol=3e-5)
    print('Masked SDPA versus original FlexAttention (FP32 test): max abs',
          (eager-dense).abs().max().item(), flush=True)


def make_rf2_inputs(pipe):
    from renderformer.models.material import DiffuseSpecularToLatent
    mapper = DiffuseSpecularToLatent.from_pretrained(ROOT/'weights'/'diffspec_mapper', strict=True).eval()
    for roughness in ROUGHNESS:
        triangles, normals, ids, materials = geometry(roughness)
        names, inverse = np.unique(ids, return_inverse=True)
        params, light = material_arrays(names, materials)
        with torch.inference_mode():
            latent = mapper(torch.from_numpy(params))
            raw = torch.cat([latent, torch.tensor([[0.,0.,1.]]).expand(len(names),3),
                             torch.from_numpy(light), torch.zeros((len(names),1))], dim=1)
            raw = raw.to(torch.float16).to(torch.float32)[:, :, None, None].expand(-1,-1,32,32).contiguous()
            encoded = pipe.encode_texture(raw, dtype=torch.float32).cpu().numpy()[inverse]
        with h5py.File(OUT/f'r{roughness:.2f}_rf2.h5', 'w') as f:
            fields = dict(triangles=triangles, vn=normals, c2w=camera_matrix()[None],
                          fov=np.array([FOV],np.float32), texture=encoded.astype(np.float16),
                          light_strength=light[inverse].astype(np.float16))
            for name,value in fields.items():
                f.create_dataset(name, data=value, compression='lzf')
        print(f'roughness={roughness:.2f}: RF2 input {encoded.shape}', flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('version', choices=('v1','v2'))
    p.add_argument('--resolution', type=int, default=512)
    p.add_argument('--control', type=Path)
    args = p.parse_args()
    torch.set_num_threads(4)
    assert torch.cuda.is_available(), torch.__version__
    print('Torch', torch.__version__, torch.cuda.get_device_name(0), flush=True)
    from renderformer import RenderFormerPipeline, RenderFormerV2Pipeline
    from renderformer.models import attention
    weight = ROOT/'weights'/args.version
    if args.version == 'v1':
        pipe = RenderFormerPipeline.from_pretrained(weight, device='cuda', apply_fused_kernels=False)
    else:
        from diffusers import AutoencoderKLQwenImage
        verify_masked_sdpa()
        attention.flex_attention = masked_sdpa
        checkpoint = ROOT/'weights'/'qwen_vae'
        vae = AutoencoderKLQwenImage.from_pretrained(checkpoint, local_files_only=True).eval()
        pipe = RenderFormerV2Pipeline.from_pretrained(
            weight, resolution=args.resolution, device='cuda', apply_fused_kernels=False,
            load_auxiliary_models=False, environment_encoder=vae, texture_encoder=vae,
            environment_encoder_is_video=True, texture_encoder_is_video=True,
            environment_encoder_dtype=torch.float32, texture_encoder_dtype=torch.float32,
        )
        make_rf2_inputs(pipe)
    if args.control:
        if args.version != 'v1':
            raise ValueError('The Cornell Box positive control is in V1 format')
        output = pipe.render_scene(pipe.load_h5(args.control), resolution=args.resolution, precision='fp16')
        img = output.hdr[0,0].detach().float().cpu().numpy()
        assert np.isfinite(img).all()
        np.save(args.control.with_suffix('.npy'), img)
        print('Official Cornell Box', {'min':float(img.min()), 'mean':float(img.mean()), 'max':float(img.max())})
        return
    input_suffix = {'v1':'rf1', 'v2':'rf2'}[args.version]
    stats = []
    for roughness in ROUGHNESS:
        path = OUT/f'r{roughness:.2f}_{input_suffix}.h5'
        scene = pipe.load_h5(path)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.perf_counter()
        output = pipe.render_scene(scene, resolution=args.resolution, precision='fp16')
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        img = np.ascontiguousarray(output.hdr[0, 0].detach().float().cpu().numpy())
        assert img.shape == (args.resolution,args.resolution,3) and np.isfinite(img).all(), img.shape
        np.save(OUT/f'r{roughness:.2f}_{args.version}.npy', img)
        import mitsuba as mi
        mi.set_variant('scalar_rgb')
        mi.Bitmap(img).write(str(OUT/f'r{roughness:.2f}_{args.version}.exr'))
        row = dict(roughness=roughness, seconds=seconds, triangles=scene.num_triangles,
                   max_allocated_gib=round(torch.cuda.max_memory_allocated()/2**30,3),
                   min=float(img.min()), max=float(img.max()), mean=float(img.mean()))
        stats.append(row)
        print(args.version, row, flush=True)
    (OUT/f'{args.version}_run.json').write_text(json.dumps(stats,indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
