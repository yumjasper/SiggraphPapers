import argparse
import csv
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from infer import h5py, torch, np, masked_sdpa, verify_masked_sdpa
import scene as setup
from measure import BANDS, sampling_map, profile, stripe_levels, crop_box, tone
from PIL import Image, ImageDraw

MODES = ('original', 'inward_walls', 'retessellated')
ROUGH = 0.03
GEOMETRY = setup.geometry
SOURCE = ROOT / 'main_results'


def mesh(mode, roughness):
    tr, vn, ids, mats = GEOMETRY(roughness)
    if mode != 'original':
        side = np.isin(ids, ('side_l', 'side_r'))
        tr[side] = tr[side][:, [0, 2, 1], :]
        vn[side] *= -1
    if mode != 'retessellated':
        return tr, vn, ids, mats, np.arange(len(tr))

    triangles, normals, names, original_index = [], [], [], []

    def rectangle(name, origin, u, v):
        o, u, v = map(np.asarray, (origin, u, v))
        normal = np.cross(u, v)
        normal = normal / np.linalg.norm(normal)
        triangles.extend(((o, o + u, o + u + v), (o, o + u + v, o + v)))
        normals.extend(([normal] * 3, [normal] * 3))
        names.extend((name, name))
        original_index.extend([int(np.flatnonzero(ids == name)[0])] * 2)

    rectangle('mirror', (-.55, -.76, 0), (1.1, 0, 0), (0, 1.16, 0))
    rectangle('wall', (-.55, .4, 0), (1.1, 0, 0), (0, 0, .57))
    rectangle('side_l', (-.55, -.76, 0), (0, 1.16, 0), (0, 0, .57))
    rectangle('side_r', (.55, .4, 0), (0, -1.16, 0), (0, 0, .57))
    for left, right, cycles in BANDS:
        width = (right - left) / (2 * cycles)
        for i in range(2 * cycles):
            rectangle('dark' if i % 2 else 'bright',
                      (left + i * width, setup.BOARD_Y, setup.Z0),
                      (width, 0, 0), (0, 0, setup.Z1 - setup.Z0))
    index = int(np.flatnonzero(ids == 'light')[0])
    triangles.append(tr[index])
    normals.append(vn[index])
    names.append('light')
    original_index.append(index)
    return (np.asarray(triangles, np.float32), np.asarray(normals, np.float32),
            np.asarray(names), mats, np.asarray(original_index))


def model_inputs(version):
    with h5py.File(SOURCE / f'r{ROUGH:.2f}_rf{1 if version == "v1large" else 2}.h5') as f:
        fields = {name: f[name][:] for name in f if name not in ('triangles', 'vn')}
    for mode in MODES:
        tr, vn, _, _, select = mesh(mode, ROUGH)
        out = HERE / f'{mode}_{version}.h5'
        with h5py.File(out, 'w') as f:
            for k, value in dict(fields, triangles=tr, vn=vn).items():
                if k in ('texture', 'light_strength'):
                    value = value[select]
                f.create_dataset(k, data=value, compression='lzf')
        yield mode, out


def infer_models():
    from renderformer import RenderFormerPipeline, RenderFormerV2Pipeline
    from renderformer.models import attention
    from diffusers import AutoencoderKLQwenImage
    import gc
    torch.set_num_threads(4)
    assert torch.cuda.is_available()
    for version in ('v1large', 'v2'):
        if version == 'v1large':
            pipe = RenderFormerPipeline.from_pretrained(ROOT / 'weights' / version,
                                                       device='cuda', apply_fused_kernels=False)
        else:
            verify_masked_sdpa()
            attention.flex_attention = masked_sdpa
            vae = AutoencoderKLQwenImage.from_pretrained(ROOT / 'weights/qwen_vae', local_files_only=True).eval()
            pipe = RenderFormerV2Pipeline.from_pretrained(
                ROOT / 'weights' / version, resolution=512, device='cuda', apply_fused_kernels=False,
                load_auxiliary_models=False, environment_encoder=vae, texture_encoder=vae,
                environment_encoder_is_video=True, texture_encoder_is_video=True,
                environment_encoder_dtype=torch.float32, texture_encoder_dtype=torch.float32)
        for mode, path in model_inputs(version):
            s = pipe.load_h5(path)
            output = pipe.render_scene(s, resolution=512, precision='fp16', first_view_only=True)
            hdr = output.hdr[0, 0].float().cpu().numpy()
            assert hdr.shape == (512, 512, 3) and np.isfinite(hdr).all()
            np.save(HERE / f'{mode}_{version}.npy', hdr)
            print(version, mode, s.num_triangles, 'triangles', flush=True)
            del output, s
        del pipe
        gc.collect()
        torch.cuda.empty_cache()


def references(spp):
    for mode in MODES[1:]:
        folder = HERE / mode
        folder.mkdir(exist_ok=True)
        setup.OUT = folder
        setup.geometry = lambda r: mesh(mode, r)[:4]
        setup.render_reference(ROUGH, 512, spp)


def report():
    original_ref = np.load(SOURCE / f'r{ROUGH:.2f}_reference.npy')
    exposure = 3.06470673123469
    labels = ('Mitsuba', 'V1 Base', 'V1.1 Large', 'V2 512')
    crop = Image.new('RGB', (1570, 330 * len(MODES)), (23, 25, 29))
    draw = ImageDraw.Draw(crop)
    rows = []
    for j, mode in enumerate(MODES):
        ref = original_ref if mode == 'original' else np.load(HERE / mode / f'r{ROUGH:.2f}_reference.npy')
        models = [(labels[0], ref)]
        if mode == 'original':
            models.append((labels[1], np.load(SOURCE / f'r{ROUGH:.2f}_v1.npy')))
        models.extend([(label, np.load(HERE / f'{mode}_{key}.npy')) for label, key in zip(labels[2:], ('v1large', 'v2'))])
        draw.text((7, j * 330 + 3), mode, fill='white', font_size=21)
        for label, img in models:
            k = labels.index(label)
            x = 7 + 390 * k
            y = j * 330 + 32
            draw.text((x, y), label + '   direct / mirror', fill='white', font_size=16)
            for part, sign in (('direct', 1), ('mirror', -1)):
                view = tone(img, exposure).crop(crop_box(512, sign))
                view = view.resize((376, round(view.height * 376 / view.width)), Image.Resampling.NEAREST)
                crop.paste(view, (x, y + (24 if sign == 1 else 155)))
                for left, right, cycles in BANDS:
                    maps = sampling_map(left, right, sign, 512)
                    r, t = profile(ref, maps), profile(img, maps)
                    w, b = stripe_levels(t, cycles)
                    rw, rb = stripe_levels(r, cycles)
                    assert rw > rb
                    contrast = 100*((w-b)/(w+b))/((rw-rb)/(rw+rb)) if w+b > 1e-8 else float('nan')
                    corr = float(np.corrcoef(r, t)[0, 1]) if t.std() > 1e-12 else float('nan')
                    rows.append(dict(mode=mode, model=label, region=part, cycles=cycles,
                                     contrast=round(contrast, 3), r=round(corr, 4)))
        previous = np.load(SOURCE / f'r{ROUGH:.2f}_v2.npy')
        if mode == 'original':
            delta = previous - models[-1][1]
            print('Original V2 rerun delta (max, mean absolute):', abs(delta).max(), abs(delta).mean())
        else:
            print(mode, 'reference ms error vs fixed walls', np.mean((ref - (fixed_ref if j > 1 else ref)) ** 2))
            if j == 1:
                fixed_ref = ref
    crop.save(HERE / 'stripe_controls.png')
    with (HERE / 'metrics.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for mode in MODES:
        for label in labels[1:]:
            group = [r for r in rows if r['mode'] == mode and r['model'] == label]
            if group:
                print(mode, label, [r['contrast'] for r in group], [r['r'] for r in group])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('infer', 'reference', 'report'))
    parser.add_argument('--spp', type=int, default=256)
    args = parser.parse_args()
    if args.action == 'infer':
        infer_models()
    elif args.action == 'reference':
        references(args.spp)
    else:
        report()
