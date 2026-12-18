# RenderFormer official-example reproduction

The comparison panels show the official published display image, a new local forward pass, and five times the absolute display-image error. `metrics.csv` measures agreement with the authors' display images, not accuracy against a path tracer. PSNR uses unshifted full RGB frames in 8-bit display space. SSIM uses per-channel 11×11 Gaussian windows (sigma 1.5), then averages the valid locations and channels. No resizing, exposure fitting or geometric registration is used. V1 official images are PNG; V2 official images are JPEG.

## Sources and setup

- V1: [Microsoft official gallery](https://microsoft.github.io/renderformer/#gallery), [original static-example launcher](https://github.com/microsoft/RenderFormer/blob/main/render-images.sh) and [V1.1 Swin Large weights](https://huggingface.co/microsoft/renderformer-v1.1-swin-large). The test renders `cbox`, `compose-scene`, `crystals`, and `horse-and-heart` from the repository's maintained copies of the official JSON/OBJ examples; those use the original CLI's default 512 output. `crystals` and `horse-and-heart` use its AgX display mapping; the other two use `none`.
- V2: [authors' project gallery](https://renderformer.github.io/v2/), the published prepared frames and [native 512 weights](https://huggingface.co/RenderFormer/renderformer-v2/tree/main/transformer_512). The repository copies of the `Transparent Torus` and `Displacement Mapped Cornell Cube` reference JPEGs have the same SHA-256 as the project page's images. Their prepared frames are exported by bpy 4.5.10 with the official raw profile at 512 and 4096 spp. The local forward pass uses the published material mappers, Qwen image VAE and `release` execution profile. VAE material encoding happens inside the pipeline on raw H5 maps. V2 uses equivalent masking with PyTorch scaled dot-product attention on Windows; its FP32 toy mask check is not a full end-to-end backend equality test.
- Official pipeline checkout: [RenderFormer Studio b128481](https://github.com/iamNCJ/RenderFormer-Studio/tree/b128481a48a8e77b8dbbd1d4fe68e72615f68ae9). Inference ran on an NVIDIA RTX 5080 at FP16, using PyTorch 2.11.0+cu128 with fused kernels disabled. The PNGs follow official display mappings; normalizing image exposure to improve the score is not part of the procedure. Mitsuba only serializes linear EXR, it does not generate the model images.

## Re-run in the test workspace

From the parent `reflection_benchmark` directory with the installed workspace dependencies and weights:

```powershell
$env:PYTHONPATH=''
python -u official_repro/render_v1.py
$env:BLENDER_BACKEND='CUDA'
$b='cache/blender-4.5.10-windows-x64/4.5/python/bin/python.exe'
& $b -u official_repro/generate_v2.py -- transparent-torus 4096
& $b -u official_repro/generate_v2.py -- displacement-mapped-cornell-cube 4096
python -u official_repro/render_v2.py official_repro/transparent-torus-raw-4096/v2_training_raw.h5 official_repro/displacement-mapped-cornell-cube-raw-4096/v2_training_raw.h5
$env:PYTHONPATH="$PWD/deps312"
python -u official_repro/compare.py
```

The V2 generation tool expects a fresh output directory. The archive does not bundle pretrained weights, Blender, or duplicate prepared-frame assets. Use the source project above for these files. These tests verify the selected demo images only, not generalization to new mirror scenes, recursive mirror tests, or the 2048 checkpoint.
