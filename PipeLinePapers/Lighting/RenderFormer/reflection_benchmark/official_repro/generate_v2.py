import os
from pathlib import Path
import sys
import traceback

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STUDIO = ROOT / 'studio'
sys.path[:0] = [str(STUDIO / 'src'), str(ROOT / 'deps311_torch'), str(ROOT / 'deps311_vision'),
                str(ROOT / 'deps311'), str(ROOT / 'deps_blender_helpers'),
                str(ROOT / 'deps311_extras'), str(ROOT / 'deps311_bpy')]
os.environ.setdefault('RENDERFORMER_BRDF_MAPPER_ROOT', str(ROOT / 'weights'))
os.environ.setdefault('OPENCV_IO_ENABLE_OPENEXR', '1')

try:
    import runpy
    args = sys.argv[sys.argv.index('--') + 1:]
    scene = args[0]
    spp = args[1] if len(args) > 1 else '4096'
    source = STUDIO / 'examples' / 'rf2' / 'scenes' / scene / 'frame'
    sys.argv = ['renderformer', 'data', 'generate', '--prepared-frame', str(source),
                '--profile', str(STUDIO / 'src/renderformer/data/profiles/v2_training_raw.yaml'),
                '--output-dir', str(HERE / (scene + '-raw-' + spp)),
                '--resolution', '512', '--spp', spp,
                '--texture-crop-res', '256', '--texture-target-res', '256', '--texture-size', '32']
    runpy.run_module('renderformer', run_name='__main__')
except Exception:
    traceback.print_exc()
    raise
