from pathlib import Path
import argparse
import os
import numpy as np

ROOT = Path(__file__).resolve().parent
PILOT = os.environ.get('RF_PILOT') == '1'
OUT = ROOT / ('results' if PILOT else 'main_results')
CAMERA = (0., -1.65, .69)
TARGET = (0., -.01, .025)
UP = (0., 0., 1.)
FOV = 39.
ROUGHNESS = (.03, .12)
BANDS = ((-.45, -.15, 2), (-.15, .15, 4), (.15, .45, 8))
BOARD_Y, Z0, Z1 = .398, .13, .43
BOARD_R = .77


def camera_matrix():
    back = np.subtract(CAMERA, TARGET)
    back /= np.linalg.norm(back)
    right = np.cross(UP, back)
    right /= np.linalg.norm(right)
    mat = np.eye(4, dtype=np.float32)
    mat[:3, :3] = np.stack([right, np.cross(back, right), back], axis=-1)
    mat[:3, 3] = CAMERA
    return mat


def geometry(roughness):
    # (diffuse RGB, specular RGB, roughness, emitted radiance RGB)
    materials = {
        'wall': [(.56, .56, .56), (0.,)*3, .9, (0.,)*3],
        'side_l': [(.26, .33, .42), (0.,)*3, .9, (0.,)*3],
        'side_r': [(.43, .36, .28), (0.,)*3, .9, (0.,)*3],
        'dark': [(.035,)*3, (0.,)*3, .9, (0.,)*3],
        'bright': [(BOARD_R,)*3, (0.,)*3, .9, (0.,)*3],
        'mirror': [(0.,)*3, (.91,)*3, roughness, (0.,)*3],
        'light': [((0.,) if PILOT else (1.,))*3, (0.,)*3, 1., ((22.,) if PILOT else (5000.,))*3],
    }
    triangles, ids = [], []
    def quad(origin, u, v, nu, nv, material):
        p, u, v = np.asarray(origin), np.asarray(u), np.asarray(v)
        for j in range(nv):
            for i in range(nu):
                a = p + (i/nu)*u + (j/nv)*v
                b, d = a+u/nu, a+v/nv
                c = b+v/nv
                triangles.extend(([a,b,c], [a,c,d]))
                ids.extend([material,material])
    quad((-.55, -.76, 0), (1.1,0,0), (0,1.16,0), 20, 20, 'mirror')
    quad((-.55, .4, 0), (1.1,0,0), (0,0,.57), 20, 12, 'wall')
    quad((-.55,.4,0), (0,-1.16,0), (0,0,.57), 18, 10, 'side_l')
    quad((.55,-.76,0), (0,1.16,0), (0,0,.57), 18, 10, 'side_r')
    for left, right, cycles in BANDS:
        width = (right-left)/(2*cycles)
        for i in range(2*cycles):
            quad((left+i*width, BOARD_Y, Z0), (width,0,0), (0,0,Z1-Z0),
                 max(1, round(width/.033)), 9, 'bright' if i%2 == 0 else 'dark')
    # Calibrated tri.obj: official small area and shape, oriented toward the room.
    if PILOT:
        light_tri = [[-.31,-.48,.80],[0,.20,.80],[.31,-.48,.80]]
    else:
        light_tri = np.array([[-.025,.025,.025],[.025,.025,-.025],[.025,-.025,.025]]) * 2.5
        light_tri += [0.,0.,2.1]
    triangles.append(light_tri)
    ids.append('light')
    triangles = np.array(triangles, dtype=np.float32)
    flat = np.cross(triangles[:,1]-triangles[:,0], triangles[:,2]-triangles[:,0])
    flat /= np.linalg.norm(flat, axis=1, keepdims=True)
    normals = np.repeat(flat[:,None,:], 3, axis=1)
    return triangles, normals, np.array(ids), materials


def material_arrays(ids, materials):
    params = np.array([np.r_[*materials[i][:3]] for i in ids], dtype=np.float32)
    emission = np.array([materials[i][3] for i in ids], dtype=np.float32)
    return params, emission


def save_input(roughness):
    import h5py
    from renderformer.data.exporters.v1 import _rf1_lower_triangular_mask
    tri, vn, ids, materials = geometry(roughness)
    params, light = material_arrays(ids, materials)
    shared = dict(triangles=tri, vn=vn, c2w=camera_matrix()[None], fov=np.array([FOV], np.float32))
    normal = np.broadcast_to([.5, .5, 1.], (len(tri), 3)).astype('f4')
    values = np.concatenate((params, normal, light), axis=1)
    texture = np.broadcast_to(values[:,:,None,None], (len(tri),13,32,32)).copy()
    texture[:, :, ~_rf1_lower_triangular_mask(32)] = 0
    with h5py.File(OUT / f'r{roughness:.2f}_rf1.h5', 'w') as f:
        for name, value in dict(shared, texture=texture).items():
            f.create_dataset(name, data=value, compression='lzf')
    print(f'roughness={roughness:.2f}, {len(tri)} triangles: RF1 input', flush=True)


def render_reference(roughness, resolution, spp):
    import mitsuba as mi
    mi.set_variant('cuda_ad_rgb')
    triangles, _, ids, materials = geometry(roughness)
    rgb = lambda x: {'type':'rgb','value':list(x)}
    scene = {'type':'scene', 'integrator':{'type':'path', 'max_depth':8},
             'sensor':{'type':'perspective', 'fov':FOV, 'fov_axis':'x',
                       'to_world':mi.ScalarTransform4f().look_at(origin=CAMERA, target=TARGET, up=UP),
                       'film':{'type':'hdrfilm','width':resolution,'height':resolution,
                               'pixel_format':'rgb','component_format':'float32',
                               'rfilter':{'type':'box'}},
                       'sampler':{'type':'independent','sample_count':spp}}}
    for name, (diff, spec, rough, emission) in materials.items():
        verts = triangles[ids == name].reshape(-1, 3)
        faces = np.arange(len(verts), dtype=np.int32).reshape(-1,3)
        ply = OUT / f'{name}.ply'
        with ply.open('w', encoding='ascii') as f:
            f.write(f'ply\nformat ascii 1.0\nelement vertex {len(verts)}\nproperty float x\nproperty float y\nproperty float z\nelement face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n')
            np.savetxt(f, verts, fmt='%.9g')
            np.savetxt(f, faces, fmt='3 %d %d %d')
        bsdf = ({'type':'roughconductor','material':'none','distribution':'ggx',
                 'alpha':max(rough*rough, 1e-4),'specular_reflectance':rgb(spec)}
                if name == 'mirror' else {'type':'diffuse','reflectance':rgb(diff)})
        obj = {'type':'ply','filename':str(ply),'bsdf':bsdf}
        if any(emission):
            obj['emitter'] = {'type':'area','radiance':rgb(emission)}
        scene[name] = obj
    scene = mi.load_dict(scene)
    img = np.zeros((resolution,resolution,3), dtype=np.float32)
    for start in range(0, spp, 16):
        count = min(spp-start, 16)
        img += np.array(mi.render(scene, seed=20261218+start, spp=count)) * (count/spp)
    assert img.shape == (resolution,resolution,3) and np.isfinite(img).all()
    np.save(OUT / f'r{roughness:.2f}_reference.npy', img)
    mi.Bitmap(img).write(str(OUT / f'r{roughness:.2f}_reference.exr'))
    print(f'roughness={roughness:.2f}: reference {resolution}² at {spp} spp', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=('input','reference'))
    p.add_argument('--resolution', type=int, default=512)
    p.add_argument('--spp', type=int, default=256)
    args = p.parse_args()
    OUT.mkdir(exist_ok=True)
    for roughness in ROUGHNESS:
        if args.mode == 'input':
            save_input(roughness)
        else:
            render_reference(roughness, args.resolution, args.spp)
