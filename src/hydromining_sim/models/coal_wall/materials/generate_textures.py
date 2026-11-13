"""生成煤壁 PBR 贴图（反照率/法线/粗糙度），供 Gazebo ogre2 使用。

运行：
    python src/hydromining_sim/models/coal_wall/materials/generate_textures.py
"""
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent/'textures'
HERE.mkdir(parents=True, exist_ok=True)
SIZE = 1024
rng = np.random.default_rng(20261105)


def smooth_noise(size, scale):
    """多尺度平滑噪声：先低频随机场，再双线性放大。"""
    small = rng.normal(size=(max(2, size//scale), max(2, size//scale)))
    img = Image.fromarray(((small-small.min())/(small.ptp()+1e-9)*255).astype(np.uint8))
    return np.asarray(img.resize((size, size), Image.BICUBIC), float)/255.


def height_field():
    height = np.zeros((SIZE, SIZE))
    for scale, weight in ((64, .45), (24, .3), (8, .15), (3, .1)):
        height += weight*smooth_noise(SIZE, scale)
    # 水平层理 + 裂隙
    y = np.arange(SIZE)[:, None]
    height += .08*np.sin(2*np.pi*y/180. + 0.7*np.sin(2*np.pi*y/37.))
    for _ in range(40):
        x0, y0 = rng.integers(0, SIZE, 2)
        length = rng.integers(80, 420)
        angle = rng.normal(0, .25)
        for t in range(length):
            x = int(x0 + t*np.cos(angle)) % SIZE
            y = int(y0 + t*np.sin(angle)) % SIZE
            height[y, x] -= .05
    return (height-height.min())/(height.ptp()+1e-9)


height = height_field()
# 反照率：深灰黑 + 褐色调 + 层理明暗 + 裂隙
base = .125 + .145*height
r = np.clip(base*1.18 + .02, 0, 1)
g = np.clip(base*1.04, 0, 1)
b = np.clip(base*.94, 0, 1)
albedo = (np.stack([r, g, b], -1)*255).astype(np.uint8)
Image.fromarray(albedo).save(HERE/'coal_albedo.png')

# 法线：高度梯度
gy, gx = np.gradient(height*2.5)
nx, ny, nz = -gx, -gy, np.ones_like(height)
norm = np.sqrt(nx*nx+ny*ny+nz*nz)
normal = np.stack([(nx/norm*.5+.5), (ny/norm*.5+.5), (nz/norm*.5+.5)], -1)
Image.fromarray((normal*255).astype(np.uint8)).save(HERE/'coal_normal.png')

# 粗糙度：0.78–0.95，裂隙处更粗糙
rough = .78 + .17*(1-height)
Image.fromarray((np.clip(rough, 0, 1)*255).astype(np.uint8)).save(HERE/'coal_roughness.png')
print('textures ->', HERE)
