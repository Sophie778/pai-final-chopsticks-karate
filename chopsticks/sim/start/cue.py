"""How the target position is told to SmolVLA. Position (box or number) x starting noise (normal or shifted)."""
import numpy as np
import torch

MODES = {'start+blur': (False, False), 'start': (False, False),
         'number': (False, False), 'number+source': (False, True), 'box': (True, False), 'box+source': (True, True)}
BETA = .2  # Cocos default (arXiv 2505.11123), alpha = 1
HALF, WIDTH, INK = 9, 2, (255, 0, 255)  # box half-size and line in 224 px images
# Fixed overview camera, as in sim/hier/vision5.py
Z, CAM = .50325, np.array([.004, -.190, .603])
C, S = np.cos(np.deg2rad(14)), np.sin(np.deg2rad(14))
AXES = np.array([[1, 0, 0], [0, S, -C], [0, C, S]])
F = 112/np.tan(np.deg2rad(47/2))


def pixel(xy_mm):
    local = (np.r_[np.asarray(xy_mm, float)*.001, Z]-CAM) @ AXES
    return 111.5+local[:2]/local[2]*[-F, F]


def draw(rgb, xy_mm):
    """Point-VLA style: a box on a separate copy of the first overview frame. Input image is not changed."""
    out = rgb.copy()
    u, v = np.rint(pixel(xy_mm)).astype(int)
    a = np.array([v-HALF, u-HALF]).clip(0, 224)
    b = np.array([v+HALF+1, u+HALF+1]).clip(0, 224)
    ring = np.zeros((224, 224), bool)
    ring[a[0]:b[0], a[1]:b[1]] = True
    ring[max(v-HALF+WIDTH, 0):max(v+HALF+1-WIDTH, 0), max(u-HALF+WIDTH, 0):max(u+HALF+1-WIDTH, 0)] = False
    out[ring] = INK
    return out


def _basis():
    q, _ = torch.linalg.qr(torch.randn(520, 2, generator=torch.Generator().manual_seed(20261226), dtype=torch.float64))
    return (q*260**.5).float()  # orthogonal columns: an exact linear code of z; unit mean variance for unit z


BASIS = _basis()


def source(eps, z, told):
    """x0 = code(z) + beta*eps for rows that are told a position; ordinary noise otherwise."""
    mean = (z.float()[:, None, :]*BASIS.to(z.device)[None]).sum(2).reshape(-1, 20, 26)
    out = eps.clone()  # the six unused action dimensions always keep ordinary noise
    out[:, :, :26] = torch.where(told[:, None, None], mean+BETA*eps[:, :, :26], eps[:, :, :26])
    return out
