"""RGB wrist measurements. Camera frame in metres, integer pixel centres."""
import cv2
import numpy as np

cv2.setNumThreads(1)
STEPS = (70, 76, 81, 85, 90, 94, 98, 102)


def tip_center(wood, uv, shaft, radius):
    """Fit the rounded end and sides of a capsule near the FK projection."""
    y, x = np.mgrid[-10:11, -10:11]
    x += round(uv[0])
    y += round(uv[1])
    w = wood[y, x].ravel()
    d = np.stack([x.ravel(), y.ravel()], 1) - uv
    a = shaft - uv
    a /= np.linalg.norm(a)
    b = np.array([-a[1], a[0]])
    # Initial fit from the transverse centreline and the leading cap.
    s, t = d @ a, d @ b
    keep = (w > .5) & (abs(t) < 5) & (s < 6)
    if keep.sum() < 8:
        return None
    dt = np.median(t[keep])
    edge = keep & (abs(t-dt) < 1.6)
    if edge.sum() < 3:
        return None
    ds = np.partition(s[edge], 2)[:3].mean()+radius-.65
    # Soft edge coverage from colour. Fit the 2-D translation of the
    # silhouette, truncating the shaft to avoid distant objects.
    offset = ds*a + dt*b
    for _ in range(6):
        xy = d-offset
        u = xy @ a
        radial = xy-np.maximum(u, 0)[:, None]*a
        length = np.linalg.norm(radial, axis=1)
        near = (u < 5.) & (abs(length-radius) < 1.1)
        normal = radial[near]/length[near, None]
        residual = w[near]-np.clip(radius+.5-length[near], 0, 1)
        offset += np.linalg.solve(normal.T@normal+.01*np.eye(2), normal.T@residual)
    if np.linalg.norm(offset) > 5:
        return None
    # Subpixel corrections for colour thresholding, measured on development RGB.
    return uv + offset + [-.08, .32]


def blobs(r, g, b, color):
    masks = {'red': (r > 2.1*g) & (r > 1.8*b) & (r > 45),
             'green': (g > 1.55*r) & (g > 1.45*b) & (g > 40),
             'white': (r > 113) & (abs(r-g) < 20) & (b < r+9) & (b > r-32)}
    _, _, stats, centers = cv2.connectedComponentsWithStats(masks[color].astype('uint8'))
    for (_, _, width, height, area), center in zip(stats[1:], centers[1:]):
        if 13 <= area <= 65 and width <= 11 and height <= 10:
            yield center + ([.28, .23] if color == "white" else [.10, .07]), int(area)


def measure(rgb, color, pos, axes, f, tips, rods, descent, radius=.030):
    def project(xyz):
        local = (xyz-pos) @ axes
        return 111.5 + local[..., :2]/local[..., 2:]*[-f, f]

    r, g, b = rgb.astype(np.float32).transpose(2, 0, 1)
    wood = np.clip((r-b-14)/50, 0, 1)*np.clip((g-.38*r)/19, 0, 1)*np.clip((r-g-7)/20, 0, 1)
    projected = project(tips)
    radii = .0025*f/((pos-tips) @ axes[:, 2])
    ends = [tip_center(wood, uv, shaft, radius)
            for uv, shaft, radius in zip(projected, project(rods), radii)]
    if any(p is None for p in ends):
        return None
    ends = np.array(ends)
    mid = tips.mean(axis=0)
    # Reference of the open DART pinch. The hover-to-pinch stroke is 35 mm.
    ref = mid + np.array([.00038, -.00020, descent-.0345])
    target = project(ref)
    desired = target-projected.mean(axis=0)
    shift = (ends-projected).mean(axis=0)
    # Fuse close FK and RGB estimates. For a larger common displacement trust RGB.
    weight = .5 if np.linalg.norm(shift) < .4 else 1.
    origin = projected.mean(axis=0) + weight*shift
    jac = ((project(ref+np.eye(3)[:2]*1e-5)-target)/1e-5).T
    best, result = radius, None
    for uv, area in blobs(r, g, b, color):
        diff = uv-origin
        error = np.linalg.solve(jac, diff-desired)
        dist = np.linalg.norm(error)
        if dist < best:
            best = dist
            result = dict(tips=ends.tolist(), fk=projected.tolist(), bean=uv.tolist(), area=area, weight=weight,
                          delta_px=diff.tolist(), desired_px=desired.tolist(),
                          error_mm=(error*1000).tolist(), distance_mm=float(dist*1000))
    return result
