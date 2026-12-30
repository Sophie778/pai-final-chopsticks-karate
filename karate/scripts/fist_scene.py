"""Visual-only closed fists for G1: same mass, contacts and dynamics.

The stock rubber hands are visual geoms without collision. They are hidden and
replaced by capsules/boxes that are also visual only, so a policy behaves
identically; only rendered pictures change.
"""
import numpy as np, mujoco

def model_with_fists(scene='data/unitree_g1/scene.xml'):
    spec = mujoco.MjSpec.from_file(str(scene))
    for side, s in (('left', 1), ('right', -1)):       # palm faces -s*y, thumb side +z
        body = spec.body(side+'_wrist_yaw_link')
        rgba = None
        for g in list(body.geoms):
            if g.meshname == side+'_rubber_hand': g.rgba = [0, 0, 0, 0]
        def add(kind, size, pos=None, fromto=None, c=.82):
            g = body.add_geom(); g.type = kind; g.contype = 0; g.conaffinity = 0; g.group = 2
            g.mass = 0; g.density = 0; g.rgba = [c, c, c, 1]; g.size[:len(size)] = size
            if fromto is not None: g.fromto = fromto
            if pos is not None: g.pos = pos
        C, E = mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_ELLIPSOID
        y = lambda v: s*v
        add(C, [.021], fromto=[.040, 0, -.004, .062, y(.002), -.004], c=.70)
        add(E, [.036, .021, .042], pos=[.082, y(.004), 0], c=.80)
        for k, z in enumerate((.029, .010, -.009, -.027)):
            r = (.0112, .0116, .0110, .0098)[k]; x = .112-(0, 0, .002, .006)[k]
            add(C, [r], fromto=[x-.018, y(.014), z, x, y(.010), z])
            add(C, [r], fromto=[x, y(.010), z, x, y(-.022), z], c=.86)
            add(C, [r*.95], fromto=[x, y(-.022), z, x-.030, y(-.027), z], c=.78)
        add(C, [.0112], fromto=[.066, y(-.012), .034, .088, y(-.036), .022], c=.74)
        add(C, [.0104], fromto=[.088, y(-.036), .022, .098, y(-.038), .000], c=.70)
    return spec.compile()

if __name__ == '__main__':
    a = mujoco.MjModel.from_xml_path('data/unitree_g1/scene.xml'); b = model_with_fists()
    q = np.load('reference/start_pose.npz')['qpos']; out = []
    for m in (a, b):
        d = mujoco.MjData(m); d.qpos[:] = q[0]
        for i in range(250): d.ctrl[:] = q[min(i//10, 149), 7:]; mujoco.mj_step(m, d)
        out.append(d.qpos.copy())
    print('mass equal', np.array_equal(a.body_mass, b.body_mass), 'max qpos diff after 250 steps', np.abs(out[0]-out[1]).max())
