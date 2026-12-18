# scene_extras.py
# Ye file simulation mein ye cheezein upar se add karti hai (XML ko chhue baghair):
#   1. Shore (kinara) + Surface Station + pier (jetty)
#   2. Depth ruler (depth ka scale, 7 layers ke rang ke saath)
#   3. 7 sensor NODES (har layer mein ek) - robot qareeb aaye to data collect
#   4. Samundar ki satah par 3 WAVES (swell, wind wave, ripple)
import numpy as np
import mujoco

SEA_Z = 9.9                       # samundar ki satah
LAY_H = SEA_Z / 7.0               # har layer ki height (schematic)
LAYER_RANGES = [(0, 50), (50, 200), (200, 1000), (1000, 4000),
                (4000, 6000), (6000, 9000), (9000, 11000)]
LAYER_NAMES = ["Surface Layer", "Epipelagic (Sunlight)", "Mesopelagic (Twilight)",
               "Bathypelagic (Midnight)", "Abyssopelagic (Abyss)",
               "Hadalpelagic (Upper)", "Hadal Trench"]
LAYER_RGB = [(0.95, 0.10, 0.10), (1.00, 0.50, 0.00), (0.90, 0.10, 0.85),
             (0.10, 0.90, 0.95), (1.00, 0.95, 0.10), (0.55, 0.25, 0.95),
             (1.00, 0.55, 0.75)]


def depth_of(z):
    """Robot ki unchai z (m) se asli depth (m). Layers barabar height ki hain,
    aur har layer ke andar depth us layer ki asli range ke hisaab se badalti hai."""
    s = min(max(SEA_Z - z, 0.0), SEA_Z - 1e-9)
    i = int(s // LAY_H)
    frac = (s - i * LAY_H) / LAY_H
    top, bottom = LAYER_RANGES[i]
    return top + frac * (bottom - top)


def z_of(depth_m):
    """depth_of ka ulta: depth (m) se unchai z."""
    for i, (top, bottom) in enumerate(LAYER_RANGES):
        if top <= depth_m <= bottom:
            frac = (depth_m - top) / (bottom - top)
            return SEA_Z - (i + frac) * LAY_H
    return 0.0


# ---------------- 3 waves ----------------
# amp = unchai (m), wl = lambai (m), w = raftaar (rad/s), ang = rukh (degree)
WAVES = [dict(name="Swell",     amp=0.12, wl=9.0, w=0.9, ang=0),
         dict(name="Wind wave", amp=0.07, wl=4.5, w=1.6, ang=35),
         dict(name="Ripple",    amp=0.04, wl=2.2, w=2.6, ang=-60)]
for wv in WAVES:
    wv["k"] = 2 * np.pi / wv["wl"]
    wv["c"], wv["s"] = np.cos(np.radians(wv["ang"])), np.sin(np.radians(wv["ang"]))

NODE_COLLECT_RADIUS = 1.6
NODE_POS = [(-5.1, -5.1, SEA_Z - (i + 0.5) * LAY_H) for i in range(6)] + [(5.1, 5.1, 0.7)]


def print_scale():
    print("DEPTH SCALE (7 layers):")
    for i, ((a, b), n) in enumerate(zip(LAYER_RANGES, LAYER_NAMES)):
        print(f"  Layer {i+1}: {n:<26} {a:>6} - {b:<6} m")


class Scene:
    """Waves aur nodes ko chalane wala hissa."""

    def __init__(self, model):
        self.wave_bodies = [b for b in range(model.nbody)
                            if (model.body(b).name or "").startswith("wave_")]
        self.mocap_ids = np.array([model.body_mocapid[b] for b in self.wave_bodies])
        self.xy = np.array([model.body_pos[b][:2] for b in self.wave_bodies])
        self.node_gid = [model.geom(f"node{i+1}_core").id for i in range(7)]
        self.collected = set()

    def eta(self, x, y, t):
        e = 0.0
        for wv in WAVES:
            e = e + wv["amp"] * np.sin(wv["k"] * (x * wv["c"] + y * wv["s"]) - wv["w"] * t)
        return e

    def update_waves(self, data):
        if len(self.mocap_ids):
            data.mocap_pos[self.mocap_ids, 2] = SEA_Z + self.eta(self.xy[:, 0], self.xy[:, 1], data.time)

    def surface_height(self, pos, t):
        return self.eta(pos[0], pos[1], t)

    def wave_force(self, pos, depth_m, t):
        """Waves ka asar robot par: satah ke qareeb zyada, gehrai mein khatam."""
        decay = np.exp(-depth_m / 80.0)
        f = np.zeros(3)
        for wv in WAVES:
            ph = wv["k"] * (pos[0] * wv["c"] + pos[1] * wv["s"]) - wv["w"] * t
            f[0] += wv["amp"] * wv["c"] * np.cos(ph)
            f[1] += wv["amp"] * wv["s"] * np.cos(ph)
            f[2] += wv["amp"] * np.sin(ph)
        return 8.0 * decay * f

    def check_nodes(self, model, pos):
        """Robot kisi node ke qareeb aaye to data collect karo. Naye nodes ki list wapas."""
        new = []
        for i in range(7):
            if i in self.collected:
                continue
            if np.linalg.norm(np.array(NODE_POS[i]) - pos) < NODE_COLLECT_RADIUS:
                self.collected.add(i)
                model.geom_rgba[self.node_gid[i]] = [0.2, 1.0, 0.3, 1.0]   # hara = collect ho gaya
                new.append(i)
        return new


def build_scene(xml_path):
    """XML load karo aur shore, station, ruler, nodes, waves upar se jodo.
    (model, scene) wapas deta hai. Agar MuJoCo purana ho to (model, None)."""
    if not hasattr(mujoco, "MjSpec"):
        print("MuJoCo purana hai (MjSpec nahi): extras band. 'pip install -U mujoco' karo.")
        return mujoco.MjModel.from_xml_path(xml_path), None

    spec = mujoco.MjSpec.from_file(xml_path)
    wb = spec.worldbody
    BOX, CYL, SPH, CAP = (mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER,
                          mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_CAPSULE)

    def add(parent, name, typ, pos, size, rgba, solid=False, fromto=None):
        kw = dict(name=name, type=typ, size=size, rgba=rgba,
                  contype=1 if solid else 0, conaffinity=1 if solid else 0,
                  group=0 if solid else 2)
        if fromto is not None:
            kw["fromto"] = fromto
        else:
            kw["pos"] = pos
        parent.add_geom(**kw)

    # ---- 1. SHORE (kinara) ----
    add(wb, "shore_land", BOX, [-11.0, 0, 4.95], [3.0, 8.0, 4.95], [0.82, 0.72, 0.50, 1], solid=True)
    add(wb, "shore_grass", BOX, [-11.0, 0, 10.0], [3.0, 8.0, 0.1], [0.25, 0.60, 0.25, 1])
    add(wb, "shore_beach", BOX, [-8.6, 0, 9.95], [0.6, 8.0, 0.05], [0.95, 0.88, 0.62, 1])
    for k, (tx, ty) in enumerate([(-12.5, 3.0), (-11.5, 6.0), (-12.5, -3.0)]):          # darakht
        add(wb, f"tree{k}_trunk", CAP, None, [0.12, 0, 0], [0.45, 0.30, 0.15, 1],
            fromto=[tx, ty, 10.1, tx, ty, 11.6])
        add(wb, f"tree{k}_leaves", SPH, [tx, ty, 11.8], [0.6, 0, 0], [0.15, 0.55, 0.20, 1])

    # ---- 2. SURFACE STATION + PIER ----
    add(wb, "station_building", BOX, [-11.0, -6.0, 10.8], [1.0, 0.8, 0.7], [0.92, 0.92, 0.95, 1])
    add(wb, "station_roof", BOX, [-11.0, -6.0, 11.55], [1.15, 0.95, 0.08], [0.80, 0.15, 0.15, 1])
    add(wb, "station_mast", CAP, None, [0.06, 0, 0], [0.5, 0.5, 0.55, 1], fromto=[-11.0, -6.0, 11.6, -11.0, -6.0, 13.0])
    add(wb, "station_dish", SPH, [-11.0, -6.0, 13.1], [0.22, 0, 0], [1.0, 0.85, 0.1, 1])
    add(wb, "pier_deck", BOX, [-7.4, -6.0, 10.0], [1.4, 0.35, 0.05], [0.55, 0.40, 0.25, 1])
    for k, px in enumerate([-8.6, -6.4]):
        add(wb, f"pier_post{k}", CAP, None, [0.07, 0, 0], [0.45, 0.32, 0.2, 1],
            fromto=[px, -6.0, 8.6, px, -6.0, 10.0])

    # ---- 3. DEPTH RULER (depth ka scale) ----
    for i in range(7):
        top = SEA_Z - i * LAY_H
        add(wb, f"ruler_seg{i+1}", CAP, None, [0.06, 0, 0], list(LAYER_RGB[i]) + [1],
            fromto=[-7.5, -7.5, top - 0.05, -7.5, -7.5, top - LAY_H + 0.05])
    for b in range(8):
        zb = max(SEA_Z - b * LAY_H, 0.03)
        add(wb, f"ruler_tick{b}", BOX, [-7.5, -7.5, zb], [0.35, 0.03, 0.03], [1, 1, 1, 1])

    # ---- 4. SENSOR NODES (har layer mein ek) ----
    for i, (x, y, z) in enumerate(NODE_POS):
        c = list(LAYER_RGB[i])
        add(wb, f"node{i+1}_core", SPH, [x, y, z], [0.15, 0, 0], c + [1])
        add(wb, f"node{i+1}_ring", CYL, [x, y, z], [0.34, 0.012, 0], c + [0.5])
        add(wb, f"node{i+1}_mast", CAP, None, [0.025, 0, 0], c + [1], fromto=[x, y, z + 0.15, x, y, z + 0.45])

    # ---- 5. WAVES (satah par 16 x 16 tukde, har tukda upar neeche hota hai) ----
    for gx in range(16):
        for gy in range(16):
            x, y = -7.5 + gx, -7.5 + gy
            b = wb.add_body(name=f"wave_{gx}_{gy}", pos=[x, y, SEA_Z], mocap=True)
            b.add_geom(type=BOX, size=[0.5, 0.5, 0.02], rgba=[0.35, 0.75, 0.95, 0.30],
                       contype=0, conaffinity=0, group=2)

    model = spec.compile()
    return model, Scene(model)