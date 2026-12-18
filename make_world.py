# make_world.py
# Ye script simulation/underwater_world.xml khud bana deti hai.
# Chalane ke liye terminal mein:  python make_world.py
import os

LAY_H = 9.9 / 7.0          # har layer ki height (schematic, barabar)

# 7 layers ke rang (har layer ke hurdles aur dots ka bhi yehi rang)
RGB = ["0.95 0.10 0.10",   # 1 laal
       "1.00 0.50 0.00",   # 2 narangi
       "0.90 0.10 0.85",   # 3 magenta
       "0.10 0.90 0.95",   # 4 cyan
       "1.00 1.00 1.00",   # 5 safaid
       "0.55 0.25 0.95",   # 6 jamni
       "1.00 0.55 0.75"]   # 7 gulabi

# Hurdles: (layer number 0 se 6, x, y) - har layer mein 2
HURDLES = [
    (0, -4.73, -4.44),
    (0, -2.96, -4.23),
    (1, -3.60, -3.60),
    (1, -3.24, -1.97),
    (2, -2.39, -2.54),
    (2, -0.77, -2.18),
    (3, -1.12, -0.98),
    (3, -0.77, 0.65),
    (4, 0.43, 0.29),
    (4, 2.06, 0.65),
    (5, 0.68, 4.77),
    (5, 0.57, 5.90),
    (6, 3.26, 3.12),
    (6, 3.69, 4.96)
]

slabs, frames, tallies, rocks = [], [], [], []

# 1. Har layer ka halka rangeen dabba
for li in range(7):
    zc = 9.9 - li * LAY_H - LAY_H / 2
    slabs.append(f'        <geom name="layer{li+1}" type="box" pos="0 0 {zc:.4f}" '
                 f'size="8 8 {LAY_H/2:.4f}" rgba="{RGB[li]} 0.10" '
                 f'contype="0" conaffinity="0" group="2"/>')

# 2. Layers ke beech safaid frame (boundary)
for b in range(8):
    zb = max(9.9 - b * LAY_H, 0.02)
    for name, pos, size in (("a", f"0 8 {zb:.4f}", "8 0.03 0.03"),
                            ("b", f"0 -8 {zb:.4f}", "8 0.03 0.03"),
                            ("c", f"8 0 {zb:.4f}", "0.03 8 0.03"),
                            ("d", f"-8 0 {zb:.4f}", "0.03 8 0.03")):
        frames.append(f'        <geom name="frame{b}{name}" type="box" pos="{pos}" '
                      f'size="{size}" rgba="1 1 1 0.85" contype="0" conaffinity="0" group="2"/>')

# 3. Corners par dots: dots ki ginti = layer number
corners = [(-7.6, -7.6, 1), (7.6, -7.6, -1), (7.6, 7.6, -1), (-7.6, 7.6, 1)]
for li in range(7):
    zc = 9.9 - li * LAY_H - LAY_H / 2
    for ci, (cx, cy, dx) in enumerate(corners):
        for k in range(li + 1):
            tallies.append(f'        <geom name="tally{li+1}_{ci}_{k}" type="sphere" '
                           f'pos="{cx + dx*0.3*k:.2f} {cy:.2f} {zc:.3f}" size="0.10" '
                           f'rgba="{RGB[li]} 1" contype="0" conaffinity="0" group="2"/>')

# 4. Hurdles (khambe)
for k, (li, x, y) in enumerate(HURDLES, start=1):
    zc = 9.9 - li * LAY_H - LAY_H / 2
    rocks.append(f'        <geom name="rock{k}" type="cylinder" pos="{x:.2f} {y:.2f} {zc:.3f}" '
                 f'size="0.18 {LAY_H/2 - 0.12:.3f}" rgba="{RGB[li]} 1"/>')

NL = chr(10)
xml = f"""<mujoco model="coral_ai_world">

    <option timestep="0.01" gravity="0 0 -9.81"/>

    <asset>
        <texture type="skybox" builtin="gradient"
                 rgb1="0.10 0.35 0.60" rgb2="0.0 0.03 0.12"
                 width="512" height="512"/>
    </asset>

    <worldbody>

        <light pos="0 0 14" dir="0 0 -1" directional="true"/>

        <geom name="seabed" type="plane" size="8 8 0.1" rgba="0.35 0.45 0.5 1"/>

        <geom name="start_marker" type="cylinder" pos="-6 -6 0.02" size="0.6 0.02" rgba="0.1 0.9 0.2 1" contype="0" conaffinity="0"/>
        <geom name="target_marker" type="cylinder" pos="6 6 0.02" size="0.6 0.02" rgba="1.0 0.8 0.0 1" contype="0" conaffinity="0"/>

{NL.join(slabs)}

{NL.join(frames)}

{NL.join(tallies)}

{NL.join(rocks)}

        <body name="auv" pos="-6 -6 9.7">
            <joint name="auv_free" type="free" damping="0.3"/>
            <geom name="auv_body" type="ellipsoid" size="0.45 0.14 0.14" mass="5" rgba="0.1 0.4 0.9 1"/>
            <geom name="front_camera" type="sphere" pos="0.43 0 0" size="0.07" mass="0" rgba="0.05 0.05 0.05 1"/>
            <geom name="sonar_housing" type="cylinder" pos="0.20 0 0.10" quat="0.7071 0 0.7071 0" size="0.09 0.04" mass="0" rgba="0.15 0.15 0.15 1"/>
            <geom name="left_thruster" type="cylinder" pos="-0.43 0.09 0" quat="0.7071 0 0.7071 0" size="0.07 0.06" mass="0" rgba="0.12 0.12 0.12 1"/>
            <geom name="right_thruster" type="cylinder" pos="-0.43 -0.09 0" quat="0.7071 0 0.7071 0" size="0.07 0.06" mass="0" rgba="0.12 0.12 0.12 1"/>
        </body>

    </worldbody>

</mujoco>
"""

os.makedirs("simulation", exist_ok=True)
with open("simulation/underwater_world.xml", "w") as f:
    f.write(xml)
print("simulation/underwater_world.xml bana diya.")