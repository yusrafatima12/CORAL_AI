import csv
import sys
import time
import numpy as np
import mujoco
import mujoco.viewer
import matplotlib
HEADLESS = "--headless" in sys.argv          # sirf testing ke liye
if HEADLESS:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ocean_layers import ocean_state, LAYERS
from scene_extras import build_scene, depth_of, z_of, print_scale, LAYER_NAMES, SEA_Z

# ---------------------------------
# 1. World load karo (shore, station, nodes, waves upar se judte hain)
# ---------------------------------
model, scene = build_scene("simulation/underwater_world.xml")
data = mujoco.MjData(model)
auv_id = model.body("auv").id
rock_ids = [i for i in range(model.ngeom) if model.geom(i).name.startswith("rock")]

# Sajawat (fish, seaweed, coral...) ko group 1 mein dalo taake sonar ignore kare
for i in range(model.ngeom):
    g = model.geom(i)
    if (model.geom_contype[i] == 0 and model.geom_group[i] == 0
            and model.geom_bodyid[i] == 0 and not g.name.startswith("rock")):
        model.geom_group[i] = 1
model.light_castshadow[:] = 0                 # shadows band = kam lag

# ---------------------------------
# 2. Physics
# ---------------------------------
mass = model.body_mass[auv_id]
buoyancy_force = mass * 9.81
base_drag = 8.0

SURFACE_Z = SEA_Z        # samundar ki satah (depth_of scene_extras se aata hai)

# ---------------------------------
# 3. Mission ki jagahein
# ---------------------------------
home = np.array([-6.0, -6.0, 9.88])   # START: ek corner, surface par (pier ke neeche)
dive = np.array([-6.0, -6.0, 0.8])    # usi corner ke neeche, kaam karne ki depth
goal = np.array([6.0, 6.0, 0.8])      # TARGET: doosra corner (neeche)
RATE = 0.6                           # upar neeche jane ki raftaar (m/s)

# ---------------------------------
# 4. Controller, battery, sonar
# ---------------------------------
kp, kd, max_force = 15.0, 17.0, 15.0
battery_pct = 100.0
low_battery_limit = 30.0

sonar_range = 2.0
influence = 1.8
rep_gain, swirl_gain = 4.0, 8.0
ray_angles = np.radians(np.arange(0, 360, 5))        # 72 rays
GEOMGROUP = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)   # sirf rocks/seabed/shore

FPS = 30                 # screen kitni baar update ho (atke to 20 karo)
SIM_SPEED = 2.0          # simulation ki raftaar (1.0 = asli time)
STEPS_PER_FRAME = max(1, round(SIM_SPEED / FPS / model.opt.timestep))

def sonar_scan(pos):
    dists, dirs = [], []
    for a in ray_angles:
        d = np.array([np.cos(a), np.sin(a), 0.0])
        gid = np.zeros(1, dtype=np.int32)
        r = mujoco.mj_ray(model, data, pos.copy(), d, GEOMGROUP, 1, auv_id, gid)
        dists.append(sonar_range if (r < 0 or r > sonar_range) else r)
        dirs.append(d)
    return np.array(dists), dirs

# ---------------------------------
# 5. Mission state
# ---------------------------------
# phase 0 = neeche jao, 1 = goal ki taraf, 2 = wapas, 3 = surface par jao, 4 = khatam
phase = 0
returning = False
target_z = home[2]
swirl_dir = 0.0
warned = False
last_layer = None

# --- Coral survey: reef zone (100 m) par ruk kar photo lena ---
SURVEY_Z = z_of(100.0)           # 100 m depth wali unchai
HOLD = 3.0                       # kitne second ruke
captured_down = False            # neeche jate waqt photo li?
captured_up = False              # upar aate waqt photo li?
hold_until = None
survey_log = []

def take_photo(direction):
    n = len(survey_log) + 1
    d = depth_of(data.qpos[2])
    survey_log.append({"id": n, "time": round(data.time, 1), "depth_m": round(d),
                       "layer": ocean_state(d)["layer"], "direction": direction})
    print(f"CAPTURE #{n}: coral image at {d:.0f} m ({direction})")

dt = model.opt.timestep

times, depths, batts, xs, ys = [], [], [], [], []

# --- Start / Stop (ENTER key) aur text dikhana/chhupana (H key) ---
running = True
show_hud = True

def on_key(key):
    global running, show_hud
    if key in (257, 335):          # ENTER
        running = not running
        print("START" if running else "STOP")
    elif key == 72:                # H
        show_hud = not show_hud

print("Mission: STATION/START (green corner) -> TARGET (gold corner) -> back to STATION")
print_scale()

viewer = None
if not HEADLESS:
    viewer = mujoco.viewer.launch_passive(model, data, key_callback=on_key)
    with viewer.lock():
        viewer.cam.lookat[:] = [-2, 0, 5]
        viewer.cam.distance = 32
        viewer.cam.azimuth = 135
        viewer.cam.elevation = -22
    viewer.sync()
    print("Window par click karo, phir ENTER = start / stop, H = text chhupao/dikhao")

step = 0
next_frame = time.perf_counter()
while (viewer is None or viewer.is_running()) and step < 60000:
    if not running:                      # ruka hua hai
        viewer.sync()
        time.sleep(0.03)
        next_frame = time.perf_counter()
        continue

    pos = data.qpos[:3].copy()
    vel = data.qvel[:3].copy()
    depth = depth_of(pos[2])
    st = ocean_state(depth)                   # is depth par paani ki halat

    # Layer badli? Message dikhao
    if st["layer"] != last_layer:
        print(f"[{data.time:5.1f}s] Entering {st['layer']} | depth {depth:.0f} m")
        last_layer = st["layer"]

    # Battery kam? Wapsi shuru
    if returning:
        captured_up = True            # battery kam: photo chhodo, seedha wapas
        if phase == 0:
            phase = 3
            target_z = pos[2]
        elif phase == 1:
            phase = 2

    # --- Mission ke phases ---
    if phase == 0:
        if not captured_down and target_z <= SURVEY_Z:
            target_z = SURVEY_Z                       # reef depth par ruko
            if abs(pos[2] - SURVEY_Z) < 0.05:         # robot wahan pohanch gaya?
                if hold_until is None:
                    hold_until = data.time + HOLD
                elif data.time >= hold_until:
                    take_photo("descent")
                    captured_down = True
                    hold_until = None
        else:
            target_z = max(dive[2], target_z - RATE * dt)
        target = np.array([home[0], home[1], target_z])
        if abs(pos[2] - dive[2]) < 0.15 and target_z <= dive[2] + 1e-6:
            phase = 1
            print("=== PHASE 2: Navigating to TARGET (avoiding obstacles with sonar) ===")
    if phase == 1:
        target = goal
        if np.linalg.norm(goal - pos) < 0.2:
            phase = 2
            print("=== TARGET REACHED. PHASE 3: Returning to START ===")
    if phase == 2:
        target = dive.copy()
        target_z = dive[2]
        if np.linalg.norm(dive - pos) < 0.2:
            phase = 3
            print("=== PHASE 4: Ascending through layers 7 to 1 ===")
    if phase == 3:
        if not captured_up and target_z >= SURVEY_Z:
            target_z = SURVEY_Z                       # reef depth par ruko
            if abs(pos[2] - SURVEY_Z) < 0.05:         # robot wahan pohanch gaya?
                if hold_until is None:
                    hold_until = data.time + HOLD
                elif data.time >= hold_until:
                    take_photo("ascent")
                    captured_up = True
                    hold_until = None
        else:
            target_z = min(home[2], target_z + RATE * dt)
        target = np.array([home[0], home[1], target_z])
        if abs(pos[2] - home[2]) < 0.02 and target_z >= home[2] - 1e-6:
            phase = 4
            print("=== MISSION COMPLETE: robot is back at the STATION (START point) ===")
            if scene is not None:
                print(f"Station ko {len(scene.collected)}/7 nodes ka data mil gaya.")
            break

    err = target - pos
    to_target = err / (np.linalg.norm(err) + 1e-6)

    # --- SONAR (sirf jab side mein chal rahe hon) ---
    dists, dirs = sonar_scan(pos)
    repulsion = np.zeros(3)
    if phase in (1, 2):
        blocked = False
        for d, dist in zip(dirs, dists):
            if dist < influence:
                repulsion += -d * rep_gain * (1.0 / max(dist, 0.15) - 1.0 / influence)
                if np.dot(d, to_target) > 0.7:
                    blocked = True
        if blocked:
            side = np.array([-to_target[1], to_target[0], 0.0])
            if swirl_dir == 0.0:
                left = sum(x for d, x in zip(dirs, dists) if np.dot(d, side) > 0.5)
                right = sum(x for d, x in zip(dirs, dists) if np.dot(d, side) < -0.5)
                swirl_dir = 1.0 if left >= right else -1.0
            repulsion += swirl_gain * swirl_dir * side
            if not warned:
                print("SONAR: obstacle ahead, going around it...")
                warned = True
        else:
            swirl_dir = 0.0
            warned = False

    # --- CONTROLLER ---
    control = np.clip(kp * err - kd * vel, -max_force, max_force)
    control[:2] = np.clip(control[:2], -6, 6)
    force = control + repulsion
    force[2] = control[2]
    force = np.clip(force, -max_force, max_force)

    # --- Layer ka asar: drag aur current ---
    drag_coeff = base_drag * st["density"] / 1025.0
    current = st["current"] * np.array([np.cos(0.3 * data.time),
                                        np.sin(0.3 * data.time), 0.0])

    # --- 3 WAVES: satah ke tukde hilao aur robot par asar (gehrai mein khatam) ---
    if scene is not None:
        scene.update_waves(data)
        wave_f = scene.wave_force(pos, depth, data.time)
    else:
        wave_f = np.zeros(3)

    data.xfrc_applied[auv_id, :] = 0
    data.xfrc_applied[auv_id, :3] = -drag_coeff * vel + force + current + wave_f
    # gravcomp wale XML mein gravity pehle hi cancel hai
    data.xfrc_applied[auv_id, 2] += buoyancy_force * (1.0 - model.body_gravcomp[auv_id])
    mujoco.mj_step(model, data)

    # --- Nodes: robot qareeb aaye to data collect ---
    if scene is not None:
        for i in scene.check_nodes(model, pos):
            print(f"NODE {i + 1} ({LAYER_NAMES[i]}): data collected at {depth:.0f} m "
                  f"[{len(scene.collected)}/7]")

    # --- Battery: pressure zyada = kharch zyada ---
    battery_pct -= (0.002 + 0.0005 * np.linalg.norm(force)) * (1.0 + 0.5 * st["pressure_mpa"] / 90.0)
    if battery_pct < low_battery_limit and not returning:
        print("LOW BATTERY! Returning home...")
        returning = True

    # Graph data
    times.append(data.time)
    depths.append(depth)
    batts.append(battery_pct)
    xs.append(pos[0])
    ys.append(pos[1])

    step += 1
    if step % 500 == 0:
        print(f"  Depth {depth:6.0f} m | {st['pressure_mpa']:5.1f} MPa | "
              f"{st['temperature']:4.1f} C | Battery {battery_pct:5.1f}%")

    # --- Smooth display: har kuch steps baad ek frame, barabar waqfe se ---
    if viewer is not None and step % STEPS_PER_FRAME == 0:
        try:                                       # screen par text (agar MuJoCo naya ho)
            phase_txt = ["Descending", "Going to TARGET", "Returning to START",
                         "Ascending", "Done"][phase]
            near = "Avoiding obstacle" if dists.min() < influence else "Clear"
            wave_h = scene.surface_height(pos, data.time) if scene is not None else 0.0
            n_nodes = len(scene.collected) if scene is not None else 0
            if show_hud:
                viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_100,
                                  mujoco.mjtGridPos.mjGRID_BOTTOMRIGHT,
                                  "Layer\nDepth\nPressure\nTemperature\nBattery\nPhase\nSonar\nWave height\nNodes",
                                  f"{st['layer']}\n{depth:.0f} m\n{st['pressure_mpa']:.1f} MPa\n"
                                  f"{st['temperature']:.1f} C\n{battery_pct:.0f} %\n{phase_txt}\n{near}\n"
                                  f"{wave_h:+.2f} m\n{n_nodes} / 7"))
            else:
                viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_100,
                                  mujoco.mjtGridPos.mjGRID_BOTTOMRIGHT, "", ""))
        except Exception:
            pass
        viewer.sync()
        next_frame += 1.0 / FPS
        wait = next_frame - time.perf_counter()
        if wait > 0:
            time.sleep(wait)
        else:
            next_frame = time.perf_counter()

# Mission khatam: window khuli rakho jab tak aap band na karo
if viewer is not None:
    print("Window band karo, phir graphs aayenge.")
    while viewer.is_running():
        viewer.sync()
        time.sleep(0.05)

if not times:
    sys.exit("Mission start nahi hua, is liye graph nahi bana.")

# ---------------------------------
# 6. Graphs
# ---------------------------------
colors = ["#e3f2ff", "#cfe8ff", "#9ac4f0", "#5f95d6", "#355fa8", "#24407f", "#1b2f6b"]
fig, ax = plt.subplots(1, 3, figsize=(17, 5))

# Depth vs Time, layers ke rang ke saath
for (name, top, bottom, _, _), c in zip(LAYERS, colors):
    ax[0].axhspan(top, bottom, color=c, alpha=0.6)
    ax[0].text(times[-1] * 0.98, (top + bottom) / 2, name,
               ha="right", va="center", fontsize=6)
ax[0].plot(times, depths, color="black")
ax[0].set_ylim(11000, 0)
ax[0].set_xlabel("Time (s)")
ax[0].set_ylabel("Depth (m)")
ax[0].set_title("Depth vs Time (ocean layers)")

ax[1].plot(times, batts, color="green")
ax[1].set_xlabel("Time (s)")
ax[1].set_ylabel("Battery (%)")
ax[1].set_title("Battery vs Time")

# Top view
ax[2].plot(xs, ys, label="AUV path")
for gid in rock_ids:
    cx, cy = model.geom_pos[gid][:2]
    r = model.geom_size[gid][0]
    ax[2].add_patch(plt.Circle((cx, cy), r, color=model.geom_rgba[gid][:3], ec="black"))
ax[2].scatter([home[0]], [home[1]], c="green", s=120, label="Start (Station)", zorder=5)
ax[2].scatter([goal[0]], [goal[1]], c="gold", s=120, label="Target", zorder=5)
ax[2].axvspan(-8, -9, color="#d9c9a0", alpha=0.6)        # shore
ax[2].set_xlim(-9, 8)
ax[2].set_ylim(-8, 8)
ax[2].set_aspect("equal")
ax[2].legend(fontsize=7)
ax[2].set_xlabel("X (m)")
ax[2].set_ylabel("Y (m)")
ax[2].set_title("Top view: path around obstacles")

plt.tight_layout()
plt.savefig("results.png", dpi=150)
if not HEADLESS:
    plt.show()
print("Graph results.png mein save ho gaya.")

# Survey ka record save karo
with open("survey_log.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["id", "time", "depth_m", "layer", "direction"])
    w.writeheader()
    w.writerows(survey_log)
print("Survey log: survey_log.csv")