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

# ---------------------------------
# 1. World load karo
# ---------------------------------
model = mujoco.MjModel.from_xml_path("simulation/underwater_world.xml")
data = mujoco.MjData(model)
auv_id = model.body("auv").id
rock_ids = [model.geom(f"rock{i}").id for i in range(1, 6)]

# ---------------------------------
# 2. Physics
# ---------------------------------
mass = model.body_mass[auv_id]
buoyancy_force = mass * 9.81
base_drag = 8.0

SURFACE_Z = 9.9          # simulation mein 1 m = ocean ke 1000 m

def depth_of(z):
    return max(0.0, (SURFACE_Z - z) * 1000.0)

# ---------------------------------
# 3. Mission ki jagahein
# ---------------------------------
home = np.array([0.0, 0.0, 9.88])     # surface par shuru
dive = np.array([0.0, 0.0, 0.8])     # neeche kaam karne ki depth
goal = np.array([6.0, 4.5, 0.8])     # goal (neeche, obstacles ke saath)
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
GEOMGROUP = np.array([1, 1, 0, 0, 0, 0], dtype=np.uint8)   # layers ko sonar nahi dekhta

DELAY = 0.004            # simulation dheema chalane ke liye (zyada tez lage to barhao)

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
dt = model.opt.timestep

times, depths, batts, xs, ys = [], [], [], [], []

print("Mission start")

viewer = None
if not HEADLESS:
    viewer = mujoco.viewer.launch_passive(model, data)
    wait_start = time.time()                  # 10 second ruko, camera set karo
    while time.time() - wait_start < 10:
        viewer.sync()
        time.sleep(0.05)

step = 0
while (viewer is None or viewer.is_running()) and step < 60000:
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
        if phase == 0:
            phase = 3
            target_z = pos[2]
        elif phase == 1:
            phase = 2

    # --- Mission ke phases ---
    if phase == 0:
        target_z = max(dive[2], target_z - RATE * dt)
        target = np.array([0.0, 0.0, target_z])
        if abs(pos[2] - dive[2]) < 0.15 and target_z <= dive[2] + 1e-6:
            phase = 1
            print("Reached working depth, heading to goal...")
    if phase == 1:
        target = goal
        if np.linalg.norm(goal - pos) < 0.2:
            phase = 2
            print("Goal reached! Returning...")
    if phase == 2:
        target = dive.copy()
        target_z = dive[2]
        if np.linalg.norm(dive - pos) < 0.2:
            phase = 3
            print("Back at home point, ascending...")
    if phase == 3:
        target_z = min(home[2], target_z + RATE * dt)
        target = np.array([0.0, 0.0, target_z])
        if abs(pos[2] - home[2]) < 0.02 and target_z >= home[2] - 1e-6:
            phase = 4
            print("Mission complete: robot is back at the surface")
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

    data.xfrc_applied[auv_id, :] = 0
    data.xfrc_applied[auv_id, :3] = -drag_coeff * vel + force + current
    data.xfrc_applied[auv_id, 2] += buoyancy_force
    mujoco.mj_step(model, data)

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

    if viewer is not None:
        viewer.sync()
        time.sleep(DELAY)

# Mission khatam: window khuli rakho jab tak aap band na karo
if viewer is not None:
    print("Window band karo, phir graphs aayenge.")
    while viewer.is_running():
        viewer.sync()
        time.sleep(0.05)

# ---------------------------------
# 6. Graphs
# ---------------------------------
colors = ["#e3f2ff", "#cfe8ff", "#9ac4f0", "#5f95d6", "#355fa8", "#24407f", "#1b2f6b"]
fig, ax = plt.subplots(1, 3, figsize=(17, 5))

# Depth vs Time, layers ke rang ke saath
for (name, top, bottom, _, _), c in zip(LAYERS, colors):
    ax[0].axhspan(top, min(bottom, 9900), color=c, alpha=0.6)
    ax[0].text(times[-1] * 0.98, (top + min(bottom, 9900)) / 2, name,
               ha="right", va="center", fontsize=6)
ax[0].plot(times, depths, color="black")
ax[0].set_ylim(9900, 0)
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
    ax[2].add_patch(plt.Circle((cx, cy), r, color="red"))
ax[2].scatter([home[0]], [home[1]], c="green", s=80, label="Home")
ax[2].scatter([goal[0]], [goal[1]], c="gold", s=80, label="Goal")
ax[2].set_aspect("equal")
ax[2].legend()
ax[2].set_xlabel("X (m)")
ax[2].set_ylabel("Y (m)")
ax[2].set_title("Top view: path around obstacles")

plt.tight_layout()
plt.savefig("results.png", dpi=150)
if not HEADLESS:
    plt.show()
print("Graph results.png mein save ho gaya.")