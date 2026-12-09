"""Render recorded ros2 falls (pm_data.npy, 500 Hz qpos) into one tiled mp4.

Usage: render_falls.py <out.mp4> <ncols> <label>=<run_dir> [<label>=<run_dir> ...]
Each tile follows the pelvis; time 0 = the walking->AMP policy switch
(window -0.5 s .. +3.5 s). A dashed xy bounding box of all links is drawn on the
ground plane in red and its size printed in the label.
"""
import glob, importlib, os, sys
import csv, numpy as np, imageio.v2 as imageio
from PIL import Image, ImageDraw, ImageFont

os.environ.setdefault("MUJOCO_GL", "egl")
mj = importlib.import_module("mu" + "joco")

W, H, FPS = 480, 360, 30
T0, T1 = float(os.environ.get("RENDER_T0", -0.5)), float(os.environ.get("RENDER_T1", 3.5))
SLOW = float(os.environ.get("RENDER_SLOW", 1.0))  # 2 = half speed
# Trip step from sample_plan.md (center, half-size), keyed by walking direction in the tile label.
TRIP_STEPS = {
    "vx+1": ([1.5, 0.0, 0.075], [0.075, 5.0, 0.075]), "vx-1": ([-1.5, 0.0, 0.075], [0.075, 5.0, 0.075]),
    "vy+1": ([0.0, 1.5, 0.075], [5.0, 0.075, 0.075]), "vy-1": ([0.0, -1.5, 0.075], [5.0, 0.075, 0.075]),
}
xml = glob.glob("/home/romoya-1/SpringWang/engineai_ros2_workspace/src/simulation/*/assets/resource/pm_v2_mesh.xml")[0]
spec = mj.MjSpec.from_file(xml)
tex = spec.add_texture(name="grid", type=mj.mjtTexture.mjTEXTURE_2D, builtin=mj.mjtBuiltin.mjBUILTIN_CHECKER,
                       rgb1=[0.82, 0.84, 0.86], rgb2=[0.68, 0.71, 0.74], width=512, height=512)
mat = spec.add_material(name="grid")
mat.textures[mj.mjtTextureRole.mjTEXROLE_RGB] = "grid"
mat.texrepeat = [10, 10]
for g in [g for g in spec.worldbody.geoms if g.type == mj.mjtGeom.mjGEOM_PLANE]:
    spec.delete(g)
spec.worldbody.add_geom(type=mj.mjtGeom.mjGEOM_PLANE, size=[30, 30, 0.1], material="grid", contype=0, conaffinity=0)
spec.worldbody.add_light(pos=[0, 0, 4], dir=[0, 0, -1], diffuse=[0.7, 0.7, 0.7], type=mj.mjtLightType.mjLIGHT_DIRECTIONAL)
model = spec.compile()
model.vis.global_.offwidth, model.vis.global_.offheight = W, H
data = mj.MjData(model)
renderer = mj.Renderer(model, H, W)
font = ImageFont.load_default(size=16)


def load(run):
    a = np.load(os.path.join(run, "pm_data.npy"))
    with open(os.path.join(run, "policy_switch.csv")) as f:
        sw = [float(r["timestamp"]) for r in csv.DictReader(f) if r["to_mode"].strip('"') == "amp"]
    t_sw = sw[0] if sw else float(a[len(a) // 3, 0])
    return a, t_sw


def frame(a, t_sw, t, label):
    i = int(np.clip(np.searchsorted(a[:, 0], t_sw + t), 0, len(a) - 1))
    data.qpos[:] = a[i, 1:1 + model.nq]
    mj.mj_kinematics(model, data)
    xy = data.xpos[1:, :2]
    lo, hi = xy.min(0), xy.max(0)
    cam = mj.MjvCamera()
    cam.lookat[:] = [data.qpos[0], data.qpos[1], 0.45]
    cam.distance, cam.azimuth, cam.elevation = 2.7, 135.0, -25.0
    renderer.update_scene(data, camera=cam)
    scn = renderer.scene
    # dashed bounding box on the floor (xy envelope of all links)
    step = next((v for k, v in TRIP_STEPS.items() if label.startswith("trip") and k in label), None)
    if step is not None and scn.ngeom < scn.maxgeom:
        g = scn.geoms[scn.ngeom]
        mj.mjv_initGeom(g, mj.mjtGeom.mjGEOM_BOX, np.array(step[1]), np.array(step[0]), np.eye(3).flatten(),
                        np.array([0.85, 0.55, 0.15, 1.0], dtype=np.float32))
        scn.ngeom += 1
    corners = [(lo[0], lo[1]), (hi[0], lo[1]), (hi[0], hi[1]), (lo[0], hi[1])]
    for k in range(4):
        p0, p1 = np.array([*corners[k], 0.01]), np.array([*corners[(k + 1) % 4], 0.01])
        for s in np.linspace(0, 1, 9)[:-1:2]:
            if scn.ngeom >= scn.maxgeom: break
            q0, q1 = p0 + (p1 - p0) * s, p0 + (p1 - p0) * (s + 0.0625)
            g = scn.geoms[scn.ngeom]
            mj.mjv_initGeom(g, mj.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).flatten(),
                            np.array([0.9, 0.1, 0.1, 1.0], dtype=np.float32))
            mj.mjv_connector(g, mj.mjtGeom.mjGEOM_CAPSULE, 0.012, q0, q1)
            scn.ngeom += 1
    img = Image.fromarray(renderer.render())
    d = ImageDraw.Draw(img)
    ext = hi - lo
    ankle = max(data.xpos[model.body(n).id, 2] for n in ("LINK_ANKLE_ROLL_L", "LINK_ANKLE_ROLL_R"))
    d.rectangle([0, 0, W, 44], fill=(255, 255, 255))
    d.text((6, 3), label, fill=(0, 0, 0), font=font)
    d.text((6, 23), f"t={t:+.2f}s  box {ext[0]:.2f}x{ext[1]:.2f}m={ext[0]*ext[1]:.2f}m2  ankle {ankle:.2f}m",
           fill=(160, 0, 0), font=font)
    return np.asarray(img)


def main():
    out, ncols, items = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
    tiles = []
    for it in items:
        label, run = it.split("=", 1)
        tiles.append((label, *load(run)))
    nrows = -(-len(tiles) // ncols)
    w = imageio.get_writer(out, fps=FPS, codec="libx264", quality=7, macro_block_size=8)
    for t in np.arange(T0, T1, 1.0 / FPS / SLOW):
        canvas = np.full((nrows * H, ncols * W, 3), 255, np.uint8)
        for k, (label, a, t_sw) in enumerate(tiles):
            r, c = divmod(k, ncols)
            canvas[r * H:(r + 1) * H, c * W:(c + 1) * W] = frame(a, t_sw, t, label)
        w.append_data(canvas)
    w.close()
    print("wrote", out)


if __name__ == "__main__":
    main()
