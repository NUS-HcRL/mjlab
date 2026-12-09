"""Render AMP reference clips (npz, kinematic playback, no physics) into one tiled mp4.

Usage: render_references.py <out.mp4> <ncols> <label>=<npz> [...]
Env: REF_SLOW (default 2 = half speed), REF_AZ (135), REF_EL (-25), REF_DIST (3.0).
Shorter clips hold their final frame. Each tile shows head / chest / hand clearance (m).
"""
import importlib, os, sys
import numpy as np, imageio.v2 as imageio
from PIL import Image, ImageDraw, ImageFont

os.environ.setdefault("MUJOCO_GL", "egl")
mj = importlib.import_module("mu" + "joco")
W, H, FPS = 480, 360, 25
SLOW = float(os.environ.get("REF_SLOW", 2)); AZ = float(os.environ.get("REF_AZ", 135))
EL = float(os.environ.get("REF_EL", -25)); DIST = float(os.environ.get("REF_DIST", 3.0))
spec = mj.MjSpec.from_file("/home/romoya-1/SpringWang/mjlab/src/mjlab/asset_zoo/robots/engineai_pm01/xmls/pm01.xml")
tex = spec.add_texture(name="grid", type=mj.mjtTexture.mjTEXTURE_2D, builtin=mj.mjtBuiltin.mjBUILTIN_CHECKER,
                       rgb1=[0.82, 0.84, 0.86], rgb2=[0.68, 0.71, 0.74], width=512, height=512)
mat = spec.add_material(name="grid"); mat.textures[mj.mjtTextureRole.mjTEXROLE_RGB] = "grid"; mat.texrepeat = [10, 10]
spec.worldbody.add_geom(name="floor", type=mj.mjtGeom.mjGEOM_PLANE, size=[30, 30, 0.1], material="grid")
spec.worldbody.add_light(pos=[0, 0, 4], dir=[0, 0, -1], diffuse=[0.7, 0.7, 0.7], type=mj.mjtLightType.mjLIGHT_DIRECTIONAL)
m = spec.compile(); m.vis.global_.offwidth, m.vis.global_.offheight = W, H
m.vis.headlight.ambient[:] = [0.45, 0.45, 0.45]; m.vis.headlight.diffuse[:] = [0.6, 0.6, 0.6]
d = mj.MjData(m); ren = mj.Renderer(m, H, W); font = ImageFont.load_default(size=16)
FL = m.geom("floor").id
G = {"head": ["collision_head1"], "chest": ["collision_torso_upper"],
     "hand": ["collision_left_elbow_end", "collision_right_elbow_end"]}
G = {k: [m.geom(n).id for n in v] for k, v in G.items()}


def frame(z, t, label):
  fps = float(np.ravel(z["fps"])[0]); i = min(int(t * fps), len(z["joint_pos"]) - 1)
  d.qpos[:3] = z["body_pos_w"][i, 0]; d.qpos[3:7] = z["body_quat_w"][i, 0]; d.qpos[7:] = z["joint_pos"][i]
  mj.mj_kinematics(m, d); mj.mj_collision(m, d)
  c = {k: min(mj.mj_geomDistance(m, d, g, FL, 2.0, None) for g in v) for k, v in G.items()}
  cam = mj.MjvCamera(); cam.lookat[:] = [d.qpos[0], d.qpos[1], 0.4]
  cam.distance, cam.azimuth, cam.elevation = DIST, AZ, EL
  ren.update_scene(d, camera=cam)
  img = Image.fromarray(ren.render()); dr = ImageDraw.Draw(img)
  dr.rectangle([0, 0, W, 44], fill=(255, 255, 255))
  dr.text((6, 3), f"{label}  t={i / fps:.2f}s", fill=(0, 0, 0), font=font)
  dr.text((6, 23), f"head {c['head']*100:4.1f}  chest {c['chest']*100:4.1f}  hand {c['hand']*100:4.1f} cm", fill=(160, 0, 0), font=font)
  return np.asarray(img)


out, ncols, items = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
tiles = [(it.split("=", 1)[0], dict(np.load(it.split("=", 1)[1]))) for it in items]
dur = max(len(z["joint_pos"]) / float(np.ravel(z["fps"])[0]) for _, z in tiles) + 0.5
nrows = -(-len(tiles) // ncols)
w = imageio.get_writer(out, fps=FPS, codec="libx264", quality=7, macro_block_size=8)
for t in np.arange(0, dur, 1.0 / FPS / SLOW):
  canvas = np.full((nrows * H, ncols * W, 3), 255, np.uint8)
  for k, (label, z) in enumerate(tiles):
    r, c = divmod(k, ncols); canvas[r * H:(r + 1) * H, c * W:(c + 1) * W] = frame(z, t, label)
  w.append_data(canvas)
w.close(); print("wrote", out)
