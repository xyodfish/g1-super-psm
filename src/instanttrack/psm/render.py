"""Render an unedited ONNX-driven closed-loop rollout recorded by psm.deploy."""

import argparse
import json
import subprocess
from functools import lru_cache
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .deploy import model
from .task import DT


@lru_cache(None)
def font(size, kind="Regular"):
    if kind == "mono":
        return ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", size
        )
    return ImageFont.truetype(
        f"/usr/share/fonts/opentype/noto/NotoSansCJK-{kind}.ttc", size, index=2
    )


def studio(m):
    # A half-meter floor grid. Only rendering parameters change.
    m.vis.global_.fovy = 33
    m.vis.quality.shadowsize = 4096
    m.vis.map.shadowclip = 3.5
    m.vis.quality.offsamples = 4
    m.vis.headlight.ambient[:] = 0.52
    m.vis.headlight.diffuse[:] = 0.46
    m.vis.headlight.specular[:] = 0.18
    m.light_dir[0] = [0.19, 0.12, -1.0]
    m.light_diffuse[0] = 0.46
    m.light_diffuse[1] = 0.10
    m.light_specular[:] = 0.16
    m.mat_reflectance[0] = 0
    m.mat_specular[0] = 0
    m.mat_texrepeat[0] = [1, 1]
    tex = m.tex_data.reshape(int(m.tex_height[0]), int(m.tex_width[0]), 3)
    tex[:] = [170, 186, 193]
    tex[:: len(tex) // 2] = [115, 136, 144]
    tex[:, :: len(tex) // 2] = [115, 136, 144]
    tex[:2] = [129, 145, 152]
    tex[:, :2] = [129, 145, 152]
    m.vis.rgba.fog[:] = [0.78, 0.83, 0.86, 1]
    m.vis.map.fogstart = 1.8
    m.vis.map.fogend = 6.0


def overlay(im, j, tr, c, view):
    draw = ImageDraw.Draw(im, "RGBA")
    dark = (11, 32, 42, 231)
    white = "#f6fafb"
    mint = "#76efce"
    muted = "#b4c9d4"

    def text(x, y, s, size, color=white, kind="Regular", anchor="lm"):
        draw.text((x, y), s, font=font(size, kind), fill=color, anchor=anchor)

    speed = tr["measured"][max(j - 9, 0) : j + 1].mean(0)
    speed[np.abs(speed) < 0.005] = 0
    cmd = tr["goal"][j, :3]
    vx, vy, w = cmd
    if abs(w) > 0.1:
        label = "左转" if w > 0 else "右转"
    elif abs(vy) > 0.05:
        label = "左移" if vy > 0 else "右移"
    elif vx < 0:
        label = "后退"
    elif vx > 0.75:
        label = "快走"
    elif vx > 0.0:
        label = "前行"
    else:
        label = "站立"
    draw.rounded_rectangle((38, 38, 392, 138), radius=12, fill=dark)
    text(60, 70, "G1   /   PSM  +  WM", 26, white, "Bold")
    text(
        60,
        111,
        f"ONNX   •   50 Hz   /   {c['weights'].upper()}  {c['iteration']}",
        15,
        mint,
        "mono",
    )
    draw.rounded_rectangle((38, 156, 392, 492), radius=12, fill=dark)
    text(61, 196, label, 29, white, "Bold")
    text(366, 196, f"{(j + 1) * DT:05.2f} s", 20, muted, "mono", "rm")
    draw.line((60, 230, 369, 230), fill=(255, 255, 255, 62))
    for x, t in ((60, "速度"), (240, "指令"), (365, "实测")):
        text(x, 258, t, 18, muted, anchor="lm" if x == 60 else "rm")
    for idx, key in enumerate(["前向", "侧向", "转向"]):
        y = 302 + idx * 47
        text(60, y, key, 20)
        text(240, y, f"{cmd[idx]:+.2f}", 22, white, "mono", "rm")
        text(365, y, f"{speed[idx]:+.2f}", 22, mint, "mono", "rm")
    text(60, 441, "平移 m/s     转向 rad/s", 15, muted)
    text(60, 467, "实测为最近 0.2 秒均值", 15, muted)
    caption = {"orbit": "平地仿真", "front": "正面", "side": "侧面"}[view]
    text(1240, 678, f"MuJoCo   /   {caption}   •   1×", 18, "#102934", "Medium", "rm")
    draw.rectangle((0, 713, 1279, 719), fill=dark)
    draw.rectangle((0, 713, int(1279 * (j + 1) / len(tr["qpos"])), 719), fill="#19ac92")
    return im


def render(directory, preview=False, view="orbit"):
    suffix = "" if view == "orbit" else "_" + view
    c = json.loads((directory / "g1_psm.json").read_text())
    tr = dict(np.load(directory / "trajectory.npz"))
    m = model()
    studio(m)
    data = mj.MjData(m)
    cam = mj.MjvCamera()
    opt = mj.MjvOption()
    opt.geomgroup[3:] = 0
    q = tr["qpos"]
    n = len(q)
    # Stabilize only the camera against rapid yaw oscillation.
    w, x, y, z = q[:, 3:7].T
    heading = np.unwrap(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    heading = np.rad2deg(
        np.convolve(np.pad(heading, 9, mode="edge"), np.ones(19) / 19, mode="valid")
    )
    if not preview:
        proc = subprocess.Popen(
            [
                "ffmpeg",
                "-nostdin",
                "-loglevel",
                "error",
                "-n",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                "1280x720",
                "-r",
                "50",
                "-i",
                "-",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "16",
                "-threads",
                "4",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(directory / f"g1_psm{suffix}.mp4"),
            ],
            stdin=subprocess.PIPE,
        )
    try:
        with mj.Renderer(m, 720, 1280) as renderer:
            for j in [0, n // 2, n - 1] if preview else range(n):
                data.qpos[:] = q[j]
                mj.mj_forward(m, data)
                # Filter only camera translation. Robot poses and timing are untouched.
                center = q[max(j - 10, 0) : min(j + 11, n), :2].mean(0)
                a = 129 + 18 * np.sin(2 * np.pi * j / n)
                if view != "orbit":
                    a = heading[j] + (180 if view == "front" else 90)
                cam.distance = 3.15 if view == "orbit" else 2.94
                cam.azimuth = a
                cam.elevation = -19 if view == "orbit" else -6
                angle = np.deg2rad(a)
                cam.lookat[:2] = center - 0.47 * np.array(
                    [np.sin(angle), -np.cos(angle)]
                )
                cam.lookat[2] = 0.65
                data.light_xpos[0] = [*center, 3.5]
                renderer.update_scene(data, cam, scene_option=opt)
                if view != "orbit":
                    # The low camera would look into empty black space above the floor.
                    scene = renderer.scene
                    direction = np.array([np.cos(angle), np.sin(angle), 0.0])
                    normal = np.array([-np.sin(angle), np.cos(angle), 0.0])
                    wall = scene.geoms[scene.ngeom]
                    mj.mjv_initGeom(
                        wall,
                        mj.mjtGeom.mjGEOM_BOX,
                        np.array([7.0, 0.02, 4.0]),
                        np.r_[center, 2.0] + direction * 5,
                        np.stack((normal, -direction, [0.0, 0.0, 1.0]), -1).flatten(),
                        np.array([0.70, 0.79, 0.83, 1.0], np.float32),
                    )
                    wall.specular = 0
                    scene.ngeom += 1
                image = overlay(Image.fromarray(renderer.render()), j, tr, c, view)
                if preview:
                    image.save(directory / f"preview{suffix}_{j}.jpg", quality=94)
                else:
                    proc.stdin.write(image.tobytes())
    finally:
        if not preview:
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("Encoding failed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--preview", action="store_true")
    p.add_argument("--view", choices=("front", "side", "orbit"), default="orbit")
    args = p.parse_args()
    render(args.directory, args.preview, args.view)
