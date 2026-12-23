"""Render a fresh showcase.py trace with an EGL studio and a tracking camera."""

import argparse
import json
import subprocess
from functools import lru_cache
from pathlib import Path

import moderngl as gl
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ASSETS = Path(__file__).with_name("studio")


def unit(v):
    return v / np.linalg.norm(v)


def view(eye, focus):
    back = unit(eye - focus)
    right = unit(np.cross([0, 0, 1], back))
    v = np.eye(4)
    v[:3, :3] = np.stack([right, np.cross(back, right), back])
    v[:3, 3] = -v[:3, :3] @ eye
    return v


def projection(fov, aspect, position):
    scale = 1 / np.tan(np.deg2rad(fov) / 2)
    return np.array(
        [
            [scale / aspect, 0, 1 - 2 * position, 0],
            [0, scale, 0, 0],
            [0, 0, -1.002, -0.2002],
            [0, 0, -1, 0],
        ]
    )


def smooth(t, start, end):
    u = np.clip((t - start) / (end - start), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def dolly(t):
    # Azimuth in world space, elevation, distance, lens angle, screen fraction.
    stops = np.array(
        [
            [0, -28, 3, 3.30, 28, 0.705],
            [3.2, -61, 6, 3.55, 27, 0.617],
            [6.8, -96, 10, 3.35, 29, 0.49],
            [10.6, -61, 42, 3.9, 32, 0.52],
            [14.4, 4, 24, 3.45, 30, 0.54],
            [17.6, -36, 7, 3.42, 29, 0.635],
            [20, -49, 3.5, 3.55, 28, 0.705],
        ]
    )
    j = np.clip(np.searchsorted(stops[:, 0], t), 1, len(stops) - 1)
    left, right = stops[j - 1], stops[j]
    return left[1:] + smooth(t, left[0], right[0]) * (right[1:] - left[1:])


def mat(u, matrix):
    u.write(matrix.swapaxes(-1, -2).astype("f4").tobytes())


def visor(m, index, geom):
    """Visual-only smoked insert under the stock open helmet. No collision or inertial changes."""
    u, v = np.meshgrid(
        np.linspace(0, 2 * np.pi, 65), np.linspace(-np.pi / 2, np.pi / 2, 33)
    )
    sphere = np.stack(
        (np.cos(v) * np.cos(u), np.cos(v) * np.sin(u), np.sin(v)), axis=-1
    )
    radii = np.array([0.061, 0.050, 0.071])
    origin = np.array([0.003, 0, 0.406])
    tri = (
        np.array(
            [
                sphere[:-1, :-1],
                sphere[:-1, 1:],
                sphere[1:, 1:],
                sphere[:-1, :-1],
                sphere[1:, 1:],
                sphere[1:, :-1],
            ]
        )
        .transpose(1, 2, 0, 3)
        .reshape(-1, 3)
    )
    r = np.zeros(9)
    mj.mju_quat2Mat(r, m.geom_quat[geom])
    pos = (tri * radii + origin - m.geom_pos[geom]) @ r.reshape(3, 3)
    n = (tri / radii) @ r.reshape(3, 3)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    return np.column_stack([pos, n, np.tile([index, 1.0], (len(pos), 1))])


def route(path):
    # Store path distance and time in floor coordinates. This keeps edges
    # antialiased at every zoom level and cuts per-frame CPU uploads.
    field = np.full((1024, 2048, 2), 1e3, dtype="f4")
    for i in range(30, 880):
        center = (path[i] + 2) * 128
        x, y = np.rint(center).astype(int)
        direction = unit(path[i + 1] - path[i - 1])
        yy, xx = np.mgrid[y - 21 : y + 22, x - 21 : x + 22]
        dx, dy = xx + 0.5 - center[0], yy + 0.5 - center[1]
        along = dx * direction[0] + dy * direction[1]
        across = dy * direction[0] - dx * direction[1]
        stride = max(0.1, np.linalg.norm(path[i + 1] - path[i - 1]) * 64)
        cells = field[y - 21 : y + 22, x - 21 : x + 22]
        close = np.abs(along) < stride * 0.66
        cells[close, 0] = i + along[close] / stride
        cells[close, 1] = across[close] / 128
    return field


class Studio:
    def __init__(self, take, width):
        self.width, self.height = width, width * 9 // 16
        self.model = m = mj.MjModel.from_binary_path(str(take / "g1.mjb"))
        self.state = mj.MjData(m)
        self.report = json.loads((take / "metrics.json").read_text())
        with np.load(take / "trace.npz") as z:
            self.q = z["qpos"]
            self.measured = z["measured"]
            self.goal = z["goal"]
        if self.report["fall"] or len(self.q) != 1000 or self.report["dt"] != 0.02:
            raise ValueError("Use the complete 20-second showcase course")
        # Only the dolly and the painted ground trace are smoothed.
        kernel = unit(np.exp(-0.5 * (np.arange(-24, 25) / 9) ** 2))
        self.path = np.stack(
            [
                np.convolve(np.pad(r, 24, mode="edge"), kernel / kernel.sum(), "valid")
                for r in self.q[:, :2].T
            ],
            axis=1,
        )
        self.sun = unit(np.array([0.74, -0.54, 1.27]))
        c = self.context = gl.create_standalone_context(backend="egl", require=330)
        self.size = (self.width, self.height)
        self.scene = c.simple_framebuffer(self.size, components=4, samples=4)
        self.final = c.simple_framebuffer(self.size, components=4)
        self.shadow = c.depth_texture((2048, 2048))
        self.shadows = c.framebuffer(depth_attachment=self.shadow)
        self.raw = c.sampler(
            texture=self.shadow, compare_func="", filter=(gl.NEAREST, gl.NEAREST)
        )
        self.depth = c.sampler(
            texture=self.shadow, compare_func="<=", repeat_x=False, repeat_y=False
        )
        self.reflection = c.texture((self.width // 2, self.height // 2), 4)
        self.reflected = c.framebuffer(
            self.reflection, c.depth_renderbuffer(self.reflection.size)
        )
        self.reflection.repeat_x = self.reflection.repeat_y = False
        self.trail = c.texture((2048, 1024), 2, route(self.path).tobytes(), dtype="f4")
        self.trail.repeat_x = self.trail.repeat_y = False
        self.trail.use(2)

        def shader(name):
            return (ASSETS / name).read_text()

        # The stock MJCF visual geometry is read directly from the compiled G1.
        self.ids = np.flatnonzero(
            (m.geom_group == 2) & (m.geom_type == mj.mjtGeom.mjGEOM_MESH)
        )
        if len(self.ids) != 35:
            raise ValueError("Expected 35 G1 visual meshes")
        meshes = []
        for i, g in enumerate(self.ids):
            k = m.geom_dataid[g]
            first = m.mesh_faceadr[k]
            sl = slice(first, first + m.mesh_facenum[k])
            xyz = m.mesh_vert[m.mesh_face[sl].reshape(-1) + m.mesh_vertadr[k]]
            normals = m.mesh_normal[
                m.mesh_facenormal[sl].reshape(-1) + m.mesh_normaladr[k]
            ]
            tag = np.tile([i, m.geom_matid[g] == 2], (len(xyz), 1))
            meshes.append(np.column_stack((xyz, normals, tag)))
            if m.mesh(k).name == "robot/head_link":
                meshes.append(visor(m, i, g))
        buffer = c.buffer(np.vstack(meshes).astype("f4").tobytes())
        common = "#version 330\n" + shader("lights.glsl")
        self.body = c.program(
            vertex_shader=shader("body.vert"),
            fragment_shader=common + shader("body.frag"),
        )
        self.floor = c.program(
            vertex_shader=shader("floor.vert"),
            fragment_shader=common + shader("floor.frag"),
        )
        self.zpass = c.program(
            vertex_shader=shader("body.vert"),
            fragment_shader="#version 330\nvoid main() {}",
        )
        self.skin = c.vertex_array(
            self.body, [(buffer, "3f 3f 2f", "vertex", "normal", "part")]
        )
        self.caster = c.vertex_array(
            self.zpass, [(buffer, "3f 12x 2f", "vertex", "part")]
        )
        self.ground = c.vertex_array(self.floor, [])
        for program in (self.floor, self.body):
            if "sun" in program:
                program["sun"].value = tuple(self.sun)
            program["depthMap"].value = 0
            program["filtered"].value = 1
        self.floor["screen"].value = self.size
        self.floor["marks"].value = 2
        self.floor["reflected"].value = 3
        self.leg = [
            m.body(f"robot/{side}_ankle_roll_link").id for side in ("left", "right")
        ]

    def render(self, i, shot="film"):
        hero = shot == "cover"
        c, m, d = self.context, self.model, self.state
        t = i / 50.0
        d.qpos[:] = self.q[i]
        mj.mj_forward(m, d)
        pose = np.tile(np.eye(4), (len(self.ids), 1, 1))
        pose[:, :3, :3] = d.geom_xmat[self.ids].reshape(-1, 3, 3)
        pose[:, :3, 3] = d.geom_xpos[self.ids]
        center = np.r_[self.path[i], 0.655]
        az, el, dist, fov, offset = (
            dolly(t) if not hero else (-56, 6, 3.42, 27.7, 0.703)
        )
        if shot in {"FRONT", "SIDE"}:
            az, el, dist, fov, offset = (
                (0 if shot == "FRONT" else -90),
                6,
                3.42,
                28,
                0.5,
            )
        a, e = np.deg2rad([az, el])
        eye = center + dist * np.array(
            [np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)]
        )
        camera = projection(fov, self.width / self.height, offset) @ view(eye, center)
        light = np.diag([0.68, 0.68, -0.32, 1.0])
        light[2, 3] = -1.28
        light = light @ view(center + self.sun * 4, center)
        c.enable(gl.DEPTH_TEST)
        self.shadows.use()
        self.shadows.clear()
        mat(self.zpass["camera"], light)
        mat(self.zpass["pose"], pose)
        self.caster.render()
        self.raw.use(0)
        self.depth.use(1)
        self.trail.use(2)
        self.floor["frame"].value = float(i)
        for program in (self.body, self.floor):
            mat(program["lightSpace"], light)
            program["eye"].value = tuple(eye)
        mat(self.body["pose"], pose)
        radii = [
            0.09,
            0.058,
            0.071,
            0.069,
            0.042,
            0.058,
            0.071,
            0.069,
            0.042,
            0.142,
            0.089,
            0.05,
            0.05,
            0.05,
            0.05,
        ]
        ids = [0, 2, 4, 5, 7, 8, 10, 11, 13, 16, 18, 19, 22, 27, 30]
        centers = d.xipos[m.geom_bodyid[self.ids[ids]]]
        self.body["occluders"].write(
            np.column_stack((centers, radii)).astype("f4").tobytes()
        )
        self.reflected.use()
        self.reflected.clear()
        mat(self.body["camera"], camera @ np.diag([1.0, 1.0, -1.0, 1.0]))
        self.skin.render()
        self.reflection.build_mipmaps()
        self.reflection.use(3)
        self.scene.use()
        self.scene.clear()
        c.disable(gl.DEPTH_TEST)
        mat(self.floor["inverseCamera"], np.linalg.inv(camera))
        self.floor["center"].value = tuple(self.path[i])
        self.floor["focus"].value = (
            1.0 if hero else 1.0 - smooth(t, 1.8, 3.3) + smooth(t, 18.5, 19.3),
            float(shot == "film"),
        )
        self.floor["foot"].write(d.xpos[self.leg].astype("f4").tobytes())
        self.floor["stop"].value = smooth(t, 17.6, 18.24) if not hero else 0.0
        self.ground.render(vertices=3)
        c.enable(gl.DEPTH_TEST)
        mat(self.body["camera"], camera)
        self.skin.render()
        c.copy_framebuffer(self.final, self.scene)
        buf = self.final.read(components=3, alignment=1)
        return Image.frombytes("RGB", self.size, buf, "raw", "RGB", 0, -1)


INK = (18, 27, 36)
GRAY = (58, 73, 86)
ORANGE = (239, 68, 13)
BLUE = (0, 116, 179)


@lru_cache(None)
def font(size, weight):
    name = "DejaVuSansMono.ttf" if weight == "Mono" else f"Lato-{weight}.ttf"
    return ImageFont.truetype(name, size)


def titles(image, s, i, hero=False):
    width, height = image.size
    scale = width / 1280
    t = i / 50
    intro = 1.0 if hero else 1.0 - smooth(t, 1.85, 2.18)
    out = smooth(t, 19, 19.34) if not hero else 0.0
    turn = 340 <= i < 720
    brand = BLUE if turn and not hero else ORANGE
    layer = Image.new("RGBA", image.size)
    canvas = ImageDraw.Draw(layer)

    def xy(x, y):
        return round(x * scale), round(y * scale)

    def label(x, y, words, size, weight="Bold", color=INK, anchor="ls"):
        canvas.text(
            xy(x, y),
            words,
            fill=color,
            font=font(round(size * scale), weight),
            anchor=anchor,
        )

    def line(coords, clr, wide=1):
        canvas.line(
            [xy(*p) for p in coords],
            fill=clr,
            width=max(1, round(wide * scale)),
            joint="curve",
        )

    def composite(alpha):
        if alpha > 0:
            mask = layer.getchannel("A")
            if alpha < 1:
                mask = mask.point(lambda x: int(x * alpha))
            image.paste(layer, mask=mask)
        canvas.rectangle((0, 0, width, height), fill=(0, 0, 0, 0))

    if intro > 0 or out > 0:
        y = int(10 * (1 - intro - out))
        x = 76
        label(x, 144 + y, "H U M A N O I D    L O C O M O T I O N", 16, "Heavy", GRAY)
        label(x - 6, 294 + y, "G1", 157, "Black")
        for j in range(3):
            a = 293 + j * 30
            canvas.polygon(
                [
                    xy(a, 294 + y),
                    xy(a + 30, 220 + y),
                    xy(a + 49, 220 + y),
                    xy(a + 19, 294 + y),
                ],
                fill=ORANGE,
            )
        label(x - 3, 393 + y, "SUPER PSM", 89, "Black")
        line([(x, 426 + y), (x + 67, 426 + y)], ORANGE, 4)
        label(x, 480 + y, "World model + Predictive Style Matching", 24, "Bold")
        label(x, 516 + y, "MuJoCo   /   29 joints   /   50 Hz", 18, "Mono", GRAY)
        composite(float(intro + out))
    if hero:
        return image
    live = smooth(t, 2.18, 2.51) * (1.0 - smooth(t, 18.66, 19.0))
    if live > 0:
        for x0, y0, x1, y1 in [(32, 27, 365, 355), (1014, 27, 1246, 195)]:
            box = (*xy(x0, y0), *xy(x1, y1))
            region = image.crop(box).filter(ImageFilter.GaussianBlur(10 * scale))
            plate = Image.blend(
                region, Image.new("RGB", region.size, (244, 246, 250)), 0.74
            )
            mask = Image.new("L", region.size)
            ImageDraw.Draw(mask).rounded_rectangle(
                (0, 0, plate.width - 1, plate.height - 1),
                radius=round(scale * 9),
                fill=round(255 * live),
            )
            image.paste(plate, box, mask)
        line([(55, 49), (55, 73)], brand, 6)
        label(72, 69, "G1   /   SUPER PSM", 22, "Black")
        label(
            53,
            138,
            ("Left turn" if i < 530 else "Right turn")
            if turn
            else ("Stop" if i >= 880 else "Forward"),
            37,
            "Heavy",
        )
        axis = 2 if turn else 0
        units = "rad/s" if turn else "m/s"
        begin = max(i - 9, 0)
        request = s.goal[i, axis]
        value = s.measured[begin : i + 1, axis].mean()
        if abs(value) < 0.005:
            value = 0
        label(54, 182, "TARGET", 15, "Heavy", GRAY)
        label(187, 182, "MEAN  0.2 s", 15, "Heavy", GRAY)
        label(52, 227, f"{request:.2f}", 35, "Black")
        label(185, 227, f"{value:.2f}", 35, "Black", brand)
        advance = font(round(35 * scale), "Black").getlength(f"{value:.2f}") / scale
        label(192 + advance, 227, units, 16, "Mono", GRAY)
        start, end = (340, 720) if turn else (0, 340) if i < 340 else (720, 1000)

        def graph(j, v):
            return (
                96 + 244 * (j - start) / (end - start),
                292 - 60 * v if turn else 328 - 60 * v,
            )

        high, low = (0.6, -0.6) if turn else (1.2, 0.0)
        for v in [high, 0.0, low] if turn else [high, low]:
            y = graph(start, v)[1]
            line([(96, y), (340, y)], (191, 200, 209))
            label(88, y + 4, f"{v:.1f}", 12, "Mono", GRAY, "rs")

        for j in range(start, end - 6, 15):
            line(
                [graph(j, s.goal[j, axis]), graph(j + 7, s.goal[j + 7, axis])],
                GRAY,
                1.5,
            )
        path = [
            graph(j, s.measured[max(j - 9, 0) : j + 1, axis].mean())
            for j in range(start, i + 1, 2)
        ]
        if len(path) > 1:
            baseline = graph(start, 0)[1]
            canvas.polygon(
                [
                    xy(path[0][0], baseline),
                    *[xy(*pt) for pt in path],
                    xy(path[-1][0], baseline),
                ],
                fill=(*brand, 30),
            )
            line(path, brand, 2.6)
        x, y = graph(i, value)
        canvas.ellipse([xy(x - 4, y - 4), xy(x + 4, y + 4)], fill=brand)
        # Top-down route in world coordinates.
        route = [(1042 + 16 * x, 122 - 16 * y) for x, y in s.path]
        line(route, (141, 158, 170), 3)
        line(route[: min(340, i + 1)], ORANGE, 3)
        if turn or i >= 720:
            line(route[339 : min(720, i + 1)], BLUE, 3)
        if i >= 720:
            line(route[719 : i + 1], ORANGE, 3)
        x, y = route[i]
        canvas.ellipse(
            [xy(x - 6, y - 6), xy(x + 6, y + 6)],
            fill=INK,
            outline="white",
            width=max(1, round(scale)),
        )
        label(1218, 169, f"{(i + 1) * 0.02:05.2f} / 20.00 s", 16, "Mono", GRAY, "rs")
        composite(float(live))
    return image


def movie(studio, out):
    # Every control tick becomes exactly one frame, without interpolation.
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-video_size",
        f"{studio.width}x{studio.height}",
        "-framerate",
        "50",
        "-i",
        "-",
        "-an",
        "-vf",
        "scale=out_color_matrix=bt709,format=yuv420p",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-c:v",
        "libx264",
        "-threads",
        "6",
        "-crf",
        "17",
        "-preset",
        "medium",
        "-movflags",
        "+faststart",
        str(out),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as pipe:
        for i in range(len(studio.q)):
            frame = titles(studio.render(i), studio, i)
            pipe.stdin.write(frame.tobytes())
            if i % 100 == 0:
                print(f"{i}/{len(studio.q)}", flush=True)
        pipe.stdin.close()
        if pipe.wait():
            raise RuntimeError("Video encoding failed")


def dual(studio, out):
    # Four 0.68 second cycles of straight walking, two synchronized cameras.
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-video_size",
        "1920x864",
        "-framerate",
        "25",
        "-i",
        "-",
        "-filter_complex",
        "[0:v]scale=960:432:flags=lanczos,split[p][v];[p]palettegen=stats_mode=full:max_colors=224[pal];[v][pal]paletteuse=dither=bayer:bayer_scale=4",
        "-loop",
        "0",
        str(out),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as pipe:
        for i in range(198, 334, 2):
            frame = Image.new("RGB", (1920, 864))
            draw = ImageDraw.Draw(frame)
            for k, label in enumerate(("FRONT", "SIDE")):
                image = studio.render(i, shot=label)
                frame.paste(image.crop((288, 0, 1248, 864)), (960 * k, 0))
                x = 960 * k + 48
                draw.rectangle((x, 48, x + 8, 80), fill=ORANGE)
                draw.text((x + 24, 42), label, font=font(32, "Black"), fill=INK)
            draw.line((960, 0, 960, 864), fill=(247, 248, 251), width=4)
            pipe.stdin.write(frame.tobytes())
        pipe.stdin.close()
        if pipe.wait():
            raise RuntimeError("GIF encoding failed")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("take", type=Path, help="Output of tools/showcase.py --output")
    p.add_argument(
        "output", type=Path, help="New destination file (.mp4, .png or .gif)"
    )
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a new file")
    if args.output.suffix == ".mp4":
        movie(Studio(args.take, 1920), args.output)
    elif args.output.suffix == ".gif":
        dual(Studio(args.take, 1536), args.output)
    elif args.output.suffix == ".png":
        studio = Studio(args.take, 2560)
        titles(studio.render(200, shot="cover"), studio, 200, True).save(
            args.output, optimize=True
        )
    else:
        p.error("Choose .mp4, .png or .gif")


if __name__ == "__main__":
    main()
