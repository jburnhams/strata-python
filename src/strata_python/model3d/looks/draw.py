"""The server's program for looks: runs any of them over a prepared scene on WebGPU, with no browser (wgpu, over Vulkan,
Metal or Direct3D 12; Mesa's lavapipe where there is no graphics card). strata-react's runs the same files in a page.

On one graphics driver the two give the same picture. Drivers differ in the last bits, so between machines a few points
on edges differ. Needs the `looks` and `model3d` extras."""

import io
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import wgpu  # pyright: ignore[reportMissingTypeStubs]
from numpy.typing import NDArray
from PIL import Image

from strata_python.model3d.looks import Colour, Json, Look, load, text
from strata_python.model3d.looks.scene import HELD, STRIDE, Camera, Scene

LENS, NEAR, FAR = 30, 0.1, 20
LARGEST = 4096
WRAPS = {33071: "clamp-to-edge", 33648: "mirror-repeat", 10497: "repeat"}
SIZES = (3, 3, 2, 3, 3)  # of what a point holds, STRIDE in all


class CannotDraw(RuntimeError):
    """There is no WebGPU here, or it refused. The message says which."""


@dataclass(frozen=True)
class _Pass:
    owner: str
    spec: Json
    reads: tuple[str, ...]  # the full names of the pictures it reads
    layout: Any
    pipe: Any
    culled: Any  # the same, leaving out what faces away (but not from a shadow, which has no picture)


class Renderer:
    """Draws looks. Keep one for many pictures: a look is compiled once. Not for use from two threads at a time."""

    def __init__(self) -> None:
        try:
            self._adapter: Any = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
            self._device: Any = self._adapter.request_device_sync()
        except Exception as e:  # wgpu raises plain RuntimeError and its own kinds, by platform
            raise CannotDraw(f"No graphics driver here can draw a look: {e}") from e
        self._made: dict[str, tuple[_Pass, ...]] = {}
        self._mover: Any = None  # made for the first scene that moves
        every, seen = wgpu.ShaderStage.VERTEX | wgpu.ShaderStage.FRAGMENT, wgpu.ShaderStage.FRAGMENT
        numbers = {"binding": 0, "visibility": every, "buffer": {"type": "uniform"}}
        smooth = {"visibility": seen, "sampler": {"type": "filtering"}}
        skin = {"binding": 1, "visibility": seen, "texture": {"sample_type": "float"}}
        self._frame = self._device.create_bind_group_layout(entries=[numbers, {"binding": 1, **smooth}])
        self._part = self._device.create_bind_group_layout(entries=[numbers, skin, {"binding": 2, **smooth}])

    @property
    def driver(self) -> str:
        """What is drawing, for a log or a doctor."""
        info: Any = self._adapter.info
        return f"{info['device']} ({info['backend_type']})"

    def draw(
        self,
        look: Look,
        scene: Scene,
        size: int = 1024,
        camera: Camera | None = None,
        ground: Colour | None = None,
        time: float = 0,
        move: str | None = None,
    ) -> bytes:
        """A square PNG, cut out unless a `ground` colour is given (sRGB, 0 to 1; `look.ground` is what suits it).
        `time` is seconds into `move`, one of `scene.moves`, and moves a look that moves by itself. CannotDraw when the driver refuses, ValueError for a size over 4096."""
        pixels = self.pixels(look, scene, size, camera, ground, time, move)
        out = io.BytesIO()
        Image.fromarray(pixels).save(out, "PNG")
        return out.getvalue()

    def pixels(
        self,
        look: Look,
        scene: Scene,
        size: int = 1024,
        camera: Camera | None = None,
        ground: Colour | None = None,
        time: float = 0,
        move: str | None = None,
    ) -> NDArray[np.uint8]:
        """`draw`'s picture as (size, size, 4), its colours not multiplied by its cover."""
        if not 16 <= size <= LARGEST:
            raise ValueError(f"A look is drawn from 16 to {LARGEST} points across.")
        bones = scene.bones(move, time) if move is not None else None
        try:
            return self._draw(self._steps(look), scene, size, camera or scene.camera, ground, time, bones)
        except (wgpu.GPUError, RuntimeError) as e:
            raise CannotDraw(f"{look.title} could not be drawn: {e}") from e

    # ---- a look, ready to run

    def _steps(self, look: Look) -> tuple[_Pass, ...]:
        known = load(look.name) == look
        if known and look.name in self._made:
            return self._made[look.name]
        under = load(look.over) if look.over else None
        code = self._device.create_shader_module(code=look.code())
        steps = (*(self._steps(under) if under else ()), *(self._compile(look, under, code, p) for p in look.passes))
        if known:  # one with numbers of its own is not worth keeping
            self._made[look.name] = steps
        return steps

    def _compile(self, look: Look, under: Look | None, code: Any, p: Json) -> _Pass:
        d, reads, model = self._device, p.get("reads", []), p["draws"] != "picture"
        entries: list[Json] = []
        for i, r in enumerate(reads):
            kind = "float" if "." in r else "depth"
            entries.append({"binding": i, "visibility": wgpu.ShaderStage.FRAGMENT, "texture": {"sample_type": kind}})
        layout = d.create_bind_group_layout(entries=entries)
        groups = [self._frame, layout, self._part] if model else [self._frame, layout]
        attributes: list[Json] = []
        for i, n in enumerate(SIZES):
            attributes.append({"format": f"float32x{n}", "offset": 4 * sum(SIZES[:i]), "shader_location": i})
        depth = {"format": "depth32float", "depth_write_enabled": True, "depth_compare": "less"}

        def pipe(cull: str) -> Any:
            return d.create_render_pipeline(
                layout=d.create_pipeline_layout(bind_group_layouts=groups),
                vertex={
                    "module": code,
                    "entry_point": p["vertex"],
                    "buffers": [{"array_stride": STRIDE * 4, "attributes": attributes}] if model else [],
                },
                primitive={"topology": "triangle-list", "cull_mode": cull},
                depth_stencil=depth if p.get("depth") else None,
                multisample={"count": p.get("samples", 1)},
                fragment={
                    "module": code,
                    "entry_point": p["fragment"],
                    "targets": [{"format": f} for f in p.get("targets", [])],
                }
                if "fragment" in p
                else None,
            )

        def full(r: str) -> str:
            if under and r == "under.0":
                return f"{under.name}/{under.passes[-1]['name']}.0"
            if under and r == "under.shape":
                return f"{under.name}/{under.shape}"
            return f"{look.name}/{r}"

        plain = pipe("none")
        return _Pass(
            look.name, p, tuple(map(full, reads)), layout, plain, pipe("back") if model and "targets" in p else plain
        )

    # ---- one picture

    def _buffer(self, data: bytes, usage: int) -> Any:
        return self._device.create_buffer_with_data(data=data, usage=usage)

    def _skin(self, width: int, height: int, data: bytes) -> Any:
        size, usage = (width, height, 1), wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST
        t = self._device.create_texture(size=size, format="rgba8unorm-srgb", usage=usage)
        rows = {"bytes_per_row": width * 4, "rows_per_image": height}
        self._device.queue.write_texture({"texture": t}, data, rows, size)
        return t.create_view()

    def _parts(self, scene: Scene) -> list[tuple[Json, Any]]:
        facts, data = scene.facts, scene.data
        skins: dict[int | None, Any] = {None: self._skin(1, 1, b"\xff" * 4)}
        for key, i in facts["images"].items():
            skins[int(key)] = self._skin(
                i["width"], i["height"], data[i["at"] : i["at"] + 4 * i["width"] * i["height"]]
            )
        out: list[tuple[Json, Any]] = []
        for p in facts["parts"]:
            values = [*p["colour"], *p["glow"], p["metal"], p["rough"], p["transmission"], p["cutoff"], 0]
            across, down = (WRAPS[w] for w in p["wrap"])
            sampler = self._device.create_sampler(
                mag_filter="linear", min_filter="linear", address_mode_u=across, address_mode_v=down
            )
            numbers = self._buffer(np.array(values, "<f4").tobytes(), wgpu.BufferUsage.UNIFORM)
            out.append((p, self._group(self._part, [{"buffer": numbers}, skins[p["image"]], sampler])))
        return out

    def _move(self, orders: Any, scene: Scene, bones: NDArray[np.float32], points: Any) -> None:
        """Puts the points where the bones have them, before anything is drawn."""
        d, at, count = self._device, scene.facts["moves"]["held"], scene.facts["points"]
        if self._mover is None:
            code = d.create_shader_module(code=text("move.wgsl"))
            self._mover = d.create_compute_pipeline(
                layout="auto", compute={"module": code, "entry_point": "move_points"}
            )
        held = self._buffer(scene.data[at : at + count * HELD * 4], wgpu.BufferUsage.STORAGE)
        where = self._buffer(bones.tobytes(), wgpu.BufferUsage.STORAGE)
        e = orders.begin_compute_pass()
        e.set_pipeline(self._mover)
        buffers = [{"buffer": b} for b in (held, where, points)]
        e.set_bind_group(0, self._group(self._mover.get_bind_group_layout(0), buffers))
        e.dispatch_workgroups(-(-count // 64))
        e.end()

    def _group(self, layout: Any, resources: Sequence[Any]) -> Any:
        entries = [{"binding": i, "resource": r} for i, r in enumerate(resources)]
        return self._device.create_bind_group(layout=layout, entries=entries)

    def _draw(
        self,
        steps: tuple[_Pass, ...],
        scene: Scene,
        size: int,
        camera: Camera,
        ground: Colour | None,
        time: float,
        bones: NDArray[np.float32] | None,
    ) -> NDArray[np.uint8]:
        d, facts, usage = self._device, scene.facts, wgpu.BufferUsage
        split = facts["points"] * STRIDE * 4
        points = self._buffer(scene.data[:split], usage.VERTEX | usage.STORAGE)
        order = self._buffer(scene.data[split : split + facts["corners"] * 4], usage.INDEX)
        view, lens = matrices(camera)
        behind = [*ground, 1] if ground else [0, 0, 0, 0]
        numbers = [*facts["low"], 0, *facts["high"], 0, size, size, time, 0, *behind]
        frame = np.concatenate([view.T.ravel(), lens.T.ravel(), numbers]).astype("<f4").tobytes()
        smooth = d.create_sampler(mag_filter="linear", min_filter="linear")
        first = self._group(self._frame, [{"buffer": self._buffer(frame, usage.UNIFORM)}, smooth])
        parts = self._parts(scene)

        read = {r for s in steps for r in s.reads}
        made: dict[str, Any] = {}
        spare: dict[tuple[Any, ...], Any] = {}  # what no later pass reads is drawn over: at 4096 across it is gigabytes
        orders = d.create_command_encoder()
        if bones is not None:
            self._move(orders, scene, bones, points)

        def target(kind: str, across: int, samples: int, key: Any) -> Any:
            use = wgpu.TextureUsage.RENDER_ATTACHMENT
            if samples == 1:
                use |= wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_SRC
            slot = (kind, across, samples, key)
            if key is None or slot not in spare:
                t = d.create_texture(size=(across, across, 1), format=kind, sample_count=samples, usage=use)
                if key is None:
                    return t
                spare[slot] = t
            return spare[slot]

        for s in steps:
            p, across, samples = s.spec, s.spec.get("size", size), s.spec.get("samples", 1)
            colours: list[Json] = []
            for i, kind in enumerate(p.get("targets", [])):
                made[f"{s.owner}/{p['name']}.{i}"] = t = target(kind, across, 1, None)
                c: Json = {
                    "view": t.create_view(),
                    "clear_value": (0, 0, 0, 0),
                    "load_op": "clear",
                    "store_op": "store",
                }
                if samples > 1:
                    c |= {"view": target(kind, across, samples, i).create_view(), "resolve_target": c["view"]}
                    c["store_op"] = "discard"
                colours.append(c)
            depth = None
            if p.get("depth"):
                name = f"{s.owner}/{p['name']}"
                t = target("depth32float", across, samples, None if name in read else "depth")
                made[name] = t
                depth = {
                    "view": t.create_view(),
                    "depth_clear_value": 1.0,
                    "depth_load_op": "clear",
                    "depth_store_op": "store" if name in read else "discard",
                }
            e = orders.begin_render_pass(color_attachments=colours, depth_stencil_attachment=depth)
            e.set_bind_group(0, first)
            e.set_bind_group(1, self._group(s.layout, [made[r].create_view() for r in s.reads]))
            if p["draws"] == "picture":
                e.set_pipeline(s.pipe)
                e.draw(3)
            else:
                e.set_vertex_buffer(0, points)
                e.set_index_buffer(order, "uint32")
                for part, group in parts:
                    if part["glass"] == (p["draws"] == "glass"):
                        e.set_pipeline(s.pipe if part["both"] else s.culled)
                        e.set_bind_group(2, group)
                        e.draw_indexed(part["count"], 1, part["first"])
            e.end()

        last = made[f"{steps[-1].owner}/{steps[-1].spec['name']}.0"]
        row = -(-size * 4 // 256) * 256  # rows are copied in blocks of 256 bytes
        out = d.create_buffer(size=row * size, usage=usage.COPY_DST | usage.MAP_READ)
        whole = (size, size, 1)
        orders.copy_texture_to_buffer(
            {"texture": last}, {"buffer": out, "bytes_per_row": row, "rows_per_image": size}, whole
        )
        d.queue.submit([orders.finish()])
        out.map_sync("READ")
        pixels = np.frombuffer(out.read_mapped(), np.uint8).reshape(size, row // 4, 4)[:, :size].copy()
        out.unmap()
        return pixels


def matrices(camera: Camera) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """The camera's view and lens, with depth from 0 to 1 as WebGPU has it."""
    y, p = math.radians(camera.yaw), math.radians(camera.pitch)
    ahead = np.array([-math.cos(p) * math.sin(y), math.sin(p), math.cos(p) * math.cos(y)])
    right = np.array([-math.cos(y), 0, -math.sin(y)])
    view = np.eye(4)
    view[:3, :3] = [right, np.cross(right, ahead), -ahead]
    view[2, 3] = -camera.away
    t = 1 / math.tan(math.radians(LENS) / 2)
    deep = [[0, 0, FAR / (NEAR - FAR), NEAR * FAR / (NEAR - FAR)], [0, 0, -1, 0]]
    return view, np.array([[t, 0, 0, 0], [0, t, 0, 0], *deep])
