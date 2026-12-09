"""grade: the pure parts (validation, filters, `.cube` files) and, against the real ffmpeg, what the filters do to a
colour patch. The patches are flat colours whose Y, U and V are read back with signalstats, so a wrong matrix shows as
a shift of tens of levels, not a pixel of noise.

CI installs ffmpeg and sets STRATA_TEST_FFMPEG=1, so a missing tool fails there; elsewhere the ffmpeg tests skip and say why."""

import os
import re
import shutil
import subprocess

import pytest

from strata_python import grade, media, mediatime, render
from strata_python.mediatime import Span

HAVE = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))
needs_ffmpeg = pytest.mark.skipif(
    not HAVE and not os.environ.get("STRATA_TEST_FFMPEG"),
    reason="ffmpeg is not installed (CI sets STRATA_TEST_FFMPEG=1 so it fails there instead)",
)


# --- pure ------------------------------------------------------------------------------------------------------------


def test_grade_is_checked_and_the_identity_adds_no_filter():
    assert grade.Grade().is_identity
    assert grade.fix_filters(grade.Grade()) == []
    assert grade.fix_filters(None) == []
    for bad in (
        {"black": 0.5, "white": 0.5}, {"black": -0.1}, {"white": 1.2}, {"gain": (0.1, 1, 1)},
        {"gain": (1, 1, 9)}, {"saturation": -1}, {"saturation": 5},
    ):  # fmt: skip
        with pytest.raises(ValueError, match=r"between|satisfy"):
            grade.Grade(**bad)  # pyright: ignore[reportArgumentType]


def test_fix_filters_name_the_matrix_on_both_sides_of_the_rgb_work():
    f = grade.fix_filters(grade.Grade(black=0.05, white=0.95, gain=(1.1, 1.0, 0.9), saturation=1.2))
    assert f[0] == "scale=in_color_matrix=bt709:in_range=tv"
    assert f[1] == "format=gbrp"
    assert any(x.startswith("colorlevels=") for x in f)
    assert any(x.startswith("colorchannelmixer=") for x in f)
    assert f[-3:] == ["scale=out_color_matrix=bt709:out_range=tv", "format=yuv420p", "eq=saturation=1.200000"]
    assert grade.fix_filters(grade.Grade(saturation=0.5)) == ["eq=saturation=0.500000"]


def test_source_colour_by_tag_then_by_size():
    def stream(**kw):
        raw = {k: v for k, v in kw.items() if k.startswith("color")}
        return media.Stream(
            index=0, kind="video", codec="h264", duration=1, bit_rate=None, height=kw.get("height"), raw=raw
        )

    assert grade.source_colour(stream(height=576)) == "bt601-6-625"
    assert grade.source_colour(stream(height=480)) == "bt601-6-525"
    assert grade.source_colour(stream(height=1080)) is None
    assert grade.source_colour(stream(height=576, color_space="bt709")) is None  # its own tag wins
    assert grade.source_colour(stream(height=1080, color_space="smpte170m")) == "bt601-6-525"
    assert grade.source_colour(stream(height=576, color_space="bt2020nc")) == "bt2020"
    assert grade.source_colour(stream(height=576, color_space="fcc")) is None
    with pytest.raises(ValueError, match="HDR"):
        grade.source_colour(stream(height=2160, color_space="bt2020nc", color_transfer="smpte2084"))
    assert grade.source_colour(stream(height=576, color_space="unknown")) == "bt601-6-625"
    assert grade.to_709(None) == []
    assert "iall=bt601-6-625" in grade.to_709("bt601-6-625")[0]


def test_cube_files_are_written_read_and_refused_when_wrong(tmp_path):
    p = tmp_path / "id.cube"
    grade.write_cube(p, lambda r, g, b: (r, g, b), size=5, title="identity")
    assert grade.read_cube_size(p) == 5
    short = tmp_path / "short.cube"
    short.write_text("LUT_3D_SIZE 3\n0 0 0\n")
    for text, why in (
        ("LUT_3D_SIZE 3\n0 0 0\n", "rows"), ("0 0 0\n", "LUT_3D_SIZE"), ("LUT_1D_SIZE 4\n", "1D"),
        ("LUT_3D_SIZE 2\nDOMAIN_MAX 2 2 2\n", "domain"), ("LUT_3D_SIZE 2\nLUT_3D_INPUT_RANGE 0.1 0.9\n", "input range"),
    ):  # fmt: skip
        bad = tmp_path / "bad.cube"
        bad.write_text(text)
        with pytest.raises(ValueError, match=why):
            grade.read_cube_size(bad)
    with pytest.raises(ValueError, match="rows"):
        grade.Look(str(short))  # refused when it is made, not when ffmpeg runs
    with pytest.raises(ValueError, match="at least 2"):
        grade.write_cube(tmp_path / "x.cube", lambda r, g, b: (r, g, b), size=1)
    # values are clamped to the range the reader accepts
    grade.write_cube(p, lambda r, g, b: (r * 3, -1, b), size=2)
    assert "1.000000 0.000000" in p.read_text()


def test_look_checks_and_picks_its_filter(tmp_path):
    cube = tmp_path / "a b.cube"
    grade.write_cube(cube, lambda r, g, b: (r, g, b), size=2)
    assert grade.Look(str(cube)).kind == "lut3d"
    assert grade.Look("x.PNG").kind == "haldclut"
    for kw in ({"strength": 1.5}, {"strength": -0.1}, {"interp": "cubic"}):
        with pytest.raises(ValueError, match=r"strength|interpolation"):
            grade.Look(str(cube), **kw)  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match="single quote"):
        grade.Look(str(tmp_path / "it's.cube"))
    with pytest.raises(ValueError, match="a look is a"):
        grade.Look("look.txt")
    full = grade.look_graph(grade.Look(str(cube)), "vj", None, "v")
    assert len(full) == 1
    assert full[0].startswith("[vj]scale=in_color_matrix=bt709")
    assert full[0].endswith("[v]")
    assert "file='" in full[0]  # quoted, so a space or a comma in the path is literal
    assert grade._escape("C:\\x\\a b.cube").endswith(
        "\\:/x/a b.cube'"
    )  # a drive's colon is escaped for the option parser
    assert "interp=tetrahedral" in full[0]
    half = grade.look_graph(grade.Look(str(cube), strength=0.5), "vj", None, "v")
    assert half[0] == "[vj]split[vj_a][vj_b]"
    assert "all_opacity=0.500000" in half[-1]
    assert half[-1].endswith("[v]")
    assert grade.look_graph(grade.Look(str(cube), strength=0), "vj", None, "v") == ["[vj]null[v]"]
    hald = grade.look_graph(grade.Look("c.png"), "vj", 3, "v")
    assert "[3:v]haldclut=interp=tetrahedral" in hald[1]
    assert "format=rgb24" in hald[0]
    with pytest.raises(ValueError, match="needs its picture"):
        grade.look_graph(grade.Look("c.png"), "vj", None, "v")


# --- real ffmpeg -----------------------------------------------------------------------------------------------------


def _make(out, *args):
    if not HAVE:
        pytest.fail("ffmpeg and ffprobe must be installed for this test")
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args, str(out)], check=True)
    return str(out)


def _yuv(path) -> tuple[float, float, float]:
    """The mean Y, U and V of the first frame of `path`, as the file stores them (signalstats)."""
    out = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-frames:v", "1", "-vf",
         "signalstats,metadata=print:key=lavfi.signalstats.YAVG:file=-,metadata=print:key=lavfi.signalstats.UAVG:file=-,"
         "metadata=print:key=lavfi.signalstats.VAVG:file=-", "-f", "null", "-"],
        check=True, capture_output=True, text=True,
    ).stdout  # fmt: skip
    got = {m.group(1): float(m.group(2)) for m in re.finditer(r"lavfi\.signalstats\.([YUV]AVG)=([0-9.]+)", out)}
    return got["YAVG"], got["UAVG"], got["VAVG"]


@pytest.fixture(scope="module")
def patches(tmp_path_factory):
    d = tmp_path_factory.mktemp("grade")
    red = "color=c=0xC03020:size={}:rate=25:duration=1"
    tag709 = ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv"]
    enc = ["-c:v", "libx264", "-qp", "0", "-pix_fmt", "yuv420p"]
    return {
        "hd": _make(d / "hd.mp4", "-f", "lavfi", "-i", red.format("1280x720"), *tag709, *enc),
        "sd": _make(d / "sd.mkv", "-f", "lavfi", "-i", red.format("720x576"), *enc),  # untagged: read as PAL 601
        "grey": _make(d / "grey.mkv", "-f", "lavfi", "-i", "color=c=0x808080:size=720x576:rate=25:duration=1", *enc),
        "dir": d,
    }


def _render(cuts, out, **output):
    render.render(cuts, str(out), output=render.Output(**output))
    return _yuv(out)


def _span():
    return Span.of(0, "1/2")


def _near(a, b, tol):
    return all(abs(x - y) <= tol for x, y in zip(a, b, strict=True))


@needs_ffmpeg
def test_hd_source_is_unchanged_and_the_output_is_tagged_709(patches, tmp_path):
    src = _yuv(patches["hd"])
    got = _render([render.Cut(patches["hd"], _span())], tmp_path / "o.mp4")
    assert _near(got, src, 2.5)
    probe = media.probe(tmp_path / "o.mp4")
    assert probe.video is not None
    assert [probe.video.raw.get(k) for k in ("color_space", "color_primaries", "color_transfer", "color_range")] == [
        "bt709", "bt709", "bt709", "tv",
    ]  # fmt: skip


@needs_ffmpeg
def test_sd_tape_is_converted_from_601_so_colour_moves_and_grey_does_not(patches, tmp_path):
    red_src, grey_src = _yuv(patches["sd"]), _yuv(patches["grey"])
    red = _render([render.Cut(patches["sd"], _span())], tmp_path / "r.mp4")
    grey = _render([render.Cut(patches["grey"], _span())], tmp_path / "g.mp4")
    assert _near(grey, grey_src, 2.5)  # neutral stays neutral
    assert max(abs(a - b) for a, b in zip(red, red_src, strict=True)) > 4  # a saturated colour is re-encoded for 709


@needs_ffmpeg
def test_a_grade_changes_the_cut_and_goes_in_the_manifest(patches, tmp_path):
    plain = _render([render.Cut(patches["hd"], _span())], tmp_path / "p.mp4")
    less_red = grade.Grade(gain=(0.6, 1.0, 1.0))
    made = render.render(
        [render.Cut(patches["hd"], _span(), grade=less_red)], str(tmp_path / "g.mp4"), output=render.Output()
    )
    got = _yuv(tmp_path / "g.mp4")
    assert got[2] < plain[2] - 15  # V falls with the red
    assert made.manifest()["cuts"][0]["grade"] == less_red.to_json()
    sat0 = _render([render.Cut(patches["hd"], _span(), grade=grade.Grade(saturation=0))], tmp_path / "s.mp4")
    assert abs(sat0[1] - 128) < 3  # no saturation: no chroma
    assert abs(sat0[2] - 128) < 3
    lifted = _render([render.Cut(patches["hd"], _span(), grade=grade.Grade(black=0.2))], tmp_path / "l.mp4")
    assert lifted[0] < plain[0]  # a higher black point darkens


@needs_ffmpeg
def test_an_identity_look_changes_nothing_and_a_swap_look_moves_colour(patches, tmp_path):
    ident, swap = tmp_path / "id.cube", tmp_path / "swap.cube"
    grade.write_cube(ident, lambda r, g, b: (r, g, b), size=17)
    grade.write_cube(swap, lambda r, g, b: (b, g, r), size=17)
    plain = _render([render.Cut(patches["hd"], _span())], tmp_path / "p.mp4")
    same = _render([render.Cut(patches["hd"], _span())], tmp_path / "i.mp4", look=grade.Look(str(ident)))
    assert _near(same, plain, 3)  # a round trip through RGB names its matrix, so it does not drift
    blue = _render([render.Cut(patches["hd"], _span())], tmp_path / "b.mp4", look=grade.Look(str(swap)))
    assert blue[2] < plain[2] - 30  # red became blue: V falls
    assert blue[1] > plain[1] + 30  # and U rises
    half = _render([render.Cut(patches["hd"], _span())], tmp_path / "h.mp4", look=grade.Look(str(swap), strength=0.5))
    assert blue[2] < half[2] < plain[2]
    assert plain[1] < half[1] < blue[1]
    none = _render([render.Cut(patches["hd"], _span())], tmp_path / "n.mp4", look=grade.Look(str(swap), strength=0))
    assert _near(none, plain, 2.5)


@needs_ffmpeg
def test_a_hald_clut_picture_is_a_look_and_the_manifest_names_the_file(patches, tmp_path):
    hald = _make(tmp_path / "id.png", "-f", "lavfi", "-i", "haldclutsrc=8", "-frames:v", "1")
    plain = _render([render.Cut(patches["hd"], _span())], tmp_path / "p.mp4")
    look = grade.Look(hald)
    made = render.render([render.Cut(patches["hd"], _span())], str(tmp_path / "h.mp4"), output=render.Output(look=look))
    assert _near(_yuv(tmp_path / "h.mp4"), plain, 4)
    assert made.manifest()["output"]["look"]["sha256"] == look.to_json()["sha256"]
    mixed = _render([render.Cut(patches["hd"], _span())], tmp_path / "m.mp4", look=grade.Look(hald, strength=0.5))
    assert _near(mixed, plain, 4)


@needs_ffmpeg
def test_one_look_covers_every_cut_of_an_edit(patches, tmp_path):
    swap = tmp_path / "swap.cube"
    grade.write_cube(swap, lambda r, g, b: (b, g, r), size=17)
    cuts = [render.Cut(patches["hd"], Span.of(0, "1/4")), render.Cut(patches["sd"], Span.of(0, "1/4"))]
    out = tmp_path / "two.mp4"
    made = render.render(cuts, str(out), output=render.Output(look=grade.Look(str(swap))))
    assert made.frames == 14  # 7 frames start in each quarter second
    assert mediatime.text(made.duration) == "14/25"
    assert _yuv(out)[2] < 128  # red turned blue in the first cut


@needs_ffmpeg
def test_partial_strength_weights_the_graded_picture_by_the_strength(patches, tmp_path):
    swap = tmp_path / "swap.cube"
    grade.write_cube(swap, lambda r, g, b: (b, g, r), size=17)
    cut = [render.Cut(patches["hd"], _span())]
    plain = _render(cut, tmp_path / "p.mp4")
    full = _render(cut, tmp_path / "f.mp4", look=grade.Look(str(swap)))
    quarter = _render(cut, tmp_path / "q.mp4", look=grade.Look(str(swap), strength=0.25))
    # a quarter of the way from the plain picture to the graded one, not three quarters
    want = plain[1] + 0.25 * (full[1] - plain[1])
    assert abs(quarter[1] - want) < 8
    assert abs(quarter[1] - plain[1]) < abs(quarter[1] - full[1])


@needs_ffmpeg
def test_full_range_source_is_converted_to_tv_range_not_relabelled(patches, tmp_path):
    full = _make(
        tmp_path / "full.mkv", "-f", "lavfi", "-i", "color=c=0xFFFFFF:size=320x240:rate=25:duration=1",
        "-vf", "scale=out_range=pc,format=yuv420p", "-color_range", "pc", "-c:v", "libx264", "-qp", "0",
    )  # fmt: skip
    assert _yuv(full)[0] > 250  # white at the top of the full range
    got = _render([render.Cut(full, _span())], tmp_path / "o.mp4")
    assert 232 <= got[0] <= 238  # TV-range white, not a full-range 255 labelled TV


@needs_ffmpeg
def test_a_source_with_an_odd_height_still_renders(tmp_path):
    odd = _make(
        tmp_path / "odd.mkv", "-f", "lavfi", "-i", "color=c=0xC03020:size=640x479:rate=25:duration=1",
        "-c:v", "libx264rgb", "-qp", "0", "-colorspace", "smpte170m",
    )  # fmt: skip
    _render([render.Cut(odd, _span())], tmp_path / "o.mp4")
    probe = media.probe(tmp_path / "o.mp4")
    assert probe.video is not None
    assert probe.video.height is not None
    assert probe.video.height % 2 == 0


def test_a_cut_look_is_a_lut_filter_and_a_strength_is_baked_into_the_table(tmp_path):
    cube = tmp_path / "inv.cube"
    grade.write_cube(cube, lambda r, g, b: (1 - r, 1 - g, 1 - b), size=5)
    assert grade.cut_look_filters(None, str(tmp_path), "0") == []
    assert grade.cut_look_filters(grade.Look(str(cube), 0.0), str(tmp_path), "0") == []
    full = grade.cut_look_filters(grade.Look(str(cube)), str(tmp_path), "0")
    assert any(f.startswith("lut3d=file=") and "inv.cube" in f for f in full)
    half = grade.cut_look_filters(grade.Look(str(cube), 0.5), str(tmp_path), "3")
    assert any("look-3.cube" in f for f in half)
    mixed = tmp_path / "look-3.cube"
    assert grade.read_cube_size(mixed) == 5
    rows = [ln.split() for ln in mixed.read_text().splitlines() if len(ln.split()) == 3 and ln[0].isdigit()]
    assert {tuple(r) for r in rows} == {("0.500000",) * 3}  # halfway between a colour and its inverse is mid grey
    hald = tmp_path / "h.png"
    hald.write_bytes(b"")
    with pytest.raises(ValueError, match="not a Hald CLUT"):
        grade.cut_look_filters(grade.Look(str(hald)), str(tmp_path), "0")


def test_a_partial_cut_look_needs_a_cube(tmp_path):
    dat = tmp_path / "l.3dl"
    dat.write_text("3DMESH\n")
    assert grade.cut_look_filters(grade.Look(str(dat)), str(tmp_path), "0")  # full strength: ffmpeg reads it
    with pytest.raises(ValueError, match=r"needs a \.cube"):
        grade.cut_look_filters(grade.Look(str(dat), 0.5), str(tmp_path), "0")


def test_a_partial_cut_look_refuses_what_baking_would_change(tmp_path):
    wild = tmp_path / "wild.cube"
    wild.write_text("LUT_3D_SIZE 2\n" + "\n".join(f"{2 * x - 0.5} 0 0" for x in [0, 1] * 4) + "\n")
    assert grade.cut_look_filters(grade.Look(str(wild)), str(tmp_path), "0")  # full strength reads it as it is
    with pytest.raises(ValueError, match="outside 0 to 1"):
        grade.cut_look_filters(grade.Look(str(wild), 0.5), str(tmp_path), "0")
    ok = tmp_path / "ok.cube"
    grade.write_cube(ok, lambda r, g, b: (r, g, b), size=2)
    with pytest.raises(ValueError, match="nearest"):
        grade.cut_look_filters(grade.Look(str(ok), 0.5, "nearest"), str(tmp_path), "0")
    assert grade.cut_look_filters(grade.Look(str(ok), 1.0, "nearest"), str(tmp_path), "0")
