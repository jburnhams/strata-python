"""Wide-colour pictures come back in sRGB; everything else is left exactly as it was."""

import io
import os
import struct
from pathlib import Path

import pytest
from PIL import Image, ImageCms

from strata_python import images

# D50-adapted colorants (red, green, blue) of each space.
P3 = ((0.5151, 0.2412, -0.0011), (0.2920, 0.6922, 0.0419), (0.1571, 0.0666, 0.7841))
ADOBE = ((0.6097, 0.3111, 0.0195), (0.2053, 0.6257, 0.0609), (0.1492, 0.0632, 0.7446))
SRGB = ((0.4361, 0.2225, 0.0139), (0.3851, 0.7169, 0.0971), (0.1431, 0.0606, 0.7141))


def srgb_curve(v: float) -> float:
    return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4


def profile(colorants: tuple[tuple[float, float, float], ...], gamma: float | None = None) -> bytes:
    """A minimal matrix ICC profile: the given primaries, with a plain gamma or (None) sRGB's curve as a table."""

    def xyz(x: float, y: float, z: float) -> bytes:
        return b"XYZ \0\0\0\0" + struct.pack(">3i", *(round(v * 65536) for v in (x, y, z)))

    if gamma:
        curve = b"curv\0\0\0\0" + struct.pack(">IH", 1, round(gamma * 256))
    else:
        curve = b"curv\0\0\0\0" + struct.pack(
            ">I1024H", 1024, *(round(srgb_curve(i / 1023) * 65535) for i in range(1024))
        )
    desc = b"desc\0\0\0\0" + struct.pack(">I", 3) + b"XY\0" + bytes(78)
    tags = [(b"desc", desc), (b"wtpt", xyz(0.9642, 1.0, 0.8249))]
    tags += [(n, xyz(*c)) for n, c in zip((b"rXYZ", b"gXYZ", b"bXYZ"), colorants, strict=True)]
    tags += [(n, curve) for n in (b"rTRC", b"gTRC", b"bTRC")]
    offset, table, body = 128 + 4 + 12 * len(tags), b"", b""
    for name, data in tags:
        data += bytes(-len(data) % 4)
        table += name + struct.pack(">II", offset + len(body), len(data))
        body += data
    head = bytearray(128)
    head[0:4] = struct.pack(">I", offset + len(body))
    head[8:12] = struct.pack(">I", 0x02400000)
    head[12:24] = b"mntrRGB XYZ "
    head[36:40] = b"acsp"
    head[68:80] = struct.pack(">3i", 63190, 65536, 54061)
    return bytes(head) + struct.pack(">I", len(tags)) + table + body


def save(path: Path, colour: tuple[int, ...] = (200, 60, 60), mode: str = "RGB", **info: object) -> str:
    Image.new(mode, (32, 24), colour).save(path, **info)  # pyright: ignore[reportArgumentType]
    return str(path)


def pixel(im: Image.Image) -> tuple[int, ...]:
    value = im.getpixel((5, 5))
    assert isinstance(value, tuple)
    return tuple(int(v) for v in value)


def near(got: tuple[int, ...], want: tuple[int, ...], by: int = 3) -> bool:
    return all(abs(a - b) <= by for a, b in zip(got, want, strict=True))


# What (200, 60, 60) in each space is in sRGB (worked out by hand with the published matrices).
@pytest.mark.parametrize(
    ("wide", "want"), [(profile(P3), (218, 42, 52)), (profile(ADOBE, 2.19921875), (232, 57, 57))], ids=["p3", "adobe"]
)
def test_a_wide_colour_picture_is_converted_once(tmp_path: Path, wide: bytes, want: tuple[int, ...]) -> None:
    path = save(tmp_path / "a.png", icc_profile=wide)
    im = images.open_upright(path)
    assert near(pixel(im), want), pixel(im)
    assert "icc_profile" not in im.info
    assert pixel(images.to_srgb(im)) == pixel(im)
    kept = images.open_upright(path, srgb=False)
    assert pixel(kept) == (200, 60, 60)
    assert kept.info["icc_profile"] == wide


@pytest.mark.parametrize(
    "tag", [None, ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes(), profile(SRGB), b"not a profile"]
)
def test_untagged_srgb_and_broken_profiles_are_left_alone(tmp_path: Path, tag: bytes | None) -> None:
    path = save(tmp_path / "a.png", **({} if tag is None else {"icc_profile": tag}))
    assert pixel(images.open_upright(path)) == (200, 60, 60)
    out = images.thumbnail(path, 16, cache_dir=tmp_path / "c")
    assert os.path.basename(out) == images.stat_key(path, 16, 85, 1) + ".jpg"


def test_alpha_palette_grey_and_cmyk(tmp_path: Path) -> None:
    wide = profile(P3)
    rgba = images.open_upright(save(tmp_path / "a.png", (200, 60, 60, 77), "RGBA", icc_profile=wide))
    assert rgba.mode == "RGBA"
    assert near(pixel(rgba), (218, 42, 52, 77))
    pal = Image.new("RGB", (32, 24), (200, 60, 60)).convert("P", palette=Image.Palette.ADAPTIVE)
    pal.save(tmp_path / "p.png", icc_profile=wide)
    assert near(pixel(images.open_upright(tmp_path / "p.png")), (218, 42, 52))
    grey = images.open_upright(save(tmp_path / "g.png", (128,), "L", icc_profile=wide))
    assert grey.mode == "L"
    assert grey.getpixel((0, 0)) == 128
    cmyk = images.open_upright(save(tmp_path / "c.jpg", (0, 128, 128, 0), "CMYK", icc_profile=wide))
    assert cmyk.mode == "CMYK"


@pytest.mark.parametrize("space", [b"GRAY", b"CMYK"])
def test_an_rgb_picture_with_another_kind_of_profile_is_left_alone(tmp_path: Path, space: bytes) -> None:
    other = bytearray(profile(P3))
    other[16:20] = space  # the header's colour space
    im = images.open_upright(save(tmp_path / "a.png", icc_profile=bytes(other)))
    assert pixel(im) == (200, 60, 60)
    assert im.info["icc_profile"] == bytes(other)


def test_a_transparent_palette_picture_keeps_its_transparency_as_alpha(tmp_path: Path) -> None:
    pal = Image.new("P", (32, 24), 0)
    pal.putpalette([200, 60, 60, 0, 0, 0])
    pal.paste(1, (16, 0, 32, 24))
    pal.save(tmp_path / "p.png", icc_profile=profile(P3), transparency=1)
    im = images.open_upright(tmp_path / "p.png")
    assert im.mode == "RGBA"
    assert near(pixel(im), (218, 42, 52, 255))
    assert im.getchannel("A").getpixel((20, 5)) == 0
    assert "transparency" not in im.info
    assert "icc_profile" not in im.info


def test_turned_and_drafted_pictures_are_converted(tmp_path: Path) -> None:
    exif = Image.Exif()
    exif[0x0112] = 6
    path = save(tmp_path / "a.jpg", icc_profile=profile(P3), exif=exif.tobytes(), quality=95)
    im = images.open_upright(path, draft=(8, 8))
    assert im.height > im.width
    assert near(pixel(im), (218, 42, 52), 6)


def test_thumbnails_and_crops_of_wide_files_are_converted_and_keyed_apart(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    path = save(tmp_path / "a.jpg", icc_profile=profile(P3), quality=95)
    out = images.thumbnail(path, 16, cache_dir=cache)
    assert near(pixel(Image.open(out)), (218, 42, 52), 6)
    assert os.path.basename(out) != images.stat_key(path, 16, 85, 1) + ".jpg"
    face = images.crop(path, (2, 2, 20, 20), 16, cache_dir=cache)
    assert near(pixel(Image.open(face).convert("RGB")), (218, 42, 52), 6)
    plain = save(tmp_path / "b.jpg", quality=95)
    assert os.path.basename(images.thumbnail(plain, 16, cache_dir=cache)) == images.stat_key(plain, 16, 85, 1) + ".jpg"


def test_a_made_picture_that_carries_a_profile_is_converted(tmp_path: Path) -> None:
    path = save(tmp_path / "a.png", icc_profile=profile(P3))
    out = images.thumbnail(path, 16, cache_dir=tmp_path / "c", make=lambda p, _px: Image.open(p))
    assert near(pixel(Image.open(out)), (218, 42, 52), 6)
    data = images.jpeg_bytes(Image.open(path), 95)
    assert near(pixel(Image.open(io.BytesIO(data))), (218, 42, 52), 6)
