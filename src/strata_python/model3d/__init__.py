"""3D models: reading glTF, and writing them out as other formats (the [model3d] extra: numpy and Pillow).

    from strata_python.model3d.export import FORMATS, Options, export
    out = export(glb_bytes, "md2", Options(name="ranger", kind="player"))
    out.files   # {"players/ranger/tris.md2": b"...", ...}
    out.zip()   # the same as one download

`gltf` reads and packs the masters; `bake` turns their materials into one picture; `export` is the list of formats an
app offers, each of which is a module (`quake2`, `obj`). A new format is one more entry there, so an app that shows
`FORMATS` offers it with no change of its own."""
