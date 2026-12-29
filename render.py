"""Render one headless frame. Each process loads exactly one Vulkan ICD."""
import argparse
import json
import os
import struct
from pathlib import Path

os.environ["WGPU_BACKEND_TYPE"] = "Vulkan"

import wgpu
from PIL import Image

WIDTH, HEIGHT = 960, 540
FORMAT = "rgba8unorm"
SHADER = Path(__file__).with_name("dusk.wgsl")


def source(layers):
    common = SHADER.read_text()
    if layers:
        return """
@group(0) @binding(0) var<uniform> viewport: vec4f;
""" + common + """
struct Targets {
    @location(0) color: vec4f,
    @location(1) material: vec4f,
}
@fragment fn fs(@builtin(position) p: vec4f) -> Targets {
    let v = landscape(p.xy);
    return Targets(vec4f(v.rgb, 1.0), vec4f(v.a, p.xy / viewport.xy, 1.0));
}
"""
    constant = f"const viewport = vec4f({WIDTH}., {HEIGHT}., 0., 0.);\n"
    return constant + common + """
@fragment fn fs(@builtin(position) p: vec4f) -> @location(0) vec4f {
    return vec4f(landscape(p.xy).rgb, 1.0);
}
"""


def render(dst, expected, layers):
    dst.mkdir(parents=True, exist_ok=True)
    for name in ("adapter.json", "color.png", "material.png"):
        (dst / name).unlink(missing_ok=True)
    adapter = wgpu.gpu.request_adapter_sync()
    info = dict(adapter.info)
    name = info["device"]
    print(f'{name} via {info["backend_type"]}', flush=True)
    if info["backend_type"] != "Vulkan" or expected not in name.lower():
        raise RuntimeError(f"Expected Vulkan on {expected}, found {name}")
    count = 2 if layers else 1
    # The original one-target driver lost its device in this scene.
    # This rejects that build before the first queue submission.
    if expected == "cudavk" and adapter.limits["max-color-attachments"] < 4:
        raise RuntimeError("Use the tested cudavk preview for this shader.")
    device = adapter.request_device_sync(required_limits=adapter.limits)
    shader = device.create_shader_module(code=source(layers))
    textures = [device.create_texture(
        size=(WIDTH, HEIGHT, 1), format=FORMAT,
        usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.COPY_SRC,
    ) for _ in range(count)]
    pipeline = device.create_render_pipeline(
        layout="auto", vertex={"module": shader, "entry_point": "vs"},
        fragment={"module": shader, "entry_point": "fs", "targets": [{"format": FORMAT} for _ in textures]},
    )
    if layers:
        params = device.create_buffer_with_data(
            data=struct.pack("<4f", WIDTH, HEIGHT, 0, 0), usage=wgpu.BufferUsage.UNIFORM)
        bind_group = device.create_bind_group(
            layout=pipeline.get_bind_group_layout(0),
            entries=[{"binding": 0, "resource": {"buffer": params, "offset": 0, "size": 16}}],
        )
    encoder = device.create_command_encoder()
    render_pass = encoder.begin_render_pass(color_attachments=[
        {"view": texture.create_view(), "load_op": "clear", "store_op": "store", "clear_value": (0, 0, 0, 0)}
        for texture in textures
    ])
    render_pass.set_pipeline(pipeline)
    if layers:
        render_pass.set_bind_group(0, bind_group)
    render_pass.draw(3)
    render_pass.end()
    device.queue.submit([encoder.finish()])
    for texture, label in zip(textures, ("color", "material")):
        rgba = device.queue.read_texture(
            {"texture": texture}, {"bytes_per_row": WIDTH * 4, "rows_per_image": HEIGHT}, (WIDTH, HEIGHT, 1))
        picture = Image.frombytes("RGBA", (WIDTH, HEIGHT), bytes(rgba))
        if picture.getchannel("A").getextrema() != (255, 255):
            raise RuntimeError(f"Missing pixels in {label}")
        picture.save(dst / (label + ".png"))
    (dst / "adapter.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--expect", choices=("llvmpipe", "cudavk"), required=True)
    cli.add_argument("--layers", action="store_true", help="Use a uniform and a second color attachment.")
    opt = cli.parse_args()
    render(opt.out, opt.expect, opt.layers)
