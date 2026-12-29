"""Compare software Vulkan and the pinned cudavk preview on one L4 worker."""
import hashlib
import json
from pathlib import Path

import modal

DRIVER = "517ff685ec515825b03ed5e570f55513fc4a7520"
SOURCE_TREE = "581e03dd1543335163bfcbc03db3930cb9879e1c"
CUDA = "/usr/local/cuda-12.8/targets/x86_64-linux"
ROOT = Path(__file__).resolve().parent
app = modal.App("vulkan-on-cuda-demo")

# Build only open source driver code from the named commit. CUDA components
# come from NVIDIA packages and remain in the worker image.
image = (
    modal.Image.from_registry("ubuntu:24.04", add_python="3.12")
    .apt_install("build-essential", "ninja-build", "bison", "flex", "pkg-config", "git", "curl",
                 "llvm-18-dev", "clang-18", "glslang-tools", "spirv-tools", "libdrm-dev",
                 "libexpat1-dev", "zlib1g-dev", "libzstd-dev", "libelf-dev", "libvulkan-dev",
                 "vulkan-tools", "mesa-vulkan-drivers", "libxkbcommon0", "zstd")
    .pip_install("meson==1.9.1", "mako", "pyyaml", "packaging", "Pillow", "numpy")
    .run_commands(
        "curl -fsSL --retry 3 https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb -o /tmp/keyring.deb && "
        "echo 'd2a6b11c096396d868758b86dab1823b25e14d70333f1dfa74da5ddaf6a06dba  /tmp/keyring.deb' | sha256sum -c - && dpkg -i /tmp/keyring.deb",
        "apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends cuda-nvrtc-dev-12-8 cuda-cudart-dev-12-8 cuda-driver-dev-12-8 libnvjitlink-dev-12-8",
        f"echo {CUDA}/lib > /etc/ld.so.conf.d/cudavk.conf && ldconfig",
    )
    .env({"CPATH": CUDA + "/include", "LIBRARY_PATH": f"{CUDA}/lib:{CUDA}/lib/stubs",
          "LLVM_CONFIG": "/usr/bin/llvm-config-18", "LP_NUM_THREADS": "4",
          "RAYON_NUM_THREADS": "4", "XDG_RUNTIME_DIR": "/tmp/xdg"})
    .run_commands(
        "git init /opt/mesa && cd /opt/mesa && "
        f"git fetch --depth 1 https://github.com/dualmindblade/cudavk.git {DRIVER} && "
        "git checkout --detach FETCH_HEAD && "
        f'test "$(git rev-parse HEAD)" = {DRIVER} && '
        f'test "$(git rev-parse HEAD:src/cudavk)" = {SOURCE_TREE}'
    )
)


def compile_driver():
    import os
    from subprocess import run
    os.chdir("/opt/mesa")
    run(["meson", "setup", "build", "-Dcudavk=true", "-Dgallium-drivers=",
         "-Dvulkan-drivers=", "-Dllvm=enabled", "-Dplatforms=", "-Dglx=disabled",
         "-Degl=disabled", "-Dgbm=disabled", "-Dopengl=false", "-Dgles1=disabled",
         "-Dgles2=disabled", "-Dbuildtype=debugoptimized"], check=True)
    run(["ninja", "-C", "build", "-j8", "src/cudavk/libvulkan_cudavk.so",
         "src/cudavk/cudavk_devenv_icd.x86_64.json"], check=True)


image = (image.run_function(compile_driver, cpu=8, memory=16384, timeout=1200)
         .pip_install("wgpu==0.33.0", "numpy==2.6.0", "pillow==13.0.0"))
for name in ("render.py", "compare.py", "dusk.wgsl"):
    image = image.add_local_file(ROOT / name, "/demo/" + name)


@app.function(image=image, gpu="L4", cpu=(4, 4), memory=(12288, 12288), timeout=480, retries=0,
              block_network=True, max_containers=1, single_use_containers=True)
def worker(layers):
    import os
    import subprocess as sp
    import sys
    import tempfile

    sys.path.insert(0, "/demo")
    from compare import compare

    mesa = Path("/opt/mesa")
    identity = sp.check_output(["git", "rev-parse", "HEAD", "HEAD:src/cudavk"], cwd=mesa, text=True)
    if identity.splitlines() != [DRIVER, SOURCE_TREE]:
        raise ValueError("Wrong driver source")
    drivers = {
        "cpu": next(Path("/usr/share/vulkan/icd.d").glob("lvp*json")),
        "cuda": mesa / "build/src/cudavk/cudavk_devenv_icd.x86_64.json",
    }
    device = sp.check_output(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                             text=True).strip()
    print(device, flush=True)
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        for label, path in drivers.items():
            env = dict(os.environ, XDG_RUNTIME_DIR=work, HOME=work, VK_DRIVER_FILES=str(path),
                       VK_ICD_FILENAMES=str(path), OPENBLAS_NUM_THREADS="1")
            args = [sys.executable, "/demo/render.py", "--out", root/label,
                    "--expect", "llvmpipe" if label == "cpu" else "cudavk"]
            sp.run(args + (["--layers"] if layers else []), check=True, env=env, timeout=170)
        result = compare(root/"cpu", root/"cuda", layers)
        result.update(device=device, driver_commit=DRIVER, layers=layers,
                      driver_source_tree=SOURCE_TREE,
                      wgsl=hashlib.sha256(Path("/demo/dusk.wgsl").read_bytes()).hexdigest())
        return result, {str(p.relative_to(root)): p.read_bytes() for label in drivers
                        for p in (root/label).iterdir() if p.name in ("adapter.json", "color.png", "material.png")}


@app.local_entrypoint()
def main(layers: bool = False):
    """Use --layers for the two-target test. Both modes start a billable worker."""
    out = ROOT / "out" / ("layers" if layers else "single")
    out.mkdir(exist_ok=True, parents=True)
    verdict = out / "result.json"
    verdict.unlink(missing_ok=True)
    result, files = worker.remote(layers)
    for name, blob in files.items():
        dest = out / name
        if not dest.resolve().is_relative_to(out.resolve()):
            raise ValueError("Invalid output path")
        dest.parent.mkdir(exist_ok=True, parents=True)
        dest.write_bytes(blob)
    verdict.write_text(json.dumps(result, indent=2) + "\n")
    print(verdict, json.dumps(result, indent=2))
    if not result["passed"]:
        raise SystemExit("Image comparison failed")
