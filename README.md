# Vulkan on CUDA

**Run a headless Vulkan render from Python and wgpu on a CUDA-only Linux worker.** This example draws a landscape with a WGSL shader, reads the image back and compares it against Mesa lavapipe. It runs without a display server. The GPU path uses the experimental [cudavk driver](https://github.com/dualmindblade/cudavk), a fork of [zhuker's native Mesa branch](https://github.com/zhuker/mesa/tree/cudapipe-vk-native). The example was tested on a Modal NVIDIA L4.

![A golden sun between rose and indigo ridgelines, reflected in a lake. Rendered with wgpu through cudavk on an L4.](example/cuda/color.png)

## Check the archived run locally

Use Python 3.12 or 3.13 on Linux. These commands use the saved reference and CUDA output. They require no GPU or cloud account.

```bash
git clone https://github.com/dualmindblade/vulkan-on-cuda.git
cd vulkan-on-cuda
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python compare.py example/cpu example/cuda --layers
python -m unittest -v
```

The two 960 × 540 color images differ at **3 of 518,400 pixels**. Each differs by one 8-bit channel level. The second render target, containing a material code and normalized pixel coordinates, is byte-identical across the two drivers. Both color outputs also match the corresponding single-target run. See [measurements](example/result.json) and [single-target control](example/single-target.json).

## Render with software Vulkan

Use the same virtual environment. Install the Vulkan loader and Mesa software drivers. On Debian and Ubuntu the packages are `libvulkan1` and `mesa-vulkan-drivers`. Set the manifest for this process only.

```bash
VK_DRIVER_FILES="$(find /usr/share/vulkan/icd.d -name 'lvp*.json' -print -quit)" \
  python render.py --expect llvmpipe --layers --out out/cpu
```

## Render through CUDA

Use [cudavk at 517ff68](https://github.com/dualmindblade/cudavk/commit/517ff685ec515825b03ed5e570f55513fc4a7520). That revision supports both render targets. The unmodified upstream driver lost its device in a single-target trial with this shader. The demo checks the adapter before submitting work.

### On a Linux machine with CUDA

Follow the [driver build guide](https://github.com/dualmindblade/cudavk/blob/cudavk-preview/docs/cudavk/EXPERIMENTAL.md). To reproduce the tested revision exactly, use these commands in place of its initial clone, then continue with the CUDA paths and Meson setup.

```bash
git init cudavk
cd cudavk
git fetch --depth 1 https://github.com/dualmindblade/cudavk.git 517ff685ec515825b03ed5e570f55513fc4a7520
git checkout --detach FETCH_HEAD
```

After building, return to the example directory. Compare against the software Vulkan frame from the preceding section.

```bash
VK_DRIVER_FILES="$PWD/cudavk/build/src/cudavk/cudavk_devenv_icd.x86_64.json" \
  python render.py --expect cudavk --layers --out out/cuda
python compare.py out/cpu out/cuda --layers
```

### On Modal

This optional path is **billable**. It needs a [configured Modal account](https://modal.com/docs/guide) and no local GPU or local driver build. From the example directory, run the following in the same Python environment.

```bash
python -m pip install modal==1.7.1
modal run modal_demo.py --layers
```

The launcher fetches the driver directly from GitHub and verifies the commit and the `src/cudavk` Git tree. The first run builds Mesa on an eight-core CPU worker. It then requests one L4 with networking blocked and runs each driver in its own process. Subsequent runs can reuse the build image.

Keep the terminal connected through the result download. See `out/layers/` for the PNGs, adapter metadata and result. Omit `--layers` for the one-target control in `out/single/`. The GPU worker has a 480-second per-attempt limit. Image builds and [worker restarts](https://modal.com/docs/guide/preemption) can add time and expense. Check [current rates](https://modal.com/pricing) before running.

## What this checks

The same wgpu program sends Vulkan commands to both drivers. cudavk uses CUDA for the graphics pipeline. There are no user assets in the scene. The full-screen triangle, color and material outputs all come from [dusk.wgsl](dusk.wgsl) and the short entry points in [render.py](render.py). The two-target mode adds a uniform buffer and a second color attachment.

The comparator rejects the wrong adapter, damaged images, incomplete alpha and missing scene features. It requires mean absolute RGB error at most 0.25, at most 0.1% of pixels with any channel more than four levels off, and a worst 16 × 16 tile mean no greater than three. These are demo-specific tolerances.

This is an experimental compatibility test. The Vulkan device has feature gaps. wgpu reports downlevel capabilities. There is no claim of Vulkan or WebGPU conformance, vendor endorsement, or native graphics throughput. Use trusted workloads and an isolated environment. The loader selection is local to the application. No system graphics driver needs replacing.

## Credits

The driver builds on [Mesa](https://www.mesa3d.org/) and [zhuker's native cudavk branch](https://github.com/zhuker/mesa/blob/cudapipe-vk-native/CUDAVK.md). The Python bindings are [wgpu-py](https://github.com/pygfx/wgpu-py). Vulkan is a registered trademark of the Khronos Group. CUDA is a trademark of NVIDIA.

The [MIT license](LICENSE) applies to the original example in this repository. The driver, CUDA toolkit and third-party dependencies retain their own terms.
