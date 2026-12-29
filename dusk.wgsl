// A small landscape drawn from one fullscreen triangle.
// The caller supplies viewport.xy in pixels. The auxiliary target, when
// requested, holds the material below each pixel and its screen coordinates.
@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    let v = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4f(2.0 * v - 1.0, 0.0, 1.0);
}

fn grain(p: vec2f) -> f32 {
    // All operations on the seed are integer, so tiny differences in
    // transcendental functions do not rearrange the stars.
    let cell = vec2u(p);
    var n = cell.x * 914267u + cell.y * 17231u + 71u;
    n = (n ^ (n >> 11u)) * 0x45d9f3bu;
    n = (n ^ (n >> 16u)) * 0x45d9f3bu;
    return f32(n & 65535u) / 65535.0;
}

fn noise(t: f32) -> f32 {
    let a = floor(t);
    return mix(grain(vec2f(a, 21.0)), grain(vec2f(a + 1.0, 21.0)), fract(t));
}

fn ridge(x: f32, layer: f32) -> f32 {
    let k = x * 7.0 + layer * 61.0;
    let mass = 0.61 * noise(k) + 0.24 * noise(k * 3.2)
             + 0.10 * noise(k * 10.1) + 0.05 * noise(k * 29.0);
    let sides = smoothstep(0.06, 0.66, abs(x - 0.57));
    return (0.32 - 0.058 * layer) * (0.17 + mass) * (0.27 + 1.2 * sides)
         + 0.014 * sin(x * 66.0 + layer * 3.0);
}

fn fir(uv: vec2f, left: f32, base: f32, height: f32) -> bool {
    let y = (base - uv.y) / height;
    let x = abs(uv.x - left) * viewport.x / (height * viewport.y);
    let width = (0.14 - 0.055 * fract(y * 6.0)) * (1.0 - y);
    return y > 0.0 && y < 1.0 && x < max(0.006, width);
}

fn landscape(at: vec2f) -> vec4f {
    let uv = at / viewport.xy;
    let px = vec2f(1.0) / viewport.xy;
    let horizon = 0.635;
    let aspect = viewport.x / viewport.y;
    let delta = (uv - vec2f(0.57, 0.452)) * vec2f(aspect, 1.0);
    let radial = length(delta);
    let glow = exp(-radial * 4.3);
    let star = grain(at);
    let high = vec3f(0.032, 0.051, 0.157);
    let low = vec3f(0.75, 0.257, 0.348);
    var rgb = mix(high, low, smoothstep(-0.02, horizon, uv.y));
    rgb += vec3f(0.64, 0.35, 0.055) * glow;
    rgb += vec3f(0.23, 0.22, 0.16) * smoothstep(0.33, horizon, uv.y);
    rgb += vec3f(0.93, 0.98, 1.0) * smoothstep(0.997, 1.0, star)
         * (1.0 - smoothstep(0.07, 0.39, uv.y));
    var material = 0.1;
    // Horizontal wisps, then the sun behind bands of low haze.
    let cloud = sin(uv.y * 115.0 + sin(uv.x * 7.2 - uv.y * 8.0) * 2.4)
              + sin(uv.x * 28.0 + uv.y * 141.0 + sin(uv.y * 49.0));
    rgb += vec3f(0.18, 0.112, 0.055) * smoothstep(1.25, 2.0, cloud)
         * smoothstep(0.12, 0.45, uv.y);
    let sun = 1.0 - smoothstep(0.112 - px.y, 0.112 + px.y, radial);
    let band = smoothstep(0.45, 0.595, uv.y) * smoothstep(0.62, 0.71, fract(uv.y * 68.0));
    rgb = mix(rgb, vec3f(1.0, 0.94, 0.625), sun * (1.0 - band));
    material = select(material, 0.24, sun > 0.5);
    // Reflect the mountain contours in rippled water.
    let wet = uv.y > horizon;
    let depth = max(uv.y - horizon, 0.0);
    let ripple = grain(vec2f(floor(uv.x * 64.0), floor(at.y)));
    let x = uv.x + depth * 0.092 * (ripple - 0.5);
    let y = select(uv.y, 2.0 * horizon - uv.y + depth * 0.044 * (ripple - 0.5), wet);
    if wet {
        let sheen = exp(-abs(uv.x - 0.57 + depth * 0.2 * (ripple - 0.5)) * 14.0);
        rgb = mix(vec3f(0.51, 0.248, 0.38), vec3f(0.028, 0.10, 0.223), smoothstep(0.0, 0.35, depth));
        rgb += vec3f(0.94, 0.5, 0.20) * sheen * (0.62 + 0.38 * ripple);
        rgb += vec3f(0.35, 0.32, 0.23) * smoothstep(0.94, 1.0, ripple) * (0.14 + sheen);
        material = 0.36;
    }
    for (var i = 0; i < 4; i++) {
        let t = f32(i);
        let edge = horizon - ridge(x, t) + 0.008 * t;
        if y >= edge && y < horizon + 0.012 {
            let distant = vec3f(0.515, 0.221, 0.356);
            let near = vec3f(0.045, 0.072, 0.163);
            var rock = mix(distant, near, t / 3.0);
            rock += vec3f(0.28, 0.085, 0.05) * glow * (1.0 - 0.30 * t);
            if wet { rock = mix(rock * 0.68, rgb, 0.34 + 0.21 * ripple); }
            rgb = rock;
            material = 0.47 + t * 0.11;
        }
    }
    // A dark foreground shore and trees, all anchored in pixel space.
    let bank = 0.805 + 0.33 * uv.x + 0.042 * noise(uv.x * 11.0 + 26.0)
             + 0.003 * noise(uv.x * 400.0);
    var dark = uv.y > bank;
    for (var index = -1; index <= 1; index++) {
        let n = floor(uv.x * 42.0) + f32(index) + 10.0;
        let tree = (n - 9.5) / 42.0;
        let size = (0.04 + 0.27 * grain(vec2f(n, 19.0))) * (1.0 - smoothstep(0.035, 0.47, tree));
        dark = dark || fir(uv, tree, bank + 0.02, max(0.005, size));
    }
    if dark {
        rgb = vec3f(0.014, 0.041, 0.092);
        material = 0.94;
    }
    return vec4f(rgb + vec3f((star - 0.5) * 0.007), material);
}
