// Fills the viewport with a soft spotlight and resets its depth to infinitely far, so that a
// second view can be drawn on top of the first.

struct Varyings {
    @builtin(position) position: vec4<f32>,
    // -1 to 1 over the viewport, +Y up.
    @location(0) ndc: vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> Varyings {
    let ndc = vec2(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0;
    return Varyings(vec4(ndc, 0.0, 1.0), ndc);
}

// Interleaved gradient noise (Jimenez), to hide the banding of the dark gradient.
fn noise(pixel: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(pixel, vec2(0.06711056, 0.00583715))));
}

@fragment
fn fs_main(in: Varyings) -> @location(0) vec4<f32> {
    let glow = exp(-1.6 * dot(in.ndc - vec2(0.0, 0.15), in.ndc - vec2(0.0, 0.15)));
    let color = mix(vec3(0.0035, 0.0045, 0.0065), vec3(0.026, 0.036, 0.044), glow);
    return vec4(color + (noise(in.position.xy) - 0.5) / 400.0, 1.0);
}
