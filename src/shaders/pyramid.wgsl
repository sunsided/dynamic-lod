// Builds the depth pyramid: each texel holds the farthest depth of the area it covers. Depth is
// reversed, so that is the minimum. Adapted from vulkanizer, see `LICENSE-vulkanizer`.

@group(0) @binding(1) var output: texture_storage_2d<r32float, write>;
@group(0) @binding(2) var depth: texture_depth_multisampled_2d;
@group(0) @binding(3) var finer: texture_2d<f32>;

// The finest level, from all samples of all pixels that a texel touches. It covers the main view
// at half its resolution or less, with powers of two as sides.
@compute @workgroup_size(8, 8)
fn from_depth(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(output);
    if any(id.xy >= size) {
        return;
    }

    let pixels = view.viewport.zw;
    let first = id.xy * pixels / size;
    let end = ((id.xy + 1u) * pixels + size - 1u) / size;
    var farthest = 1.0;
    for (var y = first.y; y < end.y; y++) {
        for (var x = first.x; x < end.x; x++) {
            for (var i = 0u; i < textureNumSamples(depth); i++) {
                farthest = min(farthest, textureLoad(depth, view.viewport.xy + vec2(x, y), i));
            }
        }
    }
    textureStore(output, id.xy, vec4(farthest));
}

// Any other level, from the next finer one. A side that is already 1 stays 1.
@compute @workgroup_size(8, 8)
fn from_finer(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= textureDimensions(output)) {
        return;
    }

    let last = textureDimensions(finer) - 1u;
    var farthest = 1.0;
    for (var i = 0u; i < 4u; i++) {
        let p = min(id.xy * 2u + vec2(i & 1u, i >> 1u), last);
        farthest = min(farthest, textureLoad(finer, p, 0).x);
    }
    textureStore(output, id.xy, vec4(farthest));
}
