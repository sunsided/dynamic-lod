// Occlusion culling: finds out which clusters are hidden behind others.

// What `draw_indirect` reads, and statistics.
struct Output {
    vertex_count: u32,
    instance_count: atomic<u32>,
    first_vertex: u32,
    first_instance: u32,
    triangles_tested: atomic<u32>,
    triangles_drawn: atomic<u32>,
}

@group(0) @binding(1) var<storage, read> clusters: array<Cluster>;
// The clusters that passed the tests on the CPU.
@group(0) @binding(2) var<storage, read> candidates: array<u32>;
// Per cluster, the last frame in which it was visible.
@group(0) @binding(3) var<storage, read_write> seen: array<u32>;
@group(0) @binding(4) var<storage, read_write> kept: array<u32>;
@group(0) @binding(5) var<storage, read_write> output: Output;
@group(0) @binding(6) var pyramid: texture_2d<f32>;

fn keep(id: u32) {
    kept[atomicAdd(&output.instance_count, 1u)] = id;
}

// Keeps the clusters that were visible in the last frame. They are likely to hide others.
@compute @workgroup_size(64)
fn occluders(@builtin(global_invocation_id) invocation: vec3<u32>) {
    if invocation.x >= view.candidate_count {
        return;
    }

    let id = candidates[invocation.x];
    if seen[id] == view.frame - 1u {
        keep(id);
    }
}

// Keeps the clusters that are not hidden behind the occluders, without the occluders, which are
// drawn already. Finds the occluders of the next frame.
@compute @workgroup_size(64)
fn visible(@builtin(global_invocation_id) invocation: vec3<u32>) {
    if invocation.x >= view.candidate_count {
        return;
    }

    let id = candidates[invocation.x];
    let triangles = clusters[id].index_count / 3u;
    let is_drawn = view.occlusion == 1u && seen[id] == view.frame - 1u;
    let is_visible = view.occlusion == 0u || !is_hidden(clusters[id]);

    atomicAdd(&output.triangles_tested, triangles);
    if is_visible {
        seen[id] = view.frame;
    }
    if is_visible && !is_drawn {
        keep(id);
    }
    if is_visible || is_drawn {
        atomicAdd(&output.triangles_drawn, triangles);
    }
}

// Whether the occluders cover the cluster's bounding sphere.
fn is_hidden(cluster: Cluster) -> bool {
    // The rows of the matrix are the camera's axes; those of x and y are scaled by the zoom.
    let m = transpose(view.view_projection);
    let zoom = vec2(length(m[0].xyz), length(m[1].xyz));
    let clip = view.view_projection * vec4(cluster.center, 1.0);
    let near = clip.z;
    let distance = clip.w;
    let r = cluster.radius;
    if distance - r <= near {
        return false;
    }

    let x = tangents(clip.x / zoom.x, distance, r) * zoom.x;
    let y = tangents(clip.y / zoom.y, distance, r) * zoom.y;
    let low = saturate(vec2(x[0], -y[1]) * 0.5 + 0.5);
    let high = saturate(vec2(x[1], -y[0]) * 0.5 + 0.5);

    // Reversed depth: farther is smaller.
    return farthest_depth(low, high) > near / (distance - r);
}

// The lowest and highest x / z on a circle around (x, z) that is in front of the origin: the
// slopes of the two lines through the origin that touch it.
fn tangents(x: f32, z: f32, r: f32) -> vec2<f32> {
    let t = sqrt(x * x + z * z - r * r);
    return vec2((t * x - r * z) / (t * z + r * x), (t * x + r * z) / (t * z - r * x));
}

// The farthest depth of the occluders in a rectangle of the view, given from 0 to 1. Reads the
// level of the pyramid at which the rectangle touches at most two texels per axis.
fn farthest_depth(low: vec2<f32>, high: vec2<f32>) -> f32 {
    let extent = (high - low) * vec2<f32>(textureDimensions(pyramid));
    let wanted = ceil(log2(max(max(extent.x, extent.y), 1.0)));
    let level = min(u32(wanted), textureNumLevels(pyramid) - 1u);

    let size = textureDimensions(pyramid, level);
    let a = min(vec2<u32>(low * vec2<f32>(size)), size - 1u);
    let b = min(vec2<u32>(high * vec2<f32>(size)), size - 1u);
    let top = min(textureLoad(pyramid, a, level).x, textureLoad(pyramid, vec2(b.x, a.y), level).x);
    let bottom = min(textureLoad(pyramid, vec2(a.x, b.y), level).x, textureLoad(pyramid, b, level).x);
    return min(top, bottom);
}
