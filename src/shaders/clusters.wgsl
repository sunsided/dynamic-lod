// Draws clusters, one instance each, without vertex or index buffers: the vertex shader reads
// the triangles itself. That gives each triangle its own three vertices, which the wireframe
// needs, and it needs no optional GPU feature.

@group(0) @binding(1) var<storage, read> vertices: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> indices: array<u32>;
@group(0) @binding(3) var<storage, read> clusters: array<Cluster>;
// The clusters to draw.
@group(0) @binding(4) var<storage, read> selection: array<u32>;
// Per cluster, the last frame in which the main view showed it.
@group(0) @binding(5) var<storage, read> seen: array<u32>;

struct Varyings {
    @builtin(position) position: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) normal: vec3<f32>,
    // Linear albedo, and how much ambient light arrives.
    @location(2) color: vec4<f32>,
    @location(3) barycentric: vec3<f32>,
    @location(4) @interpolate(flat) cluster: u32,
    @location(5) @interpolate(flat) size_class: u32,
    @location(6) @interpolate(flat) dimmed: u32,
}

// The inverse of `encode_normal` in `src/mesh.rs`.
fn decode_normal(p: vec2<f32>) -> vec3<f32> {
    let z = 1.0 - abs(p.x) - abs(p.y);
    let side = select(vec2(-1.0), vec2(1.0), p >= vec2(0.0));
    let folded = (1.0 - abs(p.yx)) * side;
    return normalize(vec3(select(folded, p, z >= 0.0), z));
}

@vertex
fn vs_main(@builtin(vertex_index) corner: u32, @builtin(instance_index) instance: u32) -> Varyings {
    let id = selection[instance];
    let cluster = clusters[id];

    var out: Varyings;
    if corner >= cluster.index_count {
        // Past the last triangle: collapse into a point outside the view.
        out.position = vec4(2.0, 2.0, 2.0, 1.0);
        return out;
    }

    let v = vertices[indices[cluster.first_index + corner]];
    let fraction = vec3(unpack2x16unorm(v.x), unpack2x16unorm(v.y).x);
    let color = unpack4x8unorm(v.w);

    out.world = view.origin + fraction * view.extent;
    out.position = view.view_projection * vec4(out.world, 1.0);
    out.normal = decode_normal(unpack2x16snorm(v.z));
    out.color = vec4(pow(color.rgb, vec3(2.2)), color.a);
    out.barycentric = vec3<f32>(vec3(0u, 1u, 2u) == vec3(corner % 3u));
    out.cluster = id;
    out.size_class = cluster.size_class;
    out.dimmed = u32(view.dim_culled == 1u && seen[id] != view.frame);
    return out;
}

// A stable random colour per cluster, neither dark nor grey.
fn cluster_color(id: u32) -> vec3<f32> {
    let hue = fract(f32(id) * 0.61803399);
    let lightness = 0.55 + 0.35 * fract(f32(id) * 0.75487767);
    let rgb = clamp(abs(fract(hue + vec3(0.0, 2.0, 1.0) / 3.0) * 6.0 - 3.0) - 1.0, vec3(0.0), vec3(1.0));
    return pow(mix(vec3(1.0), rgb, 0.6) * lightness, vec3(2.2));
}

// How much of a pixel is covered by a triangle edge. Fades out where the triangles are so
// small that the edges would fill everything.
fn edge(barycentric: vec3<f32>, width: vec3<f32>) -> f32 {
    let distance = barycentric / max(width, vec3(1e-6));
    let nearest = min(min(distance.x, distance.y), distance.z);
    let density = max(max(width.x, width.y), width.z);
    return (1.0 - smoothstep(0.2, 1.1, nearest)) * (1.0 - smoothstep(0.12, 0.5, density));
}

// Narkowicz's fit of the ACES film curve.
fn tone_map(x: vec3<f32>) -> vec3<f32> {
    return saturate(x * (2.51 * x + 0.03) / (x * (2.43 * x + 0.59) + 0.14));
}

// A warm key light, a cool sky, light bounced from below and a rim light from behind.
fn light(albedo: vec3<f32>, openness: f32, n: vec3<f32>, v: vec3<f32>) -> vec3<f32> {
    let key_direction = normalize(vec3(0.45, 0.8, 0.55));
    let half_vector = normalize(key_direction + v);
    let key = vec3(1.0, 0.95, 0.88) * 1.9 * saturate(dot(n, key_direction) * 0.85 + 0.15);
    let ambient = mix(vec3(0.16, 0.12, 0.09), vec3(0.34, 0.42, 0.52), n.y * 0.5 + 0.5);
    let facing = saturate(dot(n, v));
    let rim = vec3(0.35, 0.5, 0.62) * pow(1.0 - facing, 4.0) * saturate(0.6 - dot(n, key_direction));
    let gloss = 0.10 * pow(saturate(dot(n, half_vector)), 38.0);

    return albedo * (key * mix(0.5, 1.0, openness) + ambient * openness) + (rim + gloss * key) * openness;
}

@fragment
fn fs_main(in: Varyings) -> @location(0) vec4<f32> {
    // Derivatives must come before any branch.
    let face = normalize(cross(dpdy(in.world), dpdx(in.world)));
    let width = fwidth(in.barycentric);

    let to_eye = normalize(view.eye - in.world);
    let face_normal = face * select(-1.0, 1.0, dot(face, to_eye) >= 0.0);
    let normal = select(normalize(in.normal), face_normal, view.faceted == 1u);

    // The photographs are already lit and contrasty; mute them a little.
    let grey = dot(in.color.rgb, vec3(0.2126, 0.7152, 0.0722));
    var albedo = mix(vec3(grey), in.color.rgb, 0.62) * 0.8 + 0.02;
    if view.shading == SHADING_SIZE {
        albedo = view.palette[in.size_class].rgb * 0.6;
    } else if view.shading == SHADING_CLUSTER {
        albedo = cluster_color(in.cluster) * 0.6;
    }

    if in.dimmed == 1u {
        albedo = vec3(0.03);
    }

    var color = tone_map(light(albedo, in.color.a, normal, to_eye));
    if view.wireframe == 1u {
        let ink = select(vec3(0.0), vec3(0.75, 0.9, 1.0), view.shading == SHADING_MATERIAL);
        color = mix(color, ink, 0.55 * edge(in.barycentric, width));
    }
    return vec4(color, 1.0);
}
