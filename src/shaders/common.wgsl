// Shared by the other shaders; the renderer puts this file in front of them.

// Mirrors `Uniforms` in `src/renderer.rs`: keep both in step.
struct View {
    view_projection: mat4x4<f32>,
    // Camera position in world space.
    eye: vec3<f32>,
    // One of the SHADING_ constants.
    shading: u32,
    // Smallest corner of the mesh's bounding box.
    origin: vec3<f32>,
    // 1 to draw triangle edges.
    wireframe: u32,
    // Size of the mesh's bounding box.
    extent: vec3<f32>,
    // 1 to shade with the triangles' own normals.
    faceted: u32,
    // Number of the frame, from 1.
    frame: u32,
    // Number of clusters to test for occlusion.
    candidate_count: u32,
    // 1 to drop occluded clusters.
    occlusion: u32,
    // 1 to darken the clusters that the main view does not show.
    dim_culled: u32,
    // Left, top, width and height of the view in pixels of the render target.
    viewport: vec4<u32>,
    // Linear RGB per size class.
    palette: array<vec4<f32>, 12>,
}

// Mirrors `GpuCluster` in `src/renderer.rs`: keep both in step.
struct Cluster {
    // Bounding sphere.
    center: vec3<f32>,
    radius: f32,
    first_index: u32,
    index_count: u32,
    size_class: u32,
    _padding: u32,
}

const SHADING_MATERIAL: u32 = 0u;
const SHADING_SIZE: u32 = 1u;
const SHADING_CLUSTER: u32 = 2u;

@group(0) @binding(0) var<uniform> view: View;
