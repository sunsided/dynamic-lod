//! Level of detail *within* one mesh: parts near the camera keep every triangle, parts far
//! away are drawn from coarser versions, and the transitions have no cracks.
//!
//! The mesh is cut into clusters of up to 128 triangles. Neighbouring clusters are merged,
//! simplified and cut again, level by level, which gives a directed acyclic graph of
//! clusters ([`ClusterLod`]). Each frame, [`ClusterLod::select`] picks the clusters whose
//! simplification error is just below a given number of pixels *at their own distance*.
//!
//! ```mermaid
//! flowchart LR
//!     A[ClusterLod::build] -- encode --> B[(file)]
//!     B -- load --> C[select: error in pixels per cluster]
//!     C --> D[cull: frustum + normal cone]
//!     D --> E[Renderer::render: occlusion, then drawing]
//! ```

mod camera;
mod file;
mod lod;
mod mesh;
mod renderer;

pub use camera::{Camera, Orbit};
pub use file::{MeshError, decode, encode, load};
pub use lod::{
    Cluster, ClusterLod, Culled, Culling, ErrorBound, LodView, MAX_TRIANGLES, Policy, SIZE_CLASSES,
    size_class_edge,
};
pub use mesh::{Mesh, Vertex};
pub use renderer::{Draw, Occlusion, Renderer, RendererError, Shading, Style, Viewport};
