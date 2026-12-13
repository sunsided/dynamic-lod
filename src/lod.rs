//! The cluster hierarchy and the choice of what to draw from it.
//!
//! meshopt's `clusterlod` cuts the mesh into clusters, gathers neighbours into groups and
//! simplifies each group as a whole with its outer border locked. The result is cut into
//! clusters again, and so on. A group and its simplified version therefore fit the same
//! hole, and one can replace the other without a crack.
//!
//! Both sides of such a swap test *the same* [`ErrorBound`] against the threshold: the fine
//! clusters hold it as [`Cluster::parent`], the coarse ones as [`Cluster::own`]. They agree
//! without talking to each other, so every cluster can decide alone.

use crate::{Camera, Mesh};
use bytemuck::{Pod, Zeroable};
use glam::{Vec3, Vec4};
use std::ops::Range;

/// The most triangles in one cluster. The shader draws this many per instance.
pub const MAX_TRIANGLES: usize = 128;

/// Number of classes of triangle sizes, see [`Cluster::size_class`].
pub const SIZE_CLASSES: usize = 12;

/// Edge length in metres where the class after the finest begins.
const FINEST_EDGE: f32 = 0.003;

/// The edge length in metres at which a size class ends. The length grows by the square root
/// of 2 from class to class, so the area doubles. The last class has no end.
#[must_use]
pub fn size_class_edge(class: usize) -> f32 {
    let steps = u16::try_from(class).map_or(f32::INFINITY, f32::from);
    FINEST_EDGE * (steps * 0.5).exp2()
}

/// How much a deviation of the normals counts, relative to one of the positions. Higher
/// values keep the shading of a rough scan closer to the original, but also twice the
/// triangles.
const NORMAL_WEIGHTS: [f32; 3] = [0.1; 3];

/// How far a simplified surface is off, and where.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct ErrorBound {
    /// Centre of a sphere around the group, in mesh units.
    pub center: Vec3,
    /// Radius of that sphere. It encloses the spheres of all finer groups that went in.
    pub radius: f32,
    /// Deviation from the original surface in mesh units. `f32::INFINITY` when there is no
    /// coarser version.
    pub error: f32,
}

impl ErrorBound {
    /// The bound of the original geometry: no error anywhere.
    const EXACT: Self = Self {
        center: Vec3::ZERO,
        radius: 0.0,
        error: 0.0,
    };

    /// Distance from `eye` to the sphere, at least the near plane's.
    fn distance(&self, eye: Vec3) -> f32 {
        (self.center.distance(eye) - self.radius).max(Camera::NEAR)
    }
}

impl From<meshopt::ClodBounds> for ErrorBound {
    fn from(bounds: meshopt::ClodBounds) -> Self {
        let terminal = bounds.error >= f32::MAX;

        Self {
            center: bounds.center.into(),
            radius: bounds.radius,
            error: if terminal {
                f32::INFINITY
            } else {
                bounds.error
            },
        }
    }
}

/// A patch of up to [`MAX_TRIANGLES`] triangles at one level of detail. The same in memory and
/// in the file.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct Cluster {
    /// The error that this cluster shows. Zero for original geometry.
    pub own: ErrorBound,
    /// The error that the next coarser version would show.
    pub parent: ErrorBound,
    /// Centre of the bounding sphere of the triangles.
    pub center: Vec3,
    /// Radius of that sphere.
    pub radius: f32,
    /// Average direction of the triangles.
    pub cone_axis: Vec3,
    /// Sine of the normal cone's opening angle. 1 or more when the cluster always has
    /// triangles that face the camera.
    pub cone_cutoff: f32,
    /// Index of the first index in [`ClusterLod::indices`].
    pub first_index: u32,
    /// Number of triangles, at most [`MAX_TRIANGLES`].
    pub triangle_count: u32,
    /// Number of simplification steps from the original.
    pub level: u32,
    /// How large the triangles are: 0 for the smallest, below [`SIZE_CLASSES`]. See
    /// [`size_class_edge`].
    pub size_class: u32,
}

impl Cluster {
    /// Where its indices are in [`ClusterLod::indices`].
    pub(crate) fn index_range(&self) -> Range<usize> {
        let first = self.first_index as usize;
        first..first + 3 * self.triangle_count as usize
    }

    /// Whether the sphere is at least partly inside all `planes`.
    fn in_frustum(&self, planes: &[Vec4; 5]) -> bool {
        let center = self.center.extend(1.0);
        planes.iter().all(|p| p.dot(center) >= -self.radius)
    }

    /// Whether all triangles face away from `eye`.
    fn is_backfacing(&self, eye: Vec3) -> bool {
        let to_center = self.center - eye;
        to_center.dot(self.cone_axis) >= self.cone_cutoff * to_center.length() + self.radius
    }
}

/// Which invisible clusters to drop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Culling {
    /// Drop those outside the view.
    pub frustum: bool,
    /// Drop those whose triangles all face away.
    pub backface: bool,
    /// Drop those hidden behind others. Done by [`Renderer::render`](crate::Renderer::render).
    pub occlusion: bool,
}

/// Number of triangles that [`ClusterLod::cull`] dropped, by reason.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Culled {
    /// Outside the view.
    pub outside: usize,
    /// Facing away.
    pub backfacing: usize,
}

/// How the distance for the LOD choice is measured.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Policy {
    /// Each cluster uses its own distance, so detail varies within the mesh.
    #[default]
    PerPart,
    /// All clusters use the distance of the nearest one: one level of detail for the whole
    /// mesh, as in a classic LOD chain with the same quality up close.
    WholeMesh,
}

/// The camera as the LOD choice sees it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LodView {
    /// Camera position in mesh space.
    pub eye: Vec3,
    /// Size in pixels of a one-unit object at a distance of one unit.
    pub pixels_per_unit: f32,
    /// The largest error to accept, in pixels. 0 accepts only lossless simplification.
    pub threshold: f32,
}

impl LodView {
    /// The view of `camera` into a target of `height` pixels.
    #[must_use]
    pub fn new(camera: &Camera, height: f32, threshold: f32) -> Self {
        Self {
            eye: camera.position,
            pixels_per_unit: height * 0.5 / (Camera::FOV_Y * 0.5).tan(),
            threshold,
        }
    }

    /// Whether the error of `bound` is visible from `distance`.
    fn shows(&self, bound: &ErrorBound, distance: f32) -> bool {
        bound.error * self.pixels_per_unit / distance > self.threshold
    }
}

/// All levels of detail of a mesh, as clusters.
#[derive(Clone, Debug, Default)]
pub struct ClusterLod {
    /// The clusters, finest level first.
    pub clusters: Vec<Cluster>,
    /// The triangles of all clusters, as indices into the mesh's vertices.
    pub indices: Vec<u32>,
    /// Number of levels.
    pub level_count: usize,
}

impl ClusterLod {
    /// Builds the hierarchy. Takes seconds for millions of triangles, so do it ahead of time and
    /// store the result with [`encode`](crate::encode).
    ///
    /// # Panics
    ///
    /// Panics if the mesh needs more than `u32::MAX` indices over all levels. The hierarchy
    /// has about twice as many triangles as the mesh.
    #[must_use]
    pub fn build(mesh: &Mesh) -> Self {
        let positions = mesh.positions();
        let normals = mesh.normals();
        let vertices =
            meshopt::VertexDataAdapter::new(bytemuck::cast_slice(&positions), size_of::<Vec3>(), 0)
                .expect("the slice holds whole positions");
        let input = meshopt::ClodMesh {
            vertex_attributes: bytemuck::cast_slice(&normals),
            vertex_attributes_stride: size_of::<Vec3>(),
            attribute_weights: &NORMAL_WEIGHTS,
            ..meshopt::ClodMesh::new(&mesh.indices, &vertices)
        };

        let mut lod = Self::default();
        let mut groups: Vec<ErrorBound> = Vec::new();
        meshopt::clod_build(
            meshopt::clod_default_config(MAX_TRIANGLES),
            &input,
            |group, clusters| {
                let parent = ErrorBound::from(group.simplified);
                let level = u32::try_from(group.depth).expect("the depth is never negative");
                for cluster in clusters {
                    let own = usize::try_from(cluster.refined)
                        .map_or(ErrorBound::EXACT, |finer| groups[finer]);
                    lod.push(cluster.indices, &positions, &vertices, own, parent, level);
                }

                groups.push(parent);
                i32::try_from(groups.len() - 1).expect("fewer groups than indices")
            },
        );

        lod
    }

    /// Appends one cluster and its triangles.
    fn push(
        &mut self,
        indices: &[u32],
        positions: &[Vec3],
        vertices: &meshopt::VertexDataAdapter<'_>,
        own: ErrorBound,
        parent: ErrorBound,
        level: u32,
    ) {
        let bounds = meshopt::compute_cluster_bounds(indices, vertices);
        let to_u32 = |n: usize| u32::try_from(n).expect("the hierarchy fits 32-bit indices");
        self.level_count = self.level_count.max(level as usize + 1);

        self.clusters.push(Cluster {
            own,
            parent,
            center: bounds.center.into(),
            radius: bounds.radius,
            cone_axis: bounds.cone_axis.into(),
            cone_cutoff: bounds.cone_cutoff,
            first_index: to_u32(self.indices.len()),
            triangle_count: to_u32(indices.len() / 3),
            level,
            size_class: size_class(indices, positions),
        });
        self.indices.extend_from_slice(indices);
    }

    /// Chooses the clusters to draw: those that are good enough themselves while their next
    /// coarser version is not. Together they cover the surface exactly once.
    ///
    /// Puts the cluster indices into `cut`, replacing its contents.
    pub fn select(&self, view: &LodView, policy: Policy, cut: &mut Vec<u32>) {
        let shared = match policy {
            Policy::PerPart => None,
            Policy::WholeMesh => Some(self.nearest_distance(view.eye)),
        };
        let shows = |bound: &ErrorBound| {
            let distance = shared.unwrap_or_else(|| bound.distance(view.eye));
            view.shows(bound, distance)
        };

        // shortcut: tests every cluster (under 1 ms for 50 000), walk `clod_build_hierarchy`'s
        // tree or move this to a compute shader when a scene has millions.
        cut.clear();
        cut.extend(
            (0u32..)
                .zip(&self.clusters)
                .filter(|(_, c)| !shows(&c.own) && shows(&c.parent))
                .map(|(i, _)| i),
        );
    }

    /// The distance from which the nearest part of the original mesh is judged.
    fn nearest_distance(&self, eye: Vec3) -> f32 {
        self.clusters
            .iter()
            .take_while(|c| c.level == 0)
            .map(|c| c.parent.distance(eye))
            .fold(f32::INFINITY, f32::min)
    }

    /// Keeps the clusters of `cut` that pass the frustum and back-face tests of `culling` for
    /// `camera`, and puts them into `visible`, replacing its contents. Returns what it dropped.
    pub fn cull(
        &self,
        cut: &[u32],
        camera: &Camera,
        aspect: f32,
        culling: Culling,
        visible: &mut Vec<u32>,
    ) -> Culled {
        let planes = camera.frustum_planes(aspect);
        let mut culled = Culled::default();
        visible.clear();
        for &i in cut {
            let cluster = &self.clusters[i as usize];
            let triangles = cluster.triangle_count as usize;
            if culling.frustum && !cluster.in_frustum(&planes) {
                culled.outside += triangles;
            } else if culling.backface && cluster.is_backfacing(camera.position) {
                culled.backfacing += triangles;
            } else {
                visible.push(i);
            }
        }

        culled
    }

    /// Number of triangles in the given clusters.
    #[must_use]
    pub fn triangles(&self, clusters: &[u32]) -> usize {
        self.triangles_per_size(clusters).iter().sum()
    }

    /// Number of triangles in the given clusters, per size class.
    #[must_use]
    pub fn triangles_per_size(&self, clusters: &[u32]) -> [usize; SIZE_CLASSES] {
        let mut counts = [0; SIZE_CLASSES];
        for &i in clusters {
            let cluster = &self.clusters[i as usize];
            counts[cluster.size_class as usize] += cluster.triangle_count as usize;
        }

        counts
    }
}

/// The class of the edge length that the triangles would have if they were equilateral and
/// equally large.
fn size_class(indices: &[u32], positions: &[Vec3]) -> u32 {
    let triangles = indices.as_chunks::<3>().0;
    let area: f32 = triangles
        .iter()
        .map(|tri| {
            let [a, b, c] = tri.map(|i| positions[i as usize]);
            (b - a).cross(c - a).length() * 0.5
        })
        .sum();
    #[expect(clippy::cast_precision_loss, reason = "at most MAX_TRIANGLES")]
    let mean = area / triangles.len().max(1) as f32;
    let edge = (mean * 4.0 / 3.0_f32.sqrt()).sqrt();

    let class = (0..SIZE_CLASSES - 1)
        .take_while(|&class| edge >= size_class_edge(class))
        .count();
    u32::try_from(class).expect("there are few classes")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{BTreeSet, HashMap};
    use std::f32::consts::TAU;

    /// Vertices around the tube and around the ring of [`torus`].
    const TORUS_SIZE: [u32; 2] = [96, 320];

    /// A closed, bumpy torus of 61 440 triangles with a radius of 4 units.
    fn torus() -> Mesh {
        let [tube, ring] = TORUS_SIZE;
        #[expect(clippy::cast_precision_loss, reason = "small counts")]
        let point = |i: u32| {
            let (u, v) = (
                (i % tube) as f32 / tube as f32 * TAU,
                (i / tube) as f32 / ring as f32 * TAU,
            );
            let r = 1.0 + 0.1 * (6.0 * u).sin() * (30.0 * v).cos();
            let normal = Vec3::new(u.cos() * v.cos(), u.sin(), u.cos() * v.sin());
            (Vec3::new(v.cos(), 0.0, v.sin()) * 4.0 + normal * r, normal)
        };
        let (positions, normals): (Vec<_>, Vec<_>) = (0..tube * ring).map(point).unzip();

        let indices = (0..tube * ring)
            .flat_map(|i| {
                let at = |du: u32, dv: u32| (i / tube + dv) % ring * tube + (i % tube + du) % tube;
                let (near, far) = (at(0, 0), at(1, 1));
                [near, at(1, 0), far, near, far, at(0, 1)]
            })
            .collect();
        let colors = vec![[0; 4]; positions.len()];

        Mesh::new(&positions, &normals, &colors, indices)
    }

    /// Asserts that the triangles of `cut` form a closed surface: each directed edge has
    /// exactly one partner in the other direction.
    fn assert_watertight(lod: &ClusterLod, cut: &[u32]) {
        let mut edges: HashMap<(u32, u32), i32> = HashMap::new();
        for &i in cut {
            let c = &lod.clusters[i as usize];
            let indices = &lod.indices[c.index_range()];
            for &[a, b, c] in indices.as_chunks::<3>().0 {
                for (from, to) in [(a, b), (b, c), (c, a)] {
                    *edges.entry((from, to)).or_default() += 1;
                }
            }
        }

        assert!(!edges.is_empty(), "the cut is empty");
        for (&(from, to), &count) in &edges {
            let partners = edges.get(&(to, from)).copied().unwrap_or(0);
            assert_eq!(count, partners, "crack at the edge {from}-{to}");
        }
    }

    /// A view from `eye` into 1000 pixels.
    fn view(eye: Vec3, threshold: f32) -> LodView {
        LodView {
            eye,
            pixels_per_unit: 1000.0,
            threshold,
        }
    }

    #[test]
    fn every_cut_is_watertight() {
        let lod = ClusterLod::build(&torus());
        assert!(lod.level_count > 4);

        let mut cut = Vec::new();
        let mut mixed = 0;
        for eye in [
            Vec3::new(5.2, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(-9.0, 3.0, 2.0),
            Vec3::new(0.0, 300.0, 0.0),
        ] {
            for threshold in [0.0, 0.3, 1.0, 4.0, 20.0, 1e9] {
                for policy in [Policy::PerPart, Policy::WholeMesh] {
                    lod.select(&view(eye, threshold), policy, &mut cut);
                    assert_watertight(&lod, &cut);

                    let levels: BTreeSet<_> = cut
                        .iter()
                        .map(|&i| lod.clusters[i as usize].level)
                        .collect();
                    mixed = mixed.max(levels.len());
                }
            }
        }

        assert!(
            mixed >= 4,
            "some cut mixes many levels, the most was {mixed}"
        );
    }

    #[test]
    fn a_threshold_of_zero_gives_the_original() {
        let mesh = torus();
        let lod = ClusterLod::build(&mesh);
        let mut cut = Vec::new();
        lod.select(&view(Vec3::X * 100.0, 0.0), Policy::PerPart, &mut cut);

        assert_eq!(lod.triangles(&cut), mesh.triangle_count());
        assert!(cut.iter().all(|&i| lod.clusters[i as usize].level == 0));
    }

    #[test]
    fn size_classes_follow_the_edge_length() {
        let class = |edge: f32| {
            let height = edge * 0.75_f32.sqrt();
            let corners = [
                Vec3::ZERO,
                Vec3::X * edge,
                Vec3::new(edge * 0.5, height, 0.0),
            ];
            size_class(&[0, 1, 2], &corners)
        };
        assert_eq!(class(0.001), 0);
        assert_eq!(class(0.0035), 1);
        assert_eq!(class(size_class_edge(4) * 1.01), 5);
        assert_eq!(class(10.0), 11);
    }

    #[test]
    fn near_parts_are_finer_than_far_ones() {
        let lod = ClusterLod::build(&torus());
        let eye = Vec3::new(5.2, 0.0, 0.0);
        let mut cut = Vec::new();
        lod.select(&view(eye, 8.0), Policy::PerPart, &mut cut);
        let per_part = lod.triangles(&cut);

        let mean_level = |near: bool| {
            let levels: Vec<f64> = cut
                .iter()
                .map(|&i| &lod.clusters[i as usize])
                .filter(|c| (c.center.distance(eye) < 2.0) == near)
                .map(|c| f64::from(c.level))
                .collect();
            levels.iter().sum::<f64>() / f64::from(u32::try_from(levels.len()).expect("few"))
        };
        assert!(mean_level(true) + 0.5 < mean_level(false));

        lod.select(&view(eye, 8.0), Policy::WholeMesh, &mut cut);
        assert!(per_part * 2 < lod.triangles(&cut));
    }

    #[test]
    fn culling_drops_only_invisible_clusters() {
        let lod = ClusterLod::build(&torus());
        let camera = Camera {
            position: Vec3::Z * 20.0,
            forward: Vec3::NEG_Z,
        };
        let (mut cut, mut visible) = (Vec::new(), Vec::new());
        lod.select(&view(camera.position, 0.0), Policy::PerPart, &mut cut);
        let culling = Culling {
            frustum: true,
            backface: true,
            occlusion: false,
        };
        let culled = lod.cull(&cut, &camera, 1.0, culling, &mut visible);
        assert_eq!(
            lod.triangles(&visible) + culled.outside + culled.backfacing,
            lod.triangles(&cut)
        );
        assert!(
            visible.len() < cut.len(),
            "the far side of the tube is hidden"
        );

        let planes = camera.frustum_planes(1.0);
        let positions = torus().positions();
        let dropped = cut.iter().filter(|i| !visible.contains(i));
        for c in dropped.map(|&i| &lod.clusters[i as usize]) {
            let indices = &lod.indices[c.index_range()];
            for tri in indices.as_chunks::<3>().0 {
                let [a, b, c] = tri.map(|i| positions[i as usize]);
                let faces_away = (b - a).cross(c - a).dot(camera.position - a) <= 1e-6;
                let outside = planes
                    .iter()
                    .any(|p| [a, b, c].iter().all(|v| p.dot(v.extend(1.0)) < 0.0));
                assert!(faces_away || outside, "a visible triangle was culled");
            }
        }
    }
}
