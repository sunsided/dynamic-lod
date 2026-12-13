//! Builds the cluster hierarchy of a mesh.

use super::{Cluster, ClusterLod, ErrorBound, MAX_TRIANGLES, SIZE_CLASSES, size_class_edge};
use crate::Mesh;
use glam::Vec3;

/// How much a deviation of the normals counts, relative to one of the positions. Higher
/// values keep the shading of a rough scan closer to the original, but also twice the
/// triangles.
const NORMAL_WEIGHTS: [f32; 3] = [0.1; 3];

impl ErrorBound {
    /// The bound of the original geometry: no error anywhere.
    const EXACT: Self = Self {
        center: Vec3::ZERO,
        radius: 0.0,
        error: 0.0,
    };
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
}
