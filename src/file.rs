//! The file format: a mesh together with its levels of detail.
//!
//! A file is a 48-byte header (magic, counts, sizes, bounds) followed by the vertices, the
//! clusters and the indices, all compressed with meshopt's codecs. The indices of the mesh
//! itself are not stored: they are those of the finest clusters. `examples/bake.rs` writes
//! files.

use crate::{Cluster, ClusterLod, MAX_TRIANGLES, Mesh, SIZE_CLASSES};
use bytemuck::{Pod, Zeroable};
use std::path::Path;

/// The first bytes of a file. The last character is the format version.
const MAGIC: [u8; 4] = *b"DLM2";

/// The fixed-size start of a file.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct Header {
    /// [`MAGIC`].
    magic: [u8; 4],
    /// Number of vertices.
    vertex_count: u32,
    /// Number of clusters.
    cluster_count: u32,
    /// Number of indices of all clusters, a multiple of 3.
    index_count: u32,
    /// Length of the compressed vertices in bytes.
    vertex_bytes: u32,
    /// Length of the compressed clusters in bytes. The compressed indices take the rest.
    cluster_bytes: u32,
    /// [`Mesh::origin`].
    origin: [f32; 3],
    /// [`Mesh::extent`].
    extent: [f32; 3],
}

/// Why a mesh file could not be read or written.
#[derive(Debug)]
pub enum MeshError {
    /// The file system reported an error.
    Io(std::io::Error),
    /// The file does not start with a header of this format version.
    NotAMesh,
    /// The contents are damaged, or the mesh is empty or too large for the format.
    Invalid(&'static str),
    /// meshopt could not compress or decompress the data.
    Codec(meshopt::Error),
}

impl std::fmt::Display for MeshError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(e) => write!(f, "{e}"),
            Self::NotAMesh => write!(f, "not a mesh file of this version"),
            Self::Invalid(what) => write!(f, "invalid mesh: {what}"),
            Self::Codec(e) => write!(f, "mesh codec: {e}"),
        }
    }
}

impl std::error::Error for MeshError {}

impl From<std::io::Error> for MeshError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<meshopt::Error> for MeshError {
    fn from(e: meshopt::Error) -> Self {
        Self::Codec(e)
    }
}

/// Reads a file.
///
/// # Errors
///
/// [`MeshError::Io`] when the file cannot be read, else the errors of [`decode`].
pub fn load(path: impl AsRef<Path>) -> Result<(Mesh, ClusterLod), MeshError> {
    decode(&std::fs::read(path)?)
}

/// Decodes the contents of a file.
///
/// # Errors
///
/// [`MeshError::NotAMesh`] without a matching header, [`MeshError::Codec`] or
/// [`MeshError::Invalid`] for damaged contents.
pub fn decode(bytes: &[u8]) -> Result<(Mesh, ClusterLod), MeshError> {
    let (header, body) = bytes
        .split_at_checked(size_of::<Header>())
        .ok_or(MeshError::NotAMesh)?;
    let header: Header = bytemuck::pod_read_unaligned(header);
    if header.magic != MAGIC {
        return Err(MeshError::NotAMesh);
    }

    let cut_off = MeshError::Invalid("the file is cut off");
    let Some((vertices, rest)) = body.split_at_checked(header.vertex_bytes as usize) else {
        return Err(cut_off);
    };
    let Some((clusters, indices)) = rest.split_at_checked(header.cluster_bytes as usize) else {
        return Err(cut_off);
    };

    let [vertex_count, cluster_count, index_count] = [
        header.vertex_count,
        header.cluster_count,
        header.index_count,
    ]
    .map(|n| n as usize);
    if cluster_count == 0 {
        return Err(MeshError::Invalid("there are no clusters"));
    }
    if index_count == 0 || !index_count.is_multiple_of(3) {
        return Err(MeshError::Invalid("the index count is not a multiple of 3"));
    }

    // The index codec spends at least one byte per triangle, and the vertex codec at least one
    // per 16 elements and byte channel. That bounds what a damaged header can make us allocate.
    if index_count / 3 > indices.len()
        || vertex_count / 16 > vertices.len()
        || cluster_count / 16 > clusters.len()
    {
        return Err(MeshError::Invalid("the counts do not fit the file"));
    }

    let vertices = meshopt::decode_vertex_buffer(vertices, vertex_count)?;
    let clusters: Vec<Cluster> = meshopt::decode_vertex_buffer(clusters, cluster_count)?;
    let indices: Vec<u32> = meshopt::decode_index_buffer(indices, index_count)?;
    if indices.iter().any(|&i| i >= header.vertex_count) {
        return Err(MeshError::Invalid("an index is out of range"));
    }
    if !clusters.iter().all(|c| is_valid(c, index_count)) {
        return Err(MeshError::Invalid("a cluster is out of range"));
    }

    let finest = clusters.iter().filter(|c| c.level == 0);
    let mesh = Mesh {
        origin: header.origin.into(),
        extent: header.extent.into(),
        vertices,
        indices: finest
            .flat_map(|c| &indices[c.index_range()])
            .copied()
            .collect(),
    };
    let levels = clusters.iter().map(|c| c.level as usize + 1).max();
    let lod = ClusterLod {
        level_count: levels.unwrap_or(0),
        clusters,
        indices,
    };

    Ok((mesh, lod))
}

/// Whether the numbers in `cluster` make sense for a hierarchy with `index_count` indices.
fn is_valid(cluster: &Cluster, index_count: usize) -> bool {
    cluster.triangle_count as usize <= MAX_TRIANGLES
        && cluster.index_range().end <= index_count
        && (cluster.size_class as usize) < SIZE_CLASSES
}

/// Encodes a mesh and the hierarchy that was built from it as a file. Compresses best when the
/// vertices are in fetch order.
///
/// # Errors
///
/// [`MeshError::Invalid`] when a count does not fit into 32 bits, [`MeshError::Codec`] when
/// meshopt fails.
pub fn encode(mesh: &Mesh, lod: &ClusterLod) -> Result<Vec<u8>, MeshError> {
    let vertices = meshopt::encode_vertex_buffer(&mesh.vertices)?;
    let clusters = meshopt::encode_vertex_buffer(&lod.clusters)?;
    let indices = meshopt::encode_index_buffer(&lod.indices, mesh.vertices.len())?;
    let to_u32 = |n: usize| u32::try_from(n).map_err(|_| MeshError::Invalid("too large"));
    let header = Header {
        magic: MAGIC,
        vertex_count: to_u32(mesh.vertices.len())?,
        cluster_count: to_u32(lod.clusters.len())?,
        index_count: to_u32(lod.indices.len())?,
        vertex_bytes: to_u32(vertices.len())?,
        cluster_bytes: to_u32(clusters.len())?,
        origin: mesh.origin.into(),
        extent: mesh.extent.into(),
    };

    Ok([bytemuck::bytes_of(&header), &vertices, &clusters, &indices].concat())
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;

    /// A tetrahedron with a different colour per vertex, as a mesh and as a file.
    fn tetrahedron() -> (Mesh, Vec<u8>) {
        let positions = [Vec3::ZERO, Vec3::X, Vec3::Y * 2.0, Vec3::Z * 3.0];
        let normals = positions.map(|p| (p - Vec3::splat(0.3)).normalize());
        let colors = [[255, 0, 0, 1], [0, 255, 0, 2], [0, 0, 255, 3], [9, 8, 7, 6]];
        let indices = vec![0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3];
        let mesh = Mesh::new(&positions, &normals, &colors, indices);
        let bytes = encode(&mesh, &ClusterLod::build(&mesh)).expect("encodes");
        (mesh, bytes)
    }

    #[test]
    fn a_file_round_trips() {
        let (mesh, bytes) = tetrahedron();
        let (decoded, lod) = decode(&bytes).expect("decodes");
        assert_eq!(decoded.vertices, mesh.vertices);
        assert_eq!(decoded.triangle_count(), 4);
        assert_eq!(decoded.positions()[3], Vec3::Z * 3.0);

        let built = ClusterLod::build(&mesh);
        assert_eq!(lod.clusters, built.clusters);
        assert_eq!(lod.level_count, built.level_count);
        assert_eq!(lod.indices.len(), built.indices.len());
    }

    #[test]
    fn damaged_files_are_errors() {
        let (_, bytes) = tetrahedron();
        for start in [&bytes[..10], b"glTF"] {
            assert!(matches!(decode(start), Err(MeshError::NotAMesh)));
        }
        for length in size_of::<Header>()..bytes.len() {
            assert!(decode(&bytes[..length]).is_err(), "cut off at {length}");
        }

        for count in [4, 8, 12] {
            let mut huge = bytes.clone();
            huge[count..count + 4].copy_from_slice(&(u32::MAX / 3 * 3).to_le_bytes());
            assert!(matches!(decode(&huge), Err(MeshError::Invalid(_))));
        }
    }

    #[test]
    fn a_file_without_clusters_is_an_error() {
        let (mesh, _) = tetrahedron();
        let mut lod = ClusterLod::build(&mesh);
        lod.clusters.clear();
        let bytes = encode(&mesh, &lod).expect("encodes");
        assert!(matches!(decode(&bytes), Err(MeshError::Invalid(_))));
    }

    #[test]
    fn clusters_out_of_range_are_errors() {
        let (mesh, _) = tetrahedron();
        let damages: [fn(&mut Cluster); 3] = [
            |c| c.first_index = u32::MAX,
            |c| c.triangle_count = 5,
            |c| c.size_class = 99,
        ];
        for damage in damages {
            let mut lod = ClusterLod::build(&mesh);
            damage(lod.clusters.last_mut().expect("has clusters"));
            let bytes = encode(&mesh, &lod).expect("encodes");
            assert!(matches!(decode(&bytes), Err(MeshError::Invalid(_))));
        }
    }
}
