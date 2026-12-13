//! The mesh with quantized vertices.

use bytemuck::{Pod, Zeroable};
use glam::{Vec2, Vec3};

/// The largest value of a quantized coordinate.
const UNORM16_MAX: f32 = 65535.0;

/// The largest value of a quantized normal component.
const SNORM16_MAX: f32 = 32767.0;

/// Normals keep 10 of their 16 bits. The zeros below them compress to almost nothing.
const NORMAL_STEP: f32 = 64.0;

/// One vertex in 16 bytes, the same in the file, in memory and in the vertex shader.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct Vertex {
    /// Position as fractions of the mesh's bounds (unorm16), plus one unused value.
    pub position: [u16; 4],
    /// Unit normal, octahedron-encoded (snorm16).
    pub normal: [i16; 2],
    /// sRGB colour, and how much ambient light arrives (0 to 255) in the fourth byte.
    pub color: [u8; 4],
}

/// An indexed triangle mesh with quantized vertices.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Mesh {
    /// The smallest corner of the bounding box.
    pub origin: Vec3,
    /// The size of the bounding box. No component is 0.
    pub extent: Vec3,
    /// The vertices, with positions relative to the bounding box.
    pub vertices: Vec<Vertex>,
    /// Triangle list, counter-clockwise when seen from outside.
    pub indices: Vec<u32>,
}

impl Mesh {
    /// Quantizes a mesh. `normals` and `colors` (see [`Vertex::color`]) hold one
    /// entry per position.
    ///
    /// # Panics
    ///
    /// Panics if the attributes have different lengths.
    #[must_use]
    pub fn new(
        positions: &[Vec3],
        normals: &[Vec3],
        colors: &[[u8; 4]],
        indices: Vec<u32>,
    ) -> Self {
        assert_eq!(positions.len(), normals.len(), "one normal per position");
        assert_eq!(positions.len(), colors.len(), "one colour per position");

        let min = positions.iter().copied().reduce(Vec3::min);
        let max = positions.iter().copied().reduce(Vec3::max);
        let origin = min.unwrap_or_default();
        let extent = (max.unwrap_or_default() - origin).max(Vec3::splat(f32::MIN_POSITIVE));
        let vertices = positions
            .iter()
            .zip(normals)
            .zip(colors)
            .map(|((&p, &n), &color)| Vertex {
                position: quantize_position((p - origin) / extent),
                normal: encode_normal(n),
                color,
            })
            .collect();

        Self {
            origin,
            extent,
            vertices,
            indices,
        }
    }

    /// The vertex positions in mesh units.
    #[must_use]
    pub fn positions(&self) -> Vec<Vec3> {
        self.vertices
            .iter()
            .map(|v| {
                let [x, y, z, _] = v.position.map(f32::from);
                self.origin + Vec3::new(x, y, z) / UNORM16_MAX * self.extent
            })
            .collect()
    }

    /// The unit vertex normals.
    #[must_use]
    pub fn normals(&self) -> Vec<Vec3> {
        self.vertices
            .iter()
            .map(|v| decode_normal(v.normal))
            .collect()
    }

    /// Number of triangles.
    #[must_use]
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }
}

/// Quantizes a position given as fractions of the bounds.
fn quantize_position(fraction: Vec3) -> [u16; 4] {
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "clamped to the range of u16"
    )]
    let quantize = |x: f32| (x.clamp(0.0, 1.0) * UNORM16_MAX).round() as u16;
    let [x, y, z] = fraction.to_array().map(quantize);

    [x, y, z, 0]
}

/// Folds the lower half of the octahedron over the upper one, or back.
fn fold(p: Vec2) -> Vec2 {
    (Vec2::ONE - Vec2::new(p.y, p.x).abs()) * Vec2::ONE.copysign(p)
}

/// Encodes a unit vector as a point on an unfolded octahedron.
fn encode_normal(n: Vec3) -> [i16; 2] {
    let p = n / n.abs().element_sum().max(f32::MIN_POSITIVE);
    let p = if p.z >= 0.0 {
        p.truncate()
    } else {
        fold(p.truncate())
    };

    #[expect(
        clippy::cast_possible_truncation,
        reason = "clamped to the range of i16"
    )]
    let quantize = |x: f32| {
        let steps = (x.clamp(-1.0, 1.0) * SNORM16_MAX / NORMAL_STEP).round();
        (steps * NORMAL_STEP).min(SNORM16_MAX) as i16
    };
    p.to_array().map(quantize)
}

/// The inverse of [`encode_normal`]. The shader has the same code.
fn decode_normal(encoded: [i16; 2]) -> Vec3 {
    let p = (Vec2::from(encoded.map(f32::from)) / SNORM16_MAX).max(Vec2::NEG_ONE);
    let z = 1.0 - p.x.abs() - p.y.abs();
    let p = if z >= 0.0 { p } else { fold(p) };

    p.extend(z).normalize()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normals_survive_quantization() {
        for n in [
            Vec3::X,
            Vec3::NEG_Y,
            Vec3::NEG_Z,
            Vec3::new(0.3, -0.5, -0.8).normalize(),
            Vec3::new(-0.7, 0.1, 0.2).normalize(),
        ] {
            let error = decode_normal(encode_normal(n)).distance(n);
            assert!(error < 0.005, "{n} is off by {error}");
        }
    }
}
