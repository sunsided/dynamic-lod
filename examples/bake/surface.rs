//! Finds the closest point on a triangle mesh, with a hash grid.

use glam::{IVec3, Vec3};
use std::collections::HashMap;

/// Edge length of a grid cell in mesh units.
const CELL: f32 = 0.02;

/// Cells to search around a point before giving up, in each direction.
const MAX_REACH: i32 = 50;

/// Triangles in a hash grid.
pub struct Surface {
    /// Three corners per triangle.
    corners: Vec<Vec3>,
    /// The triangles whose bounding box touches a cell.
    cells: HashMap<IVec3, Vec<usize>>,
}

impl Surface {
    /// Indexes the triangles given by three `corners` each.
    pub fn new(corners: Vec<Vec3>) -> Self {
        let mut cells: HashMap<IVec3, Vec<usize>> = HashMap::new();
        for (i, &[a, b, c]) in corners.as_chunks::<3>().0.iter().enumerate() {
            let (min, max) = (cell(a.min(b).min(c)), cell(a.max(b).max(c)));
            for key in cube(min, max) {
                cells.entry(key).or_default().push(i);
            }
        }

        Self { corners, cells }
    }

    /// The triangle closest to `p` and the barycentric coordinates of its closest point.
    /// Triangle 0 if there is none within [`MAX_REACH`] cells.
    pub fn closest(&self, p: Vec3) -> (usize, Vec3) {
        let home = cell(p);
        let mut best = (f32::INFINITY, 0, Vec3::X);
        for reach in 0..=MAX_REACH {
            // Everything within this distance was searched by the reaches before.
            #[expect(clippy::cast_precision_loss, reason = "at most MAX_REACH")]
            let searched = (reach - 1).max(0) as f32 * CELL;
            if best.0 <= searched {
                break;
            }

            let shell = cube(home - reach, home + reach)
                .filter(|k| (*k - home).abs().max_element() == reach);
            for &i in shell.filter_map(|key| self.cells.get(&key)).flatten() {
                let triangle = [0, 1, 2].map(|k| self.corners[3 * i + k]);
                let weights = closest_weights(p, triangle);
                let distance = p.distance(interpolate(triangle, weights));
                if distance < best.0 {
                    best = (distance, i, weights);
                }
            }
        }

        (best.1, best.2)
    }
}

/// The grid cell that contains `p`.
fn cell(p: Vec3) -> IVec3 {
    (p / CELL).floor().as_ivec3()
}

/// All cells from `min` to `max`, both included.
fn cube(min: IVec3, max: IVec3) -> impl Iterator<Item = IVec3> {
    (min.x..=max.x).flat_map(move |x| {
        (min.y..=max.y).flat_map(move |y| (min.z..=max.z).map(move |z| IVec3::new(x, y, z)))
    })
}

/// The point with barycentric coordinates `w`.
fn interpolate([a, b, c]: [Vec3; 3], w: Vec3) -> Vec3 {
    a * w.x + b * w.y + c * w.z
}

/// Barycentric coordinates of the point of a triangle that is closest to `p`: the projection
/// onto the plane if it lies inside, else the best point of the three edges.
fn closest_weights(p: Vec3, triangle: [Vec3; 3]) -> Vec3 {
    let [a, b, c] = triangle;
    let normal = (b - a).cross(c - a);
    let area = normal.length_squared();
    if area > 0.0 {
        let to_b = (p - a).cross(c - a).dot(normal) / area;
        let to_c = (b - a).cross(p - a).dot(normal) / area;
        let inside = Vec3::new(1.0 - to_b - to_c, to_b, to_c);
        if inside.min_element() >= 0.0 {
            return inside;
        }
    }

    let along = |from: Vec3, to: Vec3| {
        let edge = to - from;
        ((p - from).dot(edge) / edge.length_squared().max(f32::MIN_POSITIVE)).clamp(0.0, 1.0)
    };
    let (ab, bc, ca) = (along(a, b), along(b, c), along(c, a));
    let candidates = [
        Vec3::new(1.0 - ab, ab, 0.0),
        Vec3::new(0.0, 1.0 - bc, bc),
        Vec3::new(ca, 0.0, 1.0 - ca),
    ];
    let distance = |w: &Vec3| p.distance_squared(interpolate(triangle, *w));
    candidates
        .into_iter()
        .min_by(|x, y| distance(x).total_cmp(&distance(y)))
        .unwrap_or(Vec3::X)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn closest_finds_faces_edges_and_corners() {
        let near = [Vec3::ZERO, Vec3::X * 0.1, Vec3::Y * 0.1];
        let far = near.map(|p| p + Vec3::Z * 0.5);
        let surface = Surface::new([near, far].concat());

        for (p, triangle, expected) in [
            (Vec3::new(0.02, 0.03, 0.1), 0, Vec3::new(0.02, 0.03, 0.0)),
            (Vec3::new(0.05, -0.07, 0.0), 0, Vec3::new(0.05, 0.0, 0.0)),
            (Vec3::new(-0.1, -0.1, 0.45), 1, Vec3::new(0.0, 0.0, 0.5)),
        ] {
            let (found, weights) = surface.closest(p);
            assert_eq!(found, triangle);
            let point = interpolate([near, far][found], weights);
            assert!(point.abs_diff_eq(expected, 1e-5), "{p}: {point}");
        }
    }
}
