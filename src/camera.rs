//! An orbit camera with an infinite, reversed-Z perspective projection.

use glam::{Mat4, Vec3, Vec4};
use std::f32::consts::TAU;

/// A point of view: everything that rendering and LOD selection need.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    /// Position in world space.
    pub position: Vec3,
    /// Unit vector that the camera looks along. Never vertical.
    pub forward: Vec3,
}

impl Camera {
    /// Vertical field of view in radians.
    pub const FOV_Y: f32 = 0.7;

    /// Distance of the near plane in metres.
    pub const NEAR: f32 = 0.01;

    /// World-to-clip matrix. Depth is 1 at the near plane and 0 at infinity.
    #[must_use]
    pub fn view_projection(&self, aspect: f32) -> Mat4 {
        Mat4::perspective_infinite_reverse_rh(Self::FOV_Y, aspect, Self::NEAR)
            * Mat4::look_to_rh(self.position, self.forward, Vec3::Y)
    }

    /// The left, right, bottom, top and near planes of the view. For each, `dot(plane.xyz,
    /// p) + plane.w` is the signed distance of a point, positive inside.
    #[must_use]
    pub fn frustum_planes(&self, aspect: f32) -> [Vec4; 5] {
        let rows = self.view_projection(aspect).transpose();
        let (x, y, z, w) = (rows.x_axis, rows.y_axis, rows.z_axis, rows.w_axis);

        [w + x, w - x, w + y, w - y, w - z].map(|plane| plane / plane.truncate().length())
    }

    /// The corners of the view at `distance` along the view axis, in circular order.
    #[must_use]
    pub fn frustum_corners(&self, aspect: f32, distance: f32) -> [Vec3; 4] {
        let right = self.forward.cross(Vec3::Y).normalize();
        let up = right.cross(self.forward);
        let half_height = (Self::FOV_Y * 0.5).tan() * distance;

        [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)].map(|(x, y)| {
            self.position
                + self.forward * distance
                + right * (x * half_height * aspect)
                + up * (y * half_height)
        })
    }
}

/// Where an orbit camera is: around a target point, at a distance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Orbit {
    /// The point in the middle of the view.
    pub target: Vec3,
    /// Angle around +Y in radians. 0 looks along -Z, from the +Z side.
    pub yaw: f32,
    /// Angle above the horizon in radians, within ±[`Self::MAX_PITCH`].
    pub pitch: f32,
    /// Distance to the target in metres, within [`Self::DISTANCES`].
    pub distance: f32,
}

impl Orbit {
    /// The largest pitch magnitude. Keeps the view direction away from the vertical.
    pub const MAX_PITCH: f32 = 1.5;

    /// The range of [`Self::distance`].
    pub const DISTANCES: std::ops::RangeInclusive<f32> = 0.05..=60.0;

    /// How fast [`Self::approach`] closes the gap: the inverse of the time constant.
    const APPROACH_RATE: f32 = 7.0;

    /// The camera at this place.
    #[must_use]
    pub fn camera(&self) -> Camera {
        let backward = Vec3::new(
            self.yaw.sin() * self.pitch.cos(),
            self.pitch.sin(),
            self.yaw.cos() * self.pitch.cos(),
        );

        Camera {
            position: self.target + backward * self.distance,
            forward: -backward,
        }
    }

    /// Turns around the target by angles in radians.
    pub fn turn(&mut self, yaw: f32, pitch: f32) {
        self.yaw += yaw;
        self.pitch = (self.pitch + pitch).clamp(-Self::MAX_PITCH, Self::MAX_PITCH);
    }

    /// Scales the distance to the target.
    pub fn zoom(&mut self, factor: f32) {
        self.distance =
            (self.distance * factor).clamp(*Self::DISTANCES.start(), *Self::DISTANCES.end());
    }

    /// Moves the target in the view plane: `x` to the right and `y` up, as fractions of the
    /// view height.
    pub fn pan(&mut self, x: f32, y: f32) {
        let forward = self.camera().forward;
        let right = forward.cross(Vec3::Y).normalize();
        let view_height = 2.0 * (Camera::FOV_Y * 0.5).tan() * self.distance;
        self.target += (right * x + right.cross(forward) * y) * view_height;
    }

    /// Adds full turns to the yaw so that the way to `goal` is at most half a turn.
    pub fn unwind(&mut self, goal: &Self) {
        self.yaw -= ((self.yaw - goal.yaw) / TAU).round() * TAU;
    }

    /// Glides towards `goal` for `dt` seconds. The distance changes by ratio, so a move from
    /// far to near feels even.
    pub fn approach(&mut self, goal: &Self, dt: f32) {
        let t = 1.0 - (-Self::APPROACH_RATE * dt).exp();
        // Unlike `lerp`, exact at the goal, so that a camera at rest does not jitter.
        self.target += (goal.target - self.target) * t;
        self.yaw += (goal.yaw - self.yaw) * t;
        self.pitch += (goal.pitch - self.pitch) * t;
        self.distance *= (goal.distance / self.distance).powf(t);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A camera five metres in front of the origin.
    const ORBIT: Orbit = Orbit {
        target: Vec3::ZERO,
        yaw: 0.0,
        pitch: 0.0,
        distance: 5.0,
    };

    #[test]
    fn frustum_contains_points_in_front_only() {
        let planes = ORBIT.camera().frustum_planes(1.5);
        let inside = |p: Vec3| planes.iter().all(|plane| plane.dot(p.extend(1.0)) >= 0.0);

        assert!(inside(Vec3::ZERO));
        assert!(inside(Vec3::Z * -1000.0));
        assert!(!inside(Vec3::Z * 6.0), "behind the camera");
        assert!(!inside(Vec3::Y * 4.0), "above the view");
    }

    #[test]
    fn frustum_corners_lie_on_the_planes() {
        let camera = ORBIT.camera();
        let planes = camera.frustum_planes(1.5);
        for corner in camera.frustum_corners(1.5, 3.0) {
            let touching = planes
                .iter()
                .filter(|p| p.dot(corner.extend(1.0)).abs() < 1e-3);
            assert_eq!(touching.count(), 2);
        }
    }

    #[test]
    fn approach_arrives() {
        let goal = Orbit {
            target: Vec3::ONE,
            yaw: 1.0,
            pitch: 0.5,
            distance: 0.2,
        };
        let mut orbit = ORBIT;
        for _ in 0..200 {
            orbit.approach(&goal, 0.016);
        }
        assert!(orbit.target.abs_diff_eq(goal.target, 1e-3));
        assert!((orbit.distance - goal.distance).abs() < 1e-3);

        // At rest, the camera does not move by as much as a rounding error.
        orbit = goal;
        for dt in [0.016, 0.0071, 0.033] {
            orbit.approach(&goal, dt);
            assert_eq!(orbit, goal);
        }
    }
}
