//! Bakes a scan into the file that the app loads: the mesh and its levels of detail.
//!
//! ```sh
//! cargo run --release --example bake -- SCAN.obj TEXTURED.obj SKULL REST OUT.mesh
//! ```
//!
//! `SCAN.obj` gives the shape. `SKULL` and `REST` are the numbers of triangles to keep in
//! front of and behind the neck, so that the part to look at from close by gets more. `TEXTURED.obj` is a coarse version of it in
//! the same place. Next to it lie `<name>-4096-diffuse.jpg` and `<name>-4096-occlusion.jpg`, whose
//! texels become vertex colours. In the scans +X is up; the output has +Y up.

#[path = "bake/surface.rs"]
mod surface;

use dynamic_lod::{ClusterLod, Mesh, encode};
use game_toolkit::prelude::{Result, anyhow};
use glam::{Vec2, Vec3};
use image::{GrayImage, RgbImage};
use std::path::Path;
use std::time::Instant;
use surface::Surface;

/// Where the skull ends, along the body in metres.
// shortcut: only right for this scan, as is the turn to +Y up; make both options for others.
const NECK_Z: f32 = 1.3;

/// Positions and triangles without other attributes.
struct Shape {
    /// One entry per distinct position.
    positions: Vec<Vec3>,
    /// Triangle list.
    indices: Vec<u32>,
}

/// The coarse model with its textures.
struct Textured {
    /// The triangles, for closest-point queries.
    surface: Surface,
    /// Texture coordinates of the corners, three per triangle. V points up.
    tex_coords: Vec<Vec2>,
    /// sRGB colour.
    diffuse: RgbImage,
    /// How much ambient light arrives.
    occlusion: GrayImage,
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [scan, textured, skull, rest, out] = &args[..] else {
        anyhow::bail!("usage: bake SCAN.obj TEXTURED.obj SKULL REST OUT.mesh");
    };
    let start = Instant::now();
    let progress = |what: String| println!("{:6.1} s  {what}", start.elapsed().as_secs_f32());

    let scan = load_shape(scan.as_ref())?;
    progress(format!(
        "scan: {} triangles, {} vertices",
        scan.indices.len() / 3,
        scan.positions.len()
    ));

    let shape = decimate(&scan, skull.parse()?, rest.parse()?)?;
    progress(format!("reduced to {} triangles", shape.indices.len() / 3));

    // The scan's own normals are noisier than the reduced mesh can show.
    let normals = smooth_normals(&shape);
    let textured = Textured::load(textured.as_ref())?;
    let colors: Vec<_> = shape.positions.iter().map(|&p| textured.color(p)).collect();
    progress(format!("coloured {} vertices", colors.len()));

    let upright = |vectors: &[Vec3]| vectors.iter().map(|v| Vec3::new(-v.y, v.x, v.z)).collect();
    let (positions, normals): (Vec<_>, Vec<_>) = (upright(&shape.positions), upright(&normals));
    let mesh = Mesh::new(&positions, &normals, &colors, shape.indices);
    let lod = ClusterLod::build(&mesh);
    progress(format!(
        "built {} clusters in {} levels",
        lod.clusters.len(),
        lod.level_count
    ));

    let bytes = encode(&mesh, &lod)?;
    std::fs::write(out, &bytes)?;
    progress(format!("wrote {out}: {} bytes", bytes.len()));
    Ok(())
}

/// Loads the triangles of all objects in an OBJ file and merges equal positions.
fn load_shape(path: &Path) -> Result<Shape> {
    let options = tobj::LoadOptions {
        triangulate: true,
        ..tobj::LoadOptions::default()
    };
    let (models, _) = tobj::load_obj(path, &options)?;

    let mut positions: Vec<Vec3> = Vec::new();
    let mut indices = Vec::new();
    for model in models {
        let base = u32::try_from(positions.len())?;
        positions.extend(
            model
                .mesh
                .positions
                .as_chunks::<3>()
                .0
                .iter()
                .map(|&p| Vec3::from(p)),
        );
        indices.extend(model.mesh.indices.iter().map(|i| base + i));
    }

    let (count, remap) = meshopt::generate_vertex_remap(&positions, Some(&indices));
    Ok(Shape {
        positions: meshopt::remap_vertex_buffer(&positions, count, &remap),
        indices: meshopt::remap_index_buffer(Some(&indices), count, &remap),
    })
}

/// The area-weighted average of the face normals around each vertex.
fn smooth_normals(shape: &Shape) -> Vec<Vec3> {
    let mut sums = vec![Vec3::ZERO; shape.positions.len()];
    for tri in shape.indices.as_chunks::<3>().0 {
        let [a, b, c] = tri.map(|i| shape.positions[i as usize]);
        let face = (b - a).cross(c - a);
        for &i in tri {
            sums[i as usize] += face;
        }
    }

    sums.into_iter()
        .map(|n| n.try_normalize().unwrap_or(Vec3::Y))
        .collect()
}

/// Reduces the parts in front of and behind the neck to about `skull` and `rest` triangles.
/// Drops the vertices that nothing uses any more and orders the others for compression.
fn decimate(shape: &Shape, skull: usize, rest: usize) -> Result<Shape> {
    let vertices = meshopt::VertexDataAdapter::new(
        bytemuck::cast_slice(&shape.positions),
        size_of::<Vec3>(),
        0,
    )?;
    let (front, back): (Vec<[u32; 3]>, Vec<[u32; 3]>) = shape
        .indices
        .as_chunks::<3>()
        .0
        .iter()
        .partition(|tri| shape.positions[tri[0] as usize].z > NECK_Z);
    println!("          {} triangles in front of the neck", front.len());

    // The locked border keeps the two parts together.
    let reduce = |part: &[[u32; 3]], triangles: usize| {
        meshopt::simplify(
            part.as_flattened(),
            &vertices,
            triangles * 3,
            1.0,
            meshopt::SimplifyOptions::LockBorder,
            None,
        )
    };
    let mut indices = [reduce(&front, skull), reduce(&back, rest)].concat();
    meshopt::optimize_vertex_cache_in_place(&mut indices, shape.positions.len());

    Ok(Shape {
        positions: meshopt::optimize_vertex_fetch(&mut indices, &shape.positions),
        indices,
    })
}

impl Textured {
    /// Loads the model and the two textures next to it.
    fn load(path: &Path) -> Result<Self> {
        let (models, _) = tobj::load_obj(path, &tobj::GPU_LOAD_OPTIONS)?;
        let mut corners = Vec::new();
        let mut tex_coords = Vec::new();
        for mesh in models.iter().map(|m| &m.mesh) {
            let points = mesh.positions.as_chunks::<3>().0;
            let coords = mesh.texcoords.as_chunks::<2>().0;
            anyhow::ensure!(
                points.len() == coords.len(),
                "texture coordinates are missing"
            );
            corners.extend(mesh.indices.iter().map(|&i| Vec3::from(points[i as usize])));
            tex_coords.extend(mesh.indices.iter().map(|&i| Vec2::from(coords[i as usize])));
        }

        let name = path.with_extension("");
        let texture = |kind: &str| image::open(format!("{}-4096-{kind}.jpg", name.display()));
        Ok(Self {
            surface: Surface::new(corners),
            tex_coords,
            diffuse: texture("diffuse")?.into_rgb8(),
            occlusion: texture("occlusion")?.into_luma8(),
        })
    }

    /// The colour and openness of the surface point closest to `p`.
    fn color(&self, p: Vec3) -> [u8; 4] {
        let (triangle, weights) = self.surface.closest(p);
        let corners = &self.tex_coords[3 * triangle..3 * triangle + 3];
        let uv = corners[0] * weights.x + corners[1] * weights.y + corners[2] * weights.z;

        let [r, g, b] = texel(&self.diffuse, uv).0;
        let [openness] = texel(&self.occlusion, uv).0;
        [r, g, b, openness]
    }
}

/// The texel at `uv`, clamped to the image.
fn texel<P: image::Pixel>(image: &image::ImageBuffer<P, Vec<P::Subpixel>>, uv: Vec2) -> P {
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss,
        reason = "clamped to the image size, which is far below 2^24"
    )]
    let at = |t: f32, size: u32| ((t.clamp(0.0, 1.0) * size as f32) as u32).min(size - 1);

    *image.get_pixel(at(uv.x, image.width()), at(1.0 - uv.y, image.height()))
}
