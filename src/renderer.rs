//! Draws lists of clusters into rectangles of the frame.

mod occlusion;

pub use occlusion::Occlusion;

use crate::{Camera, ClusterLod, MAX_TRIANGLES, Mesh, SIZE_CLASSES};
use bytemuck::{Pod, Zeroable};
use game_toolkit::prelude::wgpu::util::DeviceExt;
use game_toolkit::prelude::{CustomPass, wgpu};
use occlusion::{Buffers, Culler, Inputs, SAMPLES};

/// Format of the depth buffer, in which nearer is greater.
const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

/// The most views per frame.
const MAX_VIEWS: usize = 2;

/// Declarations that every shader starts with.
const COMMON_WGSL: &str = include_str!("shaders/common.wgsl");

/// Fills the background of a view.
const BACKDROP_WGSL: &str = include_str!("shaders/backdrop.wgsl");

/// Draws clusters.
const CLUSTERS_WGSL: &str = include_str!("shaders/clusters.wgsl");

/// What the colour of a surface shows. The values are the shader's `SHADING_` constants.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u32)]
pub enum Shading {
    /// The colours of the mesh.
    #[default]
    Material = 0,
    /// The size of the triangles, in the colours of the palette.
    Size = 1,
    /// A random colour per cluster.
    Cluster = 2,
}

/// How to draw the surface.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Style {
    /// What the colour shows.
    pub shading: Shading,
    /// Draw the triangle edges on top.
    pub wireframe: bool,
    /// Shade each triangle flat, which reveals the true geometry.
    pub faceted: bool,
}

/// A rectangle of the render target in pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Viewport {
    /// Distance from the left edge.
    pub x: u32,
    /// Distance from the top edge.
    pub y: u32,
    /// Width.
    pub width: u32,
    /// Height.
    pub height: u32,
}

impl Viewport {
    /// Width divided by height.
    #[must_use]
    #[expect(clippy::cast_precision_loss, reason = "pixel counts are small")]
    pub fn aspect(&self) -> f32 {
        self.width.max(1) as f32 / self.height.max(1) as f32
    }

    /// The part that lies within a target of `size` pixels, or `None` if nothing does.
    fn clip(self, size: [u32; 2]) -> Option<Self> {
        let width = self.width.min(size[0].saturating_sub(self.x));
        let height = self.height.min(size[1].saturating_sub(self.y));

        (width > 0 && height > 0).then_some(Self {
            width,
            height,
            ..self
        })
    }
}

/// One view of the mesh.
#[derive(Clone, Copy, Debug)]
pub struct Draw<'a> {
    /// Where to draw.
    pub viewport: Viewport,
    /// From where to look.
    pub camera: Camera,
    /// The clusters to draw, see [`ClusterLod::select`].
    pub clusters: &'a [u32],
    /// How to draw them.
    pub style: Style,
}

/// Why a [`Renderer`] could not be made.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RendererError {
    /// A buffer of the mesh is larger than the device allows.
    TooLarge {
        /// Size of the buffer in bytes.
        size: u64,
        /// The device's limit in bytes.
        limit: u64,
    },
}

impl std::fmt::Display for RendererError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::TooLarge { size, limit } => write!(
                f,
                "the mesh needs a buffer of {size} bytes, but the GPU device allows {limit}; \
                 bake it with fewer triangles"
            ),
        }
    }
}

impl std::error::Error for RendererError {}

/// The uniform data of a view. Mirrors `View` in `shaders/common.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct Uniforms {
    /// World-to-clip matrix.
    view_projection: [[f32; 4]; 4],
    /// Camera position.
    eye: [f32; 3],
    /// [`Style::shading`].
    shading: u32,
    /// [`Mesh::origin`].
    origin: [f32; 3],
    /// [`Style::wireframe`].
    wireframe: u32,
    /// [`Mesh::extent`].
    extent: [f32; 3],
    /// [`Style::faceted`].
    faceted: u32,
    /// [`Culler::frame`].
    frame: u32,
    /// Number of clusters to test for occlusion.
    candidate_count: u32,
    /// Whether to drop occluded clusters.
    occlusion: u32,
    /// Whether to darken the clusters that the main view does not show.
    dim_culled: u32,
    /// Left, top, width and height in pixels of the render target.
    viewport: [u32; 4],
    /// Linear RGB per size class; the fourth component is unused.
    palette: [[f32; 4]; SIZE_CLASSES],
}

/// What the shader needs to know of a cluster. Mirrors `Cluster` in `shaders/common.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct GpuCluster {
    /// Centre of the bounding sphere.
    center: [f32; 3],
    /// Radius of the bounding sphere.
    radius: f32,
    /// Index of the first index.
    first_index: u32,
    /// Number of indices.
    index_count: u32,
    /// Class of the triangle size.
    size_class: u32,
    /// Padding to 32 bytes.
    padding: u32,
}

/// The pipelines for one kind of render target.
struct Pipelines {
    /// The colour format that the pipelines were made for.
    format: wgpu::TextureFormat,
    /// Fills the background.
    backdrop: wgpu::RenderPipeline,
    /// Draws clusters.
    clusters: wgpu::RenderPipeline,
}

/// Holds the mesh on the GPU and draws selections of its clusters.
pub struct Renderer {
    /// [`Mesh::origin`].
    origin: [f32; 3],
    /// [`Mesh::extent`].
    extent: [f32; 3],
    /// Linear RGB per size class.
    palette: [[f32; 4]; SIZE_CLASSES],
    /// The [`Uniforms`] of each view.
    uniforms: [wgpu::Buffer; MAX_VIEWS],
    /// The [`GpuCluster`]s.
    clusters: wgpu::Buffer,
    /// The cluster list of each view. The main view's goes through `culler` first.
    selections: [wgpu::Buffer; MAX_VIEWS],
    /// Finds out what the main view shows.
    culler: Culler,
    /// Layout of `bind_groups`, shared by both pipelines.
    layout: wgpu::BindGroupLayout,
    /// The resources of each view.
    bind_groups: [wgpu::BindGroup; MAX_VIEWS],
    /// The pipelines; made on first use.
    pipelines: Option<Pipelines>,
}

impl Renderer {
    /// Uploads the mesh. `palette` holds a linear RGB colour per size class for
    /// [`Shading::Size`].
    ///
    /// # Errors
    ///
    /// [`RendererError::TooLarge`] when the mesh does not fit the device's buffer limits.
    pub fn new(
        device: &wgpu::Device,
        mesh: &Mesh,
        lod: &ClusterLod,
        palette: &[[f32; 3]; SIZE_CLASSES],
    ) -> Result<Self, RendererError> {
        let clusters: Vec<_> = lod
            .clusters
            .iter()
            .map(|c| GpuCluster {
                center: c.center.into(),
                radius: c.radius,
                first_index: c.first_index,
                index_count: c.triangle_count * 3,
                size_class: c.size_class,
                padding: 0,
            })
            .collect();
        let cluster_count = clusters.len();
        let vertices = storage_buffer(device, "vertices", bytemuck::cast_slice(&mesh.vertices))?;
        let indices = storage_buffer(device, "indices", bytemuck::cast_slice(&lod.indices))?;
        let clusters = storage_buffer(device, "clusters", bytemuck::cast_slice(&clusters))?;

        let uniforms: [_; MAX_VIEWS] = std::array::from_fn(|_| {
            let usage = wgpu::BufferUsages::UNIFORM;
            dynamic_buffer(device, "view", size_of::<Uniforms>(), usage)
        });
        let selections: [_; MAX_VIEWS] = std::array::from_fn(|_| {
            let size = size_of::<u32>() * cluster_count.max(1);
            dynamic_buffer(device, "selection", size, wgpu::BufferUsages::STORAGE)
        });
        let inputs = Inputs {
            uniforms: &uniforms[0],
            clusters: &clusters,
            candidates: &selections[0],
        };
        let culler = Culler::new(device, &inputs, cluster_count);

        let layout = bind_group_layout(device);
        let Buffers { seen, kept, .. } = &culler.buffers;
        let bind_groups =
            [(&uniforms[0], kept), (&uniforms[1], &selections[1])].map(|(uniforms, selection)| {
                let buffers = [uniforms, &vertices, &indices, &clusters, selection, seen];
                bind_group(device, &layout, buffers)
            });

        Ok(Self {
            origin: mesh.origin.into(),
            extent: mesh.extent.into(),
            palette: palette.map(|[r, g, b]| [r, g, b, 1.0]),
            uniforms,
            clusters,
            selections,
            culler,
            layout,
            bind_groups,
            pipelines: None,
        })
    }

    /// Records the `main` view, and the `overview` over it.
    ///
    /// With `occlusion`, the clusters of the main view that others hide are not drawn. The
    /// overview darkens all clusters that the main view does not show.
    ///
    /// # Panics
    ///
    /// Panics when the frame does not have 4 samples per pixel (`AppConfig::msaa_samples`).
    pub fn render(
        &mut self,
        pass: &mut CustomPass<'_>,
        main: &Draw<'_>,
        occlusion: bool,
        overview: Option<&Draw<'_>>,
    ) {
        let samples = pass.multisample().count;
        assert_eq!(samples, SAMPLES, "unsupported AppConfig::msaa_samples");
        let Some(viewport) = main.viewport.clip(pass.size()) else {
            return;
        };

        let main = Draw { viewport, ..*main };
        let overview = overview.and_then(|draw| {
            let viewport = draw.viewport.clip(pass.size())?;
            Some(Draw { viewport, ..*draw })
        });
        self.prepare(pass, &main, occlusion, overview.as_ref());

        let pipelines = self
            .pipelines
            .take_if(|p| p.format == pass.format())
            .unwrap_or_else(|| Pipelines::new(pass.device, &self.layout, pass.format()));
        self.draw_occluders(pass, &pipelines, &main, occlusion);
        self.draw_rest(pass, &pipelines, &main, overview.as_ref());
        self.pipelines = Some(pipelines);
    }

    /// Starts a frame: uploads what the shaders need and adapts the textures to the size.
    fn prepare(
        &mut self,
        pass: &CustomPass<'_>,
        main: &Draw<'_>,
        occlusion: bool,
        overview: Option<&Draw<'_>>,
    ) {
        self.culler.frame += 1;
        self.culler.update_counts(pass.device);
        self.upload(pass.queue, 0, main, occlusion);
        if let Some(overview) = overview {
            self.upload(pass.queue, 1, overview, false);
        }

        let inputs = Inputs {
            uniforms: &self.uniforms[0],
            clusters: &self.clusters,
            candidates: &self.selections[0],
        };
        let sizes = [pass.size(), [main.viewport.width, main.viewport.height]];
        self.culler.resize(pass.device, &inputs, sizes);
    }

    /// Records the background and, with `occlusion`, the clusters that are likely to hide others,
    /// and the depth pyramid from them.
    fn draw_occluders(
        &self,
        pass: &mut CustomPass<'_>,
        pipelines: &Pipelines,
        main: &Draw<'_>,
        occlusion: bool,
    ) {
        if occlusion {
            self.culler
                .record_occluders(pass.encoder, count(main.clusters));
        }

        let mut render_pass = begin_pass(pass, self.culler.depth(), true);
        set_view(&mut render_pass, &self.bind_groups[0], main.viewport);
        render_pass.set_pipeline(&pipelines.backdrop);
        render_pass.draw(0..3, 0..1);
        if occlusion {
            render_pass.set_pipeline(&pipelines.clusters);
            render_pass.draw_indirect(&self.culler.buffers.output, 0);
        }

        drop(render_pass);
        if occlusion {
            self.culler.record_pyramid(pass.encoder);
        }
    }

    /// Records the visible clusters that are not drawn yet, and the overview.
    fn draw_rest(
        &mut self,
        pass: &mut CustomPass<'_>,
        pipelines: &Pipelines,
        main: &Draw<'_>,
        overview: Option<&Draw<'_>>,
    ) {
        self.culler
            .record_visible(pass.encoder, count(main.clusters));

        let mut render_pass = begin_pass(pass, self.culler.depth(), false);
        set_view(&mut render_pass, &self.bind_groups[0], main.viewport);
        render_pass.set_pipeline(&pipelines.clusters);
        render_pass.draw_indirect(&self.culler.buffers.output, 0);

        if let Some(overview) = overview {
            set_view(&mut render_pass, &self.bind_groups[1], overview.viewport);
            render_pass.set_pipeline(&pipelines.backdrop);
            render_pass.draw(0..3, 0..1);
            render_pass.set_pipeline(&pipelines.clusters);
            let corners = u32::try_from(3 * MAX_TRIANGLES).expect("a few hundred");
            render_pass.draw(0..corners, 0..count(overview.clusters));
        }
    }

    /// The newest result of the occlusion test, from a few frames ago.
    #[must_use]
    pub fn occlusion(&self) -> Occlusion {
        self.culler.counts
    }

    /// Sends the uniforms and the cluster list of the view with index `i` to the GPU.
    fn upload(&self, queue: &wgpu::Queue, i: usize, draw: &Draw<'_>, occlusion: bool) {
        let view_projection = draw.camera.view_projection(draw.viewport.aspect());
        let Viewport {
            x,
            y,
            width,
            height,
        } = draw.viewport;
        let uniforms = Uniforms {
            view_projection: view_projection.to_cols_array_2d(),
            eye: draw.camera.position.into(),
            shading: draw.style.shading as u32,
            origin: self.origin,
            wireframe: draw.style.wireframe.into(),
            extent: self.extent,
            faceted: draw.style.faceted.into(),
            frame: self.culler.frame,
            candidate_count: count(draw.clusters),
            occlusion: occlusion.into(),
            dim_culled: (i > 0).into(),
            viewport: [x, y, width, height],
            palette: self.palette,
        };

        queue.write_buffer(&self.uniforms[i], 0, bytemuck::bytes_of(&uniforms));
        queue.write_buffer(&self.selections[i], 0, bytemuck::cast_slice(draw.clusters));
    }
}

/// The length of a cluster list.
fn count(clusters: &[u32]) -> u32 {
    u32::try_from(clusters.len()).expect("cluster indices are u32, and each is listed once")
}

/// A render pass onto the colour target of `pass` with our own `depth`, because shaders can't read
/// the multisampled one of the toolkit. The `first` one clears the depth, the second one finishes
/// the picture.
fn begin_pass<'a>(
    pass: &'a mut CustomPass<'_>,
    depth: &wgpu::TextureView,
    first: bool,
) -> wgpu::RenderPass<'a> {
    let (load, store) = if first {
        (wgpu::LoadOp::Clear(0.0), wgpu::StoreOp::Store)
    } else {
        (wgpu::LoadOp::Load, wgpu::StoreOp::Discard)
    };

    pass.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("dynamic-lod"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: pass.view,
            depth_slice: None,
            resolve_target: pass.resolve_target.filter(|_| !first),
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Load,
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: depth,
            depth_ops: Some(wgpu::Operations { load, store }),
            stencil_ops: None,
        }),
        ..wgpu::RenderPassDescriptor::default()
    })
}

/// Directs the following draws to `viewport`, with the resources in `bind_group`.
fn set_view(pass: &mut wgpu::RenderPass<'_>, bind_group: &wgpu::BindGroup, viewport: Viewport) {
    let Viewport {
        x,
        y,
        width,
        height,
    } = viewport;
    #[expect(clippy::cast_precision_loss, reason = "pixel counts are small")]
    let [left, top, w, h] = [x, y, width, height].map(|n| n as f32);
    pass.set_viewport(left, top, w, h, 0.0, 1.0);
    pass.set_scissor_rect(x, y, width, height);
    pass.set_bind_group(0, bind_group, &[]);
}

impl Pipelines {
    /// Compiles both pipelines for a colour format.
    fn new(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        format: wgpu::TextureFormat,
    ) -> Self {
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("dynamic-lod"),
            bind_group_layouts: &[Some(layout)],
            immediate_size: 0,
        });
        let backdrop = wgpu::CompareFunction::Always;
        let nearer = wgpu::CompareFunction::Greater;

        Self {
            format,
            backdrop: pipeline(device, &layout, BACKDROP_WGSL, format, backdrop),
            clusters: pipeline(device, &layout, CLUSTERS_WGSL, format, nearer),
        }
    }
}

/// A pipeline that runs `vs_main` and `fs_main` of `source` and writes colour and depth.
fn pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    source: &str,
    format: wgpu::TextureFormat,
    depth_compare: wgpu::CompareFunction,
) -> wgpu::RenderPipeline {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("dynamic-lod"),
        source: wgpu::ShaderSource::Wgsl(format!("{COMMON_WGSL}{source}").into()),
    });

    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("dynamic-lod"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("vs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState {
            cull_mode: Some(wgpu::Face::Back),
            ..wgpu::PrimitiveState::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(true),
            depth_compare: Some(depth_compare),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState {
            count: SAMPLES,
            ..wgpu::MultisampleState::default()
        },
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some("fs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(format.into())],
        }),
        multiview_mask: None,
        cache: None,
    })
}

/// A read-only storage buffer with `contents`, checked against the device's limits.
fn storage_buffer(
    device: &wgpu::Device,
    label: &str,
    contents: &[u8],
) -> Result<wgpu::Buffer, RendererError> {
    let limits = device.limits();
    let limit = limits
        .max_buffer_size
        .min(limits.max_storage_buffer_binding_size);
    let size = contents.len() as u64;
    if size > limit {
        return Err(RendererError::TooLarge { size, limit });
    }

    Ok(
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents,
            usage: wgpu::BufferUsages::STORAGE,
        }),
    )
}

/// A zeroed buffer of `size` bytes that the CPU writes every frame.
fn dynamic_buffer(
    device: &wgpu::Device,
    label: &str,
    size: usize,
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size as u64,
        usage: usage | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// The bindings of `shaders/clusters.wgsl`: the uniforms, then five storage buffers.
fn bind_group_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    let entries: [_; 6] = std::array::from_fn(|i| wgpu::BindGroupLayoutEntry {
        binding: u32::try_from(i).expect("six entries"),
        visibility: if i == 0 {
            wgpu::ShaderStages::VERTEX_FRAGMENT
        } else {
            wgpu::ShaderStages::VERTEX
        },
        ty: wgpu::BindingType::Buffer {
            ty: if i == 0 {
                wgpu::BufferBindingType::Uniform
            } else {
                wgpu::BufferBindingType::Storage { read_only: true }
            },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    });

    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("dynamic-lod"),
        entries: &entries,
    })
}

/// A bind group with `buffers` at the bindings 0 to 5.
fn bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    buffers: [&wgpu::Buffer; 6],
) -> wgpu::BindGroup {
    let entries: Vec<_> = (0u32..)
        .zip(buffers)
        .map(|(binding, buffer)| wgpu::BindGroupEntry {
            binding,
            resource: buffer.as_entire_binding(),
        })
        .collect();

    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("dynamic-lod"),
        layout,
        entries: &entries,
    })
}

#[cfg(test)]
mod tests {
    use super::occlusion::{CULL_WGSL, PYRAMID_WGSL};
    use super::*;

    /// Parses and validates a shader.
    fn validate(source: &str) -> naga::Module {
        let module = naga::front::wgsl::parse_str(source)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));

        module
    }

    #[test]
    fn shaders_validate() {
        for body in [BACKDROP_WGSL, CLUSTERS_WGSL, CULL_WGSL, PYRAMID_WGSL] {
            let module = validate(&format!("{COMMON_WGSL}{body}"));

            let view = module
                .types
                .iter()
                .find(|(_, ty)| ty.name.as_deref() == Some("View"));
            let Some((
                _,
                naga::Type {
                    inner: naga::TypeInner::Struct { span, .. },
                    ..
                },
            )) = view
            else {
                panic!("the View struct is missing");
            };
            assert_eq!(*span as usize, size_of::<Uniforms>());
        }
    }

    #[test]
    fn viewports_are_clipped_to_the_target() {
        let viewport = Viewport {
            x: 10,
            y: 20,
            width: 100,
            height: 100,
        };
        let clipped = viewport.clip([50, 400]).expect("overlaps");
        assert_eq!((clipped.width, clipped.height), (40, 100));
        assert!(viewport.clip([10, 400]).is_none());
    }
}
