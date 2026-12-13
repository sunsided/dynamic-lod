//! Occlusion culling on the GPU.
//!
//! ```mermaid
//! flowchart LR
//!     A[candidates] --> B[those visible<br>in the last frame]
//!     B --> C[draw]
//!     C --> D[depth pyramid]
//!     D --> E[test all candidates]
//!     A --> E
//!     E --> F[draw those<br>not yet drawn]
//!     E -.next frame.-> B
//! ```
//!
//! The last frame only suggests what to draw first. All candidates are then tested against the
//! depth of the current frame, so nothing appears a frame late. And nothing is drawn twice: a
//! separate depth pre-pass would cost more time than the culling saves.

use super::{COMMON_WGSL, DEPTH_FORMAT, dynamic_buffer};
use crate::MAX_TRIANGLES;
use game_toolkit::compute::ReadbackRing;
use game_toolkit::prelude::wgpu;
use game_toolkit::prelude::wgpu::util::DeviceExt;

/// Tests clusters.
pub(super) const CULL_WGSL: &str = include_str!("../shaders/cull.wgsl");

/// Builds the depth pyramid.
pub(super) const PYRAMID_WGSL: &str = include_str!("../shaders/pyramid.wgsl");

/// Samples per pixel of the depth buffer. The only count besides 1 that WebGPU has.
// shortcut: no support for frames without multisampling, add a second pyramid shader for that.
pub(super) const SAMPLES: u32 = 4;

/// Clusters per workgroup in `shaders/cull.wgsl`.
const CULL_GROUP: u32 = 64;

/// Texels per workgroup and axis in `shaders/pyramid.wgsl`.
const PYRAMID_GROUP: u32 = 8;

/// Number of `u32` in `Output` in `shaders/cull.wgsl`.
const OUTPUT_LEN: usize = 6;

/// Triangle counts of the occlusion test.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Occlusion {
    /// Triangles in the clusters that were drawn.
    pub drawn: usize,
    /// Triangles in the clusters that were hidden behind others.
    pub hidden: usize,
}

/// The buffers that both the culling and the drawing use.
pub(super) struct Buffers {
    /// Per cluster, the last frame in which it was visible, as `u32`.
    pub seen: wgpu::Buffer,
    /// The clusters to draw: first the occluders, then the others that are visible.
    pub kept: wgpu::Buffer,
    /// The `Output` of the shader, which starts with the arguments of an indirect draw.
    pub output: wgpu::Buffer,
}

impl Buffers {
    /// Makes the buffers for a mesh with `cluster_count` clusters.
    pub fn new(device: &wgpu::Device, cluster_count: usize) -> Self {
        let size = size_of::<u32>() * cluster_count.max(1);
        let output_usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::INDIRECT
            | wgpu::BufferUsages::COPY_SRC;

        Self {
            seen: dynamic_buffer(device, "seen", size, wgpu::BufferUsages::STORAGE),
            kept: dynamic_buffer(device, "kept", size, wgpu::BufferUsages::STORAGE),
            output: dynamic_buffer(
                device,
                "output",
                size_of::<[u32; OUTPUT_LEN]>(),
                output_usage,
            ),
        }
    }
}

/// What the tests read.
pub(super) struct Inputs<'a> {
    /// The uniforms of the view.
    pub uniforms: &'a wgpu::Buffer,
    /// The `Cluster`s of the shader.
    pub clusters: &'a wgpu::Buffer,
    /// The candidates.
    pub candidates: &'a wgpu::Buffer,
}

/// The resources that depend on the size of the view or the render target.
struct Sized {
    /// Size of the render target and of the view in pixels.
    sizes: [[u32; 2]; 2],
    /// The depth buffer, as large as the render target.
    depth: wgpu::TextureView,
    /// Per level of the pyramid, its bindings and its number of workgroups.
    levels: Vec<(wgpu::BindGroup, [u32; 2])>,
    /// The bindings of [`Culler::visible`].
    visible: wgpu::BindGroup,
}

/// Finds the visible clusters of a view.
pub(super) struct Culler {
    /// The buffers with the results.
    pub buffers: Buffers,
    /// The number of the current frame. The first is 1, so that all clusters, which were last
    /// seen in frame 0, start as occluders.
    pub frame: u32,
    /// The newest triangle counts. They arrive some frames late.
    pub counts: Occlusion,
    /// Brings the counts to the CPU.
    readback: ReadbackRing<u32>,
    /// The initial contents of [`Buffers::output`].
    empty_output: wgpu::Buffer,
    /// Keeps the candidates that were visible in the last frame.
    occluders: wgpu::ComputePipeline,
    /// The bindings of [`Self::occluders`].
    occluders_group: wgpu::BindGroup,
    /// Keeps the candidates that the pyramid does not hide.
    visible: wgpu::ComputePipeline,
    /// Makes the finest level of the pyramid.
    from_depth: wgpu::ComputePipeline,
    /// Makes the other levels of the pyramid.
    from_finer: wgpu::ComputePipeline,
    /// The textures; made on first use.
    sized: Option<Sized>,
}

impl Culler {
    /// Compiles the shaders and makes the buffers for `cluster_count` clusters.
    pub fn new(device: &wgpu::Device, inputs: &Inputs<'_>, cluster_count: usize) -> Self {
        let cull = shader(device, &format!("{COMMON_WGSL}{CULL_WGSL}"));
        let pyramid = shader(device, &format!("{COMMON_WGSL}{PYRAMID_WGSL}"));
        let corners = u32::try_from(3 * MAX_TRIANGLES).expect("a few hundred");
        let empty: [u32; OUTPUT_LEN] = [corners, 0, 0, 0, 0, 0];

        let buffers = Buffers::new(device, cluster_count);
        let occluders = compute(device, &cull, "occluders");
        // This shader does not read the clusters themselves.
        let [uniforms, _, others @ ..] = cull_entries(inputs, &buffers);
        let occluders_entries = [&[uniforms][..], &others].concat();

        Self {
            occluders_group: bind_group(device, &occluders, &occluders_entries),
            occluders,
            visible: compute(device, &cull, "visible"),
            from_depth: compute(device, &pyramid, "from_depth"),
            from_finer: compute(device, &pyramid, "from_finer"),
            frame: 0,
            counts: Occlusion::default(),
            readback: ReadbackRing::new(device, "occlusion", OUTPUT_LEN, 4),
            empty_output: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("empty output"),
                contents: bytemuck::cast_slice(&empty),
                usage: wgpu::BufferUsages::COPY_SRC,
            }),
            buffers,
            sized: None,
        }
    }

    /// Makes the textures for a render target and a view of `sizes` pixels, unless they exist.
    /// Comes before all the methods that record.
    pub fn resize(&mut self, device: &wgpu::Device, inputs: &Inputs<'_>, sizes: [[u32; 2]; 2]) {
        if self.sized.as_ref().is_some_and(|s| s.sizes == sizes) {
            return;
        }

        let [target, view] = sizes;
        let depth = texture(device, target, 1, SAMPLES, DEPTH_FORMAT);
        let depth = depth.create_view(&wgpu::TextureViewDescriptor::default());
        // Half the resolution hides as much as the full one, and takes a quarter of a millisecond
        // less to build.
        let finest = view.map(|n| previous_power_of_two(n.div_ceil(2)));
        let level_count = finest[0].max(finest[1]).ilog2() + 1;
        let pyramid = texture(
            device,
            finest,
            level_count,
            1,
            wgpu::TextureFormat::R32Float,
        );
        let views: Vec<_> = (0..level_count).map(|i| level_view(&pyramid, i)).collect();

        let levels = (0..views.len())
            .map(|i| {
                let output = entry(1, &views[i]);
                let bind_group = if i == 0 {
                    let uniforms = wgpu::BindGroupEntry {
                        binding: 0,
                        resource: inputs.uniforms.as_entire_binding(),
                    };
                    let entries = [uniforms, output, entry(2, &depth)];
                    bind_group(device, &self.from_depth, &entries)
                } else {
                    let entries = [output, entry(3, &views[i - 1])];
                    bind_group(device, &self.from_finer, &entries)
                };
                let groups = finest.map(|n| (n >> i).max(1).div_ceil(PYRAMID_GROUP));
                (bind_group, groups)
            })
            .collect();

        let pyramid = pyramid.create_view(&wgpu::TextureViewDescriptor::default());
        let mut entries = cull_entries(inputs, &self.buffers).to_vec();
        entries.push(entry(6, &pyramid));
        let visible = bind_group(device, &self.visible, &entries);
        self.sized = Some(Sized {
            sizes,
            depth,
            levels,
            visible,
        });
    }

    /// Fetches the newest triangle counts.
    pub fn update_counts(&mut self, device: &wgpu::Device) {
        while let Some(output) = self.readback.try_take(device) {
            let [.., tested, drawn] = output[..] else {
                continue;
            };
            self.counts = Occlusion {
                drawn: drawn as usize,
                hidden: tested.saturating_sub(drawn) as usize,
            };
        }
    }

    /// The depth buffer to draw with.
    pub fn depth(&self) -> &wgpu::TextureView {
        &self.sized().depth
    }

    /// Puts those of the candidates into [`Buffers::kept`] that were visible in the last frame.
    pub fn record_occluders(&self, encoder: &mut wgpu::CommandEncoder, candidate_count: u32) {
        self.record_test(
            encoder,
            &self.occluders,
            &self.occluders_group,
            candidate_count,
        );
    }

    /// Puts those of the candidates into [`Buffers::kept`] that are visible and not drawn yet.
    /// Needs the pyramid, unless the uniforms turn the occlusion test off.
    pub fn record_visible(&mut self, encoder: &mut wgpu::CommandEncoder, candidate_count: u32) {
        self.record_test(
            encoder,
            &self.visible,
            &self.sized().visible,
            candidate_count,
        );
        self.readback
            .request(encoder, &self.buffers.output, 0..OUTPUT_LEN);
    }

    /// Records one of the two tests.
    fn record_test(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        pipeline: &wgpu::ComputePipeline,
        bind_group: &wgpu::BindGroup,
        candidate_count: u32,
    ) {
        self.clear_output(encoder);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        pass.dispatch_workgroups(candidate_count.div_ceil(CULL_GROUP), 1, 1);
    }

    /// The textures and what depends on them.
    fn sized(&self) -> &Sized {
        self.sized.as_ref().expect("resize comes first")
    }

    /// Empties the list of kept clusters. A copy, because the queue's writes all happen before
    /// the first command of a frame.
    fn clear_output(&self, encoder: &mut wgpu::CommandEncoder) {
        encoder.copy_buffer_to_buffer(&self.empty_output, 0, &self.buffers.output, 0, None);
    }

    /// Builds the pyramid from what is in the depth buffer, finest level first.
    pub fn record_pyramid(&self, encoder: &mut wgpu::CommandEncoder) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&self.from_depth);
        for (i, (bind_group, [x, y])) in self.sized().levels.iter().enumerate() {
            if i == 1 {
                pass.set_pipeline(&self.from_finer);
            }
            pass.set_bind_group(0, bind_group, &[]);
            pass.dispatch_workgroups(*x, *y, 1);
        }
    }
}

/// The bindings 0 to 5 of `shaders/cull.wgsl`.
fn cull_entries<'a>(inputs: &Inputs<'a>, buffers: &'a Buffers) -> [wgpu::BindGroupEntry<'a>; 6] {
    let mut binding = 0..;
    [
        inputs.uniforms,
        inputs.clusters,
        inputs.candidates,
        &buffers.seen,
        &buffers.kept,
        &buffers.output,
    ]
    .map(|buffer| wgpu::BindGroupEntry {
        binding: binding.next().expect("endless"),
        resource: buffer.as_entire_binding(),
    })
}

/// Binds a texture.
fn entry(binding: u32, view: &wgpu::TextureView) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::TextureView(view),
    }
}

/// A bind group for the only group of `pipeline`.
fn bind_group(
    device: &wgpu::Device,
    pipeline: &wgpu::ComputePipeline,
    entries: &[wgpu::BindGroupEntry<'_>],
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("occlusion"),
        layout: &pipeline.get_bind_group_layout(0),
        entries,
    })
}

/// Compiles WGSL.
fn shader(device: &wgpu::Device, source: &str) -> wgpu::ShaderModule {
    device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("occlusion"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    })
}

/// A pipeline for a compute shader, with the bindings that the shader uses.
fn compute(
    device: &wgpu::Device,
    module: &wgpu::ShaderModule,
    entry_point: &str,
) -> wgpu::ComputePipeline {
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry_point),
        layout: None,
        module,
        entry_point: Some(entry_point),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    })
}

/// A texture that shaders can read, and write either as an attachment (depth) or directly.
fn texture(
    device: &wgpu::Device,
    [width, height]: [u32; 2],
    mip_level_count: u32,
    sample_count: u32,
    format: wgpu::TextureFormat,
) -> wgpu::Texture {
    let written = if format == DEPTH_FORMAT {
        wgpu::TextureUsages::RENDER_ATTACHMENT
    } else {
        wgpu::TextureUsages::STORAGE_BINDING
    };

    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("occlusion"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count,
        sample_count,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: written | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    })
}

/// A view of one mip level.
fn level_view(texture: &wgpu::Texture, level: u32) -> wgpu::TextureView {
    texture.create_view(&wgpu::TextureViewDescriptor {
        base_mip_level: level,
        mip_level_count: Some(1),
        ..wgpu::TextureViewDescriptor::default()
    })
}

/// The largest power of two that is at most `n`, which must not be 0.
fn previous_power_of_two(n: u32) -> u32 {
    1 << n.ilog2()
}
