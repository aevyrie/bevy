use bevy_asset::{load_embedded_asset, AssetServer, Handle};
use bevy_core_pipeline::{prepass::PreviousViewData, FullscreenShader};
use bevy_ecs::{
    component::Component,
    entity::Entity,
    resource::Resource,
    system::{Commands, Query, Res, ResMut},
};
use bevy_render::{
    render_resource::{
        binding_types::{
            sampler, texture_2d, texture_2d_array, texture_2d_multisampled, texture_depth_2d,
            texture_storage_2d, uniform_buffer,
        },
        BindGroupLayoutDescriptor, BindGroupLayoutEntries, CachedComputePipelineId,
        CachedRenderPipelineId, ColorTargetState, ColorWrites, CompareFunction,
        ComputePipelineDescriptor, DepthBiasState, DepthStencilState, DownlevelFlags, FilterMode,
        FragmentState, PipelineCache, RenderPipelineDescriptor, Sampler, SamplerBindingType,
        SamplerDescriptor, ShaderStages, SpecializedComputePipeline, SpecializedComputePipelines,
        SpecializedRenderPipeline, SpecializedRenderPipelines, StencilState, StorageTextureAccess,
        TextureFormat, TextureSampleType, TextureUsages, VertexState,
    },
    renderer::{RenderAdapter, RenderDevice},
    view::{ExtractedView, Msaa, ViewUniform},
};
use bevy_shader::{Shader, ShaderDefVal};
use bevy_utils::default;

use super::MotionBlurUniform;

/// The format of the full resolution texture holding each pixel's velocity and linear depth.
pub(crate) const PREPARED_FORMAT: TextureFormat = TextureFormat::Rgba16Float;
/// The format of the tile-resolution velocity textures.
pub(crate) const TILE_VELOCITY_FORMAT: TextureFormat = TextureFormat::Rgba16Float;
/// The depth format used to keep the largest velocity while scattering tiles.
pub(crate) const TILE_DEPTH_FORMAT: TextureFormat = TextureFormat::Depth32Float;
/// The format of the half resolution blur: color, and linear depth in alpha for the upsample.
pub(crate) const HALF_RESOLUTION_BLUR_FORMAT: TextureFormat = TextureFormat::Rgba16Float;

/// Bind group layouts and shaders shared by all motion blur pipelines. See the top of
/// `motion_blur.wesl` for a description of each pass.
#[derive(Resource)]
pub struct MotionBlurPipeline {
    /// Whether the prepare pass runs as a compute shader that also finds each tile's largest
    /// velocity. Without compute shaders (WebGL2), the prepare and tile max passes are separate
    /// fragment shaders instead.
    pub(crate) compute_prepare: bool,
    /// Indexed by `[multisampled][camera_blur]`.
    pub(crate) prepare_layouts: [[BindGroupLayoutDescriptor; 2]; 2],
    /// Only used without [`Self::compute_prepare`].
    pub(crate) tile_max_layout: BindGroupLayoutDescriptor,
    pub(crate) scatter_layout: BindGroupLayoutDescriptor,
    pub(crate) gather_layout: BindGroupLayoutDescriptor,
    pub(crate) upsample_layout: BindGroupLayoutDescriptor,
    pub(crate) fullscreen_shader: FullscreenShader,
    pub(crate) shader: Handle<Shader>,
    /// Nearest-neighbor sampler for reading depth, which WebGL2 cannot `textureLoad`.
    pub(crate) depth_sampler: Sampler,
    /// Bilinear sampler for upsampling the half resolution blur.
    pub(crate) linear_sampler: Sampler,
}

impl MotionBlurPipeline {
    pub(crate) fn new(
        fullscreen_shader: FullscreenShader,
        shader: Handle<Shader>,
        compute_prepare: bool,
        depth_sampler: Sampler,
        linear_sampler: Sampler,
    ) -> Self {
        let float = TextureSampleType::Float { filterable: false };

        let prepare_layout = |multisampled: bool, camera_blur: bool| {
            // Single-sampled depth is read through a sampler: WebGL2 cannot `textureLoad` depth
            // textures, but can sample them.
            let (motion_vectors, depth) = if multisampled {
                (
                    texture_2d_multisampled(float),
                    texture_2d_multisampled(float),
                )
            } else {
                (texture_2d(float), texture_depth_2d())
            };
            let label = match (multisampled, camera_blur) {
                (false, false) => "motion_blur_prepare_layout",
                (true, false) => "motion_blur_prepare_layout_msaa",
                (false, true) => "motion_blur_prepare_layout_camera",
                (true, true) => "motion_blur_prepare_layout_msaa_camera",
            };
            let entries = (
                (0, motion_vectors),
                (1, uniform_buffer::<MotionBlurUniform>(true)),
                (4, depth),
                (6, uniform_buffer::<ViewUniform>(true)),
                (13, sampler(SamplerBindingType::NonFiltering)),
            );
            let previous_view = (8, uniform_buffer::<PreviousViewData>(true));
            // The compute shader writes its outputs to storage textures, while the fragment shader
            // writes to a render target.
            let outputs = (
                (
                    10,
                    texture_storage_2d(PREPARED_FORMAT, StorageTextureAccess::WriteOnly),
                ),
                (
                    11,
                    texture_storage_2d(TILE_VELOCITY_FORMAT, StorageTextureAccess::WriteOnly),
                ),
            );
            let entries = match (compute_prepare, camera_blur) {
                (true, true) => BindGroupLayoutEntries::with_indices(
                    ShaderStages::COMPUTE,
                    (
                        entries.0,
                        entries.1,
                        entries.2,
                        entries.3,
                        entries.4,
                        previous_view,
                        outputs.0,
                        outputs.1,
                    ),
                )
                .to_vec(),
                (true, false) => BindGroupLayoutEntries::with_indices(
                    ShaderStages::COMPUTE,
                    (
                        entries.0, entries.1, entries.2, entries.3, entries.4, outputs.0, outputs.1,
                    ),
                )
                .to_vec(),
                (false, true) => BindGroupLayoutEntries::with_indices(
                    ShaderStages::FRAGMENT,
                    (
                        entries.0,
                        entries.1,
                        entries.2,
                        entries.3,
                        entries.4,
                        previous_view,
                    ),
                )
                .to_vec(),
                (false, false) => {
                    BindGroupLayoutEntries::with_indices(ShaderStages::FRAGMENT, entries).to_vec()
                }
            };
            BindGroupLayoutDescriptor::new(label, &entries)
        };

        Self {
            compute_prepare,
            depth_sampler,
            linear_sampler,
            prepare_layouts: [
                [prepare_layout(false, false), prepare_layout(false, true)],
                [prepare_layout(true, false), prepare_layout(true, true)],
            ],
            tile_max_layout: BindGroupLayoutDescriptor::new(
                "motion_blur_tile_max_layout",
                &BindGroupLayoutEntries::with_indices(
                    ShaderStages::FRAGMENT,
                    ((7, texture_2d(float)),),
                ),
            ),
            scatter_layout: BindGroupLayoutDescriptor::new(
                "motion_blur_scatter_layout",
                &BindGroupLayoutEntries::with_indices(
                    ShaderStages::VERTEX,
                    ((2, texture_2d(float)),),
                ),
            ),
            gather_layout: BindGroupLayoutDescriptor::new(
                "motion_blur_gather_layout",
                &BindGroupLayoutEntries::with_indices(
                    ShaderStages::FRAGMENT,
                    (
                        (1, uniform_buffer::<MotionBlurUniform>(true)),
                        (2, texture_2d(float)),
                        (3, texture_2d(float)),
                        (5, texture_2d(float)),
                        (6, uniform_buffer::<ViewUniform>(true)),
                        (7, texture_2d(float)),
                        (9, texture_2d_array(float)),
                    ),
                ),
            ),
            upsample_layout: BindGroupLayoutDescriptor::new(
                "motion_blur_upsample_layout",
                &BindGroupLayoutEntries::with_indices(
                    ShaderStages::FRAGMENT,
                    (
                        (1, uniform_buffer::<MotionBlurUniform>(true)),
                        (3, texture_2d(float)),
                        (5, texture_2d(float)),
                        (7, texture_2d(float)),
                        (
                            12,
                            texture_2d(TextureSampleType::Float { filterable: true }),
                        ),
                        (14, sampler(SamplerBindingType::Filtering)),
                    ),
                ),
            ),
            fullscreen_shader,
            shader,
        }
    }

    pub(crate) fn prepare_layout(
        &self,
        multisampled: bool,
        camera_blur: bool,
    ) -> &BindGroupLayoutDescriptor {
        &self.prepare_layouts[multisampled as usize][camera_blur as usize]
    }

    /// The usage, besides being sampled, of the textures written by the prepare pass.
    pub(crate) fn prepare_output_usage(&self) -> TextureUsages {
        if self.compute_prepare {
            TextureUsages::STORAGE_BINDING
        } else {
            TextureUsages::RENDER_ATTACHMENT
        }
    }
}

pub fn init_motion_blur_pipeline(
    mut commands: Commands,
    fullscreen_shader: Res<FullscreenShader>,
    asset_server: Res<AssetServer>,
    render_adapter: Res<RenderAdapter>,
    render_device: Res<RenderDevice>,
) {
    let shader = load_embedded_asset!(asset_server.as_ref(), "motion_blur.wesl");
    let compute_prepare = render_adapter
        .get_downlevel_capabilities()
        .flags
        .contains(DownlevelFlags::COMPUTE_SHADERS)
        && [PREPARED_FORMAT, TILE_VELOCITY_FORMAT]
            .iter()
            .all(|format| {
                render_adapter
                    .get_texture_format_features(*format)
                    .allowed_usages
                    .contains(TextureUsages::STORAGE_BINDING)
            });
    commands.insert_resource(MotionBlurPipeline::new(
        fullscreen_shader.clone(),
        shader,
        compute_prepare,
        render_device.create_sampler(&SamplerDescriptor {
            label: Some("motion_blur_depth_sampler"),
            ..default()
        }),
        render_device.create_sampler(&SamplerDescriptor {
            label: Some("motion_blur_linear_sampler"),
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            ..default()
        }),
    ));
}

/// The render passes that make up motion blur.
#[derive(PartialEq, Eq, Hash, Clone, Copy, Debug)]
pub enum MotionBlurPass {
    /// Packs each pixel's velocity and depth, without compute shaders.
    Prepare,
    /// Finds the largest velocity of each tile, without compute shaders.
    TileMax,
    /// Dilates tile velocities along their direction of motion.
    Scatter,
    /// Blurs the image.
    Gather,
    /// Blurs one pixel of every 2x2 block of the image, into a half resolution target.
    HalfResolutionGather,
    /// Fills in the full resolution image from the half resolution blur.
    Upsample,
    /// Smooths the sampling noise of the full resolution blur along the direction of motion.
    Smooth,
}

#[derive(PartialEq, Eq, Hash, Clone, Copy)]
pub struct MotionBlurPipelineKey {
    pass: MotionBlurPass,
    target_format: TextureFormat,
    prepare: MotionBlurPrepareKey,
}

/// Only the prepare pass reads the multisampled prepass textures and reprojects camera motion, so
/// only it is specialized for these.
#[derive(PartialEq, Eq, Hash, Clone, Copy, Default)]
pub struct MotionBlurPrepareKey {
    multisampled: bool,
    /// Whether camera motion is blurred by a different amount than object motion.
    camera_blur: bool,
}

impl MotionBlurPrepareKey {
    fn shader_defs(&self) -> Vec<ShaderDefVal> {
        let mut shader_defs = vec![];
        if self.multisampled {
            shader_defs.push("MULTISAMPLED".into());
        }
        if self.camera_blur {
            shader_defs.push("CAMERA_BLUR".into());
        }
        shader_defs
    }
}

impl SpecializedComputePipeline for MotionBlurPipeline {
    type Key = MotionBlurPrepareKey;

    fn specialize(&self, key: Self::Key) -> ComputePipelineDescriptor {
        let mut shader_defs = key.shader_defs();
        shader_defs.push("COMPUTE_PREPARE".into());
        ComputePipelineDescriptor {
            label: Some("motion_blur_prepare_pipeline".into()),
            layout: vec![self
                .prepare_layout(key.multisampled, key.camera_blur)
                .clone()],
            shader: self.shader.clone(),
            shader_defs,
            entry_point: Some("prepare".into()),
            // Every element of workgroup memory is written before it is read.
            zero_initialize_workgroup_memory: false,
            ..default()
        }
    }
}

impl SpecializedRenderPipeline for MotionBlurPipeline {
    type Key = MotionBlurPipelineKey;

    fn specialize(&self, key: Self::Key) -> RenderPipelineDescriptor {
        #[cfg_attr(
            not(all(feature = "webgl", target_family = "wasm", not(feature = "webgpu"))),
            expect(unused_mut, reason = "only WebGL2 adds a shader def")
        )]
        let mut shader_defs: Vec<ShaderDefVal> = match key.pass {
            MotionBlurPass::Prepare => key.prepare.shader_defs(),
            MotionBlurPass::HalfResolutionGather => vec!["HALF_RESOLUTION".into()],
            MotionBlurPass::Smooth => vec!["SMOOTH".into()],
            _ => vec![],
        };
        // The upsample reads four depths with a texture gather, which WebGL2 does not have.
        #[cfg(all(feature = "webgl", target_family = "wasm", not(feature = "webgpu")))]
        shader_defs.push("WEBGL2".into());

        let fragment = |entry_point: &'static str, format: TextureFormat| FragmentState {
            shader: self.shader.clone(),
            shader_defs: shader_defs.clone(),
            entry_point: Some(entry_point.into()),
            targets: vec![Some(ColorTargetState {
                format,
                blend: None,
                write_mask: ColorWrites::ALL,
            })],
            ..default()
        };
        let fullscreen =
            |label: &'static str,
             layout: &BindGroupLayoutDescriptor,
             entry_point: &'static str,
             format: TextureFormat| RenderPipelineDescriptor {
                label: Some(label.into()),
                layout: vec![layout.clone()],
                vertex: self.fullscreen_shader.to_vertex_state(),
                fragment: Some(fragment(entry_point, format)),
                ..default()
            };

        match key.pass {
            MotionBlurPass::Prepare => fullscreen(
                "motion_blur_prepare_pipeline",
                self.prepare_layout(key.prepare.multisampled, key.prepare.camera_blur),
                "prepare_fragment",
                PREPARED_FORMAT,
            ),
            MotionBlurPass::TileMax => fullscreen(
                "motion_blur_tile_max_pipeline",
                &self.tile_max_layout,
                "tile_max",
                TILE_VELOCITY_FORMAT,
            ),
            MotionBlurPass::Scatter => RenderPipelineDescriptor {
                label: Some("motion_blur_scatter_pipeline".into()),
                layout: vec![self.scatter_layout.clone()],
                vertex: VertexState {
                    shader: self.shader.clone(),
                    shader_defs: shader_defs.clone(),
                    entry_point: Some("scatter_vertex".into()),
                    buffers: vec![],
                    constants: vec![],
                },
                fragment: Some(fragment("scatter_fragment", TILE_VELOCITY_FORMAT)),
                depth_stencil: Some(DepthStencilState {
                    format: TILE_DEPTH_FORMAT,
                    depth_write_enabled: Some(true),
                    // Depth encodes the velocity magnitude: keep the largest.
                    depth_compare: Some(CompareFunction::Greater),
                    stencil: StencilState::default(),
                    bias: DepthBiasState::default(),
                }),
                ..default()
            },
            MotionBlurPass::Gather => fullscreen(
                "motion_blur_gather_pipeline",
                &self.gather_layout,
                "gather",
                key.target_format,
            ),
            // The half resolution blur keeps each blurred pixel's linear depth in its alpha for
            // the upsample, so it needs a float format whatever the view's.
            MotionBlurPass::HalfResolutionGather => fullscreen(
                "motion_blur_gather_pipeline",
                &self.gather_layout,
                "gather",
                HALF_RESOLUTION_BLUR_FORMAT,
            ),
            MotionBlurPass::Upsample | MotionBlurPass::Smooth => fullscreen(
                "motion_blur_upsample_pipeline",
                &self.upsample_layout,
                "upsample",
                key.target_format,
            ),
        }
    }
}

/// How a view's prepare pass runs.
pub enum MotionBlurPreparePipelines {
    /// One compute pass that also finds each tile's largest velocity.
    Compute(CachedComputePipelineId),
    /// Two fragment passes, without compute shaders.
    Fragment {
        prepare: CachedRenderPipelineId,
        tile_max: CachedRenderPipelineId,
    },
}

/// The specialized pipelines of each motion blur pass for a view.
#[derive(Component)]
pub struct MotionBlurPipelineIds {
    pub prepare: MotionBlurPreparePipelines,
    pub scatter: CachedRenderPipelineId,
    pub gather: CachedRenderPipelineId,
    /// Fills in the full resolution image from the gather pass: an upsample with
    /// [`MotionBlur::half_resolution`](super::MotionBlur::half_resolution), otherwise a smoothing
    /// pass.
    pub upsample: CachedRenderPipelineId,
}

pub(crate) fn prepare_motion_blur_pipelines(
    mut commands: Commands,
    pipeline_cache: Res<PipelineCache>,
    mut pipelines: ResMut<SpecializedRenderPipelines<MotionBlurPipeline>>,
    mut compute_pipelines: ResMut<SpecializedComputePipelines<MotionBlurPipeline>>,
    pipeline: Res<MotionBlurPipeline>,
    cameras: Query<(Entity, &ExtractedView, &Msaa, &MotionBlurUniform)>,
) {
    for (entity, view, msaa, settings) in &cameras {
        let prepare_key = MotionBlurPrepareKey {
            multisampled: msaa.samples() > 1,
            camera_blur: settings.scales_camera(),
        };
        let half_resolution = settings.half_resolution != 0;
        let mut specialize = |pass| {
            pipelines.specialize(
                &pipeline_cache,
                &pipeline,
                MotionBlurPipelineKey {
                    pass,
                    target_format: view.target_format,
                    // Keep the key the same for the other passes, to avoid compiling duplicates.
                    prepare: if pass == MotionBlurPass::Prepare {
                        prepare_key
                    } else {
                        MotionBlurPrepareKey::default()
                    },
                },
            )
        };

        let prepare = if pipeline.compute_prepare {
            MotionBlurPreparePipelines::Compute(compute_pipelines.specialize(
                &pipeline_cache,
                &pipeline,
                prepare_key,
            ))
        } else {
            MotionBlurPreparePipelines::Fragment {
                prepare: specialize(MotionBlurPass::Prepare),
                tile_max: specialize(MotionBlurPass::TileMax),
            }
        };
        commands.entity(entity).insert(MotionBlurPipelineIds {
            prepare,
            scatter: specialize(MotionBlurPass::Scatter),
            gather: specialize(if half_resolution {
                MotionBlurPass::HalfResolutionGather
            } else {
                MotionBlurPass::Gather
            }),
            upsample: specialize(if half_resolution {
                MotionBlurPass::Upsample
            } else {
                MotionBlurPass::Smooth
            }),
        });
    }
}
