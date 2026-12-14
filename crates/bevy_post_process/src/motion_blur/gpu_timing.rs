//! TEMP-MB-TIMING: env-gated GPU timestamp instrumentation for motion blur. Delete this file.
//!
//! Active only when `MB_GPU_TIMING` is set (and the device has `TIMESTAMP_QUERY`). Uses end-of-pass
//! stamps only: a tiny 1x1 marker pass that samples the motion blur input writes a reference
//! stamp, then each measured pass writes its end stamp. Per-pass cost = end(i) - end(i - 1).
//! Query sets live in a ring; a slot is resolved >= 3 frames after it was written, in a later
//! frame's encoder, then mapped one frame after that.

use bevy_ecs::resource::Resource;
use bevy_render::{render_resource::TextureView, renderer::RenderContext};
use std::collections::VecDeque;
use std::sync::{
    atomic::{AtomicU8, Ordering},
    Arc, Mutex,
};

const RING: usize = 8;
const RESOLVE_AGE: u64 = 3;
// Timestamp period on Apple M-series under wgpu/Metal was verified to be 1 ns.
const NS_PER_TICK: f64 = 1.0;

enum State {
    Free,
    Encoding,
    Written(u64),
    Resolved(u64),
    Mapping(Arc<AtomicU8>),
}

struct Slot {
    qs: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    read: wgpu::Buffer,
    state: State,
}

struct Inner {
    device: wgpu::Device,
    marker: wgpu::RenderPipeline,
    _target: wgpu::Texture,
    target_view: wgpu::TextureView,
    slots: Vec<Slot>,
    frame: u64,
    samples: u64,
    window: usize,
    // series[i] for i in 0..names.len() are per-pass; last is total.
    series: Vec<VecDeque<f64>>,
}

/// Render-world resource; inserted only when `MB_GPU_TIMING` is set.
#[derive(Resource)]
pub struct MbTiming {
    names: &'static [&'static str],
    inner: Mutex<Option<Inner>>,
    disabled: std::sync::atomic::AtomicBool,
}

/// Stamps for one frame. Index 0 is the reference marker, pass `i` (0-based) uses `i + 1`.
pub struct FrameStamps {
    qs: wgpu::QuerySet,
    slot: usize,
}

pub fn enabled() -> bool {
    std::env::var("MB_GPU_TIMING").is_ok_and(|v| !v.is_empty() && v != "0")
}

pub fn install(render_app: &mut bevy_app::SubApp, names: &'static [&'static str]) {
    if enabled() {
        render_app.insert_resource(MbTiming {
            names,
            inner: Mutex::new(None),
            disabled: Default::default(),
        });
    }
}

/// Timestamp writes for pass `i` (0-based), or `None` when timing is inactive.
pub fn tw(stamps: &Option<FrameStamps>, i: u32) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
    stamps.as_ref().map(|s| wgpu::RenderPassTimestampWrites {
        query_set: &s.qs,
        beginning_of_pass_write_index: None,
        end_of_pass_write_index: Some(i + 1),
    })
}

const MARKER_WGSL: &str = r#"
@group(0) @binding(0) var src: texture_2d<f32>;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
}
@fragment fn fs() -> @location(0) vec4<f32> {
    return textureLoad(src, vec2<i32>(0, 0), 0);
}
"#;

impl MbTiming {
    fn create(&self, device: &wgpu::Device) -> Option<Inner> {
        if !device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            tracing::warn!("MBTIMING: TIMESTAMP_QUERY not enabled on device; timing disabled");
            return None;
        }
        let n = self.names.len() as u32 + 1;
        let m = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("mb_timing_marker"),
            source: wgpu::ShaderSource::Wgsl(MARKER_WGSL.into()),
        });
        let marker = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("mb_timing_marker"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &m,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &m,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::TextureFormat::Rgba8Unorm.into())],
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("mb_timing_marker_target"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let target_view = target.create_view(&Default::default());
        let slots = (0..RING)
            .map(|_| Slot {
                qs: device.create_query_set(&wgpu::QuerySetDescriptor {
                    label: Some("mb_timing"),
                    ty: wgpu::QueryType::Timestamp,
                    count: n,
                }),
                resolve: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("mb_timing_resolve"),
                    size: n as u64 * 8,
                    usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                }),
                read: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("mb_timing_read"),
                    size: n as u64 * 8,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
                state: State::Free,
            })
            .collect();
        let window = std::env::var("MB_TIMING_WINDOW")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(600);
        tracing::info!("MBTIMING: enabled, passes {:?}, window {window}", self.names);
        Some(Inner {
            device: device.clone(),
            marker,
            _target: target,
            target_view,
            slots,
            frame: 0,
            samples: 0,
            window,
            series: vec![VecDeque::new(); self.names.len() + 1],
        })
    }

    /// Call right before the first measured pass. `input` is the motion blur's color input.
    pub fn begin_frame(&self, ctx: &mut RenderContext, input: &TextureView) -> Option<FrameStamps> {
        if self.disabled.load(Ordering::Relaxed) {
            return None;
        }
        let mut guard = self.inner.lock().unwrap();
        if guard.is_none() {
            let device = ctx.render_device().wgpu_device().clone();
            *guard = self.create(&device);
            if guard.is_none() {
                self.disabled.store(true, Ordering::Relaxed);
                return None;
            }
        }
        let inner = guard.as_mut().unwrap();
        inner.frame += 1;
        let f = inner.frame;
        let _ = inner.device.poll(wgpu::PollType::Poll);
        let n = self.names.len() as u32 + 1;
        let mut readings = Vec::new();
        for slot in inner.slots.iter_mut() {
            match &slot.state {
                State::Encoding => slot.state = State::Free,
                State::Written(fw) if f >= fw + RESOLVE_AGE => {
                    let enc = ctx.command_encoder();
                    enc.resolve_query_set(&slot.qs, 0..n, &slot.resolve, 0);
                    enc.copy_buffer_to_buffer(&slot.resolve, 0, &slot.read, 0, n as u64 * 8);
                    slot.state = State::Resolved(f);
                }
                State::Resolved(fr) if f > *fr => {
                    let flag = Arc::new(AtomicU8::new(0));
                    let flag2 = flag.clone();
                    slot.read.slice(..).map_async(wgpu::MapMode::Read, move |r| {
                        flag2.store(if r.is_ok() { 1 } else { 2 }, Ordering::Release);
                    });
                    slot.state = State::Mapping(flag);
                }
                State::Mapping(flag) => match flag.load(Ordering::Acquire) {
                    1 => {
                        let t: Vec<u64> = slot
                            .read
                            .slice(..)
                            .get_mapped_range()
                            .unwrap()
                            .chunks(8)
                            .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
                            .collect();
                        slot.read.unmap();
                        readings.push(t);
                        slot.state = State::Free;
                    }
                    2 => slot.state = State::Free,
                    _ => {}
                },
                _ => {}
            }
        }
        for t in readings {
            self.record(inner, &t);
        }

        let slot_idx = inner
            .slots
            .iter()
            .position(|s| matches!(s.state, State::Free))?;
        let qs = inner.slots[slot_idx].qs.clone();
        let bind_group = inner.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mb_timing_marker"),
            layout: &inner.marker.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(input),
            }],
        });
        {
            let enc = ctx.command_encoder();
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("mb_timing_marker"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &inner.target_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: Some(wgpu::RenderPassTimestampWrites {
                    query_set: &qs,
                    beginning_of_pass_write_index: None,
                    end_of_pass_write_index: Some(0),
                }),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            rp.set_pipeline(&inner.marker);
            rp.set_bind_group(0, &bind_group, &[]);
            rp.draw(0..3, 0..1);
        }
        inner.slots[slot_idx].state = State::Encoding;
        Some(FrameStamps { qs, slot: slot_idx })
    }

    /// Call after the last measured pass was encoded.
    pub fn finish(&self, stamps: Option<FrameStamps>) {
        let Some(stamps) = stamps else { return };
        let mut guard = self.inner.lock().unwrap();
        if let Some(inner) = guard.as_mut() {
            let f = inner.frame;
            inner.slots[stamps.slot].state = State::Written(f);
        }
    }

    fn record(&self, inner: &mut Inner, t: &[u64]) {
        let k = self.names.len();
        let push = |s: &mut VecDeque<f64>, a: u64, b: u64, w: usize| {
            let d = b as i64 - a as i64;
            // Drop negative/zero and absurd (> 1 s, e.g. unwritten query) deltas.
            if d > 0 && d < 1_000_000_000 {
                s.push_back(d as f64 * NS_PER_TICK / 1e6);
                if s.len() > w {
                    s.pop_front();
                }
            }
        };
        for i in 0..k {
            push(&mut inner.series[i], t[i], t[i + 1], inner.window);
        }
        push(&mut inner.series[k], t[0], t[k], inner.window);
        inner.samples += 1;
        if inner.samples % 100 == 0 {
            self.print(inner, "progress");
        }
    }

    fn print(&self, inner: &Inner, tag: &str) {
        let k = self.names.len();
        for i in 0..=k {
            let name = if i == k { "total" } else { self.names[i] };
            let mut v: Vec<f64> = inner.series[i].iter().copied().collect();
            if v.is_empty() {
                println!("MBTIMING[{tag}] pass={name} n=0 samples_total={}", inner.samples);
                continue;
            }
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            println!(
                "MBTIMING[{tag}] pass={name} min={:.4} p10={:.4} med={:.4} p90={:.4} n={} samples_total={}",
                v[0],
                v[v.len() / 10],
                v[v.len() / 2],
                v[v.len() * 9 / 10],
                v.len(),
                inner.samples
            );
        }
    }
}

impl Drop for MbTiming {
    fn drop(&mut self) {
        if let Ok(guard) = self.inner.lock()
            && let Some(inner) = guard.as_ref()
        {
            self.print(inner, "final");
        }
    }
}
