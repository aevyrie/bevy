// Reconstruction-filter motion blur.
//
// This is a gather-based post process that is able to blur moving objects *outside* of their
// silhouette, over whatever is behind them, as well as reveal the background *inside* the
// silhouette of a fast moving object. It is built from three passes:
//
// 1. `prepare` (compute): packs each pixel's blur velocity and linear depth into one texture, so
//    that later passes need a single load to know how a pixel moves and how far away it is. With
//    MSAA, it takes both from the sample closest to the camera, so that the anti-aliased edges of
//    an object move with that object rather than with whatever is behind it. Each workgroup covers
//    one `TILE_SIZE`² tile and also reduces it to one dominant (largest magnitude) velocity, along
//    with the smallest speed in the tile. Without compute shaders, `prepare_fragment` and
//    `tile_max` do the same in two fragment passes.
// 2. `scatter_vertex`/`scatter_fragment`: dilates the tile velocities by rasterizing, for every
//    tile, a quad swept along its velocity into a tile-resolution target. Depth testing keeps the
//    largest velocity that reaches each tile. Unlike the classic fixed 3x3 "NeighborMax" pass,
//    this lets blur travel further than a single tile, and only dilates in the direction an object
//    actually moves. This is the "velocity scatter" approach used by Unreal Engine 5.
// 3. `gather`: the per-pixel reconstruction filter from Guertin, McGuire and Nowrouzezahrai,
//    "A Fast and Stable Feature-Aware Motion Blur Filter" (HPG 2014), which builds on McGuire et
//    al., "A Reconstruction Filter for Plausible Motion Blur" (I3D 2012). Samples are split
//    between the dominant neighborhood velocity and the pixel's own velocity, and each sample is
//    weighted by depth order, velocity magnitude, *and* velocity direction. Regions where
//    everything moves the same way take a cheaper path that only blurs color.
//
// With `half_resolution`, `gather` blurs a quarter of the pixels, and `upsample` fills in the
// others.
//
// All velocities in this file are "blur radius" vectors in pixels: half of the distance an object
// travels while the shutter is open, because the blur is centered on the object's position.

import bevy_render::view::View;

// Must match `TILE_SIZE` in `mod.rs`.
const TILE_SIZE: i32 = 16;
// Depth stored for pixels with nothing rendered (e.g. the sky), which are infinitely far away.
// This is close to the largest finite `f16`.
const FAR_DEPTH: f32 = 65000.0;

// Parameters from Guertin et al. 2014, section 5. `{N, r, τ, η, γ, φ}`.
// γ: velocity magnitude (pixels) above which a pixel's own velocity fully determines the center
// sampling direction.
const CENTER_DIRECTION_THRESHOLD: f32 = 1.5;
// τ: slope of the probability of jittering the tile lookup into a neighboring tile.
const TILE_JITTER_SLOPE: f32 = 1.0;
// Width of the soft depth comparison, relative to depth. Guertin et al. use 1 (100%), which lets a
// fast background a few percent behind a static object (like the ground under a car) smear onto
// it. A few percent still avoids hard edges between nearly coplanar surfaces.
const SOFT_DEPTH_EXTENT: f32 = 0.05;
// A tile takes the color-only fast path when the slowest pixel in it moves at least this fraction
// of the dominant neighborhood speed, in nearly the same direction.
const FAST_PATH_SPEED_RATIO: f32 = 0.9;
const FAST_PATH_MIN_COS: f32 = 0.98;
/// The radius, in full resolution pixels, of the filter that fills in the pixels skipped by the
/// half resolution gather.
/// The longest stretch, in pixels, that the half resolution upsample smooths along the motion.
const MAX_FAST_PATH_SMOOTHING: f32 = 16.0;
const UPSAMPLE_RADIUS: f32 = 2.5;
/// Taps on each side of the center in the smoothing pass.
// Most taps on each side of the smoothing filter. It places one tap every few pixels: a small
// bright object that only some of the gather samples hit needs many neighbors to average out.
const SMOOTH_TAPS: i32 = 8;

struct MotionBlur {
    shutter_angle: f32,
    samples: u32,
    camera_rotation_blur: f32,
    camera_translation_blur: f32,
    half_resolution: u32,
    // The largest blur radius, as a fraction of the screen width.
    max_blur: f32,
    _padding_0: f32,
    _padding_1: f32,
}

// Must match `PreviousViewData` in `bevy_core_pipeline`.
struct PreviousViewUniforms {
    view_from_world: mat4x4<f32>,
    clip_from_world: mat4x4<f32>,
    unjittered_clip_from_world: mat4x4<f32>,
    clip_from_view: mat4x4<f32>,
    world_from_clip: mat4x4<f32>,
    view_from_clip: mat4x4<f32>,
}

// Bindings are unique across all passes so that each pipeline can use its own layout while
// sharing this module.
@if(MULTISAMPLED)
@group(0) @binding(0) var motion_vectors: texture_multisampled_2d<f32>;
@if(!MULTISAMPLED)
@group(0) @binding(0) var motion_vectors: texture_2d<f32>;
@group(0) @binding(1) var<uniform> settings: MotionBlur;
@group(0) @binding(2) var tile_max_velocity: texture_2d<f32>;
@group(0) @binding(3) var screen_texture: texture_2d<f32>;
@if(MULTISAMPLED)
@group(0) @binding(4) var depth: texture_multisampled_2d<f32>;
@if(!MULTISAMPLED)
// Read through a sampler rather than with `textureLoad`, which WebGL2 does not support for depth
// textures.
@group(0) @binding(4) var depth: texture_depth_2d;
@group(0) @binding(5) var neighbor_max_velocity: texture_2d<f32>;
@group(0) @binding(6) var<uniform> view: View;
// xy: blur velocity in pixels, z: linear depth.
@group(0) @binding(7) var prepared: texture_2d<f32>;
@group(0) @binding(9) var blue_noise: texture_2d_array<f32>;
@if(COMPUTE_PREPARE)
@group(0) @binding(10) var prepared_output: texture_storage_2d<rgba16float, write>;
@if(COMPUTE_PREPARE)
@group(0) @binding(11) var tile_max_output: texture_storage_2d<rgba16float, write>;
@group(0) @binding(12) var half_resolution_blur: texture_2d<f32>;
@group(0) @binding(14) var linear_sampler: sampler;
@group(0) @binding(13) var depth_sampler: sampler;
@if(CAMERA_BLUR)
@group(0) @binding(8) var<uniform> previous_view: PreviousViewUniforms;

// -------------------------------------------------------------------------------------------------
// Pass 1: Prepare, per pixel
// -------------------------------------------------------------------------------------------------

fn to_linear_depth(ndc_depth: f32) -> f32 {
    // Only the z and w rows of the inverse projection matter for a point on the view axis.
    let z = view.view_from_clip[2].z * ndc_depth + view.view_from_clip[3].z;
    let w = view.view_from_clip[2].w * ndc_depth + view.view_from_clip[3].w;
    return min(-z / max(w, 1e-30), FAR_DEPTH);
}

/// Packs a pixel's velocity in pixels (xy) and linear depth (z).
fn prepare_pixel(coords: vec2<i32>, screen_size: vec2<f32>) -> vec4<f32> {

    // Use the sample closest to the camera (reverse-Z: the largest depth). Motion vectors are not
    // resolved, and an edge pixel's color is dominated by the object in front, so taking another
    // sample would drag that object's edge along with the background.
    var sample_index = 0;
    var ndc_depth = 0.0;
    @if(MULTISAMPLED) {
        let sample_count = i32(textureNumSamples(depth));
        ndc_depth = -1.0;
        for (var i = 0; i < sample_count; i++) {
            let d = textureLoad(depth, coords, i).x;
            if d > ndc_depth {
                ndc_depth = d;
                sample_index = i;
            }
        }
    }
    @if(!MULTISAMPLED) {
        let depth_size = vec2<f32>(textureDimensions(depth));
        ndc_depth = textureSampleLevel(depth, depth_sampler, (vec2<f32>(coords) + 0.5) / depth_size, 0);
    }
    var motion_vector = textureLoad(motion_vectors, coords, sample_index).rg;

    // Split the motion into the part caused by the camera moving, and the part caused by the
    // object moving, so that camera motion can be blurred less (or not at all). The camera's part
    // is how far the point under this pixel would have moved on screen if it were static: reproject
    // it with the previous frame's camera, like the motion vector prepass does for the background.
    // This is only compiled in when camera blur is scaled, so the default costs nothing.
    @if(CAMERA_BLUR) {
        let uv = (vec2<f32>(coords) + 0.5) / screen_size;
        let ndc = vec2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
        // Homogeneous, so that points at infinity (the sky) also reproject correctly.
        let world_position = view.world_from_clip * vec4(ndc, ndc_depth, 1.0);
        let current = view.unjittered_clip_from_world * world_position;
        let previous = previous_view.unjittered_clip_from_world * world_position;
        var camera_motion =
            (current.xy / current.w - previous.xy / previous.w) * vec2(0.5, -0.5);
        // The part of that caused by the camera turning: reproject the point as if the camera had
        // only turned, by moving the point along with the camera's change of position.
        let previous_rotation = transpose(mat3x3(
            previous_view.view_from_world[0].xyz,
            previous_view.view_from_world[1].xyz,
            previous_view.view_from_world[2].xyz,
        ));
        let previous_camera = -(previous_rotation * previous_view.view_from_world[3].xyz);
        let turned = previous_view.unjittered_clip_from_world * vec4(
            world_position.xyz + (previous_camera - view.world_position) * world_position.w,
            world_position.w,
        );
        var rotation_motion =
            (current.xy / current.w - turned.xy / turned.w) * vec2(0.5, -0.5);
        if ndc_depth <= 0.0 {
            // The background (at infinite distance in reversed Z) never moves on its own, and its
            // motion vectors are computed by a separate pass that does not exactly match the
            // reprojection above, so all of its motion is the camera's, and from turning alone.
            camera_motion = motion_vector;
            rotation_motion = motion_vector;
        }
        // Only ever reduce blur, and keep it along the pixel's motion on screen. Subtracting the
        // camera's part would be wrong for an object that the camera follows: it barely moves on
        // screen, so it should stay sharp, but subtracting would leave it a large velocity opposite
        // to the camera's. Instead, scale the motion on screen down to the length of the motion
        // with the camera's turning and moving scaled, which is never more than the motion on
        // screen.
        let translation_motion = camera_motion - rotation_motion;
        let kept = motion_vector - camera_motion
            + rotation_motion * settings.camera_rotation_blur
            + translation_motion * settings.camera_translation_blur;
        let screen_length = length(motion_vector);
        motion_vector *= min(length(kept) / max(screen_length, 1e-12), 1.0);
    }

    // Motion vectors are the UV-space distance traveled during an entire frame. The shutter angle
    // is the fraction of the frame that the shutter is open, and the blur radius is half of that.
    // Clamped first so that an infinite motion vector (an object whose previous position projects
    // through the camera plane) stays finite: scaling it down by its length would give 0 * inf.
    var velocity = clamp(
        motion_vector * screen_size * (0.5 * settings.shutter_angle),
        vec2(-1e6),
        vec2(1e6),
    );
    let len = length(velocity);
    let max_len = settings.max_blur * screen_size.x;
    if len > max_len {
        velocity *= max_len / len;
    }
    return vec4(velocity, to_linear_depth(ndc_depth), 0.0);
}

// -------------------------------------------------------------------------------------------------
// Pass 1 (compute): one workgroup per tile prepares its pixels, then reduces them to the tile's
// largest velocity and smallest speed in workgroup memory. Fusing the reduction into the prepare
// pass avoids reading the full resolution texture a second time.
// -------------------------------------------------------------------------------------------------

@if(COMPUTE_PREPARE)
var<workgroup> tile_velocity: array<vec2<f32>, 256>;
@if(COMPUTE_PREPARE)
var<workgroup> tile_min_length_squared: array<f32, 256>;

@if(COMPUTE_PREPARE)
@compute @workgroup_size(16, 16, 1)
fn prepare(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(local_invocation_index) local_index: u32,
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
) {
    let size = textureDimensions(motion_vectors);
    let coords = vec2<i32>(global_id.xy);
    var velocity = vec2(0.0);
    var min_length_squared = 3.4e38;
    if all(global_id.xy < size) {
        let packed = prepare_pixel(coords, vec2<f32>(size));
        textureStore(prepared_output, coords, packed);
        velocity = packed.xy;
        min_length_squared = dot(velocity, velocity);
    }
    tile_velocity[local_index] = velocity;
    tile_min_length_squared[local_index] = min_length_squared;
    workgroupBarrier();

    for (var stride = 128u; stride > 0u; stride >>= 1u) {
        if local_index < stride {
            let other = tile_velocity[local_index + stride];
            if dot(other, other) > dot(tile_velocity[local_index], tile_velocity[local_index]) {
                tile_velocity[local_index] = other;
            }
            tile_min_length_squared[local_index] = min(
                tile_min_length_squared[local_index],
                tile_min_length_squared[local_index + stride],
            );
        }
        workgroupBarrier();
    }

    if local_index == 0u {
        textureStore(
            tile_max_output,
            vec2<i32>(workgroup_id.xy),
            vec4(tile_velocity[0], sqrt(tile_min_length_squared[0]), 1.0),
        );
    }
}

// -------------------------------------------------------------------------------------------------
// Pass 1 without compute shaders: `prepare_fragment` renders the packed velocity and depth, then
// `tile_max` reads them back to reduce each tile.
// -------------------------------------------------------------------------------------------------

@fragment
fn prepare_fragment(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    return prepare_pixel(vec2<i32>(position.xy), vec2<f32>(textureDimensions(motion_vectors)));
}

@fragment
fn tile_max(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let size = vec2<i32>(textureDimensions(prepared));
    let origin = vec2<i32>(position.xy) * TILE_SIZE;
    var max_velocity = vec2(0.0);
    var max_length_squared = 0.0;
    var min_length_squared = 3.4e38;
    for (var y = 0; y < TILE_SIZE; y++) {
        for (var x = 0; x < TILE_SIZE; x++) {
            let coords = origin + vec2(x, y);
            if any(coords >= size) {
                continue;
            }
            let velocity = textureLoad(prepared, coords, 0).xy;
            let length_squared = dot(velocity, velocity);
            if length_squared > max_length_squared {
                max_velocity = velocity;
                max_length_squared = length_squared;
            }
            min_length_squared = min(min_length_squared, length_squared);
        }
    }
    return vec4(max_velocity, sqrt(min_length_squared), 1.0);
}

// -------------------------------------------------------------------------------------------------
// Pass 2: Velocity scatter (tile dilation)
// -------------------------------------------------------------------------------------------------

struct ScatterOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) @interpolate(flat) velocity: vec2<f32>,
}

// Six vertices (two triangles) are drawn per tile.
@vertex
fn scatter_vertex(@builtin(vertex_index) vertex_index: u32) -> ScatterOutput {
    let tile_count = vec2<u32>(textureDimensions(tile_max_velocity));
    let tile_index = vertex_index / 6u;
    let tile = vec2(tile_index % tile_count.x, tile_index / tile_count.x);
    let velocity = textureLoad(tile_max_velocity, tile, 0).xy;

    var out: ScatterOutput;
    out.velocity = velocity;

    let speed = length(velocity);
    if speed < 0.5 {
        // Nothing to blur, emit a degenerate triangle. The target is cleared to zero velocity.
        out.position = vec4(2.0, 2.0, 0.0, 1.0);
        return out;
    }

    // Build a quad, in tile units, that covers every tile that this tile's pixels can blur onto.
    // The blur is symmetric, so the tile is swept by `±velocity`. The quad is aligned with the
    // velocity, and padded by `s` so that every tile the swept area touches has its center covered,
    // as there is no conservative rasterization.
    let axis = velocity / speed;
    let perpendicular = vec2(-axis.y, axis.x);
    // One more tile on every side, because the gather near a tile border sometimes reads the
    // neighboring tile instead (`jittered_tile`): without it, that neighbor could be just outside
    // the dilated area, with no velocity, and clip the end of the blur.
    let s = abs(axis.x) + abs(axis.y) + 1.0;
    let along = speed / f32(TILE_SIZE) + s;

    var corners = array<vec2<f32>, 6>(
        vec2(-1.0, -1.0), vec2(1.0, -1.0), vec2(1.0, 1.0),
        vec2(-1.0, -1.0), vec2(1.0, 1.0), vec2(-1.0, 1.0),
    );
    let corner = corners[vertex_index % 6u];
    let tile_space = vec2<f32>(tile) + 0.5 + axis * (corner.x * along) + perpendicular * (corner.y * s);
    let uv = tile_space / vec2<f32>(tile_count);

    // Depth testing keeps the largest velocity. Any monotonic mapping of speed into (0, 1) works.
    let depth = speed / (speed + 1.0);
    out.position = vec4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    return out;
}

@fragment
fn scatter_fragment(in: ScatterOutput) -> @location(0) vec4<f32> {
    return vec4(in.velocity, 0.0, 1.0);
}

// -------------------------------------------------------------------------------------------------
// Pass 3: Gather
// -------------------------------------------------------------------------------------------------

/// Whether a blur of radius `radius` reaches distance `t`, with a one pixel transition so that
/// the edge of the blur is antialiased (Jimenez 2014).
fn reaches(t: f32, radius: f32) -> f32 {
    return clamp(radius - t + 1.0, 0.0, 1.0);
}

/// How much `b` is in front of `a`: 1 when well in front, 0 when well behind, and 0.5 at the same
/// depth. The transition region is relative to depth, so this behaves the same regardless of the
/// scale of the scene.
fn depth_in_front(a: f32, b: f32) -> f32 {
    return clamp(0.5 + (a - b) / (SOFT_DEPTH_EXTENT * min(a, b)), 0.0, 1.0);
}

/// Picks the dilated velocity tile for this pixel. Near a tile border, the neighboring tile across
/// that border is chosen with a probability that grows as the border gets closer (but never a
/// diagonal tile). This trades the blocky discontinuities between tiles for noise (Guertin et al.
/// 2014, section 4.2).
fn jittered_tile(coords: vec2<i32>, noise: f32) -> vec2<i32> {
    let tile_count = vec2<i32>(textureDimensions(neighbor_max_velocity));
    let tile_position = (vec2<f32>(coords) + 0.5) / f32(TILE_SIZE);
    var tile = vec2<i32>(floor(tile_position));
    let in_tile = fract(tile_position);
    let border_distance = min(in_tile, 1.0 - in_tile);
    // Selected as floats: GLSL ES 3.0 (WebGL2) has no component-wise select of integer vectors.
    let toward_border = vec2<i32>(select(vec2(-1.0), vec2(1.0), in_tile > vec2(0.5)));

    let horizontal = border_distance.x < border_distance.y;
    let nearest_border = select(border_distance.y, border_distance.x, horizontal);
    let probability = max(0.0, 0.5 - TILE_JITTER_SLOPE * nearest_border);
    if noise < probability {
        tile += select(vec2(0, toward_border.y), vec2(toward_border.x, 0), horizontal);
    }
    return clamp(tile, vec2(0), tile_count - 1);
}

/// Whether every tile that the segment `p ± v_max` crosses moves uniformly with `v_max`: its
/// slowest pixel is nearly as fast, and its fastest pixel moves in nearly the same direction.
fn uniform_motion_along(p: vec2<i32>, v_max: vec2<f32>, v_max_length: f32) -> bool {
    let tile_count = vec2<i32>(textureDimensions(tile_max_velocity));
    // Step at most one tile at a time, so no tile along the segment is skipped.
    let steps = i32(ceil(v_max_length / f32(TILE_SIZE)));
    for (var i = -steps; i <= steps; i++) {
        let position = vec2<f32>(p) + v_max * (f32(i) / f32(steps));
        let tile = clamp(vec2<i32>(floor(position / f32(TILE_SIZE))), vec2(0), tile_count - 1);
        let tile_data = textureLoad(tile_max_velocity, tile, 0);
        if tile_data.z < FAST_PATH_SPEED_RATIO * v_max_length
            || dot(tile_data.xy, v_max) < FAST_PATH_MIN_COS * length(tile_data.xy) * v_max_length {
            return false;
        }
    }
    return true;
}

/// Interleaved gradient noise (Jimenez 2014): a cheap per-pixel value in [0, 1) whose 3x3
/// neighborhoods are well distributed, so it converges quickly under TAA like blue noise does.
fn interleaved_gradient_noise(p: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
}

/// Two noise values in [0, 1) for this pixel and frame. Spatiotemporal blue noise is
/// well distributed in both space and time, so it looks good on its own and converges quickly
/// under TAA. Without the blue noise texture (a 1x1 placeholder), fall back to interleaved
/// gradient noise, offset every frame by an additive recurrence so that each pixel cycles through
/// well spread values over time.
fn sample_noise(p: vec2<i32>, screen_size: vec2<i32>) -> vec2<f32> {
    let dimensions = textureDimensions(blue_noise);
    if all(dimensions > vec2(1u)) {
        let layer = view.frame_count % textureNumLayers(blue_noise);
        return textureLoad(blue_noise, vec2<u32>(p) % dimensions, layer, 0).xy;
    }
    // Per-frame offsets of the golden ratio (2^32 / phi) and, to decorrelate the second value,
    // sqrt(2) - 1, as wrapping 0.32 fixed point so they stay exact for any frame count.
    let offsets = vec2<f32>(
        vec2(view.frame_count * 2654435769u, view.frame_count * 1779033704u) >> vec2(8u),
    ) * (1.0 / 16777216.0);
    let pf = vec2<f32>(p);
    // The second value reads the noise transposed and shifted, so it is not a copy of the first.
    let ign = vec2(
        interleaved_gradient_noise(pf),
        interleaved_gradient_noise(pf.yx + vec2(19.0, 47.0)),
    );
    return fract(ign + offsets);
}

/// How much a sample at `offset` from the center pixel, moving along `direction`, sweeps over the
/// center: 1 when the center lies within a pixel of the sample's line of motion, or within about
/// 6° of it, falling to 0 at twice that. The angle allows for curved motion, and for samples taken
/// along a dominant velocity that points a little away from the object's own: on a turning car,
/// another part of it sets the neighborhood's velocity a few degrees off the body's. With no
/// plateau, a mismatch of only a few degrees would discard most of the body's samples ahead of it,
/// and its blur would stop short at its silhouette.
fn sweep_coverage(offset: vec2<f32>, direction: vec2<f32>, distance: f32) -> f32 {
    let perpendicular = abs(offset.x * direction.y - offset.y * direction.x);
    return saturate(2.0 - perpendicular / (1.0 + 0.1 * distance));
}

/// The gather pass's output alpha. At half resolution it carries the blurred pixel's linear depth,
/// so that the upsample can read the depths of four neighbors with a single `textureGather`. At
/// full resolution it keeps the scene's alpha.
fn gather_alpha(p: vec2<i32>, alpha_or_depth: f32) -> f32 {
    @if(HALF_RESOLUTION) {
        return textureLoad(prepared, p, 0).z;
    }
    return alpha_or_depth;
}

@fragment
fn gather(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let screen_size = vec2<i32>(textureDimensions(screen_texture));
    var p = vec2<i32>(position.xy);
    @if(HALF_RESOLUTION) {
        // Each pixel of the half resolution target blurs the top left pixel of its 2x2 block.
        p = min(p * 2, screen_size - 1);
    }
    let center_color = textureLoad(screen_texture, p, 0);

    // One value jitters the samples along the blur, the other picks the velocity tile.
    // At half resolution, index the noise by the half resolution pixel: skipping every other texel
    // would lose the blue noise property.
    let noise_pair = sample_noise(vec2<i32>(position.xy), screen_size);
    let noise = noise_pair.x;
    let tile_noise = noise_pair.y;

    let v_max = textureLoad(neighbor_max_velocity, jittered_tile(p, tile_noise), 0).xy;
    let v_max_length = length(v_max);
    if v_max_length < 0.5 {
        // Nothing in the neighborhood moves enough to be blurred.
        return vec4(center_color.rgb, gather_alpha(p, center_color.a));
    }

    // Take at most one sample pair per pixel of blur, always an even count so that samples are
    // split evenly between the two directions.
    let max_samples = max(2u * settings.samples, 2u);
    let sample_count = min(max_samples, max(2u, 2u * u32(ceil(v_max_length * 0.5))));
    let n = f32(sample_count);
    // Each direction's samples are stratified: one sample in each of `n / 2` equal intervals of
    // the blur, at a random offset within it. Unlike evenly spaced samples with a small shared
    // jitter, this covers every distance with equal probability and treats both sides of the pixel
    // alike, so the blur fades symmetrically across the silhouette of an object. The two
    // directions use different offsets.
    let strata = 0.5 * n;
    let offsets = vec2(noise, fract(noise + 0.618034));

    // Fast path: when every pixel that the samples can reach moves about as fast as, and in the
    // same direction as, the fastest velocity in the neighborhood, depth order and per-sample
    // velocity cannot change the result, so the blur is a plain average of colors along that
    // velocity. Checking only this pixel's own tile is not enough: samples reach into other tiles,
    // and a static object there (in front of a moving background) would be smeared.
    if uniform_motion_along(p, v_max, v_max_length) {
        var sum = center_color.rgb;
        for (var i = 0u; i < sample_count; i++) {
            let t = mix(-1.0, 1.0, (f32(i) + noise) / n);
            let sample_coords = clamp(p + vec2<i32>(round(t * v_max)), vec2(0), screen_size - 1);
            sum += textureLoad(screen_texture, sample_coords, 0).rgb;
        }
        return vec4(sum / (n + 1.0), gather_alpha(p, center_color.a));
    }

    // Choose the second sampling direction, `w_c` (Guertin et al. 2014, section 4.1). This is the
    // pixel's own velocity direction, falling back to the direction perpendicular to the dominant
    // velocity when the pixel is nearly static, so that half of the samples explore a direction
    // the dominant velocity would otherwise hide.
    let center = textureLoad(prepared, p, 0);
    let w_n = v_max / v_max_length;
    let v_c = center.xy;
    let v_c_length = max(length(v_c), 0.5);
    var w_p = vec2(-w_n.y, w_n.x);
    if dot(w_p, v_c) < 0.0 {
        w_p = -w_p;
    }
    let center_moving = clamp((v_c_length - 0.5) / CENTER_DIRECTION_THRESHOLD, 0.0, 1.0);
    let w_c = normalize(mix(w_p, v_c / v_c_length, center_moving));
    // Samples along the center direction cover the center pixel's own blur, so they spread over its
    // own velocity rather than the neighborhood's. Spread over the dominant velocity, few of them
    // would land within the center's reach next to a much faster object, and the background there
    // would stay sharp. A nearly static pixel keeps the full spread to explore the perpendicular.
    let center_extent = mix(v_max_length, min(v_c_length, v_max_length), center_moving);

    // Samples are split into two layers. The foreground layer is made of samples in front of the
    // center pixel whose blur passes over it, and covers the pixel by the fraction of samples that
    // do, so that a blurred object fades out by how much of the blur it covers (Jimenez 2014). The
    // rest of the pixel is the background layer: the center pixel blurred with the samples at its
    // depth or behind it, normalized by their own weight. Normalizing everything by the total
    // weight instead (Guertin et al. 2014) makes the result jump at the silhouette of a blurred
    // object, where the balance between its samples and the background's flips.
    var foreground_sum = vec3(0.0);
    var foreground_weight = 0.0;
    // Foreground weight found along each of the two directions.
    var foreground_coverage = vec2(0.0);
    // The center itself only fills in when no sample reaches it. Counted as a sample, it would
    // always land on the center's own object: on a moving object, whose blur covers each pixel only
    // partly, that one extra hit makes the inside of the silhouette visibly stronger than the
    // blur outside it, where the center is background and does not count toward coverage.
    var background_sum = center_color.rgb * 1e-3;
    var background_weight = 1e-3;
    let center_depth = center.z;

    for (var i = 0u; i < sample_count; i++) {
        // Alternate between the dominant direction and the center direction.
        let along_center = (i & 1u) == 1u;
        let t = mix(-1.0, 1.0, (f32(i / 2u) + select(offsets.x, offsets.y, along_center)) / strata);
        let direction = select(w_n, w_c, along_center);
        let extent = select(v_max_length, center_extent, along_center);
        let sample_distance = abs(t) * extent;
        let sample_coords = clamp(
            p + vec2<i32>(round(t * extent * direction)),
            vec2(0),
            screen_size - 1,
        );

        let sample_data = textureLoad(prepared, sample_coords, 0);
        let v_s = sample_data.xy;
        let v_s_length = max(length(v_s), 0.5);
        let sample_color = textureLoad(screen_texture, sample_coords, 0).rgb;

        // How much the sample is in front of the center pixel, or behind it. These add up to one,
        // and are both one half at the same depth.
        let foreground = depth_in_front(center_depth, sample_data.z);
        let background = 1.0 - foreground;

        // How well the center pixel's motion aligns with the sampling direction.
        let w_a = abs(dot(w_c, direction));
        // Whether the sample's blur actually passes over the center pixel. Guertin et al. use the
        // alignment of the sample's velocity with the sampling direction, but that leaks: a very
        // bright object moving mostly sideways, sampled from a static pixel above it, still gets a
        // small weight, and its brightness turns that into a visible smear perpendicular to its
        // motion. Instead, measure how far the center lies from the line the sample sweeps along.
        let w_b = sweep_coverage(vec2<f32>(sample_coords - p), v_s / v_s_length, sample_distance);

        // A sample in front counts if its own blur reaches the center pixel. A sample behind counts
        // if the center pixel's blur reaches it, revealing the background behind the center.
        let front = foreground * reaches(sample_distance, v_s_length) * w_b;
        let behind = background * reaches(sample_distance, v_c_length) * w_a;
        foreground_sum += sample_color * front;
        foreground_weight += front;
        foreground_coverage += select(vec2(front, 0.0), vec2(0.0, front), along_center);
        background_sum += sample_color * behind;
        background_weight += behind;
    }

    // Each direction estimates the coverage from its own half of the samples. An object only covers
    // the pixel along the line it moves on, so the other direction misses it: averaging over all the
    // samples would halve the coverage outside the silhouette of a blurred object, leaving a step
    // where its blur meets the inside of the object.
    let coverage = min(max(foreground_coverage.x, foreground_coverage.y) / (0.5 * n), 1.0);
    let foreground_color = foreground_sum / max(foreground_weight, 1e-6);
    let background_color = background_sum / background_weight;
    return vec4(mix(background_color, foreground_color, coverage), gather_alpha(p, center_color.a));
}

// -------------------------------------------------------------------------------------------------
// Pass 4 (optional): Upsample. With `half_resolution`, the gather pass blurs one pixel of every 2x2
// block, and this pass fills in the full resolution image from those.
// -------------------------------------------------------------------------------------------------

/// How much a tap at `q` tells about the blur added over a static center: only taps that do not
/// move themselves. Taps on other surfaces count too: a blur passing over two static surfaces adds
/// the same to both, and leaving them out where the depth changes quickly along the blur (a wall
/// seen at a grazing angle) would smooth one end of a streak but not the other.
/// The blur that blurring added over a static neighbor (its blurred color `blurred` against its own
/// `sharp` color), carried over to a static center pixel of color `center`. Blur over a static
/// pixel replaces part of its color with the color of what passes over it. Light that this adds is
/// carried over as it is, but darkening is carried over as the fraction of the neighbor's own color
/// that was replaced: subtracting a bright neighbor's loss from a dim center pixel would push it
/// below black.
fn added_blur(blurred: vec3<f32>, sharp: vec3<f32>, center: vec3<f32>) -> vec3<f32> {
    let difference = blurred - sharp;
    let replaced = saturate(-difference / max(sharp, vec3(1e-4)));
    return select(difference, -replaced * center, difference < vec3(0.0));
}

fn added_tap_weight(q: vec2<i32>, sample_step: f32) -> f32 {
    let tap_motion = length(textureLoad(prepared, q, 0).xy);
    return saturate(1.0 - (tap_motion - 0.5) / sample_step);
}

/// One tap of the smoothing at half resolution: the blurred color if it lies on its own pixel's
/// surface, and the blur it adds over the static pixel there.
struct SmoothHalfTap {
    blurred: vec3<f32>,
    on_surface: f32,
    added: vec3<f32>,
    added_weight: f32,
}

fn smooth_half_tap(
    position: vec2<i32>,
    screen_size: vec2<i32>,
    half_size: vec2<i32>,
    smooth_step: f32,
    center_color: vec3<f32>,
) -> SmoothHalfTap {
    let q = clamp(position, vec2(0), screen_size - 1);
    let q_prepared = textureLoad(prepared, q, 0);
    let uv = (vec2<f32>(q) * 0.5 + 0.5) / vec2<f32>(half_size);
    let tap = textureSampleLevel(half_resolution_blur, linear_sampler, uv, 0.0);
    let on_surface = select(0.0, 1.0, abs(tap.a - q_prepared.z) < SOFT_DEPTH_EXTENT * q_prepared.z);
    var result: SmoothHalfTap;
    result.blurred = tap.rgb * on_surface;
    result.on_surface = on_surface;
    // As at full resolution, the blur added over static pixels only comes from static pixels on the
    // same surface.
    result.added = added_blur(tap.rgb, textureLoad(screen_texture, q, 0).rgb, center_color);
    result.added_weight = on_surface * saturate(1.0 - (length(q_prepared.xy) - 0.5) / smooth_step);
    return result;
}

@fragment
fn upsample(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let p = vec2<i32>(position.xy);
    let center_color = textureLoad(screen_texture, p, 0);
    let tile_count = vec2<i32>(textureDimensions(neighbor_max_velocity));
    if length(textureLoad(neighbor_max_velocity, min(p / TILE_SIZE, tile_count - 1), 0).xy) < 0.5 {
        // Nothing nearby moves: keep the full resolution pixel.
        return center_color;
    }

    let screen_size = vec2<i32>(textureDimensions(screen_texture));
    let center = textureLoad(prepared, p, 0);

    @if(SMOOTH) {
        // The gather pass jitters its samples by up to one step along the blur, which turns
        // banding into noise. Neighbors along the direction of motion sampled at other offsets, so
        // averaging them over one step integrates the blur between the samples instead.
        let v_max = textureLoad(neighbor_max_velocity, min(p / TILE_SIZE, tile_count - 1), 0).xy;
        let v_max_length = length(v_max);
        let max_samples = max(2u * settings.samples, 2u);
        let n = f32(min(max_samples, max(2u, 2u * u32(ceil(v_max_length * 0.5)))));
        // The width of one stratum of the gather's samples along the dominant velocity.
        let sample_step = 4.0 * v_max_length / n;
        if sample_step < 1.5 {
            return textureLoad(half_resolution_blur, p, 0);
        }
        let direction = v_max / v_max_length;
        var smooth_blurred = vec3(0.0);
        var smooth_weight = 0.0;
        // The blur added over static neighbors, from static neighbors only: subtracting the sharp
        // color of a moving neighbor (a bright projectile) would leave a dark gap around it.
        var smooth_added = vec3(0.0);
        var smooth_added_weight = 0.0;
        let radius = sample_step;
        let taps = clamp(i32(radius / 3.0), 2, SMOOTH_TAPS);
        for (var i = 0; i <= taps; i++) {
            let t = f32(i) / f32(taps);
            let tent = 1.0 - t * 0.5;
            let offset = vec2<i32>(round(direction * (t * radius)));
            let q_plus = clamp(p + offset, vec2(0), screen_size - 1);
            let q_minus = clamp(p - offset, vec2(0), screen_size - 1);
            let blurred_plus = textureLoad(half_resolution_blur, q_plus, 0).rgb;
            let blurred_minus = textureLoad(half_resolution_blur, q_minus, 0).rgb;
            // Taps come in mirrored pairs (the center counts once).
            let pair = select(1.0, 0.5, i == 0);
            // The blurred image is smoothed across silhouettes too: the gather already blends the
            // two sides continuously, and smoothing each side on its own would pull them apart.
            smooth_blurred += (blurred_plus + blurred_minus) * (tent * pair);
            smooth_weight += 2.0 * tent * pair;
            // The blur added over static pixels only comes from static pixels on the same surface.
            // A pair counts only as much as its weaker tap, so that the window stays centered at a
            // silhouette: averaging only the taps on the outer side, where the blur fades, would
            // make it fainter right next to the object.
            let added_plus = added_tap_weight(q_plus, sample_step);
            let added_minus = added_tap_weight(q_minus, sample_step);
            let added_weight = tent * pair * min(added_plus, added_minus);
            smooth_added += (added_blur(blurred_plus, textureLoad(screen_texture, q_plus, 0).rgb,
                center_color.rgb)
                + added_blur(blurred_minus, textureLoad(screen_texture, q_minus, 0).rgb,
                center_color.rgb)) * added_weight;
            smooth_added_weight += 2.0 * added_weight;
        }
        smooth_blurred /= smooth_weight;
        // A pixel whose own blur is shorter than the smoothing keeps its own detail, and only the
        // blur added over it from elsewhere is smoothed.
        let smooth_keep_detail = saturate(1.0 - (length(center.xy) - 0.5) / sample_step);
        let smooth_color = mix(
            smooth_blurred,
            center_color.rgb + smooth_added / max(smooth_added_weight, 1e-6),
            smooth_keep_detail,
        );
        return vec4(max(smooth_color, vec3(0.0)), center_color.a);
    }

    let half_size = vec2<i32>(textureDimensions(half_resolution_blur));

    // Smoothing along the motion, as at full resolution: the gather jitters its samples by up to
    // one stratum along the blur, so averaging neighbors over one stratum to either side integrates
    // the blur between samples. The blurred image is read with bilinear taps; a tap whose
    // interpolated depth is not its own pixel's straddles a silhouette, and is left out.
    let smooth_v_max = textureLoad(neighbor_max_velocity, min(p / TILE_SIZE, tile_count - 1), 0).xy;
    let smooth_v_length = length(smooth_v_max);
    let smooth_samples = max(2u * settings.samples, 2u);
    let smooth_n = f32(min(smooth_samples, max(2u, 2u * u32(ceil(smooth_v_length * 0.5)))));
    let smooth_step = 4.0 * smooth_v_length / smooth_n;
    if smooth_step >= 1.5 {
        let direction = smooth_v_max / smooth_v_length;
        // Blurred pixels are 2 apart, so taps closer than that read the same ones.
        let radius = max(smooth_step, 2.0);
        let taps = clamp(i32(radius / 4.0), 1, SMOOTH_TAPS);
        var smooth_blurred = vec3(0.0);
        var smooth_weight = 0.0;
        var smooth_added = vec3(0.0);
        var smooth_added_weight = 0.0;
        for (var i = 0; i <= taps; i++) {
            let t = f32(i) / f32(taps);
            let tent = 1.0 - t * 0.5;
            // Taps come in mirrored pairs (the center counts once).
            let pair = select(1.0, 0.5, i == 0);
            let offset = vec2<i32>(round(direction * (t * radius)));
            // The two taps of the pair, written out rather than in a loop over an array: an array
            // indexed in a loop can end up in slow per-thread memory, which slows this whole pass,
            // even for pixels that never come here.
            let plus = smooth_half_tap(p + offset, screen_size, half_size, smooth_step, center_color.rgb);
            let minus = smooth_half_tap(p - offset, screen_size, half_size, smooth_step, center_color.rgb);
            smooth_blurred += (plus.blurred + minus.blurred) * (tent * pair);
            smooth_weight += (plus.on_surface + minus.on_surface) * (tent * pair);
            // A pair counts only as much as its weaker tap, so that the window stays centered at a
            // silhouette.
            let added_weight = tent * pair * min(plus.added_weight, minus.added_weight);
            smooth_added += (plus.added + minus.added) * added_weight;
            smooth_added_weight += 2.0 * added_weight;
        }
        if smooth_weight > 0.0 {
            smooth_blurred /= smooth_weight;
            let smooth_keep_detail = saturate(1.0 - (length(center.xy) - 0.5) / smooth_step);
            var smooth_static = center_color.rgb;
            if smooth_added_weight > 0.0 {
                smooth_static += smooth_added / smooth_added_weight;
            } else {
                smooth_static = smooth_blurred;
            }
            let smooth_color = mix(smooth_blurred, smooth_static, smooth_keep_detail);
            return vec4(max(smooth_color, vec3(0.0)), center_color.a);
        }
    }

    // Fast path: a moving pixel whose four nearest blurred pixels all lie on its own surface needs
    // no depth weighting, so the hardware's bilinear filter interpolates them in one read. Blurred
    // pixel `q` sits at full resolution pixel `2 * q`, which puts this pixel at `p / 2` in blurred
    // texels.
    let half_uv = (vec2<f32>(p) * 0.5 + 0.5) / vec2<f32>(half_size);
    if length(center.xy) >= 1.5 {
        var depths: vec4<f32>;
        @if(WEBGL2) {
            // GLSL ES 3.0 has no texture gather: load the four nearest blurred pixels instead.
            let base = vec2<i32>(floor(half_uv * vec2<f32>(half_size) - 0.5));
            let last = half_size - 1;
            depths = vec4(
                textureLoad(half_resolution_blur, clamp(base, vec2(0), last), 0).a,
                textureLoad(half_resolution_blur, clamp(base + vec2(1, 0), vec2(0), last), 0).a,
                textureLoad(half_resolution_blur, clamp(base + vec2(0, 1), vec2(0), last), 0).a,
                textureLoad(half_resolution_blur, clamp(base + vec2(1, 1), vec2(0), last), 0).a,
            );
        }
        @if(!WEBGL2) {
            depths = textureGather(3, half_resolution_blur, linear_sampler, half_uv);
        }
        let tolerance = 0.1 * SOFT_DEPTH_EXTENT * center.z;
        if all(abs(depths - vec4(center.z)) < vec4(tolerance)) {
            var blurred = textureSampleLevel(half_resolution_blur, linear_sampler, half_uv, 0.0).rgb;
            // Two more bilinear taps along the motion, a quarter of a stratum of the gather's
            // samples to either side, so that the three together span the stratum: this pixel is
            // blurred along that direction anyway, so this only integrates the sampling noise
            // between samples. A tap whose interpolated depth strays from this pixel's straddles
            // another surface, and is skipped.
            let v_max = textureLoad(neighbor_max_velocity, min(p / TILE_SIZE, tile_count - 1), 0).xy;
            let v_max_length = length(v_max);
            let max_samples = max(2u * settings.samples, 2u);
            let n = f32(min(max_samples, max(2u, 2u * u32(ceil(v_max_length * 0.5)))));
            let sample_step = min(4.0 * v_max_length / n, MAX_FAST_PATH_SMOOTHING);
            if sample_step >= 1.0 {
                let offset = v_max / v_max_length * (0.125 * sample_step)
                    / vec2<f32>(half_size);
                var weight = 1.0;
                for (var side = -1.0; side <= 1.0; side += 2.0) {
                    let tap = textureSampleLevel(
                        half_resolution_blur, linear_sampler, half_uv + side * offset, 0.0
                    );
                    if abs(tap.a - center.z) < tolerance {
                        blurred += tap.rgb;
                        weight += 1.0;
                    }
                }
                blurred /= weight;
            }
            return vec4(max(blurred, vec3(0.0)), center_color.a);
        }
    }
    // The blurred pixels are those with even coordinates. Interpolate the nearest of them with a
    // tent filter a little wider than the spacing between them, which also smooths the sampling
    // noise, and prefer those at a similar depth so that blur does not bleed across the edges of
    // objects.
    let base = p / 2;
    // A pixel that does not move itself only has blur from other objects added over it, so keep
    // its own detail and add only the change that blurring made nearby. A moving pixel is blurred
    // itself, so its own detail must not survive, and it skips reading the sharp neighbors.
    let keep_detail = saturate(1.5 - length(center.xy));
    var blurred = vec3(0.0);
    var total_weight = 0.0;
    var added = vec3(0.0);
    var added_weight = 0.0;
    // Only the blurred pixels within the tent's radius: two or three per axis, depending on
    // whether this pixel's coordinate is even (it is a blurred pixel itself) or odd.
    let first = select(vec2(0), vec2(-1), (p & vec2(1)) == vec2(0));
    for (var y = first.y; y <= 1; y++) {
        for (var x = first.x; x <= 1; x++) {
            let q = clamp(base + vec2(x, y), vec2(0), half_size - 1);
            let source = min(q * 2, screen_size - 1);
            let distance = length(vec2<f32>(source - p));
            let tent = max(0.0, 1.0 - distance / UPSAMPLE_RADIUS);
            if tent == 0.0 {
                continue;
            }
            // The blurred pixel's linear depth rides in its alpha.
            let source_blurred_depth = textureLoad(half_resolution_blur, q, 0);
            let source_blurred = source_blurred_depth.rgb;
            let depth_difference = abs(source_blurred_depth.a - center.z);
            let depth_weight =
                saturate(1.0 - depth_difference / (SOFT_DEPTH_EXTENT * center.z)) + 1e-3;
            let weight = tent * depth_weight;
            blurred += source_blurred * weight;
            total_weight += weight;
            if keep_detail > 0.0 {
                // As in the smoothing above, only static neighbors tell how much blur was added.
                let source_static = saturate(1.5 - length(textureLoad(prepared, source, 0).xy));
                added += added_blur(source_blurred, textureLoad(screen_texture, source, 0).rgb,
                    center_color.rgb) * weight * source_static;
                added_weight += weight * source_static;
            }
        }
    }
    blurred /= total_weight;

    let color = mix(blurred, center_color.rgb + added / max(added_weight, 1e-6), keep_detail);
    return vec4(max(color, vec3(0.0)), center_color.a);
}
