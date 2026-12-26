//! Builds the mip levels of the pyramids that approximate mode blurs reflections
//! with, one level per dispatch.
//!
//! The trace pass writes mip 0. Each further level is a blur of the previous one at
//! half the size, and the blur passes pick the levels that match the GGX lobe.
//!
//! The reflection pyramid stores the premultiplied hit color, with the hit fraction
//! in alpha. The distance pyramid stores:
//!
//! * x: the distance to where the hit object touches the surface, in texels of the
//!   trace texture, times the hit fraction.
//! * y: the fraction of the texel that was traced.
//! * z: the log2 of the blur width, before scaling by the surface's roughness, times
//!   the hit fraction.
//! * w: the surface's depth (see `ssr_plane_depth`), times y.
//!
//! Where a texel covers several surfaces, it leaves out those in front of the
//! furthest one. Blending them would give a depth that matches neither, and the blur
//! would reject the whole texel.

//!
//! The first level also finds how far the blur of the hits in each tile reaches, for
//! `ssr_tiles.wesl`. Its workgroups cover exactly one tile each.

import package::ssr::common::{SSR_DEPTH_PRECISION, SSR_TILE_SIZE};

@group(0) @binding(0) var reflection_source: texture_2d<f32>;
@group(0) @binding(1) var reflection_destination: texture_storage_2d<rgba16float, write>;
@group(0) @binding(2) var distance_source: texture_2d<f32>;
@group(0) @binding(3) var distance_destination: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var linear_sampler: sampler;
/// The maximum reach of the hits in each tile, in trace texels, squared.
@if(FIRST_LEVEL)
@group(0) @binding(5) var tile_destination: texture_storage_2d<r32float, write>;

/// The bits of the furthest distance to a contact point in the tile. For positive
/// floats, these sort like the floats themselves.
@if(FIRST_LEVEL)
var<workgroup> tile_distance: atomic<u32>;

@if(FIRST_LEVEL)
const WORKGROUP_SIZE: u32 = u32(SSR_TILE_SIZE) / 2u;
@if(!FIRST_LEVEL)
const WORKGROUP_SIZE: u32 = 8u;

/// The least coverage, relative to the most covered texel, at which a texel's depth
/// is used to tell surfaces apart. Below it, the depth is mostly rounding error.
const MIN_RELATIVE_COVERAGE: f32 = 0.02;

/// How far off a plane a texel can be and still be on it, relative to the change in
/// depth over one texel.
const PLANE_TOLERANCE: f32 = 0.25;

/// The 4x4 texels of the previous level that a texel is filtered from. Each column of
/// a matrix is a row of texels.
struct SourceTexels {
    /// The coordinates of the columns and rows of texels, clamped to the texture.
    x: vec4<f32>,
    y: vec4<f32>,
    /// The fraction of each texel that was traced.
    coverages: mat4x4<f32>,
    /// The depth of each texel's surface.
    depths: mat4x4<f32>,
    /// The coverage below which `depths` is unreliable.
    min_coverage: f32,
}

/// The offsets of a row or column of texels from the center of the source.
const OFFSETS_FROM_CENTER: vec4<f32> = vec4(-1.5, -0.5, 0.5, 1.5);

/// The weights of the tent filter along an axis.
const TENT_WEIGHTS: vec4<f32> = vec4(0.125, 0.375, 0.375, 0.125);

@compute
@workgroup_size(WORKGROUP_SIZE, WORKGROUP_SIZE, 1)
fn main(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local_index: u32,
) {
    downsample_reflection(global_id);
    @if(FIRST_LEVEL) {
        // X is the distance to the contact point of the hit object, or 0 for a miss.
        let first = global_id.xy * 2u;
        var distance = 0.0;
        for (var i = 0u; i < 4u; i += 1u) {
            distance = max(distance, textureLoad(distance_source, first + vec2(i & 1u, i >> 1u), 0).x);
        }
        atomicMax(&tile_distance, bitcast<u32>(distance));
        workgroupBarrier();
        if (local_index == 0u) {
            // The reach is 4 times the distance, chosen empirically.
            let reach = 4.0 * bitcast<f32>(atomicLoad(&tile_distance));
            textureStore(tile_destination, workgroup_id.xy, vec4(reach * reach, 0.0, 0.0, 0.0));
        }
    }
}

fn downsample_reflection(global_id: vec3<u32>) {
    let destination_size = textureDimensions(reflection_destination);
    if (any(global_id.xy >= destination_size)) {
        return;
    }
    let source_size = vec2<f32>(textureDimensions(reflection_source));

    // Use a 4x4 tent filter rather than a 2x2 box, whose blocks would show in blurry
    // levels. Its weights along each axis are 1/8, 3/8, 3/8 and 1/8.
    //
    // Mip sizes round down, so map the center through UV, as the blur passes do.
    let center = (vec2<f32>(global_id.xy) + 0.5) * source_size / vec2<f32>(destination_size);
    let first_texel = floor(center - 1.5);

    // Each gather returns 2x2 texels, from the bottom left and counterclockwise.
    var coverage_quads: array<vec4<f32>, 4>;
    var depth_quads: array<vec4<f32>, 4>;
    for (var quad = 0; quad < 4; quad += 1) {
        let uv = (first_texel + 1.0 + 2.0 * vec2<f32>(vec2(quad & 1, quad >> 1u))) / source_size;
        let coverages = textureGather(1, distance_source, linear_sampler, uv);
        coverage_quads[quad] = coverages;
        depth_quads[quad] = textureGather(3, distance_source, linear_sampler, uv) / max(coverages, vec4(1e-6));
    }
    var source: SourceTexels;
    let texel_offsets = vec4(0.0, 1.0, 2.0, 3.0);
    source.x = clamp(first_texel.x + texel_offsets, vec4(0.0), vec4(source_size.x - 1.0));
    source.y = clamp(first_texel.y + texel_offsets, vec4(0.0), vec4(source_size.y - 1.0));
    source.coverages = quads_to_rows(coverage_quads);
    source.depths = quads_to_rows(depth_quads);

    let least_coverages = min(min(source.coverages[0], source.coverages[1]), min(source.coverages[2], source.coverages[3]));
    let least_coverage = min(min(least_coverages.x, least_coverages.y), min(least_coverages.z, least_coverages.w));
    let most_coverages = max(max(source.coverages[0], source.coverages[1]), max(source.coverages[2], source.coverages[3]));
    let most_coverage = max(max(most_coverages.x, most_coverages.y), max(most_coverages.z, most_coverages.w));
    source.min_coverage = MIN_RELATIVE_COVERAGE * most_coverage;

    // The least-squares fit of a plane to the depths. 20 is the sum of the squared
    // offsets along an axis.
    let column_sums = source.depths * vec4(1.0);
    let row_sums = vec4(1.0) * source.depths;
    let mean_depth = dot(column_sums, vec4(1.0)) / 16.0;
    let gradient = vec2(dot(column_sums, OFFSETS_FROM_CENTER), dot(row_sums, OFFSETS_FROM_CENTER)) / 20.0;
    var nearest = -1e9;
    var furthest = 1e9;
    for (var row = 0; row < 4; row += 1) {
        let residuals = source.depths[row] - mean_depth - gradient.x * OFFSETS_FROM_CENTER
            - gradient.y * OFFSETS_FROM_CENTER[row];
        nearest = max(nearest, max(max(residuals.x, residuals.y), max(residuals.z, residuals.w)));
        furthest = min(furthest, min(min(residuals.x, residuals.y), min(residuals.z, residuals.w)));
    }
    // Most texels cover a single surface.
    let single_surface = least_coverage > source.min_coverage
        && nearest - furthest <= max(PLANE_TOLERANCE * length(gradient), SSR_DEPTH_PRECISION * abs(mean_depth));

    var reflection = vec4(0.0);
    var distance_sum = vec4(0.0);
    if (single_surface) {
        // 4 bilinear samples add up to the same tent.
        for (var i = 0; i < 4; i += 1) {
            let uv = (first_texel + 1.25 + 1.5 * vec2<f32>(vec2(i & 1, i >> 1u))) / source_size;
            reflection += 0.25 * textureSampleLevel(reflection_source, linear_sampler, uv, 0.0);
            distance_sum += 0.25 * textureSampleLevel(distance_source, linear_sampler, uv, 0.0);
        }
    } else if (most_coverage > 0.0) {
        let weights = furthest_surface_weights(source);
        for (var row = 0; row < 4; row += 1) {
            let row_weights = weights[row] * TENT_WEIGHTS * TENT_WEIGHTS[row];
            for (var column = 0; column < 4; column += 1) {
                let texel = vec2<i32>(vec2(source.x[column], source.y[row]));
                distance_sum += row_weights[column] * textureLoad(distance_source, texel, 0);
                reflection += row_weights[column] * textureLoad(reflection_source, texel, 0);
            }
        }
    }
    textureStore(reflection_destination, global_id.xy, reflection);
    textureStore(distance_destination, global_id.xy, distance_sum);
}

/// Rearranges 4 gathers of 2x2 texels into 4 rows.
fn quads_to_rows(quads: array<vec4<f32>, 4>) -> mat4x4<f32> {
    return mat4x4(
        vec4(quads[0].wz, quads[1].wz),
        vec4(quads[0].xy, quads[1].xy),
        vec4(quads[2].wz, quads[3].wz),
        vec4(quads[2].xy, quads[3].xy),
    );
}

/// Weights each texel by whether it's on the furthest surface in the footprint, or
/// behind its plane, rather than on one in front.
///
/// This only indexes matrices and vectors by loop counters, which unroll. Indexing them
/// by anything else would move them out of registers, and take twice as long.
fn furthest_surface_weights(source: SourceTexels) -> mat4x4<f32> {
    // Find the furthest texel. The masks are 1 at its column and row.
    var furthest_depth = 1e9;
    var column_mask = vec4(0.0);
    var row_mask = vec4(0.0);
    for (var row = 0; row < 4; row += 1) {
        let depths = select(vec4(1e9), source.depths[row], source.coverages[row] > vec4(source.min_coverage));
        let least = min(min(depths.x, depths.y), min(depths.z, depths.w));
        if (least < furthest_depth) {
            furthest_depth = least;
            // The first of any equal ones.
            let is_least = depths == vec4(least);
            column_mask = select(
                select(select(vec4(0.0, 0.0, 0.0, 1.0), vec4(0.0, 0.0, 1.0, 0.0), is_least.z), vec4(0.0, 1.0, 0.0, 0.0), is_least.y),
                vec4(1.0, 0.0, 0.0, 0.0),
                is_least.x,
            );
            row_mask = select(vec4(0.0), vec4(1.0), vec4(row) == vec4(0, 1, 2, 3));
        }
    }
    let x_offsets = source.x - dot(source.x, column_mask);
    let y_offsets = source.y - dot(source.y, row_mask);

    // Find the plane of that surface. Two neighbors give its gradient along an axis,
    // unless one of them is on another surface. So try every pair in the furthest
    // texel's row and column, and keep the gradient that the most texels agree with.
    let row_depths = source.depths * row_mask;
    let column_depths = column_mask * source.depths;
    let row_reliable = source.coverages * row_mask > vec4(source.min_coverage);
    let column_reliable = column_mask * source.coverages > vec4(source.min_coverage);
    let x_reliable = row_reliable.xyz & row_reliable.yzw;
    let y_reliable = column_reliable.xyz & column_reliable.yzw;
    let x_gradients = select(vec3(0.0), row_depths.yzw - row_depths.xyz, x_reliable);
    let y_gradients = select(vec3(0.0), column_depths.yzw - column_depths.xyz, y_reliable);
    let found_pair = any(x_reliable | y_reliable);
    let coverage = dot(source.coverages * vec4(1.0), vec4(1.0));

    var gradient = vec2(0.0);
    var best_score = -1.0;
    for (var i = 0; i < 3; i += 1) {
        for (var j = 0; j < 3; j += 1) {
            let candidate = vec2(x_gradients[i], y_gradients[j]);
            let steepness = length(candidate);
            let tolerance = max(PLANE_TOLERANCE * steepness + 0.5 * SSR_DEPTH_PRECISION * abs(furthest_depth), 1e-10);
            var score = 0.0;
            for (var row = 0; row < 4; row += 1) {
                let residuals = source.depths[row] - furthest_depth - candidate.x * x_offsets - candidate.y * y_offsets[row];
                score += dot(source.coverages[row], saturate(2.0 - abs(residuals) / tolerance));
            }
            // Between equal ones, prefer the flattest, which rejects the most.
            score -= 1e-3 * coverage * steepness / max(abs(furthest_depth), 1e-6);
            if (score > best_score) {
                best_score = score;
                gradient = candidate;
            }
        }
    }

    let tolerance = max(max(length(gradient), SSR_DEPTH_PRECISION * abs(furthest_depth)), 1e-10);
    var weights: mat4x4<f32>;
    for (var row = 0; row < 4; row += 1) {
        let in_front = source.depths[row] - furthest_depth - gradient.x * x_offsets - gradient.y * y_offsets[row];
        // Without any pair of neighbors, the plane is unknown, so keep everything.
        weights[row] = select(vec4(1.0), saturate(2.0 - in_front / tolerance), found_pair);
    }
    return weights;
}
