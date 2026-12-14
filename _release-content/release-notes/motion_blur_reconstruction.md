---
title: Motion blur that blurs past an object's outline
authors: ["@aevyrie"]
pull_requests: []
---

`MotionBlur` has been rewritten around a reconstruction filter.
Previously, each pixel was blurred only along its own motion, so a moving object could only smear *inside* its own silhouette: a fast projectile rendered as a sharp-edged ball, and a fast car kept a hard outline.
The new implementation blurs moving objects over whatever is behind them, reveals the background behind them, and keeps static objects in front of them sharp.

It combines the filter from *A Fast and Stable Feature-Aware Motion Blur Filter* (Guertin, McGuire and Nowrouzezahrai, 2014) with Unreal Engine 5–style velocity scatter, which lets blur reach as far as an object actually moves rather than a fixed neighborhood.
Regions where everything moves together, such as a camera pan, take a cheaper path, and it is usually faster than the previous implementation.

New settings come with it:

- `MotionBlur::camera_rotation_blur` and `MotionBlur::camera_translation_blur` scale only the blur caused by the camera turning and by the camera moving. Turning the camera is the motion players most often find uncomfortable: at `camera_rotation_blur: 0.0`, turning leaves the scene sharp, while moving through the world and objects moving still blur. With both at `0.0`, only objects' own motion blurs. They cost nothing at the default of `1.0`.
- `MotionBlur::half_resolution` blurs a quarter of the pixels and fills in the rest. It is on by default: in motion it looks nearly the same as full resolution and costs less. Turn it off for the sharpest blur.
- `MotionBlur::max_blur` caps how far a blur reaches on each side of a pixel, as a fraction of the screen's width (`0.05` by default, similar to other engines).

It runs on WebGPU and on WebGL2, where it falls back from compute shaders to fragment shaders.

```rust
commands.spawn((
    Camera3d::default(),
    MotionBlur {
        shutter_angle: 0.5,
        samples: 8,
        camera_rotation_blur: 0.0,
        ..default()
    },
));
```
