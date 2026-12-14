---
title: New `MotionBlur` fields
pull_requests: []
---

`MotionBlur` has four new fields, `camera_rotation_blur`, `camera_translation_blur`, `half_resolution` and `max_blur`. If you construct it with a struct literal, add `..default()`:

```rust
// 0.19
MotionBlur {
    shutter_angle: 1.0,
    samples: 2,
}

// 0.20
MotionBlur {
    shutter_angle: 1.0,
    samples: 2,
    ..default()
}
```

The default `samples` changed from `1` to `8`, and blur now runs at half resolution by default (`half_resolution: true`); set it to `false` for full resolution. The new filter needs more samples to avoid visible noise, but it skips pixels near which nothing moves and takes a cheaper path where everything moves together. If you relied on the default, compare performance and quality and set `samples` explicitly if needed.
