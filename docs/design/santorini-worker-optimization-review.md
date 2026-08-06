# Santorini worker optimization review

Runtime metrics exported by the actual showcase factory:

| Variant | Visible meshes | Triangles | Unique cached geometries |
|---|---:|---:|---:|
| Builder | 28 | 4,449 | 26 |
| Architect | 23 | 4,456 | 21 |

Both variants remain within the sculpt contract's 6,000-triangle and 28-visible-part budgets. Arms and hands are individual cached meshes parented beneath the named shoulder pivots so those pivots genuinely articulate the limbs; feet, eyes, brows, straps, cuffs, scarf tails, hair clumps, and plan ends retain instancing. All immutable geometries live in a module cache and are tagged `sharedGeometry`; per-worker materials remain independently disposable and palette-safe. Scene cleanup disposes each shared-per-instance material only once.

The runtime `componentMap` exposes named components and per-instance indices for semantic selection, while `sculptRuntime` exposes nodes, sockets, collider, dimensions, repetition systems, and the full parts list. The img2threejs part-coverage gate reported 24 specified components covered, 25 built entries including the utility root, zero errors, and zero warnings.

The selected-state ring is scene-owned and only exists for one active worker. Picking raycasts only the non-rendering `WorkerHitProxy` array with recursion disabled, so decorative meshes do not add pointer-event intersection work; the proxy is excluded from visible-mesh and triangle figures.
