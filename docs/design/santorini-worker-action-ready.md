# Santorini worker action-ready verification

The runtime showcase exported the following checks for both builder and architect, in both palettes:

- root: `SantoriniWorkerRoot`
- root pivot Y: `0`
- rendered visual floor Y: `0`
- named semantic nodes: `8`
- exposed sockets: `5`
- stable colliders: `1`
- builder semantic component mappings: `23`
- architect semantic component mappings: `19`
- `WorkerVisual`: present
- `WorkerHitProxy`: present

The pair-level runtime manifest covers all 25 contract entries (24 modeled components plus the utility root). Shared components are labeled `shared`, role details remain assigned to `builder` or `architect`, and repeated details expose per-instance indices through `sculptRuntime.componentMap`.

The live controller verification additionally proves clickability, selected visual scaling, selection-ring independence, root-level movement, visual-only idle bobbing, exact support-height landing, and desktop/mobile build flow. The named shoulder pivots now own their respective arm and hand meshes, while the head, torso, lower body, accessory socket, and component mappings preserve a stable path for later articulated actions without requiring a skin rig.
