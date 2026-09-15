# Santorini worker interaction review

Fresh browser verification exercised both roles and both player palettes through the real controller/engine flow:

- two Player One placements and two AI placements completed on desktop and mobile;
- clicking the architect selected the invisible stable hit proxy and displayed the sole-plane ring;
- a legal move completed with whole-root interpolation and no part lag or collider drift;
- a legal build completed, the AI answered, and all workers returned to exact tile/building support heights;
- the detailed level-one geometry remained clickable through its exact hidden stack proxy;
- drag rotation and wheel zoom preserved worker orientation, attachments, and picking;
- the 390×844 layout remained at `scrollWidth = 390` with no horizontal overflow;
- the same move/build sequence completed at mobile size, leaving four visible workers and a detailed building in the final capture.

Evidence: `docs/design/qa/santorini-worker-selection.jpg`, `santorini-final-desktop.jpg`, `santorini-final-rotated.jpg`, and `santorini-final-mobile.jpg`.

The selection scale is applied only to `WorkerVisual`; the ring and `WorkerHitProxy` remain stable. Runtime metadata preserves the scene's `key`, `row`, `col`, and `baseY` alongside the factory's `sculptRuntime` nodes, sockets, collider, repetition systems, and parts manifest.
