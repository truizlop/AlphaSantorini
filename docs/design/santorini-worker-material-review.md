# Santorini worker material review

The workers use per-instance scalar PBR materials because the final figure is roughly 65–90 pixels tall and the admitted reference is a flat-color generated sheet. Projected texture maps would add baked lighting and unstable sampling without visible game-scale detail.

Runtime palette and response:

- Player One cloth: cobalt `#185FAE`, deep blue `#10497F`, cream `#F2E7D1`.
- Player Two cloth: graphite `#45423B`, umber `#302E2A`, sand-gold `#D6A34C`.
- Shared materials: warm skin, dark-brown hair, chestnut leather, dark glossy eyes, muted steel, and parchment.
- Roughness: cloth `0.82`, skin `0.55`, hair `0.68`, leather `0.72`, eyes `0.18`, steel `0.32`, parchment `0.78`.
- Metalness: trowel steel `0.75`; all other materials non-metallic.

The flared tunic is the dominant projected area from front and rear, keeping team color comfortably above the 35% silhouette target. Cream/gold cuffs, collar, sash, hem, and sandal straps preserve secondary palette continuity at side angles. No emissive worker material is used; only the scene-owned selection ring emits light.

Image review score: `0.91`. The palette is distinct beside limestone buildings and remains readable after board rotation and in the mobile capture.
