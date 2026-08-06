# Santorini visual fidelity ledger

The untouched gameplay screenshot, generated board/architecture/worker references, and final desktop/mobile renders were inspected in one QA pass.

| Comparison point | Result | Intentional deviation |
|---|---|---|
| Composition | The existing 5×5 interaction grid is preserved inside a clearly irregular island/plaza silhouette. | The runtime avoids distant islands so they cannot read as floating white blobs or compete with the game state. |
| Palette | Green tiles and brown slab edges are replaced by warm limestone, white stucco, cobalt accents, dark volcanic rock, and Aegean blue. | Color-state highlights remain stronger and more graphic than the art reference for gameplay accessibility. |
| Architecture silhouette | Three shrinking square levels and the blue dome retain unmistakable Santorini tower profiles while keeping exact 0.30-unit stacking. | Level dimensions are compressed to fit one logical tile rather than copying real building proportions. |
| Architectural detail | Runtime GLB roots include stairs, arched doors, windows, shutters, cornices, exposed brick patches, dome ribs, and a finial. | Details are chunky and low-poly so they remain visible at normal play zoom and do not create fragile raycast surfaces. |
| Terrain | The board sits on layered irregular limestone/basalt terrain with cracks, border rails, entry steps, pots, and plants. | Vegetation is restrained and kept outside selectable footprints. |
| Lighting and atmosphere | Warm key, cool fill, rim, soft shadows, ACES tone mapping, sea, fog, and a custom sky establish a bright Cycladic atmosphere. | Water is a stable stylized plane rather than the concept's photoreal waves. |
| Workers | Cylinder placeholders are replaced by a scarfed builder and curly-haired architect, each available in cobalt/cream and graphite/sand-gold. | The runtime uses a more geometric 2.4-head tabletop style, simplified fingers, and enlarged tools for 65–90 px readability. |
| Interaction readability | Placement, move, build, hover, selected ring, and building highlights remain visible across limestone, workers, and detailed geometry. | Highlight colors intentionally exceed the naturalistic concept saturation. |
| Responsive behavior | Desktop preserves close architectural/worker detail; 390×844 fits the full rotation-safe island without horizontal overflow and still shows roles, palettes, and buildings. | Mobile starts farther away so the whole island remains tappable and rotation-safe. |

Overall result: the game now reads as a stylized sunlit Santorini diorama rather than a generic grid, while engine state, click targets, exact stacks, and performance budgets remain intact.
