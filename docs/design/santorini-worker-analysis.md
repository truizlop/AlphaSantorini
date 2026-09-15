# Santorini worker reference analysis

Reference: `santorini-worker-turnaround.png`

Intended use: real-time browser game pieces, rendered roughly 65–90 px tall.
Suitability: **pass, stylized character reconstruction**. The sheet provides front, three-quarter, profile, and rear views for two clear humanoid targets on a neutral background. Exact human likeness, realistic anatomy, and hidden garment interiors are outside scope.

## Layered observation

1. **Identification and classification** — Two stylized Cycladic island workers presented as premium tabletop miniatures. Primary domain: `character`; compound, articulated-looking but runtime-static game pieces. Confidence `0.99`.
2. **Overall form and silhouette** — Upright bilateral figures with oversized rounded heads, short limbs, broad feet, and a compact roughly 2.4-head-unit target proportion. Worker A is identified by a wide tied headscarf and side knot; Worker B by a rounded wavy-hair crown. Both have a triangular tunic silhouette cinched at the waist.
3. **Macro → meso → micro** — Macro: root, legs, torso, arms, head. Meso: tunic, undershirt, belt, sash, hair/headscarf, sandals. Micro: eyes/brows, belt buckle, trim bands, A's trowel and pouch, B's rolled plan.
4. **Spatial relationships** — Feet overlap sandals and support the body; legs embed into the tunic hem; arms hinge from shoulder sockets and overlap the torso; hands terminate the forearms; neck embeds into torso and head; hair/scarf overlaps the upper/rear head; belt, sash, pouch, trowel, and scroll sit on or attach to the tunic/belt.
5. **Materials and surface** — Skin is warm dielectric satin (`roughness ~0.55`); cloth is matte woven-looking without visible microtexture at game scale (`~0.82`); hair is dark matte-satin (`~0.68`); leather is warm dark brown (`~0.72`); eye surfaces are glossy (`~0.18`); trowel is the only metallic accent (`metalness ~0.75`, `roughness ~0.32`).
6. **Color and finish** — Player One: medium cobalt-blue tunic/sash with warm cream trim. Player Two: charcoal/umber tunic with sand-gold trim. Shared skin is warm tan, hair deep brown, leather chestnut, and eye recesses near-black. Finishes are rounded and softly highlighted, never chrome or emissive.
7. **Identity-defining features** — A: tied cream headscarf with rear knot/tails, diagonal sash, belt pouch, small trowel. B: full wavy hair mass, short rolled sleeves, belt-mounted scroll. Both: oversized head/hands, sturdy sandals, tunic hem trim, team color readable over at least 35% of the visible silhouette.
8. **Uncertainty** — The sheet does not define inner garment thickness, sole undersides, exact facial topology, or mechanical joint deformation. Those regions are approximated as closed game-piece forms. Fine facial and cloth detail may be intentionally omitted if it aliases at final board scale.

## Quality contract

- Definition of done: both workers are immediately distinguishable from each other and from the original cylinder placeholders; team color remains readable from every board angle; their feet stay inside a 0.46-unit footprint and total height stays near 0.68 units.
- Required macro systems: head, torso, paired arms, paired legs/feet.
- Required meso systems: tunic, belt, team sash/trim, hair or scarf, hands, sandals.
- Required micro systems: simple face, A trowel+pouch, B scroll, belt buckle, garment hem.
- Required viewpoints: board hero view, rotated board view, desktop gameplay with four pieces, and mobile default framing.
- Blocking failures: detached limbs/accessories, unreadable team colors, workers wider than their tile, head/hair degenerating into flat cards, selection ring occlusion, or visual ambiguity with buildings.

## Procedural strategy

Use a named `THREE.Group` factory with base-pivoted semantic groups. Lathed cloth volumes and tapered capsules provide rounded continuous silhouettes. The head is one ellipsoid with shallow attached facial forms. Worker A uses an overlapping scarf cap plus knot/tails; Worker B uses one scalp mass plus 7 deterministic volumetric hair clumps. Accessories are separate named parts parented to belt sockets. The runtime animates the whole root, while stable shoulder/head/accessory pivots and collider metadata keep the model action-ready.
