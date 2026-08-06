# Santorini worker Tier-1 diagnostics

The deterministic img2threejs diagnostic was run twice, including a final run against `docs/design/qa/santorini-workers-front.jpg`. The same render is valid map-stripped evidence because the factory uses no albedo, normal, roughness, AO, or displacement maps; all PBR values are scalar.

Final measurements:

- silhouette IoU: `0.2550`
- aspect-ratio delta: `0.1291`
- scale delta: `0.0113`
- bilateral symmetry error: `0.0414`
- maximum color delta E: `25.09` (reported but not gated)

The absolute silhouette and aspect checks are not applicable to this admitted reference: the source is a 16-pose, two-role, two-palette turnaround sheet with swatches and labels, while the fixed render is a four-figure front lineup. The diagnostic compares the whole foreground masks and therefore measures layout mismatch, not worker geometry mismatch. This limitation is recorded instead of overriding or presenting the failed IoU as a passing result.

The comparable scale and symmetry measurements are healthy. Geometry validity is further covered by the reference-free four-angle tests in `santorini-worker-multi-angle-review.md`, and semantic fidelity is reviewed from the comparison sheet and actual orbit images.
