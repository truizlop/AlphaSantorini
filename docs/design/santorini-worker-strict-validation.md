# Santorini worker sculpt-spec validation

The admitted turnaround is a generated, flat-color design sheet intended for a 65–90 px game piece. Material projection was deliberately skipped because it would encode sheet lighting and background color instead of useful surface evidence. The sculpt spec therefore wires every component to an explicit procedural scalar-PBR material, with independent team palettes and local seam/cavity response.

Validated on 2026-08-06 with the img2threejs schema 2.1 validator:

```text
/opt/homebrew/bin/python3.12 forge/stage2_spec/validate_sculpt_spec.py docs/design/santorini-worker-sculpt-spec.json
PASS

/opt/homebrew/bin/python3.12 forge/stage2_spec/validate_sculpt_spec.py docs/design/santorini-worker-sculpt-spec.json --strict
PASS
```

The contract fixes the foot-plane pivot, 0.68-unit height, 0.46-unit maximum footprint, 2.4-head stylized anatomy, semantic component hierarchy, two deterministic repetition systems, action metadata, explicit attachment overlap, and the distinct scarf/trowel versus hair/scroll silhouettes.
