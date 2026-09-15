# Santorini worker attachment gate

The img2threejs attachment-anchor gate initially failed because the pouch, trowel, and plan had parent/socket contracts but no explicit `attachment.anchor`. The spec was corrected to anchor `pouch-a → belt`, `trowel-a → pouch-a`, and `scroll-b → belt`; strict schema validation still passes.

Final result:

```text
attachmentCount: 3
errors: []
warnings: []
passed: true
```

The runtime builder pouch was also moved beside the trowel so the visual grouping agrees with the semantic anchor. Fresh 0°, 45°, 90°, 180°, and 270° captures show no detached or silhouette-changing attachment defect.
