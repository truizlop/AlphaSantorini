# Santorini browser and build QA

Final automated checks:

```text
npm exec tsc -- --noEmit
PASS

npm run build
PASS (Vite 5.4.21)

validate_sculpt_spec.py santorini-worker-sculpt-spec.json --strict
PASS

attachment_anchor.py santorini-worker-sculpt-spec.json
PASS: 3 attachments, 0 errors, 0 warnings

check_part_coverage.py
PASS: 24 specified, 25 built including utility root, 0 errors, 0 warnings
```

Browser verification at 1280×720 and 390×844 covered local-page identity, canvas presence, loading dismissal, two player placements, two AI placements, worker selection, selection ring, legal movement, legal building, AI response, detailed building hit proxies, drag rotation, wheel zoom, and responsive overflow. The mobile document reported `scrollWidth = 390` at a 390-pixel viewport.

The post-audit rerun again completed placement, proxy-based worker selection, movement, building, and AI response. The isolated worker route reported exactly one canvas (the game scene is not booted behind it), truthful rendered bounds, shared-versus-role manifest attribution, 4,449/4,456 triangles, and 28/23 visible meshes for builder/architect respectively.

The only browser-console issue is the existing ONNX Runtime WASM warning `Unknown CPU vendor` inside the browser sandbox; inference sessions still initialize successfully and AI moves complete. Vite also emits its existing production chunk-size warning because the ONNX/WebAssembly application bundle exceeds 500 kB.
