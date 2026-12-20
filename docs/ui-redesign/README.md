# Santorini UI and browser checks

The island is the play surface. The stone rim carries A–E and 1–5, each roof edge has one to three blue inlays for its height, and the two players use opposite pairs of corners for their latest destination and build. The board remains visible at game over.

The captures are local files only and are excluded from the repository. Paths below are relative to `docs/ui-redesign/`.

## Edge-to-edge play and How to play

On the folded iOS 27.2 Duo simulator, Safari reported a 382 × 580 point page inside a 466 × 678 point window. Its largest viewport height was about 618 points and the safe insets were zero. The game now draws the sea across the window. Matching padding keeps the camera centered on the same playable area. The turn strip stays inside the page, above the toolbar. On the unfolded Home Screen app the controls return to the rail, with water visible beyond it under the status column.

An early version of the wider canvas caused the Home Screen app to scale down to 82% on refolding. Setting `shrink-to-fit=no` kept the scale at 100% through both hinge transitions. Positioning the dialog and its backdrop relative to the document kept the sea visible under the side controls even when [refolding with the guide open](edges-after-duo-standalone-guide-refold.png).

The launch image, page and browser tint share the same sea color. The installed app paints the loading screen before setting up WebGL. In cold-launch recordings on both simulators this removed the white flash as the splash screen faded.

| View | Before, `2a554d4` | After |
| --- | --- | --- |
| Folded Safari | [Light](edges-before-duo-safari.png) · [Dark](edges-before-duo-dark.png) | [Light](edges-after-duo-safari.png) · [Dark](edges-after-duo-dark.png) |
| Collapsed toolbar | [Hide Toolbar](edges-before-duo-toolbar-hidden.png) · [Scroll](edges-before-duo-scrolled.png) | [Hide Toolbar](edges-after-duo-toolbar-hidden.png) · [Scroll](edges-after-duo-scrolled.png) |
| Unfolded Safari | [Board](edges-before-duo-open-safari.png) | [Board](edges-after-duo-open-safari.png) · [Guide](edges-after-duo-open-guide.png) |
| Folded Home Screen app | [Board](edges-before-duo-standalone.png) | [Board](edges-after-duo-standalone.png) · [After refolding](edges-after-duo-standalone-refold.png) |
| Unfolded Home Screen app | [Board](edges-before-duo-open-standalone.png) | [Board](edges-after-duo-open-standalone.png) · [Guide](edges-after-duo-standalone-guide-unfold.png) |
| iPhone 14 | [Safari](edges-before-iphone14.png) | [Safari](edges-after-iphone14.png) · [Guide](edges-after-iphone14-guide.png) · [Home Screen](edges-after-iphone14-standalone.png) |
| Desktop at 1440 × 900 | [Board](edges-before-desktop.png) · [Rules](edges-before-desktop-rules.png) | [Board](edges-after-desktop.png) · [Guide](edges-after-desktop-rules.png) |

The game locks page scrolling while playing. The Hide Toolbar captures use Safari’s menu on the game itself. For the scroll comparison a temporary test page added a scroll range and held the same board at the top. A real upward swipe collapsed Safari’s toolbar, expanding the usable height to 618 points. Neither build needed a test mode. The reported pale band at the top did not reproduce on the simulator. The scene has no sky or fog overlay. Actual hardware still needs a check for system tint, status-bar blur and launch timing.

### Visual guide

Open **How to play** from the rail or **Menu**. Swipe horizontally, tap **Back** or **Next**, or use the left and right arrow keys. Home and End jump to the first and last steps. Escape closes the guide. The [old rules](edges-before-duo-rules.png) are now five close-ups, also available in the [desktop dialog](edges-after-desktop-rules.png).

Run `npm run guide` from `web/` with Chrome installed to regenerate the 900 × 540 WebPs in `web/public/assets/guide/`. The script uses the game’s three.js scene, workers, buildings and markers. The service worker precaches all five images, **309,360 bytes** in total.

| Image | Bytes | Folded guide |
| --- | ---: | --- |
| `place.webp` | 65,508 | [Place](edges-after-duo-guide-place.png) |
| `move.webp` | 59,942 | [Move](edges-after-duo-guide-move.png) |
| `build.webp` | 64,172 | [Build](edges-after-duo-guide-build.png) |
| `dome.webp` | 57,796 | [Dome](edges-after-duo-guide-dome.png) |
| `win.webp` | 61,942 | [Win](edges-after-duo-guide-win.png) |

With [C3 pending](edges-after-duo-menu.png), I swiped through the guide, opened and closed the Duo hinge, then returned to the [same preview](edges-after-duo-fold-back.png). Confirming placed the worker and the [neural opponent replied](edges-after-duo-reply.png). The installed app also kept the [preview](edges-after-duo-standalone-pending.png) and accepted [the move](edges-after-duo-standalone-reply.png).

For an offline check I stopped the local server and verified that it refused connections. I terminated the installed Duo app, relaunched it from the Home Screen, and opened [all five steps](edges-after-duo-offline-guide.png). After I confirmed C3 the [neural AI placed a worker at C2](edges-after-duo-offline-reply.png).

`npm run build` and the four WebKit tests in `npm run test:ui` passed. The tests also passed with the full model in a temporary build. They include touch targets near both sides, a live fold with the guide open, keyboard and pointer navigation, and decoding all five images and playing a turn with the server stopped.

## Phone layout and Safari AI

On phones, one strip shows the turn and phase. A provisional action adds the target and confirmation controls. The menu holds side, difficulty, rules, move history, view reset, new game and AI status. An amber dot on Menu signals degraded search. On wider screens the same controls return to the rail. The camera fits the projected rim and a worker on a level-three corner inside the safe area clear of the controls.

The comparison uses the [deployed site](https://truizlop.github.io/AlphaSantorini/) at `1a7a95e` and a production build on the same subpath without COOP or COEP headers. Both used the same 37,903,222-byte weights. Canvas height is a percentage of the web viewport, excluding Safari and system controls. Grid width is the approximate horizontal span of the four projected grass corners at the default camera in CSS pixels. The stone rim and cliffs are excluded.

| View and usable viewport | Canvas height | Grid width | Before | After |
| --- | ---: | ---: | --- | --- |
| Duo folded, Safari with the reported model error, 382 × 580 | 35.3% → 100% | 150 → 335 | [Before](phone-before-duo-safari-baseline.png) | [After](phone-after-duo-safari.png) |
| Duo folded, Safari with the model available, 382 × 580 | 40.3% → 100% | 171 → 335 | [Before](phone-before-duo-safari.png) | [After](phone-after-duo-safari.png) |
| Duo folded, Home Screen, 382 × 678 | 43.9% → 100% | 218 → 335 | [Before](phone-before-duo-standalone.png) | [After](phone-after-duo-standalone.png) |
| Duo unfolded, Safari, 951 × 585 | 100% → 100% | 442 → 455 | [Before](phone-before-duo-open-safari.png) | [After](phone-after-duo-open-safari.png) |
| Duo unfolded, Home Screen, 867 × 669 | 100% → 100% | 395 → 519 | [Before](phone-before-duo-open-standalone.png) | [After](phone-after-duo-open-standalone.png) |
| iPhone 14, Safari, 390 × 699 on a 390 × 844 screen | 50.4% → 100% | 258 → 342 | [Before](phone-before-iphone14-safari.png) | [After](phone-after-iphone14-safari.png) |
| WebKit, 390 × 844 | 49.4% → 100% | 270 → 342 | [Before](phone-before-iphone.png) | [After](phone-after-iphone.png) |
| WebKit, 844 × 390 | 100% → 100% | 302 → 389 | [Before](phone-before-landscape.png) | [After](phone-after-landscape.png) |
| Chrome, 1440 × 900 | 100% → 100% | 697 → 742 | [Before](phone-before-desktop.png) | [After](phone-after-desktop.png) |

### Why the neural opponent failed

On the iOS 27.2 Duo simulator, Safari reproduced the deployed site's intermittent fallback on a return visit. A diagnostic copy of the deployed build read all 37,903,222 bytes from Cache Storage, then failed before inference with `RangeError: Out of memory`. ONNX Runtime Web 1.23.2's bundled loader requested a shared WebAssembly memory with a 16 MiB initial size and a **4 GiB maximum** even with [one inference thread](https://onnxruntime.ai/docs/tutorials/web/env-flags-and-session-options.html). In five failing launches, retrying just that allocation in the same worker with a **512 MiB maximum** succeeded and the session loaded. The maximum is a reservation limit, separate from the model size and initial allocation.

`web/vite.config.ts` limits only that loader in development and production. The version is pinned and the transform rejects a changed allocation expression. Swift memory, SIMD, search, rules and model bytes are unchanged. The fixed worker reported `crossOriginIsolated === false` and `typeof SharedArrayBuffer === "undefined"` on one fresh download and two cache hits. All three loaded and the first evaluation after C3 returned a value of −0.5485. The uninstrumented build showed [Neural AI ready](phone-after-duo-neural.png) and [the C4 reply](phone-after-duo-reply.png). A separate iPhone 14 test interrupted the download, then used Retry AI to [recover](phone-after-iphone14-recovered.png) from [baseline](phone-after-iphone14-interrupted.png) with the C3 preview intact.

### Verification

The native captures used iOS 27.2 Simulator, Safari and Share → Add to Home Screen. Opening the [Duo hinge](https://github.com/artemnovichkov/hinge) with the menu open preserved the [C3 preview](phone-after-duo-preview.png) on the [unfolded display](phone-after-duo-open-preview.png). Folding back and confirming produced an [AI turn](phone-after-duo-thinking.png) and a reply. Physical device memory pressure, thermals and delivery over the user's mobile network still need hardware verification.

`npm run build` and all three WebKit tests in `npm run test:ui` passed. The suite passed both with the Git LFS pointer and with the full production weights in a disposable copy. It covers both outer files by touch, a mid-preview fold, retry, a reload without isolation headers and an offline game with the preview server stopped. A separate 24-size WebKit sweep checked safe areas, targets and camera bounds. Saved legal games exercised the [late board](phone-after-midgame.png), [result](phone-after-result.png) and Play again.

## Earlier redesign comparison

The remaining captures and performance measurements document the earlier redesign, before the phone layout above.

| Position | Original | Redesign |
| --- | --- | --- |
| 1440 × 900 · opening | [Before](before-1440x900-default.png) | [After](after-1440x900-default.png) |
| 1440 × 900 · level 3 and dome | [Before](before-1440x900-midgame.png) | [After](after-1440x900-midgame.png) |
| 1440 × 900 · AI win | [Before](before-1440x900-win.png) | [After](after-1440x900-win.png) |
| 390 × 844 · opening | [Before](before-390x844-default.png) | [After](after-390x844-default.png) |
| 390 × 844 · level 3 and dome | [Before](before-390x844-midgame.png) | [After](after-390x844-midgame.png) |
| 390 × 844 · AI win | [Before](before-390x844-win.png) | [After](after-390x844-win.png) |

The original Chrome run used `77f889b` and the model-backed Easy opponent. To compare the same positions, an external Playwright harness replayed its action IDs through the redesigned controller with automatic replies paused. Each ID had to pass the WASM legal-action check. Action 18 leaves a dome at B3 and level 3 at C3. Action 26 wins at C5. This replay is separate from the live games below. The application contains no fixture mode.

```text
16 12 8 13 57 50 129 39 103 116 50 110 145 114 97 29 140 60
27 60 37 52 133 121 121 60
```

The [move preview](chrome-move-1440x900.png) and [dome preview](chrome-dome-1440x900.png) show actual mouse hover after action 20. The [human win](chrome-coral-win-390x844.png) replays the position as Coral and selects B5 → C5 with the mouse.

## Fold and touch evidence

The five WebKit views show the same uncommitted A4 build after B2 → A3. The first tap previews the piece and names the square and resulting level. Tap again or use **Confirm** to commit. **Cancel** backs out one step. A worker selection needs one tap. Drag to orbit and tilt, pinch or scroll to zoom, and use the reset control to return home.

| WebKit view | Capture |
| --- | --- |
| Folded portrait | [390 × 844](webkit-folded-390x844.png) |
| Folded landscape | [844 × 390](webkit-folded-844x390.png) |
| Unfolded portrait | [768 × 1024](webkit-unfolded-768x1024.png) |
| Unfolded landscape | [1024 × 768](webkit-unfolded-1024x768.png) |
| Square | [820 × 820](webkit-square-820x820.png) |
| AI opening after a side switch | [844 × 390](webkit-opponent-first.png) |
| End of the 16-action touch game, opened to desktop size | [1440 × 900](webkit-live-1440x900.png) |

- Playwright WebKit used a mobile viewport, touch input and a 3× device scale. The test resized from 768 × 1024 to 1024 × 768 during a 240 ms worker hop. Separate resizes occurred with a destination or build preview pinned and during model search. Selection, provisional moves, history and the eventual AI response survived on the same page. Canceling twice, building, opening history, switching sides and restarting during search also passed.
- A separate instrumented run sampled the first WebGL draw after seven resizes. The camera and drawing buffer matched the new aspect and each sample near the center contained scene color. The resize event to draw submission took 0.6–15.9 ms in that run. This measures JavaScript submission time, excluding display latency.
- A 20-size WebKit sweep from 320 × 568 to 1440 × 900 simulated safe insets including 59 px at the top and 34 px at the bottom in portrait. It passed with model and baseline AI. Checks included board bounds, control hit testing, 44 px minimum controls, select text, overflow and camera aspect. Projected cells can be closer than 44 px. Touch picking expands legal hits and uses screen distance to resolve overlaps.
- Chrome touch events exercised one-finger orbit and two-finger pinch without scrolling or zooming the page. A 3× → 1.5× → 3× density switch at constant CSS size verified live buffer resizing. Reduced motion stops idle rendering and skips animations.
- With the board focused, use arrow keys or a coordinate such as C3, then Enter or Space. Escape steps back or finishes motion, R or Home resets the view, and +/− zoom.

## Build and verification

From the repository root, with the supplied `web/public/wasm/` package present, run

```sh
cd web
npm ci
npm run build
npx playwright install webkit
npm run test:ui
```

- `npm run build` runs TypeScript with `--noEmit` followed by Vite. Both passed. Vite reports a size advisory for the main Three.js bundle, 708 kB minified and 190 kB gzipped.
- `npm run test:ui` passed against a local production preview. It checks WebKit touch preview, confirmation, changing insets and orientation, AI replies, occupied placement, illegal build, cancel, a build on the vacated square, move history, control bounds, WebGL context and console errors.
- Live Easy games used the repository's ONNX weights. Chrome played through the Vite dev server via mouse clicks. WebKit completed 48 actions on a production build served under `/AlphaSantorini/` using keyboard input alone. The AI won with D4 → E4. Play again started a fresh history. Both browsers loaded the production subpath and `?worker-showcase`. No browser console errors or unhandled page exceptions occurred during these games.
- This checkout had a 133-byte Git LFS pointer. The test server or browser route supplied the exact 37,903,222-byte file separately, verified against the pointer's SHA-256 `0da06afc704da13b00fd145f67f6a782ea9c501d93f5fc52ea5ab245c35b9ae4`. The tracked file is unchanged. With the pointer alone the UI reports baseline MCTS and logs a warning. Use Git LFS to populate the model for neural play.

### Frame measurements

Apple M5 Max, GPU-backed headless Chrome 159 and Playwright WebKit 26.6. Five-second runs counted Three.js rendered frames at the 18-action position after warm-up. The desktop drawing buffer was 1807 × 1549 at a requested 2× scale. The phone used 780 × 833 at a requested 3× scale.

| Browser and CSS viewport | Still camera | Continuous orbit | Orbit p95 RAF interval |
| --- | ---: | ---: | ---: |
| Chrome · 1440 × 900 | 60.00 fps | 60.00 fps | 16.67 ms |
| WebKit · 1440 × 900 | 59.97 fps | 59.19 fps | 19.12 ms |
| WebKit · 390 × 844 | 29.50 fps | 58.78 fps | 19.22 ms |

The phone intentionally draws ambient water at 30 Hz and requests display cadence during interaction. A second mobile WebKit sample measured 30.10 fps idle and 53.17 fps orbiting. At the matched midgame, the main render went from 293 to 29 draw calls, with 183,786 triangles in the new scene. This count excludes shadow passes.

During the 36-action Chrome game, 4,322 animation frame samples averaged 59.89 fps, with a 16.67 ms p95. Two gaps exceeded 40 ms, at 50 and 116.7 ms, both during an AI search after motion ended. A busier 30-action run averaged 57.46 fps with a 450 ms maximum. The original main-thread search had gaps up to 1.9 seconds on Easy.

Two complete WebKit touch games reached the win screen without losing a selection or action. A 28-action game with 25 viewport changes averaged 55.49 Hz in animation callbacks. A 16-action game with 13 changes averaged 53.89 Hz. The longest gaps were 1.27 s and 708 ms, both during AI searches after the pieces settled. During active motion the longest sampled interval was 69.8 ms. Whole-game samples include the test driver's move selection and viewport changes.

**Limits.** These earlier performance runs used desktop WebKit with viewport and input emulation. The later Safari checks above used iOS Simulator. Neither measures sustained performance on a physical iPhone.

## Implementation notes

I kept the architectural kit and articulated worker structure from `45c715b`. The scene uses the supplied meshes, original geometry and locally generated textures. The game rules, Swift/WASM build, MCTS algorithm, inference math, difficulty settings and trained weights are unchanged.

Paths in this table are relative to `web/` unless otherwise marked.

| File | Change |
| --- | --- |
| `index.html` | Semantic status and controls, rules, move list, side-switch confirmation, loading recovery and full-bleed safe-area viewport. |
| `src/styles.css` | Warm paper, ink, blue and coral. Newsreader titles, DM Sans data, fine rules, keyboard focus and reduced motion. A side rail fits wide and square windows. Phones use a turn strip and a menu sheet. |
| `src/main.ts` | Prepare the scene and engine together, enable input when ready, preserve the worker showcase and offer retry on startup failure. |
| `src/ui/hud.ts` | Turn, phase, target height, errors, model availability, result and a single move list shared by the rail and full history dialog. |
| `src/game/controller.ts` | Derive targets from legal actions, keep a reversible worker move until the build commits, preserve each player's last action and discard replies from canceled searches. |
| `src/game/search.worker.ts` | Reconstruct the position from action IDs in a separate WASM instance and call the existing search off the main thread. Release replay handles and send the chosen ID back for validation. |
| `src/engine/wasmBridge.ts` | Load the generated package in either the page or worker, without a window-only import map. |
| `src/ai/onnx.ts` | Load the installed WASM backend locally, recognize the small LFS pointer before inference, and keep runtime errors visible. |
| `vite.config.ts` | Resolve the local package and WASM assets, emit the worker beside the HTML for relative deployments, and use matching isolation headers for dev and preview. |
| `package.json`, `package-lock.json` | Local WASM dependency, two bundled typefaces, Playwright, TypeScript build gate and UI test command. |
| `src/ui/scene.ts` | ACES, sRGB, PMREM room light, sky and warm sun, contact shadows, depth-aware picking, keyboard, 240 ms height-aware hops and 206 ms drops with a settle. ResizeObserver, visual viewport and density checks repaint the same canvas without resetting motion or state. |
| `src/ui/island.ts` | Grass tiles, numbered limestone rim, layered cliffs, cypresses, flowering vines, steps, timber landing and skiff. |
| `src/ui/sea.ts` | A distance texture follows the rock outline. Animated shallow water, caustics, foam and glints share a shader. |
| `src/ui/materials.ts` | Seeded noise, grass and stucco textures, merged colored meshes and reusable instancing helpers. |
| `src/ui/sceneAssets.ts` | White tiers with recessed doors, shutters, worn roof borders, level inlays, ribbed blue domes and preview geometry. Four instanced tower batches and one baked mesh per worker. |
| `src/ui/workerModel.ts` | Raised faces, hair, headwear, cloth folds, sashes, sandals, tools and distinct blue and coral silhouettes on colored bases. |
| `src/ui/workerShowcase.ts` | Refit the existing four-model viewer on resize and use the game typography. |
| `src/ui/markers.ts` | Legal placement pips, worker rings, blue move dots, gold build crosses, winning arrows, separate corner marks, focus and rejection. |
| `src/ui/orbit.ts` | Bounded tilt and zoom, pointer capture, multitouch, keyboard orientation and a victory camera that checks sightlines to the workers. |
| `public/assets/summit.svg`, `public/favicon.svg` | Original rule illustration and favicon (a small-size simplification of the app icon). |
| `public/assets/font-licenses.txt` | Copyright notices and SIL Open Font License for the bundled fonts. |
| `tests/board.mjs` | Production WebKit regression using real DOM, keyboard and touch events. |
| `../README.md` | Updated web setup, model fallback and browser test instructions. |
| `../docs/ui-redesign/` | This report and the linked browser captures. |

### Choices made during testing

- An early toolbar covered the quay in small windows. The phone strip now sits below the board in portrait and beside it in wide, short windows. Pinch adjusts zoom and Reset view is in the menu.
- A low, fixed victory shot could hide a worker behind a tower. The camera now checks both screen shapes and climbs only when necessary. Four recorded finishes across five sizes kept all four worker heads in frame and pickable.
- Disabling depth writes on the translucent dome let the inner white drum wash out the preview. Keeping depth writes restored the cobalt cap.
- Contact shading, painted occlusion and a cached sun shadow preserved the edge detail without a full-screen SSAO or bloom pass. Mesh uploads and shader preparation happen during startup. The desktop buffer is capped at 2.8 megapixels with a 2048² shadow map. Touch, narrow and high-density views use a 1.55 megapixel budget and 1024² shadows.
- Lowering desktop resolution did not consistently improve WebKit frame pacing in repeated trials. I kept the higher-quality cap and corrected the idle water clock to avoid skipping extra frames when browser callbacks run late.
