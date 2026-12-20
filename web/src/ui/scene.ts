import * as THREE from "three";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import { BOARD_SIZE } from "../game/actions";
import { createIsland } from "./island";
import { Markers, type BoardView } from "./markers";
import { surfaceTexture } from "./materials";
import { Orbit } from "./orbit";
import { createPawn, LEVEL_HEIGHT, position, support, Towers, WIDTH, workerKey } from "./sceneAssets";
import { createSea, WATER_Y } from "./sea";

interface BoardInput {
  activate: (index: number, touch: boolean) => void;
  preview: (index: number | null) => void;
  cancel: () => void;
}

type Animation = { start: number; duration: number; draw: (t: number) => void };
type Hit = { box: THREE.Box3; index: number };

export class BoardScene {
  private scene = new THREE.Scene();
  private renderer = new THREE.WebGLRenderer({ antialias: true });
  private orbit: Orbit;
  private sun = new THREE.DirectionalLight(0xffedcd, 2.85);
  private reduced = matchMedia("(prefers-reduced-motion: reduce)");
  private mobile = matchMedia("(pointer: coarse)");
  private markers = new Markers();
  private pawns = new Map<string, THREE.Mesh>();
  private ghost = new THREE.Mesh(undefined, new THREE.MeshStandardMaterial({
    transparent: true, opacity: 0.59, vertexColors: true, roughness: 0.73,
  }));
  private sea: ReturnType<typeof createSea>;
  private boat: THREE.Mesh;
  private towers!: Towers;
  private view?: BoardView;
  private animations: Animation[] = [];
  private focus: number | null = null;
  private invalid: number | null = null;
  private rejectTimer?: number;
  private ray = new THREE.Raycaster();
  private hits: Hit[] = [];
  private previousFrame = 0;
  private waterDeadline = 0;
  private viewport = { width: 0, height: 0, dpr: 0, left: 0, top: 0, right: 0, bottom: 0 };
  private density = window.devicePixelRatio;
  private lowPower = false;
  private dirty = true;
  readonly ready: Promise<void>;

  constructor(private container: HTMLElement, private input: BoardInput) {
    const { renderer } = this;
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.autoUpdate = false;
    renderer.shadowMap.type = THREE.PCFShadowMap;
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 0.96;
    renderer.setClearColor(0x196588);

    const canvas = renderer.domElement;
    canvas.tabIndex = 0;
    canvas.setAttribute("role", "application");
    canvas.setAttribute("aria-label", "Santorini board. Arrow keys move the cursor, Enter chooses a tile, Escape goes back.");
    this.container.append(canvas);
    this.orbit = new Orbit(canvas, (x, y) => this.hover(x, y), () => this.input.preview(null), (x, y, touch) => {
      const index = this.pick(x, y, touch);
      if (index !== null) this.input.activate(index, touch);
    });
    this.lighting();
    const stucco = surfaceTexture();
    const { land, shore, boat } = createIsland(stucco);
    this.boat = boat;
    this.sea = createSea(shore);
    this.scene.add(this.sea, land, this.markers);
    for (const player of ["one", "two"] as const) {
      for (const id of ["one", "two"] as const) {
        const pawn = createPawn(player, id);
        this.pawns.set(pawn.name, pawn);
        this.scene.add(pawn);
      }
    }
    this.ghost.visible = false;
    this.ghost.renderOrder = 5;
    this.scene.add(this.ghost);
    this.bindControls(canvas);
    this.resize();
    this.ready = this.prepare(stucco);
  }

  private async prepare(stucco: THREE.Texture): Promise<void> {
    this.towers = await Towers.create(stucco);
    this.scene.add(this.towers);
    await this.renderer.compileAsync(this.scene, this.orbit.camera);
    // Upload the meshes once behind the loading screen, including the
    // workers and all four pieces that would otherwise first appear on tap.
    this.pawns.forEach(pawn => { pawn.visible = true; });
    this.towers.previews.forEach(mesh => { mesh.visible = true; });
    this.renderer.shadowMap.needsUpdate = true;
    this.renderer.render(this.scene, this.orbit.camera);
    this.towers.preview(null);
    this.pawns.forEach(pawn => { pawn.visible = false; });
    this.renderer.shadowMap.needsUpdate = true;
    this.renderer.render(this.scene, this.orbit.camera);
    this.renderer.setAnimationLoop(this.frame);
  }

  private lighting(): void {
    const pmrem = new THREE.PMREMGenerator(this.renderer);
    const room = new RoomEnvironment();
    this.scene.environment = pmrem.fromScene(room, 0.03).texture;
    this.scene.environmentIntensity = 0.21;
    room.dispose();
    pmrem.dispose();
    const sky = new THREE.HemisphereLight(0xd8efff, 0xffc895, 0.95);
    const bounce = new THREE.DirectionalLight(0x9acfef, 0.55);
    bounce.position.set(1, 3, -6);
    this.sun.position.set(-6.3, 8.2, 3.1);
    this.sun.castShadow = true;
    const shadow = this.sun.shadow;
    shadow.bias = -0.00014;
    shadow.normalBias = 0.009;
    Object.assign(shadow.camera, { left: -4.7, right: 4.7, top: 4.8, bottom: -4.8, near: 3, far: 18 });
    shadow.camera.updateProjectionMatrix();
    this.scene.add(this.sun, sky, bounce);
  }

  private bindControls(canvas: HTMLCanvasElement): void {
    new ResizeObserver(this.resize).observe(this.container);
    window.addEventListener("resize", this.resize);
    window.visualViewport?.addEventListener("resize", this.resize);
    this.mobile.addEventListener("change", this.resize);
    canvas.addEventListener("webglcontextrestored", () => {
      this.dirty = true;
      this.renderer.shadowMap.needsUpdate = true;
    });
    canvas.addEventListener("keydown", event => this.key(event));
    canvas.addEventListener("focus", () => {
      if (this.view && canvas.matches(":focus-visible")) this.input.preview(this.view.targets.keys().next().value ?? 12);
    });
    canvas.addEventListener("blur", () => this.input.preview(null));
    document.getElementById("reset-view")!.addEventListener("click", () => this.orbit.reset());
    document.getElementById("zoom-in")!.addEventListener("click", () => this.orbit.zoom(1.15));
    document.getElementById("zoom-out")!.addEventListener("click", () => this.orbit.zoom(1 / 1.15));
  }

  private resize = (): void => {
    this.density = window.devicePixelRatio;
    // On touch displays Safari can paint beyond even 100lvh and 100vw.
    // The part behind its controls isn't reported as a safe-area inset.
    const surface = document.documentElement.style;
    surface.setProperty("--window-width", this.mobile.matches ? `${window.outerWidth}px` : "100vw");
    surface.setProperty("--window-height", this.mobile.matches ? `${window.outerHeight}px` : "100dvh");
    this.container.classList.toggle("side-chrome", this.mobile.matches && window.outerWidth > window.innerWidth);
    const { width, height } = this.container.getBoundingClientRect();
    if (!width || !height) return;
    const style = getComputedStyle(this.container);
    const left = parseFloat(style.paddingLeft);
    const top = parseFloat(style.paddingTop);
    const right = parseFloat(style.paddingRight);
    const bottom = parseFloat(style.paddingBottom);
    if (width <= left + right || height <= top + bottom) return;
    this.lowPower = this.mobile.matches || width < 600 || this.density > 2;
    const dpr = Math.min(this.density, this.lowPower ? 2 : 1.75,
      Math.sqrt((this.lowPower ? 1550000 : 2800000) / (width * height)));
    const shadow = this.sun.shadow;
    const resolution = this.lowPower ? 1024 : 2048;
    const previous = this.viewport;
    if (previous.width === width && previous.height === height && previous.dpr === dpr &&
      previous.left === left && previous.right === right && previous.top === top &&
      previous.bottom === bottom && shadow.mapSize.width === resolution) return;
    this.viewport = { width, height, dpr, left, top, right, bottom };
    if (shadow.mapSize.width !== resolution) {
      shadow.mapSize.set(resolution, resolution);
      shadow.radius = resolution / 570;
      shadow.map?.dispose();
      shadow.map = null;
      this.renderer.shadowMap.needsUpdate = true;
    }
    this.orbit.resize(this.viewport);
    this.renderer.setDrawingBufferSize(width, height, dpr);
    // A resize clears the WebGL drawing buffer. Repaint in the same frame,
    // preserving the current interpolation, selection and user camera offsets.
    this.renderer.render(this.scene, this.orbit.camera);
    this.dirty = true;
  };

  private key(event: KeyboardEvent): void {
    if (event.metaKey || event.ctrlKey || event.altKey || !this.view) return;
    let target = this.focus ?? this.view.selected ?? this.view.targets.keys().next().value ?? 12;
    const { key } = event;
    if (key.startsWith("Arrow")) {
      const [dr, dc] = this.orbit.boardDirection(
        Number(key === "ArrowRight") - Number(key === "ArrowLeft"),
        Number(key === "ArrowDown") - Number(key === "ArrowUp"),
      );
      const row = THREE.MathUtils.clamp(Math.floor(target / BOARD_SIZE) + dr, 0, BOARD_SIZE - 1);
      const col = THREE.MathUtils.clamp(target % BOARD_SIZE + dc, 0, BOARD_SIZE - 1);
      target = row * BOARD_SIZE + col;
    } else if (key === "Enter" || key === " ") {
      if (!event.repeat) this.input.activate(target, false);
    } else if (key === "Escape") this.input.cancel();
    else if (key === "r" || key === "Home") this.orbit.reset();
    else if (key === "+" || key === "=") this.orbit.zoom(1.15);
    else if (key === "-") this.orbit.zoom(1 / 1.15);
    else if (/^[a-e]$/i.test(key)) target += key.toUpperCase().charCodeAt(0) - 65 - target % BOARD_SIZE;
    else if (/^[1-5]$/.test(key)) target = (BOARD_SIZE - Number(key)) * BOARD_SIZE + target % BOARD_SIZE;
    else return;
    event.preventDefault();
    event.stopPropagation();
    if (key.startsWith("Arrow") || /^[a-e1-5]$/i.test(key)) this.input.preview(target);
  }

  private rebuildHits(view: BoardView): void {
    this.hits = [];
    const size = new THREE.Vector3();
    const center = new THREE.Vector3();
    const add = (index: number, y: number, width: number, height: number) => {
      center.set(index % BOARD_SIZE - 2, y + height / 2, Math.floor(index / BOARD_SIZE) - 2);
      this.hits.push({ index, box: new THREE.Box3().setFromCenterAndSize(center, size.set(width, height, width)) });
    };
    view.summary.boardHeights.forEach((height, index) => {
      add(index, 0, 1, support(0));
      for (let level = 1; level <= height; level++) {
        add(index, support(level - 1), WIDTH[Math.min(3, level)], level === 4 ? 0.42 : LEVEL_HEIGHT);
      }
    });
    for (const { row, col } of view.summary.workers) {
      const index = row * BOARD_SIZE + col;
      add(index, support(view.summary.boardHeights[index]), 0.5, 0.86);
    }
  }

  private hitCell(ray: THREE.Ray): number | null {
    const contact = new THREE.Vector3();
    let closest = Infinity;
    let index: number | null = null;
    for (const hit of this.hits) {
      if (!ray.intersectBox(hit.box, contact)) continue;
      const d = ray.origin.distanceToSquared(contact);
      if (d >= closest) continue;
      closest = d;
      index = hit.index;
    }
    return index;
  }

  private pick(x: number, y: number, touch = false): number | null {
    const rect = this.container.getBoundingClientRect();
    const point = new THREE.Vector2((x - rect.left) / rect.width * 2 - 1, 1 - (y - rect.top) / rect.height * 2);
    this.ray.setFromCamera(point, this.orbit.camera);
    let index = this.hitCell(this.ray.ray);
    if (!touch || !this.view || (index !== null && this.view.targets.has(index))) return index;
    // At the far edge a foreshortened roof can be much smaller than a finger.
    // Expand each legal hit area to 44 CSS px, breaking ties by screen distance.
    let nearest = Infinity;
    for (const [cell, action] of this.view.targets) {
      const center = position(cell, this.view.summary.boardHeights[cell]);
      if (action === "select") center.y += 0.32;
      center.project(this.orbit.camera);
      const dx = (point.x - center.x) * rect.width / 2;
      const dy = (point.y - center.y) * rect.height / 2;
      const distance = dx * dx + dy * dy;
      if (Math.max(Math.abs(dx), Math.abs(dy)) <= 22 && distance < nearest) {
        nearest = distance;
        index = cell;
      }
    }
    return index;
  }

  private hover(x: number, y: number): void {
    const index = this.pick(x, y);
    const legal = index !== null && this.view?.targets.has(index);
    this.renderer.domElement.classList.toggle("interactive", !!legal);
    this.input.preview(legal ? index : null);
  }

  get previewIndex(): number | null {
    return this.focus;
  }

  preview(index: number | null): boolean {
    if (!this.view || this.focus === index) return false;
    this.focus = index;
    this.paintMarkers();
    return true;
  }

  private paintMarkers(): void {
    if (!this.view) return;
    const { summary, targets } = this.view;
    const index = this.focus;
    const mark = index === null ? null : targets.get(index);
    this.towers.preview(mark === "build" ? index : null);
    this.ghost.visible = false;
    if (index !== null && (mark === "place" || mark === "move" || mark === "win")) {
      const pawn = [...this.pawns.values()].find(mesh =>
        mark === "place" ? !mesh.visible && mesh.name.startsWith(summary.turn) : mesh.userData.index === this.view!.selected);
      if (pawn) {
        this.ghost.geometry = pawn.geometry;
        this.ghost.position.copy(position(index, summary.boardHeights[index]));
        this.ghost.visible = true;
      }
    }
    this.markers.update(this.view, index, this.invalid);
    this.dirty = true;
  }

  reject(index: number): void {
    this.preview(null);
    this.invalid = index;
    this.paintMarkers();
    window.clearTimeout(this.rejectTimer);
    this.rejectTimer = window.setTimeout(() => {
      this.invalid = null;
      this.paintMarkers();
    }, 550);
  }

  update(view: BoardView, reset = false): void {
    this.finishMotion();
    const previous = reset ? undefined : this.view;
    if (reset) this.orbit.reset();
    this.view = view;
    this.focus = this.invalid = null;
    this.renderer.domElement.classList.remove("interactive");
    this.rebuildHits(view);
    const { boardHeights, workers } = view.summary;
    this.towers.update(boardHeights);
    let hop = false;
    this.pawns.forEach((mesh, key) => {
      const worker = workers.find(w => workerKey(w) === key);
      const wasVisible = mesh.visible;
      mesh.visible = !!worker;
      if (!worker) return;
      const index = worker.row * BOARD_SIZE + worker.col;
      const end = position(index, boardHeights[index]);
      if (previous && !wasVisible) {
        this.animate(0, 190, t => {
          mesh.position.copy(end);
          mesh.position.y += (1 - t) ** 2 * 0.54;
          mesh.scale.setScalar(1 - 0.3 * (1 - t) ** 2);
        });
      } else if (previous && mesh.userData.index !== index) {
        hop = true;
        const start = mesh.position.clone();
        const rise = Math.abs(start.y - end.y);
        this.animate(0, 240, t => {
          mesh.position.lerpVectors(start, end, t * t * (3 - 2 * t));
          mesh.position.y = THREE.MathUtils.lerp(start.y, end.y, t) + 4 * t * (1 - t) * (0.25 + 0.48 * rise);
        });
      } else {
        mesh.position.copy(end);
      }
      mesh.userData.index = index;
    });
    if (previous && previous.summary.boardHeights !== boardHeights) {
      const built = boardHeights.findIndex((height, i) => height > previous.summary.boardHeights[i]);
      if (built !== -1) {
        this.animate(hop ? 165 : 0, 206, t => {
          const lift = t < 0 ? -4 : t < 0.76
            ? 0.47 * (1 - (t / 0.76) ** 2)
            : 0.032 * Math.sin((t - 0.76) / 0.24 * Math.PI);
          this.towers.drop(built, lift);
        });
      }
    }
    if (view.winner !== null && !this.reduced.matches) {
      const heads = workers.map(({ row, col }) => {
        const index = row * BOARD_SIZE + col;
        const head = position(index, boardHeights[index]);
        head.y += 0.63;
        return { index, head };
      });
      const ray = new THREE.Ray();
      this.orbit.celebrate(position(view.winner, boardHeights[view.winner]), eye => {
        ray.origin.copy(eye);
        return heads.every(({ index, head }) => this.hitCell(ray.lookAt(head)) === index);
      });
    }
    this.paintMarkers();
    this.renderer.shadowMap.needsUpdate = true;
  }

  private animate(delay: number, duration: number, draw: Animation["draw"]): void {
    if (this.reduced.matches) {
      draw(1);
      return;
    }
    draw(delay ? -1 : 0);
    this.animations.push({ start: performance.now() + delay, duration, draw });
  }

  finishMotion(): void {
    for (const animation of this.animations) animation.draw(1);
    this.animations.length = 0;
    this.orbit.step(0, true);
    this.renderer.shadowMap.needsUpdate = true;
    this.dirty = true;
  }

  private frame = (now: number): void => {
    if (document.hidden) return;
    // A display switch can change density without a resize or media event.
    if (this.density !== window.devicePixelRatio) this.resize();
    const elapsed = now - this.previousFrame;
    const moving = this.orbit.step(Math.min(elapsed, 50), this.reduced.matches);
    if (!moving && !this.dirty && !this.animations.length) {
      if (this.reduced.matches) return;
      if (this.lowPower) {
        // Keep a steady 30 Hz clock for the water. Restarting the timer at
        // each late RAF would skip every third frame on a jittery 60 Hz panel.
        const period = 1000 / 30;
        if (now < this.waterDeadline - 3) return;
        if (now - this.waterDeadline >= period) this.waterDeadline = now;
        this.waterDeadline += period;
      }
    } else {
      this.waterDeadline = 0;
    }
    this.previousFrame = now;
    this.dirty = false;
    if (this.animations.length) {
      this.animations = this.animations.filter(({ start, duration, draw }) => {
        if (now < start) return true;
        const t = Math.min((now - start) / duration, 1);
        draw(t);
        return t < 1;
      });
      this.renderer.shadowMap.needsUpdate = true;
    }
    if (!this.reduced.matches) {
      const t = now * 0.001;
      this.sea.material.uniforms.time.value = t;
      this.boat.position.y = WATER_Y + Math.sin(t * 1.28) * 0.011;
      this.boat.rotation.z = Math.sin(t * 1.55) * 0.036;
    }
    this.renderer.render(this.scene, this.orbit.camera);
  };
}
