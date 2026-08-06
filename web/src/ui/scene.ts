import * as THREE from "three";
import type { StateSummary } from "../engine/wasmBridge";
import { BOARD_SIZE, decodeAction, destination, tileKey } from "../game/actions";
import {
  cloneTemplate,
  loadSantoriniAssetKit,
  type SantoriniAssetKit,
} from "./sceneAssets";
import { createSantoriniWorkerModel } from "./workerModel";

const TILE_SIZE = 1;
const TILE_BASE_HEIGHT = 0.04;
const TILE_TOP_HEIGHT = 0.06;
const TILE_TOP = TILE_BASE_HEIGHT + TILE_TOP_HEIGHT;
const LEVEL_HEIGHT = 0.3;
const LEVEL_SIZES = [0.9, 0.76, 0.62];
const LEVEL_COLORS = [0xf3eee4, 0xeee7db, 0xe9dfd0];
const STONE_COLORS = [0xd9cbb4, 0xe0d3bd, 0xd2c2a8, 0xe5d8c4];
const BASALT = 0x34363a;
const LIMESTONE = 0xcdbfa6;
const AEGEAN = 0x176a8f;

export type HighlightType = "placement" | "move" | "build";

export class BoardScene {
  private container: HTMLElement;
  private scene: THREE.Scene;
  private camera: THREE.PerspectiveCamera;
  private renderer: THREE.WebGLRenderer;
  private raycaster: THREE.Raycaster;
  private pointer: THREE.Vector2;
  private boardGroup: THREE.Group;
  private islandGroup: THREE.Group;
  private terrainDetailsGroup: THREE.Group;
  private buildingHitGroup: THREE.Group;
  private buildingsGroup: THREE.Group;
  private workersGroup: THREE.Group;
  private workerHitMeshes: THREE.Mesh[] = [];
  private effectsGroup: THREE.Group;
  private tileMeshes: THREE.Mesh[] = [];
  private buildingHitMeshes: THREE.Mesh[] = [];
  private highlightMap: Map<string, HighlightType> = new Map();
  private hoverKey: string | null = null;
  private selectedWorkerKey: string | null = null;
  private onTileClick: (row: number, col: number) => void;
  private startTime = performance.now();
  private edgeGlowMat: THREE.LineBasicMaterial | null = null;
  private dragPointerId: number | null = null;
  private dragStart = new THREE.Vector2();
  private dragLast = new THREE.Vector2();
  private dragMoved = false;
  private rotationTarget = 0;
  private zoomDistance = 0;
  private zoomDirection = new THREE.Vector3();
  private zoomWasAdjusted = false;
  private assetKit: SantoriniAssetKit | null = null;
  private lastSummary: StateSummary | null = null;

  constructor(container: HTMLElement, onTileClick: (row: number, col: number) => void) {
    this.container = container;
    this.onTileClick = onTileClick;
    this.scene = new THREE.Scene();
    this.scene.fog = new THREE.Fog(0x82bed0, 10, 28);
    this.camera = new THREE.PerspectiveCamera(42, 1, 0.1, 60);
    this.camera.position.set(4.5, 5.6, 7.2);
    this.camera.lookAt(0, 0.12, 0);
    this.zoomDistance = this.camera.position.length();
    this.zoomDirection.copy(this.camera.position).normalize();

    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.08;
    this.renderer.setClearColor(0x82bed0, 1);

    this.raycaster = new THREE.Raycaster();
    this.pointer = new THREE.Vector2();

    this.boardGroup = new THREE.Group();
    this.islandGroup = new THREE.Group();
    this.terrainDetailsGroup = new THREE.Group();
    this.buildingHitGroup = new THREE.Group();
    this.buildingsGroup = new THREE.Group();
    this.workersGroup = new THREE.Group();
    this.effectsGroup = new THREE.Group();
    this.boardGroup.add(this.islandGroup);
    this.boardGroup.add(this.terrainDetailsGroup);
    this.boardGroup.add(this.buildingHitGroup);
    this.boardGroup.add(this.buildingsGroup);
    this.boardGroup.add(this.workersGroup);
    this.boardGroup.add(this.effectsGroup);
    this.scene.add(this.boardGroup);

    this.addEnvironment();
    this.addLights();
    this.buildBoard();
    void this.loadAssets();
    this.bindEvents();
    this.handleResize();
    this.animate();
  }

  update(summary: StateSummary, highlightMap: Map<string, HighlightType>, selectedWorkerKey: string | null): void {
    this.lastSummary = summary;
    this.highlightMap = highlightMap;
    this.selectedWorkerKey = selectedWorkerKey;
    this.updateBuildings(summary);
    this.updateWorkers(summary);
    this.clearGroup(this.effectsGroup);
    this.applyHighlights();
  }

  private buildBoard(): void {
    const tileTopGeo = new THREE.BoxGeometry(0.9, TILE_TOP_HEIGHT, 0.9);
    const tileBaseGeo = new THREE.BoxGeometry(0.97, TILE_BASE_HEIGHT, 0.97);
    const tileBaseMat = new THREE.MeshStandardMaterial({
      color: 0xb9a88e,
      roughness: 0.95,
      metalness: 0.02,
    });
    const edgeGeo = new THREE.EdgesGeometry(tileTopGeo);
    const edgeMat = new THREE.LineBasicMaterial({
      color: 0x9d8d76,
      transparent: true,
      opacity: 0.32,
    });

    for (let row = 0; row < BOARD_SIZE; row += 1) {
      for (let col = 0; col < BOARD_SIZE; col += 1) {
        const stoneColor = STONE_COLORS[(row * 3 + col * 5) % STONE_COLORS.length] ?? STONE_COLORS[0];
        const jitter = ((row * 7 + col * 11) % 5 - 2) * 0.009;
        const mat = new THREE.MeshStandardMaterial({
          color: new THREE.Color(stoneColor).offsetHSL(0, 0, jitter),
          roughness: 0.9,
          metalness: 0.015,
          emissive: new THREE.Color(0x5c5142),
          emissiveIntensity: 0.035,
        });
        const tileGroup = new THREE.Group();
        const tileBase = new THREE.Mesh(tileBaseGeo, tileBaseMat);
        tileBase.position.y = TILE_BASE_HEIGHT / 2;
        tileBase.castShadow = false;
        tileBase.receiveShadow = true;
        const tileTop = new THREE.Mesh(tileTopGeo, mat);
        tileTop.position.y = TILE_BASE_HEIGHT + TILE_TOP_HEIGHT / 2;
        tileTop.castShadow = false;
        tileTop.receiveShadow = true;
        const edges = new THREE.LineSegments(edgeGeo, edgeMat.clone());
        edges.position.y = tileTop.position.y;
        tileTop.userData = { row, col, baseColor: mat.color.clone(), edges };
        tileGroup.add(tileBase);
        tileGroup.add(tileTop);
        tileGroup.add(edges);
        const cracks = this.createTileCracks(row, col);
        if (cracks) {
          tileGroup.add(cracks);
        }
        tileGroup.position.set((col - 2) * TILE_SIZE, 0, (row - 2) * TILE_SIZE);
        this.tileMeshes.push(tileTop);
        this.boardGroup.add(tileGroup);
      }
    }

    this.islandGroup.add(this.createFallbackIsland());
    this.addTerrainDetails();

    const half = 2.55;
    const edgeY = 0.145;
    const edgePoints = [
      new THREE.Vector3(-half, edgeY, -half),
      new THREE.Vector3(half, edgeY, -half),
      new THREE.Vector3(half, edgeY, half),
      new THREE.Vector3(-half, edgeY, half),
    ];
    const edgeLoopGeo = new THREE.BufferGeometry().setFromPoints(edgePoints);
    this.edgeGlowMat = new THREE.LineBasicMaterial({
      color: 0xe9dfce,
      transparent: true,
      opacity: 0.42,
    });
    const edgeLoop = new THREE.LineLoop(edgeLoopGeo, this.edgeGlowMat);
    this.terrainDetailsGroup.add(edgeLoop);
  }

  private async loadAssets(): Promise<void> {
    const kit = await loadSantoriniAssetKit();
    if (!kit) {
      return;
    }
    this.assetKit = kit;
    this.clearGroup(this.islandGroup);
    const island = cloneTemplate(kit.islandBase);
    island.traverse((child) => {
      if (child instanceof THREE.Mesh) {
        child.castShadow = true;
        child.receiveShadow = true;
      }
    });
    this.islandGroup.add(island);
    if (this.lastSummary) {
      this.updateBuildings(this.lastSummary);
      this.applyHighlights();
    }
  }

  private addEnvironment(): void {
    const sky = new THREE.Mesh(
      new THREE.SphereGeometry(34, 32, 18),
      new THREE.ShaderMaterial({
        side: THREE.BackSide,
        depthWrite: false,
        uniforms: {
          topColor: { value: new THREE.Color(0x67a8c5) },
          horizonColor: { value: new THREE.Color(0xd9edf0) },
          bottomColor: { value: new THREE.Color(0x91c7cf) },
        },
        vertexShader: `
          varying float vHeight;
          void main() {
            vHeight = normalize(position).y;
            gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
          }
        `,
        fragmentShader: `
          varying float vHeight;
          uniform vec3 topColor;
          uniform vec3 horizonColor;
          uniform vec3 bottomColor;
          void main() {
            float upper = smoothstep(0.0, 0.72, vHeight);
            float lower = smoothstep(-0.45, 0.03, vHeight);
            vec3 lowMix = mix(bottomColor, horizonColor, lower);
            gl_FragColor = vec4(mix(lowMix, topColor, upper), 1.0);
            #include <tonemapping_fragment>
            #include <colorspace_fragment>
          }
        `,
      })
    );
    this.scene.add(sky);

    const sea = new THREE.Mesh(
      new THREE.CircleGeometry(32, 96),
      new THREE.MeshPhysicalMaterial({
        color: AEGEAN,
        roughness: 0.28,
        metalness: 0.03,
        clearcoat: 0.7,
        clearcoatRoughness: 0.22,
        transparent: true,
        opacity: 0.96,
      })
    );
    sea.rotation.x = -Math.PI / 2;
    sea.position.y = -0.62;
    sea.receiveShadow = true;
    this.scene.add(sea);

  }

  private createFallbackIsland(): THREE.Group {
    const group = new THREE.Group();
    const basalt = new THREE.Mesh(
      this.createIslandGeometry(3.42, 3.38, -0.72, -0.11, 0.075),
      new THREE.MeshStandardMaterial({ color: BASALT, roughness: 0.97, metalness: 0.01 })
    );
    basalt.castShadow = true;
    basalt.receiveShadow = true;
    group.add(basalt);

    const shelf = new THREE.Mesh(
      this.createIslandGeometry(3.16, 3.12, -0.18, 0.015, 0.025),
      new THREE.MeshStandardMaterial({ color: LIMESTONE, roughness: 0.94, metalness: 0.01 })
    );
    shelf.castShadow = true;
    shelf.receiveShadow = true;
    group.add(shelf);
    return group;
  }

  private createIslandGeometry(
    radiusX: number,
    radiusZ: number,
    bottomY: number,
    topY: number,
    jitterAmount: number
  ): THREE.BufferGeometry {
    const segments = 32;
    const positions: number[] = [];
    const indices: number[] = [];
    for (let ring = 0; ring < 2; ring += 1) {
      const y = ring === 0 ? bottomY : topY;
      for (let index = 0; index < segments; index += 1) {
        const angle = (index / segments) * Math.PI * 2;
        const cos = Math.cos(angle);
        const sin = Math.sin(angle);
        const squareX = Math.sign(cos) * Math.pow(Math.abs(cos), 0.46);
        const squareZ = Math.sign(sin) * Math.pow(Math.abs(sin), 0.46);
        const jitter = 1 + Math.sin(index * 12.9898 + radiusX * 7.3) * jitterAmount;
        positions.push(squareX * radiusX * jitter, y, squareZ * radiusZ * jitter);
      }
    }
    for (let index = 0; index < segments; index += 1) {
      const next = (index + 1) % segments;
      indices.push(index, next, segments + next, index, segments + next, segments + index);
    }
    const bottomCenter = positions.length / 3;
    positions.push(0, bottomY, 0);
    const topCenter = positions.length / 3;
    positions.push(0, topY, 0);
    for (let index = 0; index < segments; index += 1) {
      const next = (index + 1) % segments;
      indices.push(bottomCenter, next, index);
      indices.push(topCenter, segments + index, segments + next);
    }
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
    geometry.setIndex(indices);
    geometry.computeVertexNormals();
    return geometry;
  }

  private createTileCracks(row: number, col: number): THREE.LineSegments | null {
    if ((row * 2 + col * 3) % 3 === 0) {
      return null;
    }
    const seed = row * 17 + col * 29;
    const x = ((seed % 7) - 3) * 0.055;
    const z = (((seed * 5) % 9) - 4) * 0.045;
    const direction = ((seed % 5) - 2) * 0.035;
    const points = [
      new THREE.Vector3(x - 0.12, TILE_TOP + 0.002, z - direction),
      new THREE.Vector3(x, TILE_TOP + 0.002, z),
      new THREE.Vector3(x, TILE_TOP + 0.002, z),
      new THREE.Vector3(x + 0.08, TILE_TOP + 0.002, z + direction * 1.5),
    ];
    return new THREE.LineSegments(
      new THREE.BufferGeometry().setFromPoints(points),
      new THREE.LineBasicMaterial({ color: 0x786b59, transparent: true, opacity: 0.24 })
    );
  }

  private addTerrainDetails(): void {
    const railMaterial = new THREE.MeshStandardMaterial({
      color: 0xe8dfd0,
      roughness: 0.9,
      metalness: 0.01,
    });
    const horizontalRail = new THREE.BoxGeometry(5.18, 0.07, 0.075);
    const verticalRail = new THREE.BoxGeometry(0.075, 0.07, 5.18);
    for (const z of [-2.54, 2.54]) {
      const rail = new THREE.Mesh(horizontalRail, railMaterial);
      rail.position.set(0, 0.095, z);
      rail.castShadow = true;
      this.terrainDetailsGroup.add(rail);
    }
    for (const x of [-2.54, 2.54]) {
      const rail = new THREE.Mesh(verticalRail, railMaterial);
      rail.position.set(x, 0.095, 0);
      rail.castShadow = true;
      this.terrainDetailsGroup.add(rail);
    }

    const stepGeometry = new THREE.BoxGeometry(0.72, 0.07, 0.24);
    for (let index = 0; index < 3; index += 1) {
      const step = new THREE.Mesh(stepGeometry, railMaterial);
      step.position.set(-1.5, 0.01 - index * 0.065, 2.61 + index * 0.18);
      step.castShadow = true;
      step.receiveShadow = true;
      this.terrainDetailsGroup.add(step);
    }

    this.terrainDetailsGroup.add(this.createPlanter(-2.76, 2.5, 0.85));
    this.terrainDetailsGroup.add(this.createPlanter(2.72, -2.42, 0.72));
    this.terrainDetailsGroup.add(this.createPlanter(2.84, 1.55, 0.55));
  }

  private createPlanter(x: number, z: number, scale: number): THREE.Group {
    const group = new THREE.Group();
    const pot = new THREE.Mesh(
      new THREE.CylinderGeometry(0.11, 0.08, 0.16, 12),
      new THREE.MeshStandardMaterial({ color: 0xa9603c, roughness: 0.9, metalness: 0 })
    );
    pot.position.y = 0.075;
    pot.castShadow = true;
    group.add(pot);
    const leafMaterial = new THREE.MeshStandardMaterial({ color: 0x6e7d45, roughness: 0.9 });
    for (let index = 0; index < 5; index += 1) {
      const leaf = new THREE.Mesh(new THREE.ConeGeometry(0.035, 0.24, 5), leafMaterial);
      leaf.position.set(Math.cos(index * 1.9) * 0.04, 0.25, Math.sin(index * 1.9) * 0.04);
      leaf.rotation.z = (index - 2) * 0.18;
      leaf.castShadow = true;
      group.add(leaf);
    }
    group.position.set(x, 0, z);
    group.scale.setScalar(scale);
    return group;
  }

  private updateBuildings(summary: StateSummary): void {
    this.clearGroup(this.buildingsGroup);
    this.clearGroup(this.buildingHitGroup);
    this.buildingHitMeshes = [];

    summary.boardHeights.forEach((height, index) => {
      const row = Math.floor(index / BOARD_SIZE);
      const col = index % BOARD_SIZE;
      const levels = Math.min(height, 3);
      const x = (col - 2) * TILE_SIZE;
      const z = (row - 2) * TILE_SIZE;
      for (let level = 0; level < levels; level += 1) {
        const stack = this.createBuildingLevel(level);
        stack.position.set(x, TILE_TOP + LEVEL_HEIGHT / 2 + level * LEVEL_HEIGHT, z);
        stack.rotation.y = this.buildingRotation(row, col);
        stack.userData = { row, col };
        this.buildingsGroup.add(stack);
      }
      if (height >= 4) {
        const dome = this.createDome();
        dome.position.set(x, TILE_TOP + LEVEL_HEIGHT * 3, z);
        dome.rotation.y = this.buildingRotation(row, col);
        dome.userData = { row, col };
        this.buildingsGroup.add(dome);
      }
      if (height > 0) {
        for (let level = 0; level < levels; level += 1) {
          const hitMesh = new THREE.Mesh(
            new THREE.BoxGeometry(LEVEL_SIZES[level] + 0.01, LEVEL_HEIGHT, LEVEL_SIZES[level] + 0.01),
            new THREE.MeshBasicMaterial({
              visible: false,
              transparent: true,
              opacity: 0,
              depthWrite: false,
              colorWrite: false,
            })
          );
          hitMesh.position.set(x, TILE_TOP + LEVEL_HEIGHT / 2 + level * LEVEL_HEIGHT, z);
          hitMesh.userData = { row, col };
          this.buildingHitMeshes.push(hitMesh);
          this.buildingHitGroup.add(hitMesh);
        }
        if (height >= 4) {
          const domeHitMesh = new THREE.Mesh(
            new THREE.CylinderGeometry(0.32, 0.32, 0.39, 16),
            new THREE.MeshBasicMaterial({
              visible: false,
              transparent: true,
              opacity: 0,
              depthWrite: false,
              colorWrite: false,
            })
          );
          domeHitMesh.position.set(x, TILE_TOP + LEVEL_HEIGHT * 3 + 0.195, z);
          domeHitMesh.userData = { row, col };
          this.buildingHitMeshes.push(domeHitMesh);
          this.buildingHitGroup.add(domeHitMesh);
        }
      }
    });
  }

  private updateWorkers(summary: StateSummary): void {
    this.workerHitMeshes.length = 0;
    this.clearGroup(this.workersGroup);
    summary.workers.forEach((worker) => {
      const heightIndex = summary.boardHeights[worker.row * BOARD_SIZE + worker.col] ?? 0;
      const isSelected = this.selectedWorkerKey === `${worker.player}-${worker.id}`;
      const group = this.createWorkerMesh(worker, heightIndex, isSelected);
      if (isSelected) {
        group.getObjectByName("WorkerVisual")?.scale.setScalar(1.08);
      }
      this.workersGroup.add(group);
    });
  }

  private applyHighlights(): void {
    const defaultBase = new THREE.Color(STONE_COLORS[0]);
    const placement = new THREE.Color(0x53a86d);
    const move = new THREE.Color(0x2f80ed);
    const build = new THREE.Color(0xdfa13a);
    const hover = new THREE.Color(0x69b6e8);
    const noEmissive = new THREE.Color(0x000000);

    // Map of highlight emissive colors for buildings
    const highlightEmissive: Record<string, THREE.Color> = {
      placement: new THREE.Color(0x3f7d50),
      move: new THREE.Color(0x205fae),
      build: new THREE.Color(0x9a6618),
    };
    const hoverEmissive = new THREE.Color(0x5a98c8);

    for (const tile of this.tileMeshes) {
      const mat = tile.material as THREE.MeshStandardMaterial;
      const key = tileKey(tile.userData.row, tile.userData.col);
      const baseColor = tile.userData.baseColor as THREE.Color | undefined;
      let color = baseColor ? baseColor.clone() : defaultBase.clone();
      const highlight = this.highlightMap.get(key);
      if (highlight === "placement") color.lerp(placement, 0.36);
      if (highlight === "move") color.lerp(move, 0.62);
      if (highlight === "build") color.lerp(build, 0.56);
      if (this.hoverKey === key) {
        color.lerp(hover, 0.42);
      }
      mat.color.copy(color);

      const edges = tile.userData.edges as THREE.LineSegments | undefined;
      if (edges?.material instanceof THREE.LineBasicMaterial) {
        const edgeMaterial = edges.material;
        edgeMaterial.color.copy(
          this.hoverKey === key
            ? hover
            : highlight === "placement"
              ? placement
              : highlight === "move"
                ? move
                : highlight === "build"
                  ? build
                  : new THREE.Color(0x9d8d76)
        );
        edgeMaterial.opacity = highlight || this.hoverKey === key ? 0.92 : 0.28;
      }
    }

    // Apply emissive glow to buildings on highlighted/hovered tiles
    for (const group of this.buildingsGroup.children) {
      const { row, col } = group.userData as { row?: number; col?: number };
      if (row == null || col == null) continue;
      const key = tileKey(row, col);
      const highlight = this.highlightMap.get(key);
      const isHovered = this.hoverKey === key;
      const isActive = highlight != null || isHovered;

      let emissive = noEmissive;
      let intensity = 0.02;
      if (highlight && highlightEmissive[highlight]) {
        emissive = highlightEmissive[highlight];
        intensity = 0.14;
      }
      if (isHovered) {
        emissive = hoverEmissive;
        intensity = 0.2;
      }

      group.traverse((child: THREE.Object3D) => {
        if (!(child instanceof THREE.Mesh)) {
          return;
        }
        const materials = Array.isArray(child.material) ? child.material : [child.material];
        for (const material of materials) {
          if (!(material instanceof THREE.MeshStandardMaterial)) {
            continue;
          }
          const keepsOwnColor = /blue|cobalt|brick|basalt|glass|leaf|plant|terracotta/i.test(material.name);
          if (isActive && !keepsOwnColor) {
            material.emissive.copy(emissive);
            material.emissiveIntensity = intensity;
          } else {
            const defaults = (
              material.userData.defaultEmissive ?? child.userData?.defaultEmissive
            ) as { color: THREE.Color; intensity: number } | undefined;
            if (defaults?.color instanceof THREE.Color) {
              material.emissive.copy(defaults.color);
              material.emissiveIntensity = defaults.intensity;
            }
          }
        }
      });
    }
  }

  private bindEvents(): void {
    this.container.appendChild(this.renderer.domElement);
    this.container.addEventListener("pointerdown", (event) => this.handlePointerDown(event));
    this.container.addEventListener("pointermove", (event) => this.handlePointerMove(event));
    this.container.addEventListener("pointerup", (event) => this.handlePointerUp(event));
    this.container.addEventListener("pointercancel", (event) => this.handlePointerUp(event));
    this.container.addEventListener("wheel", (event) => this.handleWheel(event), { passive: false });
    window.addEventListener("resize", () => this.handleResize());
  }

  private handlePointer(event: PointerEvent | MouseEvent): void {
    this.updatePointerFromEvent(event);
    this.raycaster.setFromCamera(this.pointer, this.camera);
    const workerHit = this.pickWorkerHit();
    if (workerHit) {
      this.hoverKey = tileKey(workerHit.row, workerHit.col);
    } else {
      const tileHit = this.pickTileHit();
      this.hoverKey = tileHit ? tileKey(tileHit.row, tileHit.col) : null;
    }
    // Cursor feedback: pointer only over highlighted tiles or own workers
    const isInteractive = this.hoverKey !== null && (
      this.highlightMap.has(this.hoverKey) || this.isOwnWorkerAt(this.hoverKey)
    );
    this.container.classList.toggle("interactive", isInteractive);
    this.applyHighlights();
  }

  private isOwnWorkerAt(key: string): boolean {
    for (const worker of this.workersGroup.children) {
      if (worker.userData?.row != null && worker.userData?.col != null) {
        if (tileKey(worker.userData.row, worker.userData.col) === key) {
          return true;
        }
      }
    }
    return false;
  }

  private handleClick(event: PointerEvent | MouseEvent): void {
    this.updatePointerFromEvent(event);
    this.raycaster.setFromCamera(this.pointer, this.camera);
    const workerHit = this.pickWorkerHit();
    if (workerHit) {
      this.onTileClick(workerHit.row, workerHit.col);
      return;
    }
    const tileHit = this.pickTileHit();
    if (tileHit) {
      this.onTileClick(tileHit.row, tileHit.col);
    } else {
      this.hoverKey = null;
    }
  }

  private handlePointerDown(event: PointerEvent): void {
    if (this.dragPointerId !== null) {
      return;
    }
    this.dragPointerId = event.pointerId;
    this.dragMoved = false;
    this.dragStart.set(event.clientX, event.clientY);
    this.dragLast.copy(this.dragStart);
    this.container.setPointerCapture(event.pointerId);
  }

  private handlePointerMove(event: PointerEvent): void {
    if (this.dragPointerId === event.pointerId) {
      const dx = event.clientX - this.dragLast.x;
      const dy = event.clientY - this.dragLast.y;
      this.dragLast.set(event.clientX, event.clientY);

      if (!this.dragMoved) {
        const moved = Math.hypot(
          event.clientX - this.dragStart.x,
          event.clientY - this.dragStart.y
        );
        if (moved > 4) {
          this.dragMoved = true;
        }
      }

      if (this.dragMoved) {
        const rotationSpeed = 0.003;
        this.rotationTarget += dx * rotationSpeed;
        // Vertical drag could be used for tilt later; keep for future.
        void dy;
      } else {
        this.handlePointer(event);
      }
      return;
    }

    this.handlePointer(event);
  }

  private handlePointerUp(event: PointerEvent): void {
    if (this.dragPointerId !== event.pointerId) {
      return;
    }
    this.container.releasePointerCapture(event.pointerId);
    this.dragPointerId = null;
    if (!this.dragMoved) {
      this.handleClick(event);
    }
    this.dragMoved = false;
  }

  private handleResize(): void {
    const { clientWidth, clientHeight } = this.container;
    this.camera.aspect = clientWidth / clientHeight;
    this.camera.updateProjectionMatrix();
    if (!this.zoomWasAdjusted) {
      const verticalHalfFov = THREE.MathUtils.degToRad(this.camera.fov / 2);
      const horizontalHalfFovTangent = Math.tan(verticalHalfFov) * this.camera.aspect;
      const rotationSafeIslandRadius = 4.55;
      const aspectFitDistance = rotationSafeIslandRadius / horizontalHalfFovTangent;
      this.zoomDistance = this.camera.aspect < 0.95 ? Math.max(10.2, aspectFitDistance) : 10.2;
      this.camera.position.copy(this.zoomDirection).multiplyScalar(this.zoomDistance);
      this.camera.lookAt(0, 0.12, 0);
    }
    this.renderer.setSize(clientWidth, clientHeight);
  }

  private handleWheel(event: WheelEvent): void {
    event.preventDefault();
    const zoomSpeed = 0.0025;
    const minDistance = 5.5;
    const maxDistance = 16;
    this.zoomWasAdjusted = true;
    this.zoomDistance = THREE.MathUtils.clamp(
      this.zoomDistance + event.deltaY * zoomSpeed,
      minDistance,
      maxDistance
    );
    this.camera.position.copy(this.zoomDirection).multiplyScalar(this.zoomDistance);
    this.camera.lookAt(0, 0.12, 0);
  }

  private addLights(): void {
    const hemi = new THREE.HemisphereLight(0xdff5ff, 0x425966, 1.35);
    this.scene.add(hemi);

    const dir = new THREE.DirectionalLight(0xfff1cf, 2.05);
    dir.position.set(6.5, 9.5, 4.5);
    dir.castShadow = true;
    dir.shadow.mapSize.set(2048, 2048);
    dir.shadow.bias = -0.00018;
    dir.shadow.normalBias = 0.018;
    dir.shadow.camera.left = -6;
    dir.shadow.camera.right = 6;
    dir.shadow.camera.top = 6;
    dir.shadow.camera.bottom = -6;
    dir.shadow.camera.near = 1;
    dir.shadow.camera.far = 20;
    this.scene.add(dir);

    const fill = new THREE.DirectionalLight(0x8fd7ef, 0.68);
    fill.position.set(-6, 4, -5);
    this.scene.add(fill);

    const rim = new THREE.DirectionalLight(0xffc977, 0.42);
    rim.position.set(-2, 6, 6);
    this.scene.add(rim);
  }

  private animate(): void {
    requestAnimationFrame(() => this.animate());
    const elapsed = (performance.now() - this.startTime) / 1000;
    const lift = Math.min(elapsed / 1.2, 1);
    this.boardGroup.position.y = -0.6 + lift * 0.6;
    const rotationDelta = this.rotationTarget - this.boardGroup.rotation.y;
    this.boardGroup.rotation.y += rotationDelta * 0.08;

    // Keep the gameplay root on its exact support height; only the visual bobs.
    for (let i = 0; i < this.workersGroup.children.length; i++) {
      const worker = this.workersGroup.children[i];
      if (!worker || worker.userData.baseY === undefined) continue;
      const visual = worker.getObjectByName("WorkerVisual");
      if (!visual) continue;
      const isSelected = worker.userData.key === (this.selectedWorkerKey ? `${this.selectedWorkerKey}` : null);
      const amp = isSelected ? 0.025 : 0.015;
      const offset = i * 1.3;
      visual.position.y = Math.sin(elapsed * Math.PI + offset) * amp;
    }

    // Board edge glow pulse
    if (this.edgeGlowMat) {
      this.edgeGlowMat.opacity = 0.35 + 0.07 * Math.sin(elapsed * 1.25);
    }

    this.renderer.render(this.scene, this.camera);
  }

  private updatePointerFromEvent(event: PointerEvent | MouseEvent): void {
    const rect = this.container.getBoundingClientRect();
    this.pointer.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
    this.pointer.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;
  }

  private pickWorkerHit(): { row: number; col: number } | null {
    const hits = this.raycaster.intersectObjects(this.workerHitMeshes, false);
    for (const hit of hits) {
      let object: THREE.Object3D | null = hit.object;
      while (object) {
        const row = object.userData?.row;
        const col = object.userData?.col;
        if (Number.isInteger(row) && Number.isInteger(col)) {
          return { row, col };
        }
        object = object.parent;
      }
    }
    return null;
  }

  private pickTileHit(): { row: number; col: number } | null {
    // Check buildings first (they sit on top of tiles and occlude them)
    const buildingHits = this.raycaster.intersectObjects(this.buildingHitMeshes, false);
    for (const hit of buildingHits) {
      const row = hit.object.userData?.row;
      const col = hit.object.userData?.col;
      if (Number.isInteger(row) && Number.isInteger(col)) {
        return { row, col };
      }
    }
    const hits = this.raycaster.intersectObjects(this.tileMeshes, false);
    if (hits.length === 0) {
      return null;
    }
    const { row, col } = hits[0].object.userData as { row: number; col: number };
    return { row, col };
  }

  async animateAction(prev: StateSummary, actionId: number, next: StateSummary): Promise<void> {
    const action = decodeAction(actionId);
    const emptyHighlights = new Map<string, HighlightType>();
    this.update(prev, emptyHighlights, null);

    if (action.type === "placement") {
      const prevKeys = new Set(prev.workers.map((worker) => this.workerKey(worker)));
      const added = next.workers.find((worker) => !prevKeys.has(this.workerKey(worker)));
      if (!added) {
        return;
      }
      const heightIndex = next.boardHeights[added.row * BOARD_SIZE + added.col] ?? 0;
      const group = this.createWorkerMesh(added, heightIndex);
      group.scale.setScalar(0.01);
      this.workersGroup.add(group);
      const startY = group.position.y;
      await this.animateFor(220, (t) => {
        const eased = this.easeOutCubic(t);
        const scale = 0.2 + 0.8 * eased;
        group.scale.setScalar(scale);
        group.position.y = startY + Math.sin(Math.PI * t) * 0.06;
      });
      group.position.y = startY;
      group.userData.baseY = startY;
      return;
    }

    const mover = prev.workers.find(
      (worker) => worker.player === prev.turn && worker.id === action.workerId
    );
    if (!mover) {
      return;
    }
    const moveDest = destination(mover.row, mover.col, action.moveDir);
    const buildDest = destination(moveDest.row, moveDest.col, action.buildDir);

    const workerKey = this.workerKey(mover);
    let workerGroup = this.findWorkerGroup(workerKey);
    if (!workerGroup) {
      this.update(prev, emptyHighlights, null);
      workerGroup = this.findWorkerGroup(workerKey);
    }
    if (!workerGroup) {
      return;
    }

    const startPos = workerGroup.position.clone();
    const moveHeight = prev.boardHeights[moveDest.row * BOARD_SIZE + moveDest.col] ?? 0;
    const endPos = this.tileToWorld(moveDest.row, moveDest.col, moveHeight);
    await this.animateFor(300, (t) => {
      const eased = this.easeOutCubic(t);
      workerGroup!.position.lerpVectors(startPos, endPos, eased);
      workerGroup!.position.y =
        THREE.MathUtils.lerp(startPos.y, endPos.y, eased) + Math.sin(Math.PI * t) * 0.12;
    });
    workerGroup.position.copy(endPos);
    workerGroup.userData.baseY = endPos.y;

    const buildIndex = buildDest.row * BOARD_SIZE + buildDest.col;
    const newHeight = next.boardHeights[buildIndex] ?? 0;
    if (newHeight <= 0) {
      return;
    }
    const buildMesh = this.createBuildMesh(buildDest.row, buildDest.col, newHeight);
    if (!buildMesh) {
      return;
    }
    this.effectsGroup.add(buildMesh);
    await this.animateFor(220, (t) => {
      const eased = this.easeOutCubic(t);
      const scale = Math.max(0.05, eased);
      if (buildMesh.userData.scaleMode === "uniform") {
        buildMesh.scale.setScalar(scale);
        buildMesh.position.y = buildMesh.userData.baseY;
      } else {
        buildMesh.scale.y = scale;
        buildMesh.position.y =
          buildMesh.userData.supportY + (LEVEL_HEIGHT * scale) / 2;
      }
    });
    this.clearGroup(this.effectsGroup);
  }

  private createWorkerMesh(
    worker: StateSummary["workers"][number],
    heightIndex: number,
    isSelected = false
  ): THREE.Group {
    const group = createSantoriniWorkerModel({
      player: worker.player,
      workerId: worker.id,
    });
    if (isSelected) {
      this.addSelectionRing(group, worker.player);
    }
    const standHeight = TILE_TOP + Math.min(heightIndex, 3) * LEVEL_HEIGHT;
    group.position.set(
      (worker.col - 2) * TILE_SIZE,
      standHeight,
      (worker.row - 2) * TILE_SIZE
    );
    Object.assign(group.userData, {
      key: this.workerKey(worker),
      row: worker.row,
      col: worker.col,
      baseY: standHeight,
    });
    const hitProxy = group.getObjectByName("WorkerHitProxy");
    if (hitProxy instanceof THREE.Mesh) {
      this.workerHitMeshes.push(hitProxy);
    }
    return group;
  }

  private addSelectionRing(group: THREE.Group, player: "one" | "two"): void {
    const ringGeo = new THREE.TorusGeometry(0.33, 0.045, 12, 24);
    const ringColor = player === "one" ? 0x4a90d9 : 0x8a7b6b;
    const ringMat = new THREE.MeshStandardMaterial({
      color: ringColor,
      emissive: ringColor,
      emissiveIntensity: 0.8,
      transparent: true,
      opacity: 0.85,
      roughness: 0.4,
      metalness: 0.1,
    });
    const ring = new THREE.Mesh(ringGeo, ringMat);
    ring.name = "SelectionRing";
    ring.rotation.x = Math.PI / 2;
    ring.position.y = 0.012;
    ring.receiveShadow = true;
    ring.raycast = () => undefined;
    group.add(ring);
  }

  private createBuildingLevel(level: number): THREE.Group {
    if (this.assetKit) {
      const templates = [this.assetKit.level1, this.assetKit.level2, this.assetKit.level3];
      const template = templates[Math.min(level, templates.length - 1)];
      if (template) {
        return cloneTemplate(template);
      }
    }
    const size = LEVEL_SIZES[Math.min(level, LEVEL_SIZES.length - 1)];
    const ledgeSize = size + 0.08;
    const bodyGeo = new THREE.BoxGeometry(size, LEVEL_HEIGHT, size);
    const ledgeGeo = new THREE.BoxGeometry(ledgeSize, 0.04, ledgeSize);
    const bodyMat = new THREE.MeshStandardMaterial({
      color: LEVEL_COLORS[Math.min(level, LEVEL_COLORS.length - 1)],
      roughness: 0.65,
      metalness: 0.08,
      emissive: new THREE.Color(0xd4cbb8),
      emissiveIntensity: 0.1,
    });
    const ledgeMat = new THREE.MeshStandardMaterial({
      color: 0xe8e0d2,
      roughness: 0.7,
      metalness: 0.06,
      emissive: new THREE.Color(0xc8bfb0),
      emissiveIntensity: 0.1,
    });

    const group = new THREE.Group();
    const body = new THREE.Mesh(bodyGeo, bodyMat);
    body.castShadow = true;
    body.receiveShadow = true;
    body.userData = { defaultEmissive: { color: bodyMat.emissive.clone(), intensity: bodyMat.emissiveIntensity } };
    const ledge = new THREE.Mesh(ledgeGeo, ledgeMat);
    ledge.position.y = LEVEL_HEIGHT / 2 - 0.02;
    ledge.castShadow = true;
    ledge.receiveShadow = true;
    ledge.userData = { defaultEmissive: { color: ledgeMat.emissive.clone(), intensity: ledgeMat.emissiveIntensity } };
    group.add(body);
    group.add(ledge);
    return group;
  }

  private createDome(): THREE.Group {
    if (this.assetKit) {
      return cloneTemplate(this.assetKit.dome);
    }
    const domeRadius = 0.34;
    const baseHeight = 0.06;
    const domeGeo = new THREE.SphereGeometry(
      domeRadius,
      24,
      16,
      0,
      Math.PI * 2,
      0,
      Math.PI / 2
    );
    const baseGeo = new THREE.CylinderGeometry(domeRadius * 0.92, domeRadius, baseHeight, 24);
    const domeMat = new THREE.MeshPhysicalMaterial({
      color: 0x2255bb,
      roughness: 0.18,
      metalness: 0.1,
      clearcoat: 0.8,
      clearcoatRoughness: 0.2,
      emissive: new THREE.Color(0x1a3d7a),
      emissiveIntensity: 0.45,
    });
    const baseMat = new THREE.MeshStandardMaterial({
      color: 0xe8e0d2,
      roughness: 0.5,
      metalness: 0.2,
      emissive: new THREE.Color(0xc8bfb0),
      emissiveIntensity: 0.3,
    });

    const group = new THREE.Group();
    const base = new THREE.Mesh(baseGeo, baseMat);
    base.position.y = baseHeight / 2;
    base.castShadow = true;
    base.receiveShadow = true;
    base.userData = { defaultEmissive: { color: baseMat.emissive.clone(), intensity: baseMat.emissiveIntensity } };
    const dome = new THREE.Mesh(domeGeo, domeMat);
    dome.position.y = baseHeight;
    dome.castShadow = true;
    dome.userData = { defaultEmissive: { color: (domeMat as THREE.MeshStandardMaterial).emissive.clone(), intensity: (domeMat as THREE.MeshStandardMaterial).emissiveIntensity } };
    group.add(base);
    group.add(dome);
    return group;
  }

  private createBuildMesh(row: number, col: number, height: number): THREE.Object3D | null {
    const x = (col - 2) * TILE_SIZE;
    const z = (row - 2) * TILE_SIZE;

    if (height >= 4) {
      const dome = this.createDome();
      const baseY = TILE_TOP + LEVEL_HEIGHT * 3;
      dome.position.set(x, baseY, z);
      dome.rotation.y = this.buildingRotation(row, col);
      dome.scale.setScalar(0.2);
      dome.userData = { baseY, scaleMode: "uniform" };
      return dome;
    }

    const levelIndex = Math.max(0, height - 1);
    const block = this.createBuildingLevel(levelIndex);
    const supportY = TILE_TOP + levelIndex * LEVEL_HEIGHT;
    const initialScale = 0.2;
    const baseY = supportY + LEVEL_HEIGHT / 2;
    block.position.set(x, supportY + (LEVEL_HEIGHT * initialScale) / 2, z);
    block.rotation.y = this.buildingRotation(row, col);
    block.scale.y = initialScale;
    block.userData = { baseY, supportY };
    return block;
  }

  private tileToWorld(row: number, col: number, heightIndex: number): THREE.Vector3 {
    const standHeight = TILE_TOP + Math.min(heightIndex, 3) * LEVEL_HEIGHT;
    return new THREE.Vector3((col - 2) * TILE_SIZE, standHeight, (row - 2) * TILE_SIZE);
  }

  private buildingRotation(row: number, col: number): number {
    const x = col - Math.floor(BOARD_SIZE / 2);
    const z = row - Math.floor(BOARD_SIZE / 2);
    if (Math.abs(x) > Math.abs(z)) {
      return x > 0 ? Math.PI / 2 : -Math.PI / 2;
    }
    if (Math.abs(z) > 0) {
      return z > 0 ? 0 : Math.PI;
    }
    return ((row * 11 + col * 7) % 4) * (Math.PI / 2);
  }

  private workerKey(worker: StateSummary["workers"][number]): string {
    return `${worker.player}-${worker.id}`;
  }

  private findWorkerGroup(key: string): THREE.Group | null {
    return (this.workersGroup.children.find(
      (child) => child.userData?.key === key
    ) as THREE.Group) ?? null;
  }

  private animateFor(durationMs: number, update: (t: number) => void): Promise<void> {
    return new Promise((resolve) => {
      const start = performance.now();
      const tick = (now: number) => {
        const t = Math.min((now - start) / durationMs, 1);
        update(t);
        if (t < 1) {
          requestAnimationFrame(tick);
        } else {
          resolve();
        }
      };
      requestAnimationFrame(tick);
    });
  }

  private easeOutCubic(t: number): number {
    return 1 - Math.pow(1 - t, 3);
  }

  private clearGroup(group: THREE.Group): void {
    while (group.children.length > 0) {
      const child = group.children[0];
      if (!child) {
        continue;
      }
      group.remove(child);
      const disposedMaterials = new Set<THREE.Material>();
      child.traverse((object) => {
        if (object instanceof THREE.Mesh) {
          if (object.userData.sharedGeometry !== true) {
            object.geometry.dispose();
          }
          const material = object.material;
          if (Array.isArray(material)) {
            material.forEach((mat) => {
              if (!disposedMaterials.has(mat)) {
                mat.dispose();
                disposedMaterials.add(mat);
              }
            });
          } else if (!disposedMaterials.has(material)) {
            material.dispose();
            disposedMaterials.add(material);
          }
        }
      });
    }
  }
}
