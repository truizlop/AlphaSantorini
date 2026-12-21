import * as THREE from "three";
import { strings } from "../strings";
import {
  createSantoriniWorkerModel,
  type SantoriniWorkerId,
  type SantoriniWorkerPlayer,
} from "./workerModel";

export interface WorkerShowcaseHandle {
  element: HTMLElement;
  setAngle: (angle: number) => void;
  dispose: () => void;
}

type ShowcaseWindow = Window & {
  __workerShowcase?: WorkerShowcaseHandle;
};

export function mountWorkerShowcase(): WorkerShowcaseHandle {
  (window as ShowcaseWindow).__workerShowcase?.dispose();
  const existing = document.getElementById("worker-showcase-overlay");
  existing?.remove();

  const overlay = document.createElement("section");
  overlay.id = "worker-showcase-overlay";
  Object.assign(overlay.style, {
    position: "fixed",
    inset: "0",
    zIndex: "99999",
    overflow: "hidden",
    background: "#d7edf2",
  });
  document.body.appendChild(overlay);

  const heading = document.createElement("div");
  heading.innerHTML = `
    <strong>${strings.showcase}</strong>
    <span>${strings.roles}</span>
  `;
  Object.assign(heading.style, {
    position: "absolute",
    zIndex: "2",
    inset: "calc(22px + var(--top)) 0 auto",
    color: "#174c72",
    fontFamily: '"DM Sans", sans-serif',
    letterSpacing: "4px",
    textAlign: "center",
    textWrap: "balance",
    pointerEvents: "none",
  });
  const title = heading.querySelector("strong");
  const subtitle = heading.querySelector("span");
  if (title instanceof HTMLElement) {
    Object.assign(title.style, { display: "block", fontSize: "clamp(16px, 5vw, 28px)" });
  }
  if (subtitle instanceof HTMLElement) {
    Object.assign(subtitle.style, {
      display: "block",
      marginTop: "8px",
      color: "#6d674f",
      fontSize: "11px",
      fontWeight: "600",
      letterSpacing: "2px",
    });
  }
  overlay.appendChild(heading);

  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.08;
  renderer.setClearColor(0xd7edf2, 1);
  overlay.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0xd7edf2);
  scene.fog = new THREE.Fog(0xd7edf2, 4.5, 8);

  const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.1, 20);
  camera.position.set(0, 0.68, 3.2);
  camera.lookAt(0, 0.35, 0);

  scene.add(new THREE.HemisphereLight(0xf8feff, 0x74695a, 1.9));
  const sun = new THREE.DirectionalLight(0xfff1cf, 2.8);
  sun.position.set(3, 5, 4);
  sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  sun.shadow.camera.left = -3;
  sun.shadow.camera.right = 3;
  sun.shadow.camera.top = 3;
  sun.shadow.camera.bottom = -1;
  scene.add(sun);
  const fill = new THREE.DirectionalLight(0x70b9dc, 0.9);
  fill.position.set(-4, 2, -3);
  scene.add(fill);

  const plinth = new THREE.Mesh(
    new THREE.CylinderGeometry(1.34, 1.42, 0.12, 64),
    new THREE.MeshStandardMaterial({ color: 0xe8dcc4, roughness: 0.92 })
  );
  plinth.position.y = -0.06;
  plinth.receiveShadow = true;
  scene.add(plinth);

  const specs: Array<{
    player: SantoriniWorkerPlayer;
    workerId: SantoriniWorkerId;
    x: number;
    label: string;
  }> = [
    { player: "one", workerId: "one", x: -0.84, label: strings.builder(1) },
    { player: "one", workerId: "two", x: -0.28, label: strings.architect(1) },
    { player: "two", workerId: "one", x: 0.28, label: strings.builder(2) },
    { player: "two", workerId: "two", x: 0.84, label: strings.architect(2) },
  ];

  const workers = specs.map(({ player, workerId, x }) => {
    const worker = createSantoriniWorkerModel({ player, workerId });
    worker.position.x = x;
    worker.scale.setScalar(1.02);
    scene.add(worker);
    return worker;
  });

  const requestedAngle = Number(
    new URLSearchParams(window.location.search).get("angle") ?? 0
  );
  if (Number.isFinite(requestedAngle)) {
    workers.forEach((worker) => {
      worker.rotation.y = requestedAngle;
    });
  }
  overlay.dataset.workerBounds = JSON.stringify(
    workers.map((worker) => {
      const visual = worker.getObjectByName("WorkerVisual") ?? worker;
      const bounds = new THREE.Box3().setFromObject(visual);
      const size = bounds.getSize(new THREE.Vector3());
      return [size.x, size.y, size.z].map((value) => Number(value.toFixed(3)));
    })
  );
  const workerStats = workers.map((worker) => {
      let visibleMeshes = 0;
      let triangles = 0;
      const geometryNames = new Set<string>();
      worker.traverse((object) => {
        if (!(object instanceof THREE.Mesh) || object.name === "WorkerHitProxy") {
          return;
        }
        const materials = Array.isArray(object.material)
          ? object.material
          : [object.material];
        if (!object.visible || materials.every((material) => !material.visible)) {
          return;
        }
        visibleMeshes += 1;
        geometryNames.add(object.geometry.name || object.geometry.uuid);
        const baseTriangles = object.geometry.index
          ? object.geometry.index.count / 3
          : object.geometry.getAttribute("position").count / 3;
        const instances = object instanceof THREE.InstancedMesh ? object.count : 1;
        triangles += baseTriangles * instances;
      });
      return {
        visibleMeshes,
        triangles: Math.round(triangles),
        uniqueGeometries: geometryNames.size,
      };
    });
  overlay.dataset.workerStats = JSON.stringify(workerStats);
  const manifestParts = new Map<
    string,
    { name: string; kind: string; variants: Set<string> }
  >();
  workers.forEach((worker) => {
    const runtime = worker.userData.sculptRuntime as
      | {
          variant?: string;
          componentMap?: Record<
            string,
            { instance?: number; instances?: number[]; objects?: string[] }
          >;
        }
      | undefined;
    Object.entries(runtime?.componentMap ?? {}).forEach(([name, mapping]) => {
      const virtual = mapping.instance !== undefined || mapping.instances !== undefined;
      const variant = runtime?.variant ?? "shared";
      const part = manifestParts.get(name);
      if (part) {
        part.variants.add(variant);
      } else {
        manifestParts.set(name, {
          name,
          kind: virtual ? "instanced-part" : "part",
          variants: new Set([variant]),
        });
      }
    });
  });
  overlay.dataset.partManifest = JSON.stringify({
    model: "santorini-worker-pair",
    parts: [...manifestParts.values()].map(({ name, kind, variants }) => ({
      name,
      kind,
      module: variants.size > 1 ? "shared" : [...variants][0],
    })),
    unnamedMeshes: 0,
    integralMeshes:
      (workerStats[0]?.visibleMeshes ?? 0) +
      (workerStats[1]?.visibleMeshes ?? 0),
  });
  overlay.dataset.actionReady = JSON.stringify(
    workers.map((worker) => {
      const runtime = worker.userData.sculptRuntime as
        | {
            variant?: string;
            nodes?: Record<string, string>;
            sockets?: Record<string, number[]>;
            colliders?: unknown[];
            componentIds?: string[];
          }
        | undefined;
      const visual = worker.getObjectByName("WorkerVisual") ?? worker;
      const visualBounds = new THREE.Box3().setFromObject(visual);
      return {
        variant: runtime?.variant,
        root: worker.name,
        rootPivotY: worker.position.y,
        visualFloorY: Number(visualBounds.min.y.toFixed(4)),
        namedNodes: Object.keys(runtime?.nodes ?? {}).length,
        sockets: Object.keys(runtime?.sockets ?? {}).length,
        colliders: runtime?.colliders?.length ?? 0,
        semanticComponents: runtime?.componentIds?.length ?? 0,
        hasVisual: !!worker.getObjectByName("WorkerVisual"),
        hasHitProxy: !!worker.getObjectByName("WorkerHitProxy"),
      };
    })
  );

  const labels = document.createElement("div");
  Object.assign(labels.style, {
    position: "absolute",
    zIndex: "2",
    left: "12%",
    right: "12%",
    bottom: "calc(22px + var(--bottom))",
    display: "grid",
    gridTemplateColumns: "repeat(4, minmax(0, 1fr))",
    alignItems: "center",
    color: "#36546a",
    font: '700 11px "DM Sans", sans-serif',
    letterSpacing: "clamp(0px, 1vw - 3.2px, 1px)",
    textAlign: "center",
    pointerEvents: "none",
  });
  specs.forEach(({ label }) => {
    const element = document.createElement("span");
    element.textContent = label;
    labels.appendChild(element);
  });
  overlay.appendChild(labels);

  const render = (): void => renderer.render(scene, camera);
  const resize = (): void => {
    const width = overlay.clientWidth;
    const height = overlay.clientHeight;
    if (!width || !height) return;
    const aspect = width / height;
    const viewHeight = Math.max(1.55, 2.45 / aspect);
    labels.style.left = labels.style.right = `${50 - 112 / (viewHeight * aspect)}%`;
    camera.left = (-viewHeight * aspect) / 2;
    camera.right = (viewHeight * aspect) / 2;
    camera.top = viewHeight / 2;
    camera.bottom = -viewHeight / 2;
    camera.updateProjectionMatrix();
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(width, height);
    render();
  };

  const observer = new ResizeObserver(resize);
  const handle: WorkerShowcaseHandle = {
    element: overlay,
    setAngle: (angle: number): void => {
      workers.forEach((worker) => {
        worker.rotation.y = angle;
      });
      render();
    },
    dispose: (): void => {
      observer.disconnect();
      renderer.dispose();
      overlay.remove();
      delete (window as ShowcaseWindow).__workerShowcase;
    },
  };

  observer.observe(overlay);
  resize();
  (window as ShowcaseWindow).__workerShowcase = handle;
  return handle;
}
