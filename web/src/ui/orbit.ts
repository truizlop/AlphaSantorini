import * as THREE from "three";

type CameraPose = {
  yaw: number; tilt: number; zoom: number;
  x: number; z: number; height: number; victory: number;
};

const rest: CameraPose = { yaw: 0, tilt: 0, zoom: 1, x: 0, z: 0, height: 0, victory: 0 };
const properties = Object.keys(rest) as (keyof CameraPose)[];
const clamp = THREE.MathUtils.clamp;

export class Orbit {
  readonly camera = new THREE.PerspectiveCamera(26, 1, 0.1, 100);
  private pose = { ...rest };
  private target = { ...rest };
  private narrow = false;
  private zoomDistance = 1;
  private start = new THREE.Vector2();
  private pointers = new Map<number, THREE.Vector2>();
  private dragged = false;
  private focusing = false;

  constructor(
    private canvas: HTMLCanvasElement,
    private hover: (x: number, y: number) => void,
    private leave: () => void,
    private activate: (x: number, y: number, touch: boolean) => void,
  ) {
    canvas.addEventListener("pointerdown", (event) => {
      if (event.button !== 0) return;
      const p = new THREE.Vector2(event.clientX, event.clientY);
      if (!this.pointers.size) this.start.copy(p);
      this.pointers.set(event.pointerId, p);
      this.dragged = this.pointers.size > 1;
      canvas.setPointerCapture(event.pointerId);
    });
    canvas.addEventListener("pointermove", (event) => this.move(event));
    canvas.addEventListener("pointerup", (event) => {
      if (!this.pointers.delete(event.pointerId)) return;
      if (this.pointers.size === 0) {
        this.canvas.classList.remove("dragging");
        if (!this.dragged) this.activate(event.clientX, event.clientY, event.pointerType !== "mouse");
      }
    });
    const cancel = (event: PointerEvent) => {
      if (!this.pointers.delete(event.pointerId)) return;
      this.dragged = true;
      canvas.classList.remove("dragging");
    };
    canvas.addEventListener("lostpointercapture", cancel);
    canvas.addEventListener("pointercancel", cancel);
    canvas.addEventListener("pointerleave", (event) => {
      if (event.pointerType === "mouse" && !this.pointers.size) this.leave();
    });
    canvas.addEventListener("wheel", (event) => {
      event.preventDefault();
      const delta = event.deltaY * (event.deltaMode === 1 ? 18 : 1);
      this.zoom(Math.exp(-clamp(delta, -120, 120) * 0.0015));
    }, { passive: false });
    canvas.addEventListener("contextmenu", (event) => event.preventDefault());
  }

  private move(event: PointerEvent): void {
    const p = this.pointers.get(event.pointerId);
    const { clientX: x, clientY: y } = event;
    if (!p) {
      if (!this.pointers.size && event.pointerType === "mouse") this.hover(x, y);
      return;
    }
    const dx = x - p.x;
    const dy = y - p.y;
    if (this.pointers.size === 2) {
      const other = [...this.pointers.values()].find(point => point !== p)!;
      const distance = Math.max(10, p.distanceTo(other));
      p.set(x, y);
      this.zoom(p.distanceTo(other) / distance);
      return;
    }
    p.set(x, y);
    if (!this.dragged && p.distanceTo(this.start) <= (event.pointerType === "mouse" ? 4 : 9)) return;
    if (!this.dragged) {
      this.leave();
      this.dragged = true;
      this.canvas.classList.add("dragging");
    }
    this.focusing = false;
    this.target.yaw -= dx * 0.007;
    this.target.tilt = clamp(this.target.tilt + dy * 0.005, -0.29, 0.5);
  }

  resize(width: number, height: number): void {
    const aspect = width / height;
    this.narrow = width < 550 || aspect < 0.86;
    // Compensate for perspective at the near cliff and leave room for the
    // pier, including when a fold changes both the aspect and pixel ratio.
    const horizontal = this.narrow ? 4.25 : 4.84;
    const vertical = this.narrow ? 4.03 : 4.28;
    const tan = Math.tan(THREE.MathUtils.degToRad(this.camera.fov / 2));
    this.zoomDistance = Math.max(horizontal / aspect, vertical) / tan;
    const scale = 1 / (2 * tan * this.zoomDistance);
    this.camera.setViewOffset(width, height, -height * scale * 0.255, height * scale * 0.17, width, height);
    this.placeCamera();
  }

  private bearing({ yaw, victory }: CameraPose, narrow: boolean): number {
    // Interpolate the framing independently of user rotation. A fold during
    // the final camera move should use the new display's end angle as well.
    return yaw + (narrow ? 0.145 - victory * 0.12 : 0.35 - victory * 0.25);
  }

  private eye(pose: CameraPose, narrow: boolean, result: THREE.Vector3): THREE.Vector3 {
    const { x, z, height, zoom, tilt } = pose;
    const pitch = (narrow ? 0.965 : 0.832) + tilt;
    const yaw = this.bearing(pose, narrow);
    const distance = this.zoomDistance / zoom;
    const y = height - 0.74;
    const horizontal = Math.cos(pitch) * distance;
    return result.set(x + Math.sin(yaw) * horizontal, y + Math.sin(pitch) * distance,
      z + Math.cos(yaw) * horizontal);
  }

  private placeCamera(): void {
    this.eye(this.pose, this.narrow, this.camera.position);
    this.camera.lookAt(this.pose.x, this.pose.height - 0.74, this.pose.z);
    this.camera.updateMatrixWorld();
  }

  step(elapsed: number, instant: boolean): boolean {
    const ease = instant ? 1 : 1 - Math.exp(-elapsed / (this.focusing ? 235 : 70));
    let changing = false;
    for (const key of properties) {
      const diff = this.target[key] - this.pose[key];
      if (!diff) continue;
      changing = true;
      this.pose[key] = Math.abs(diff) < 0.0001 ? this.target[key] : this.pose[key] + diff * ease;
    }
    if (changing) this.placeCamera();
    return changing;
  }

  reset(): void {
    this.focusing = false;
    this.target = { ...rest };
    this.pose.yaw = Math.atan2(Math.sin(this.pose.yaw), Math.cos(this.pose.yaw));
  }

  zoom(factor: number): void {
    this.focusing = false;
    this.target.zoom = clamp(this.target.zoom * factor, 0.82, 1.65);
    this.leave();
  }

  celebrate(point: THREE.Vector3, clearView: (eye: THREE.Vector3) => boolean): void {
    this.focusing = true;
    this.target = {
      x: point.x * 0.09, z: point.z * 0.09, height: point.y * 0.08,
      zoom: 1.065, tilt: -0.12, yaw: this.pose.yaw, victory: 1,
    };
    // A tower in the foreground can hide a worker behind the winner.
    // Lift just far enough for the final view to work on either display.
    const eye = new THREE.Vector3();
    for (const tilt of [-0.12, 0, 0.12, 0.24, 0.36]) {
      this.target.tilt = tilt;
      this.target.zoom = 1.065 - 0.2 * Math.max(0, tilt);
      if (clearView(this.eye(this.target, false, eye)) && clearView(this.eye(this.target, true, eye))) break;
    }
  }

  boardDirection(horizontal: number, vertical: number): [number, number] {
    const turns = Math.round(this.bearing(this.pose, this.narrow) / (Math.PI / 2));
    const sin = Math.round(Math.sin(turns * Math.PI / 2));
    const cos = Math.round(Math.cos(turns * Math.PI / 2));
    return [vertical * cos - horizontal * sin, horizontal * cos + vertical * sin];
  }
}
