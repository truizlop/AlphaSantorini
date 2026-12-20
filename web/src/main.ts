import "./styles.css";

import { initWasm } from "./engine/wasmBridge";
import { GameController } from "./game/controller";
import { prepareInstallation } from "./installation";
import { BoardScene } from "./ui/scene";

async function main(): Promise<void> {
  prepareInstallation();
  const loading = document.getElementById("loading-overlay")!;
  if (new URLSearchParams(location.search).has("worker-showcase")) {
    loading.remove();
    const { mountWorkerShowcase } = await import("./ui/workerShowcase");
    mountWorkerShowcase();
    return;
  }

  try {
    // Let WebKit paint the sea-colored launch screen before the synchronous
    // WebGL setup. Otherwise the Home Screen splash can fade to white.
    if (matchMedia("(display-mode: standalone)").matches) {
      await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
    }
    let controller: GameController;
    const scene = new BoardScene(document.getElementById("scene")!, {
      activate: (index, touch) => controller.activate(index, touch),
      preview: index => controller.preview(index),
      cancel: () => controller.cancel(),
    });
    await Promise.all([scene.ready, initWasm()]);
    controller = new GameController(scene);
    controller.newGame();
    document.getElementById("app")!.inert = false;
    loading.remove();
  } catch (error) {
    console.error(error);
    document.getElementById("loading-stage")!.textContent =
      "The board couldn’t load. Check your connection and WebGL support.";
    const retry = document.getElementById("retry")!;
    retry.hidden = false;
    retry.addEventListener("click", () => location.reload());
  }
}

void main();
