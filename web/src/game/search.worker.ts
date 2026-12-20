import { initWasm, wasm } from "../engine/wasmBridge";
import { selectAction, type MCTSConfig } from "../ai/mcts";
import { isModelReady, loadModel } from "../ai/onnx";

export type SearchRequest = { actions: number[]; config: MCTSConfig };
export type SearchReply =
  | { type: "ready"; model: boolean }
  | { type: "result"; actionId: number | null; before: number; after: number }
  | { type: "failed"; message: string };

function send(reply: SearchReply): void {
  self.postMessage(reply);
}

async function start(): Promise<boolean> {
  await initWasm();
  try {
    await loadModel();
  } catch (error) {
    console.warn("Model unavailable. Using baseline MCTS.", error);
  }
  send({ type: "ready", model: isModelReady() });
  return true;
}

const ready = start().catch(error => {
  send({ type: "failed", message: String(error) });
  return false;
});

// Handles are local to a WASM instance. Replaying a short list of action IDs
// keeps the UI's live state independent of every search and every restart.
self.onmessage = async ({ data }: MessageEvent<SearchRequest>) => {
  try {
    if (!(await ready)) return;
    const engine = wasm();
    let handle = engine.createGame();
    try {
      for (const id of data.actions) {
        const next = engine.applyAction(handle, id);
        if (next < 0) throw new Error("Could not replay the current game.");
        engine.releaseState(handle);
        handle = next;
      }
      const result = await selectAction(handle, data.config);
      console.debug("AI search", result.rootValue, result.distribution);
      // The root follows the human's turn. The chosen child follows the
      // AI's. Convert both side-to-move values to Blue's perspective.
      const sign = engine.getStateSummary(handle).turn === "one" ? 1 : -1;
      send({
        type: "result", actionId: result.actionId,
        before: sign * result.rootValue, after: -sign * result.actionValue,
      });
    } finally {
      engine.releaseState(handle);
    }
  } catch (error) {
    send({ type: "failed", message: String(error) });
  }
};
