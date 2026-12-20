import { init } from "santoriniwasm";

export type StateSummary = {
  phase: "placement" | "play";
  turn: "one" | "two";
  boardHeights: number[];
  workers: Array<{ player: "one" | "two"; id: "one" | "two"; row: number; col: number }>;
};

type SantoriniWasmExports = {
  createGame: () => number;
  cloneState: (handle: number) => number;
  releaseState: (handle: number) => void;
  getStateSummary: (handle: number) => StateSummary;
  legalActions: (handle: number) => number[];
  applyAction: (handle: number, action: number) => number;
  isTerminal: (handle: number) => boolean;
  winner: (handle: number) => number;
  encodeState: (handle: number) => number[];
};

let wasmExports: SantoriniWasmExports | null = null;
let wasmReady: Promise<void> | null = null;

export async function initWasm(): Promise<void> {
  if (wasmReady) {
    return wasmReady;
  }

  wasmReady = (async () => {
    // Both the page and the search worker use the generated Swift runtime.
    // Bundling its imports also resolves the WASI shim in module workers.
    await init({ module: fetch(`${import.meta.env.BASE_URL}wasm/SantoriniWasm.wasm`) });
    const exports = (globalThis as { SantoriniWasm?: SantoriniWasmExports }).SantoriniWasm;
    if (!exports) {
      throw new Error("SantoriniWasm exports not found. Did the WASM bundle load?");
    }
    wasmExports = exports;
  })();

  return wasmReady;
}

export function wasm(): SantoriniWasmExports {
  if (!wasmExports) {
    throw new Error("WASM not initialized. Call initWasm() first.");
  }
  return wasmExports;
}
