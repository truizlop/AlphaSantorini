import { wasm, type StateSummary } from "../engine/wasmBridge";
import { BOARD_SIZE, decodeAction, destination } from "./actions";
import type { SearchReply, SearchRequest } from "./search.worker";
import { BoardScene } from "../ui/scene";
import type { BoardView, Target } from "../ui/markers";
import type { Player, Worker as Piece } from "../ui/sceneAssets";
import { Hud, type ModelState, type Play } from "../ui/hud";
import type { ReplayTurn } from "../replay/highlights";

type Move = { id: number; worker: Piece; to: number; build: number };
const cell = ({ row, col }: { row: number; col: number }) => row * BOARD_SIZE + col;
const difficulty = {
  easy: { iterations: 128, temperature: 0.8 },
  medium: { iterations: 256, temperature: 0.4 },
  hard: { iterations: 512, temperature: 0.2 },
  extreme: { iterations: 2048, temperature: 0 },
};

export class GameController {
  private stateHandle = 0;
  private summary!: StateSummary;
  private view!: BoardView;
  private humanPlayer: Player = "one";
  private selected: Piece | null = null;
  private movedTo: number | null = null;
  private armed: number | null = null;
  private history: ReplayTurn[] = [];
  private moves: Move[] = [];
  private last = new Map<Player, Play>();
  private ended = false;
  private winner: Player | null = null;
  private aiThinking = false;
  private search?: Worker;
  private model: ModelState = "loading";
  private hud: Hud;

  constructor(private scene: BoardScene) {
    this.hud = new Hud({
      restart: side => this.newGame(side),
      confirm: () => { if (this.armed !== null) this.activate(this.armed, false); },
      cancel: () => this.cancel(),
      retryAI: () => this.retryAI(),
      exportReplay: async (progress, signal) => {
        const { exportReplay } = await import("../replay/export");
        signal.throwIfAborted();
        this.scene.animateWater = false;
        try {
          await exportReplay(this.history, this.winner, progress, signal);
        } finally {
          this.scene.animateWater = true;
        }
      },
    });
    window.addEventListener("online", () => this.retryAI());
    this.startSearchWorker();
  }

  newGame(player = this.humanPlayer): void {
    if (this.aiThinking || this.model === "failed") {
      this.aiThinking = false;
      this.startSearchWorker();
    }
    this.humanPlayer = player;
    this.hud.reset(player);
    if (this.stateHandle) wasm().releaseState(this.stateHandle);
    this.stateHandle = wasm().createGame();
    this.history = [];
    this.last.clear();
    this.refresh();
  }

  private refresh(play?: Play & { id: number }, value: number | null = null): void {
    this.selected = this.movedTo = this.armed = null;
    const engine = wasm();
    const before = this.summary;
    this.summary = engine.getStateSummary(this.stateHandle);
    this.ended = engine.isTerminal(this.stateHandle);
    const winner = this.ended ? engine.winner(this.stateHandle) : 0;
    this.winner = winner === 1 ? "one" : winner === -1 ? "two" : null;
    this.aiThinking = !this.ended && this.summary.turn !== this.humanPlayer;
    this.moves = [];
    if (!this.ended && this.summary.phase === "play") {
      for (const id of engine.legalActions(this.stateHandle)) {
        const action = decodeAction(id);
        if (action.type !== "move") continue;
        const worker = this.summary.workers.find(w =>
          w.player === this.summary.turn && w.id === action.workerId)!;
        const to = destination(worker.row, worker.col, action.moveDir);
        const build = destination(to.row, to.col, action.buildDir);
        this.moves.push({ id, worker, to: cell(to), build: cell(build) });
      }
    }
    if (play) {
      // Only committed actions enter the film. The engine summaries are
      // independent snapshots, shared between consecutive turns.
      this.history.push({
        ...play, before, after: this.summary, value: this.ended ? winner : value,
        replies: new Set(this.moves.map(move => cell(move.worker) * BOARD_SIZE ** 2 + move.to)).size,
      });
    }
    this.render(!play);
    if (this.aiThinking) this.think();
  }

  private targets(): Map<number, Target> {
    const targets = new Map<number, Target>();
    if (this.aiThinking || this.ended) return targets;
    if (this.summary.phase === "placement") {
      for (const id of wasm().legalActions(this.stateHandle)) targets.set(id, "place");
    } else {
      for (const move of this.moves) {
        if (this.movedTo === null) {
          targets.set(cell(move.worker), "select");
          if (move.worker === this.selected) {
            targets.set(move.to, this.summary.boardHeights[move.to] === 3 ? "win" : "move");
          }
        } else if (move.worker === this.selected && move.to === this.movedTo) {
          targets.set(move.build, "build");
        }
      }
    }
    return targets;
  }

  private render(reset = false): void {
    // A move is reversible until the build commits its encoded action. Only
    // the view moves the worker, so building on its vacated tile stays legal.
    let summary = this.summary;
    const to = this.movedTo;
    if (to !== null) {
      const workers = summary.workers.map(w => w === this.selected ?
        { ...w, row: Math.floor(to / BOARD_SIZE), col: to % BOARD_SIZE } : w);
      summary = { ...summary, workers };
    }
    const winner = this.winner ? this.last.get(this.winner)?.to ?? null : null;
    this.view = {
      summary, targets: this.targets(), last: [...this.last.values()], winner,
      selected: to ?? (this.selected && cell(this.selected)),
    };
    this.scene.update(this.view, reset);
    this.showTurn();
  }

  private showTurn(): void {
    this.hud.show({
      view: this.view, player: this.humanPlayer, thinking: this.aiThinking,
      model: this.model, winner: this.winner, ended: this.ended,
      canCancel: this.selected !== null || this.armed !== null,
    });
    const preview = this.armed ?? this.scene.previewIndex;
    if (preview !== null) this.hud.preview(preview, this.view, this.armed !== null);
  }

  preview(index: number | null): void {
    if (!this.view || this.aiThinking || this.ended || this.armed !== null) return;
    if (this.scene.preview(index)) this.hud.preview(index, this.view, false);
  }

  activate(index: number, touch: boolean): void {
    if (!this.view || this.aiThinking || this.ended) return;
    const target = this.view.targets.get(index);
    if (!target) {
      this.armed = null;
      this.scene.reject(index);
      this.showTurn();
      const heights = this.summary.boardHeights;
      const occupied = this.view.summary.workers.find(w => cell(w) === index);
      const message = this.summary.phase === "placement" ? "That tile is occupied. Choose an open tile." :
        heights[index] === 4 ? "A dome blocks this tower." :
        occupied && this.movedTo !== null ? "Choose an empty tile to build on." :
        occupied?.player === this.humanPlayer ? "This worker has no legal move." :
        occupied ? "That tile belongs to the AI." :
        this.movedTo !== null ? "Build beside the worker you moved." :
        !this.selected ? "Choose a ringed worker first." :
        heights[index] > heights[cell(this.selected)] + 1 ? "Climb only one level at a time." :
          "Move to a neighboring blue tile.";
      this.hud.reject(message);
      return;
    }
    if (touch && target !== "select" && this.armed !== index) {
      this.armed = index;
      this.scene.preview(index);
      this.hud.preview(index, this.view, true);
      return;
    }
    this.armed = null;
    switch (target) {
      case "place":
        this.applyAction(index);
        break;
      case "select":
        this.selected = this.selected && cell(this.selected) === index ? null :
          this.summary.workers.find(w => cell(w) === index)!;
        this.render();
        break;
      case "move":
        this.movedTo = index;
        this.render();
        break;
      case "build":
      case "win": {
        const move = this.moves.find(m => m.worker === this.selected &&
          (target === "win" ? m.to === index : m.to === this.movedTo && m.build === index));
        if (move) this.applyAction(move.id);
        break;
      }
    }
  }

  cancel(): void {
    if (this.armed !== null) {
      this.armed = null;
      this.scene.preview(null);
      this.showTurn();
    } else if (this.movedTo !== null) {
      this.movedTo = null;
      this.render();
    } else if (this.selected) {
      this.selected = null;
      this.render();
    } else {
      this.scene.finishMotion();
    }
  }

  private applyAction(id: number, value: number | null = null): void {
    const engine = wasm();
    const next = engine.applyAction(this.stateHandle, id);
    if (next < 0) return;
    const move = this.moves.find(option => option.id === id);
    const play: Play = {
      player: this.summary.turn, from: move ? cell(move.worker) : null,
      to: move?.to ?? id, build: move?.build ?? null,
      height: move ? this.summary.boardHeights[move.build] + 1 : 0,
    };
    this.last.set(play.player, play);
    this.hud.record(play);
    engine.releaseState(this.stateHandle);
    this.stateHandle = next;
    this.refresh({ ...play, id }, value);
  }

  private retryAI(): void {
    if (this.model !== "baseline" && this.model !== "failed") return;
    this.startSearchWorker();
    this.showTurn();
    if (this.aiThinking) this.think();
  }

  private startSearchWorker(): void {
    this.search?.terminate();
    this.model = "loading";
    try {
      const worker = new Worker(new URL("./search.worker.ts", import.meta.url), { type: "module" });
      this.search = worker;
      worker.onmessage = ({ data }: MessageEvent<SearchReply>) => {
        if (worker !== this.search) return;
        if (data.type === "ready") {
          this.model = data.model ? "model" : "baseline";
          this.showTurn();
        } else if (data.type === "failed") {
          this.searchFailed(data.message);
        } else if (this.aiThinking) {
          const id = data.actionId;
          if (id !== null && wasm().legalActions(this.stateHandle).includes(id)) {
            const previous = this.history[this.history.length - 1];
            if (previous) previous.value = data.before;
            this.applyAction(id, data.after);
          } else this.searchFailed("The search returned no legal move.");
        }
      };
      worker.onerror = event => {
        if (worker === this.search) this.searchFailed(event.message);
      };
    } catch (error) {
      this.searchFailed(String(error));
    }
  }

  private think(): void {
    if (!this.search) {
      this.randomMove();
      return;
    }
    const level = difficulty[this.hud.level as keyof typeof difficulty] ?? difficulty.medium;
    this.search.postMessage({
      actions: this.history.map(turn => turn.id), config: { ...level, explorationConstant: 1.5 },
    } satisfies SearchRequest);
  }

  private searchFailed(message: string): void {
    console.warn("AI search unavailable.", message);
    this.search?.terminate();
    this.search = undefined;
    this.model = "failed";
    if (this.aiThinking) this.randomMove();
    else if (this.view) this.showTurn();
  }

  private randomMove(): void {
    const legal = wasm().legalActions(this.stateHandle);
    if (legal.length) this.applyAction(legal[Math.floor(Math.random() * legal.length)]);
  }
}
