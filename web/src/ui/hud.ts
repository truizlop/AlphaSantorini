import { BOARD_SIZE } from "../game/actions";
import type { BoardView } from "./markers";
import type { Player } from "./sceneAssets";

export type Play = {
  player: Player;
  from: number | null;
  to: number;
  build: number | null;
  height: number;
};

export function square(index: number): string {
  return String.fromCharCode(65 + index % BOARD_SIZE) + (BOARD_SIZE - Math.floor(index / BOARD_SIZE));
}

export type ModelState = "loading" | "model" | "baseline" | "failed";

interface Turn {
  view: BoardView;
  player: Player;
  thinking: boolean;
  model: ModelState;
  winner: Player | null;
  ended: boolean;
  canCancel: boolean;
}

interface Controls {
  restart: (side: Player) => void;
  cancel: () => void;
  confirm: () => void;
}

const element = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;

export class Hud {
  private side = element<HTMLSelectElement>("side");
  private difficulty = element<HTMLSelectElement>("difficulty");
  private current = element("current");
  private status = element("status");
  private confirm = element<HTMLButtonElement>("confirm-move");
  private cancel = element<HTMLButtonElement>("cancel-move");
  private history = element("history");
  private moves = element("moves");
  private historyDialog = element<HTMLDialogElement>("history-dialog");
  private switchDialog = element<HTMLDialogElement>("side-dialog");
  private human: Player = "one";
  private ended = false;
  private instruction = "";
  private errorTimer?: number;

  constructor(controls: Controls) {
    element("new-game").addEventListener("click", () => controls.restart(this.human));
    this.confirm.addEventListener("click", controls.confirm);
    this.cancel.addEventListener("click", controls.cancel);
    this.side.addEventListener("change", () => {
      if (!this.ended && this.history.childElementCount) {
        this.switchDialog.returnValue = "";
        this.switchDialog.showModal();
      } else {
        controls.restart(this.side.value as Player);
      }
    });
    this.switchDialog.addEventListener("close", () => {
      if (this.switchDialog.returnValue === "switch") controls.restart(this.side.value as Player);
      else this.side.value = this.human;
    });

    const rules = element<HTMLDialogElement>("rules-dialog");
    element("open-rules").addEventListener("click", () => rules.showModal());
    const list = element("move-list");
    element("open-history").addEventListener("click", () => {
      this.historyDialog.append(list);
      this.historyDialog.showModal();
      list.scrollTop = 0;
    });
    this.historyDialog.addEventListener("close", () => {
      this.moves.append(list);
      list.scrollTop = 0;
    });
    window.addEventListener("keydown", event => {
      if (event.key === "Escape" && !document.querySelector("dialog[open]")) controls.cancel();
    });
  }

  get level(): string {
    return this.difficulty.value;
  }

  reset(player: Player): void {
    this.human = player;
    this.side.value = player;
    element("hud").dataset.side = player;
    this.history.replaceChildren();
    this.moves.hidden = true;
    element("objective").hidden = false;
  }

  record(play: Play): void {
    this.moves.hidden = false;
    element("objective").hidden = true;
    const row = document.createElement("li");
    row.dataset.player = play.player;
    const field = (name: string, value: string) => {
      const item = document.createElement("span");
      item.className = name;
      item.textContent = value;
      row.append(item);
      return item;
    };
    field("number", String(this.history.childElementCount + 1));
    field("player", play.player === this.human ? "You" : "AI");
    field("move", play.from === null ? `Place ${square(play.to)}` : `${square(play.from)} → ${square(play.to)}`);
    if (play.build !== null) {
      const what = play.height === 4 ? "Dome" : `Level ${play.height}`;
      const where = square(play.build);
      field("build", `${where} · ${what}`).setAttribute("aria-label", `Built ${what} at ${where}`);
    }
    this.history.prepend(row);
    if (!this.historyDialog.open) element("move-list").scrollTop = 0;
  }

  show({ view, player, thinking, model, winner, ended, canCancel }: Turn): void {
    this.ended = ended;
    this.current.dataset.player = winner ?? view.summary.turn;
    this.current.dataset.thinking = String(thinking);
    this.current.dataset.ended = String(ended);
    this.cancel.hidden = !canCancel;
    const ai = element("ai-status");
    ai.hidden = model === "model" || model === "loading";
    ai.textContent = model === "failed" ? "Search unavailable. AI plays random legal moves." :
      model === "baseline" ? "Baseline AI · model unavailable" : "";
    element("new-game").textContent = ended ? "Play again" : "New game";
    element("turn").textContent = ended ? "Game over" : thinking ? "AI turn" : "Your turn";
    const { boardHeights, workers, phase } = view.summary;
    const title = element("phase");
    if (ended) {
      title.textContent = !winner ? "Draw" : winner === player ? "You win" : "AI wins";
      const top = view.winner;
      this.instruction = !winner ? "Neither side can move." :
        top !== null && boardHeights[top] === 3 ? `Level 3 reached at ${square(top)}.` :
          winner === player ? "The AI has no legal move." : "You have no legal move.";
    } else if (thinking) {
      title.textContent = model === "loading" ? "Loading AI…" : "Thinking…";
      this.instruction = phase === "placement" ? "The AI is placing a worker." : "The AI is choosing a move and build.";
    } else if (phase === "placement") {
      const first = !workers.some(w => w.player === player);
      title.textContent = "Place a worker";
      this.instruction = `Choose an open tile for your ${first ? "first" : "second"} worker.`;
    } else if (view.selected === null) {
      title.textContent = "Select a worker";
      this.instruction = "Choose one of your ringed workers.";
    } else if ([...view.targets.values()].includes("build")) {
      title.textContent = "Build a level";
      this.instruction = `Build next to ${square(view.selected)} on a gold tile.`;
    } else {
      title.textContent = "Move a worker";
      this.instruction = [...view.targets.values()].includes("win") ?
        "Step onto the gold arrow to win." : `Choose a blue tile next to ${square(view.selected)}.`;
    }
    this.detail(this.instruction);
  }

  preview(index: number | null, view: BoardView, armed: boolean): void {
    if (index === null) {
      this.detail(this.instruction);
      return;
    }
    const height = view.summary.boardHeights[index];
    const level = height === 4 ? "Dome" : height ? `Level ${height}` : "Ground";
    const target = view.targets.get(index);
    const action = target === "build" ? height === 3 ? "Build a dome" : `Build level ${height + 1}` :
      target === "place" ? "Place a worker" : target === "win" ? "Level 3 · Win" :
      target === "select" ? `Worker · ${level}` : target === "move" ? `Move · ${level}` :
        `${level} · Unavailable`;
    this.detail(`${square(index)} · ${action}`, "preview", armed);
    if (armed) this.cancel.hidden = false;
  }

  reject(message: string): void {
    this.detail(message, "invalid");
    this.errorTimer = window.setTimeout(() => this.detail(this.instruction), 1700);
  }

  private detail(text: string, kind = "", armed = false): void {
    window.clearTimeout(this.errorTimer);
    this.status.textContent = text;
    this.status.dataset.invalid = String(kind === "invalid");
    this.status.dataset.preview = String(kind === "preview");
    this.confirm.hidden = !armed;
  }
}
