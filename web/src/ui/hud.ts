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
  retryAI: () => void;
}

const element = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;

function setupGuide(): void {
  const dialog = element<HTMLDialogElement>("rules-dialog");
  const steps = element("rule-steps");
  const previous = element<HTMLButtonElement>("previous-rule");
  const next = element<HTMLButtonElement>("next-rule");
  const slides = [...steps.querySelectorAll("figure")];
  const last = slides.length - 1;
  let index = 0;
  const show = (step: number) => {
    if (step < 0 || step > last) return;
    index = step;
    slides.forEach((slide, i) => { slide.hidden = i !== index; });
    previous.disabled = index === 0;
    next.textContent = index === last ? "Done" : "Next";
    element("rule-count").textContent = `${index + 1} of ${slides.length}`;
  };
  element("open-rules").addEventListener("click", () => {
    show(0);
    dialog.showModal();
  });
  previous.addEventListener("click", () => show(index - 1));
  next.addEventListener("click", () => index === last ? dialog.close() : show(index + 1));
  dialog.addEventListener("keydown", event => {
    if (event.key === "ArrowLeft") show(index - 1);
    else if (event.key === "ArrowRight") show(index + 1);
    else if (event.key === "Home") show(0);
    else if (event.key === "End") show(last);
    else return;
    event.preventDefault();
  });

  let start: PointerEvent | undefined;
  steps.addEventListener("pointerdown", event => {
    if (!event.isPrimary || event.button !== 0) return;
    steps.setPointerCapture(event.pointerId);
    start = event;
  });
  steps.addEventListener("pointerup", event => {
    if (start?.pointerId !== event.pointerId) return;
    const dx = event.clientX - start.clientX;
    const dy = event.clientY - start.clientY;
    if (Math.abs(dx) > Math.max(36, Math.abs(dy))) show(index + Math.sign(-dx));
  });
  steps.addEventListener("lostpointercapture", () => { start = undefined; });
}

export class Hud {
  private side = element<HTMLSelectElement>("side");
  private difficulty = element<HTMLSelectElement>("difficulty");
  private current = element("current");
  private compact = element("compact-turn");
  private compactTurn = "";
  private status = element("status");
  private confirm = element<HTMLButtonElement>("confirm-move");
  private cancel = element<HTMLButtonElement>("cancel-move");
  private history = element("history");
  private moves = element("moves");
  private historyDialog = element<HTMLDialogElement>("history-dialog");
  private switchDialog = element<HTMLDialogElement>("side-dialog");
  private menu = element<HTMLDialogElement>("game-menu");
  private human: Player = "one";
  private ended = false;
  private instruction = "";
  private errorTimer?: number;

  constructor(controls: Controls) {
    const open = element("open-menu");
    const hud = element("hud");
    const masthead = element("masthead");
    const settings = element("settings");
    const journal = element("journal");
    // Reuse the rail's controls and history in the phone sheet.
    open.addEventListener("click", () => {
      this.menu.append(masthead, settings, journal);
      this.menu.showModal();
      this.menu.scrollTop = 0;
    });
    this.menu.addEventListener("close", () => {
      if (this.menu.open) return;
      hud.prepend(masthead);
      hud.append(journal, settings);
    });
    this.menu.addEventListener("click", event => {
      if (event.target !== this.menu) return;
      const { left, right, top } = this.menu.getBoundingClientRect();
      if (event.clientY < top || event.clientX < left || event.clientX > right) this.menu.close();
    });
    const layout = new ResizeObserver(() => {
      if (this.menu.open && !open.offsetWidth) this.menu.close();
    });
    layout.observe(open);
    element("close-menu").addEventListener("click", () => this.menu.close());
    element("reset-view").addEventListener("click", () => this.menu.close());
    element("new-game").addEventListener("click", () => controls.restart(this.human));
    element("play-again").addEventListener("click", () => controls.restart(this.human));
    element("retry-ai").addEventListener("click", controls.retryAI);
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

    setupGuide();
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
    this.menu.close();
    this.human = player;
    this.side.value = player;
    element("settings").dataset.side = player;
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
    const degraded = model === "baseline" || model === "failed";
    element("model").dataset.degraded = String(degraded);
    element("retry-ai").hidden = !degraded;
    element("ai-status").textContent = model === "failed" ? "Search unavailable · random moves" :
      model === "baseline" ? "Baseline AI · model unavailable" :
      model === "loading" ? "Loading neural AI…" : "Neural AI ready";
    const menu = element("open-menu");
    menu.dataset.degraded = String(degraded);
    menu.setAttribute("aria-label", degraded ? "Menu · Neural AI unavailable" : "Menu");
    element("play-again").hidden = !ended;
    element("new-game").textContent = ended ? "Play again" : "New game";
    element("turn").textContent = ended ? "Game over" : thinking ? "AI turn" : "Your turn";
    const { boardHeights, workers, phase } = view.summary;
    const targets = [...view.targets.values()];
    const building = targets.includes("build");
    this.current.dataset.building = String(building);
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
    } else if (building) {
      title.textContent = "Build a level";
      this.instruction = `Build next to ${square(view.selected)} on a gold tile.`;
    } else {
      title.textContent = "Move a worker";
      this.instruction = targets.includes("win") ?
        "Step onto the gold arrow to win." : `Choose a blue tile next to ${square(view.selected)}.`;
    }
    const step = phase === "placement" ? "Place" : view.selected === null ? "Select" : building ? "Build" : "Move";
    this.compactTurn = ended ? title.textContent :
      thinking ? model === "loading" ? "Loading AI…" : "AI thinking…" : `Your turn · ${step}`;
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
    const short = target === "build" ? height === 3 ? "Dome" : `Level ${height + 1}` :
      target === "place" ? "Place" : target === "win" ? "Win" :
      target === "select" ? "Select" : target === "move" ? level : "Unavailable";
    this.compact.textContent = `${square(index)} · ${short}`;
  }

  reject(message: string): void {
    this.detail(message, "invalid");
    this.errorTimer = window.setTimeout(() => this.detail(this.instruction), 1700);
  }

  private detail(text: string, kind = "", armed = false): void {
    window.clearTimeout(this.errorTimer);
    this.compact.textContent = kind === "invalid" ? text : this.compactTurn;
    this.compact.dataset.invalid = String(kind === "invalid");
    this.status.textContent = text;
    this.status.dataset.invalid = String(kind === "invalid");
    this.status.dataset.preview = String(kind === "preview");
    this.confirm.hidden = !armed;
  }
}
