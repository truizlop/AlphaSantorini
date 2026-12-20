import type { StateSummary } from "../engine/wasmBridge";
import { BOARD_SIZE } from "../game/actions";
import { square, type Play } from "../ui/hud";
import type { Player } from "../ui/sceneAssets";

export type ReplayTurn = Play & {
  id: number;
  before: StateSummary;
  after: StateSummary;
  value: number | null; // Blue's evaluation after the turn, in [-1, 1].
  replies: number; // Distinct worker moves, independent of build choice.
};
type Move = ReplayTurn & { from: number; build: number };

export const side = (player: Player) => player === "one" ? "Blue" : "Coral";

function canClimb(state: StateSummary, player: Player, tower: number): boolean {
  return state.workers.some(({ player: owner, row, col }) => owner === player &&
    state.boardHeights[row * BOARD_SIZE + col] === 2 &&
    Math.abs(row - Math.floor(tower / BOARD_SIZE)) <= 1 && Math.abs(col - tower % BOARD_SIZE) <= 1);
}

function highlight(turn: Move, move: number, previous: number | null, last: boolean) {
  const { player, before, after, to, build, height, replies, value } = turn;
  const level = before.boardHeights[to];
  const climb = level > before.boardHeights[turn.from];
  const dome = height === 4;
  const block = dome && canClimb(before, after.turn, build);
  const threat = after.boardHeights.some((h, index) => h === 3 && canClimb(after, player, index) &&
    !after.workers.some(w => w.row * BOARD_SIZE + w.col === index) &&
    (before.boardHeights[index] < 3 || !canClimb(before, player, index)));
  const swing = value == null || previous == null ? 0 : Math.abs(value - previous);
  // A full point of evaluation is worth a direct defense. Tactical cues
  // still distinguish moves when the baseline search has a flat score.
  const score = 5 * swing + (block ? 5 : dome ? 2 : 0) + (threat ? 3 : 0) +
    (replies === 1 ? 5 : replies === 2 ? 1 : 0) + (climb ? level : 0) + height * 0.2;
  const action = last && level === 3 ? `reaches level 3 at ${square(to)}` :
    last && replies === 0 ? "leaves no legal move" :
    block ? `blocks the climb at ${square(build)}` :
    dome ? `caps ${square(build)} with a dome` :
    replies === 1 ? "leaves just one reply" :
    climb ? `climbs to level ${level} at ${square(to)}` :
    height === 3 ? `raises ${square(build)} to level 3` :
    `moves to ${square(to)} and builds at ${square(build)}`;
  return { turn, move, score, swing, caption: `${side(player)} ${action}`, last };
}

export type Highlight = ReturnType<typeof highlight>;

export function highlights(history: ReplayTurn[]): Highlight[] {
  const moves = history.filter((turn): turn is Move => turn.from !== null && turn.build !== null);
  if (!moves.length) throw new Error("No completed moves to export.");
  const opening = history.length - moves.length;
  const candidates = moves.map((turn, i) =>
    highlight(turn, i + 1, history[opening + i - 1]?.value, i === moves.length - 1));
  const count = Math.min(candidates.length, 5 + Math.min(2, Math.floor(candidates.length / 12)));
  const selected = new Set([candidates.pop()!]);
  // Keep the biggest change of fortune, and give long games an early
  // beat before the board fills with towers.
  const swing = candidates.sort((a, b) => b.swing - a.swing)[0];
  if (swing?.swing >= 0.3) selected.add(swing);
  const early = Math.ceil(moves.length / 3);
  if (moves.length > 20 && [...selected].every(shot => shot.move > early)) {
    const first = candidates.filter(shot => shot.move <= early).sort((a, b) => b.score - a.score)[0];
    selected.add(first);
  }
  while (selected.size < count) {
    // Break ties in favor of a different part of the match. A real
    // exchange (threat, immediate defense) can still make consecutive cuts.
    const cuts = [...selected];
    const rank = ({ score, move }: Highlight) =>
      score + Math.min(6, ...cuts.map(shot => Math.abs(shot.move - move))) * 0.32;
    const remaining = candidates.filter(shot => !selected.has(shot));
    selected.add(remaining.sort((a, b) => rank(b) - rank(a))[0]);
  }
  return [...selected].sort((a, b) => a.move - b.move);
}
