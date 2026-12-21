import { strings } from "../strings";
import type { Player } from "../ui/sceneAssets";
import { encode, type Progress } from "./encode";
import { renderFilm } from "./film";
import type { ReplayTurn } from "./highlights";

function download(file: File): void {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(file);
  link.download = file.name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 30_000);
}

// Web Share needs a fresh gesture after a long render. Keep the existing
// Cancel action usable until the player taps to open the native sheet.
async function share(file: File, signal: AbortSignal): Promise<void> {
  const button = document.createElement("button");
  button.className = "link";
  button.textContent = strings.shareVideo;
  document.getElementById("replay-label")!.replaceChildren(button);
  button.focus({ preventScroll: true });
  try {
    await new Promise<void>((resolve, reject) => {
      signal.addEventListener("abort", () => reject(signal.reason), { once: true });
      button.onclick = () => {
        button.disabled = true;
        navigator.share({ files: [file] }).then(resolve, reject);
      };
    });
  } finally {
    button.remove();
  }
}

export async function exportReplay(history: ReplayTurn[], winner: Player | null,
  progress: Progress, signal: AbortSignal): Promise<void> {
  progress(0, strings.preparing);
  const video = await renderFilm(history, winner, signal, film => encode(film, progress, signal));
  signal.throwIfAborted();
  const now = new Date();
  const date = [now.getFullYear(), now.getMonth() + 1, now.getDate()].map(n => String(n).padStart(2, "0")).join("");
  const extension = video.type === "video/mp4" ? "mp4" : "webm";
  const file = new File([video], `alphasantorini-replay-${date}.${extension}`, { type: video.type });
  const ios = /iPad|iPhone|iPod/.test(navigator.userAgent) ||
    (navigator.platform === "MacIntel" && navigator.maxTouchPoints > 1);
  if (ios && typeof navigator.share === "function" && navigator.canShare?.({ files: [file] })) {
    progress(1, strings.replayReady);
    try {
      await share(file, signal);
      return;
    } catch (error) {
      if ((error as Error).name === "AbortError") throw error;
      // Keep the finished file if the OS cannot open the sheet.
      console.warn("Could not share the replay. Downloading instead.", error);
    }
  }
  download(file);
}
