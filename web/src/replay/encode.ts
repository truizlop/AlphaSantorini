import { ArrayBufferTarget, Muxer } from "mp4-muxer";
import { strings } from "../strings";
import { FPS, type Film } from "./film";

export type Progress = (fraction: number, label: string) => void;
const bitrate = 8_000_000;
const timestamp = (frame: number) => Math.round(frame * 1_000_000 / FPS);
const yieldToPage = (ms = 0) => new Promise(resolve => setTimeout(resolve, ms));

async function mp4({ canvas, frames, draw }: Film, progress: Progress, signal: AbortSignal): Promise<Blob | null> {
  if (typeof VideoEncoder === "undefined" || typeof VideoFrame === "undefined") return null;
  const { width, height } = canvas;
  // Baseline level 4.0 fits 1080p30 without reordering frames.
  const config: VideoEncoderConfig = {
    codec: "avc1.420028", width, height, bitrate, framerate: FPS, avc: { format: "avc" },
  };
  if (!(await VideoEncoder.isConfigSupported(config)).supported) return null;
  const target = new ArrayBufferTarget();
  const muxer = new Muxer({
    target, video: { codec: "avc", width, height, frameRate: FPS },
    fastStart: { expectedVideoChunks: frames },
  });
  let written = 0;
  let failure: unknown;
  const encoder = new VideoEncoder({
    error: error => { failure = error; },
    output: (chunk, metadata) => {
      try {
        // Safari can omit chunk.duration. Use our integer frame clock for
        // both timestamps and durations all the way through to the muxer.
        const bytes = new Uint8Array(chunk.byteLength);
        chunk.copyTo(bytes);
        muxer.addVideoChunkRaw(bytes, chunk.type, timestamp(written),
          timestamp(written + 1) - timestamp(written), metadata);
        written++;
      } catch (error) { failure = error; }
    },
  });
  const close = () => { if (encoder.state !== "closed") encoder.close(); };
  signal.addEventListener("abort", close);
  try {
    encoder.configure(config);
    let previous = "";
    for (let i = 0; i < frames; i++) {
      // Bound the uncompressed frames in flight and give Cancel a turn
      // even when a hardware encoder drains its queue immediately.
      if (i % 3 === 0) await yieldToPage();
      while (encoder.encodeQueueSize >= 3 && !failure && !signal.aborted) await yieldToPage(4);
      signal.throwIfAborted();
      if (failure) throw failure;
      const label = draw(i);
      const frame = new VideoFrame(canvas, { timestamp: timestamp(i), duration: timestamp(i + 1) - timestamp(i) });
      try {
        encoder.encode(frame, { keyFrame: label !== previous || i % (FPS * 2) === 0 });
      } finally {
        frame.close();
      }
      if (i % 3 === 0) progress(0.98 * i / frames, label);
      previous = label;
    }
    progress(0.99, strings.finishing);
    await encoder.flush();
    signal.throwIfAborted();
    if (failure) throw failure;
    if (written !== frames) throw new Error("H.264 encoder dropped frames.");
    muxer.finalize();
    return new Blob([target.buffer], { type: "video/mp4" });
  } finally {
    signal.removeEventListener("abort", close);
    close();
  }
}

async function record({ canvas, frames, draw }: Film, progress: Progress, signal: AbortSignal): Promise<Blob> {
  const mimeType = ["video/mp4;codecs=avc1.420028", "video/mp4", "video/webm;codecs=vp8", "video/webm"]
    .find(type => MediaRecorder.isTypeSupported(type));
  if (!mimeType) throw new Error("No supported video recorder.");
  let stream = canvas.captureStream(0);
  let track = stream.getVideoTracks()[0] as CanvasCaptureMediaStreamTrack;
  if (!track.requestFrame) {
    track.stop();
    stream = canvas.captureStream(FPS);
    track = stream.getVideoTracks()[0] as CanvasCaptureMediaStreamTrack;
  }
  const chunks: Blob[] = [];
  let recorder: MediaRecorder | undefined;
  try {
    recorder = new MediaRecorder(stream, { mimeType, videoBitsPerSecond: bitrate });
    const stopped = new Promise<void>(resolve => { recorder!.onstop = () => resolve(); });
    recorder.ondataavailable = ({ data }) => { if (data.size) chunks.push(data); };
    draw(0); // Warm shaders before starting the recorder's wall clock.
    recorder.start(1000);
    const start = performance.now();
    let i = 0;
    while (i < frames) {
      signal.throwIfAborted();
      if (recorder.state === "inactive") throw new Error("Recording stopped unexpectedly.");
      const label = draw(i);
      track.requestFrame?.();
      progress(i / frames, label);
      await yieldToPage(start + (i + 1) * 1000 / FPS - performance.now());
      // MediaRecorder timestamps are wall time. On a slow device sample
      // the same timeline at the next due frame, keeping the reel short.
      i = Math.max(i + 1, Math.floor((performance.now() - start) * FPS / 1000));
    }
    signal.throwIfAborted();
    recorder.stop();
    await stopped;
    signal.throwIfAborted();
    if (!chunks.length) throw new Error("The video recorder returned no frames.");
    return new Blob(chunks, { type: mimeType.split(";")[0] });
  } finally {
    if (recorder?.state === "recording") recorder.stop();
    track.stop();
  }
}

export async function encode(film: Film, progress: Progress, signal: AbortSignal): Promise<Blob> {
  try {
    const video = await mp4(film, progress, signal);
    if (video) return video;
  } catch (error) {
    signal.throwIfAborted();
    // Some devices report support but reject hardware encoder creation.
    console.warn("H.264 encoding unavailable. Trying MediaRecorder.", error);
  }
  signal.throwIfAborted();
  return record(film, progress, signal);
}
