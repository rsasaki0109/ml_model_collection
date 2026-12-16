// Record the viewer canvas (frame + overlays) to a video file with MediaRecorder.
// The canvas changes once per inference step, so the clip has the demo's own frame
// rate, in real time. No DOM besides the canvas; no upload.

const TYPES = [
  ["video/mp4;codecs=avc1", "mp4"],     // Safari, recent Chrome
  ["video/mp4", "mp4"],
  ["video/webm;codecs=vp9", "webm"],
  ["video/webm;codecs=vp8", "webm"],
  ["video/webm", "webm"],
];

/** The container this browser can record the canvas to, or null. */
export function recordFormat() {
  if (typeof MediaRecorder === "undefined" || !HTMLCanvasElement.prototype.captureStream) return null;
  for (const [mime, ext] of TYPES) if (MediaRecorder.isTypeSupported(mime)) return { mime, ext };
  return null;
}

/**
 * Start recording `canvas`. Returns {stop() -> Promise<Blob>, ext, started}; recording
 * also ends (and the promise resolves) if the stream does.
 */
export function startRecording(canvas, { fps = 30, bitrate } = {}) {
  const fmt = recordFormat();
  if (!fmt) throw new Error("MediaRecorder is not available");
  const stream = canvas.captureStream(fps);
  const px = canvas.width * canvas.height;
  const rec = new MediaRecorder(stream, {
    mimeType: fmt.mime,
    videoBitsPerSecond: bitrate ?? Math.round(Math.min(12e6, Math.max(2e6, px * 4))),
  });
  const chunks = [];
  rec.ondataavailable = (e) => { if (e.data.size) chunks.push(e.data); };
  const done = new Promise((resolve) => {
    rec.onstop = () => {
      stream.getTracks().forEach((tr) => tr.stop());
      resolve(new Blob(chunks, { type: fmt.mime.split(";")[0] }));
    };
  });
  rec.start(1000);
  return {
    ext: fmt.ext,
    started: performance.now(),
    get active() { return rec.state !== "inactive"; },
    stop() { if (rec.state !== "inactive") rec.stop(); return done; },
  };
}
