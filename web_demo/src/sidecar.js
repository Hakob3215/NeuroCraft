/**
 * Optional paired AI telemetry sidecar loader (<name>.telemetry.json.gz or .json).
 * Plain .mcpr replays without a sidecar work cleanly with zero errors.
 */

async function gunzipToString(arrayBuffer) {
  const bytes = new Uint8Array(arrayBuffer);
  // Check gzip magic bytes 0x1f 0x8b
  if (bytes.length >= 2 && bytes[0] === 0x1f && bytes[1] === 0x8b) {
    if (typeof DecompressionStream === 'undefined') {
      throw new Error('Browser does not support DecompressionStream("gzip")');
    }
    const ds = new DecompressionStream('gzip');
    const stream = new Response(bytes).body.pipeThrough(ds);
    return await new Response(stream).text();
  }
  return new TextDecoder('utf-8').decode(bytes);
}

export class TelemetrySidecar {
  constructor(data) {
    this.meta = data.meta || {};
    this.frames = Array.isArray(data.frames) ? data.frames : [];
    // Ensure frames are sorted by timestampMs (fallback to tick * 50)
    this.frames.sort((a, b) => this._frameTime(a) - this._frameTime(b));
  }

  _frameTime(frame) {
    if (typeof frame.t === 'number') return frame.t;
    if (typeof frame.timestampMs === 'number') return frame.timestampMs;
    if (typeof frame.tick === 'number') return frame.tick * 50;
    return 0;
  }

  /**
   * Binary search for the latest telemetry frame at or before timestampMs.
   */
  getFrameAt(timestampMs) {
    if (this.frames.length === 0) return null;
    let lo = 0;
    let hi = this.frames.length - 1;
    let best = 0;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      if (this._frameTime(this.frames[mid]) <= timestampMs) {
        best = mid;
        lo = mid + 1;
      } else {
        hi = mid - 1;
      }
    }
    return this.frames[best];
  }

  static async fromBuffer(arrayBuffer) {
    const text = await gunzipToString(arrayBuffer);
    const data = JSON.parse(text);
    return new TelemetrySidecar(data);
  }

  static async tryFetch(url) {
    if (!url) return null;
    try {
      const res = await fetch(url);
      if (!res.ok) return null;
      const buf = await res.arrayBuffer();
      return await TelemetrySidecar.fromBuffer(buf);
    } catch {
      return null;
    }
  }
}
