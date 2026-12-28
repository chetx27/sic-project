import type { DetectedObject } from "./types";

function jetColor(v: number): [number, number, number] {
  const x = Math.max(0, Math.min(1, v));
  const r = Math.max(0, Math.min(1, 1.5 - Math.abs(4 * x - 3)));
  const g = Math.max(0, Math.min(1, 1.5 - Math.abs(4 * x - 2)));
  const b = Math.max(0, Math.min(1, 1.5 - Math.abs(4 * x - 1)));
  return [Math.round(r * 255), Math.round(g * 255), Math.round(b * 255)];
}

async function loadImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("Could not load image into canvas (CORS or invalid URL)."));
    img.src = src;
  });
}

/**
 * Generates a compact thumbnail data URL for localStorage history persistence.
 */
export async function createThumbnail(src: string, maxSide = 220): Promise<string> {
  const img = await loadImage(src);
  const scale = Math.min(1, maxSide / Math.max(img.width, img.height));
  const w = Math.max(1, Math.round(img.width * scale));
  const h = Math.max(1, Math.round(img.height * scale));
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  if (!ctx) return src;
  ctx.drawImage(img, 0, 0, w, h);
  return canvas.toDataURL("image/jpeg", 0.78);
}

/**
 * Computes a real client-side spatial saliency / attention heatmap using
 * multi-channel Sobel edge energy + local luminance/chroma contrast (and
 * boosts regions inside DETR bounding boxes when provided).
 *
 * Returns a transparent-blended PNG data URL at display resolution.
 */
export async function computeSaliencyHeatmap(
  src: string,
  detections?: DetectedObject[],
  alpha = 0.56
): Promise<string> {
  const img = await loadImage(src);
  const grid = 64;
  const work = document.createElement("canvas");
  work.width = grid;
  work.height = grid;
  const wctx = work.getContext("2d", { willReadFrequently: true });
  if (!wctx) return "";
  wctx.drawImage(img, 0, 0, grid, grid);
  const pixels = wctx.getImageData(0, 0, grid, grid).data;

  // Luminance & global mean color for spectral-residual-style contrast
  const lum = new Float32Array(grid * grid);
  let meanR = 0,
    meanG = 0,
    meanB = 0;
  for (let i = 0; i < grid * grid; i++) {
    const r = pixels[i * 4];
    const g = pixels[i * 4 + 1];
    const b = pixels[i * 4 + 2];
    lum[i] = 0.299 * r + 0.587 * g + 0.114 * b;
    meanR += r;
    meanG += g;
    meanB += b;
  }
  meanR /= grid * grid;
  meanG /= grid * grid;
  meanB /= grid * grid;

  const raw = new Float32Array(grid * grid);
  for (let y = 1; y < grid - 1; y++) {
    for (let x = 1; x < grid - 1; x++) {
      const idx = y * grid + x;
      const gx =
        -lum[idx - grid - 1] +
        lum[idx - grid + 1] -
        2 * lum[idx - 1] +
        2 * lum[idx + 1] -
        lum[idx + grid - 1] +
        lum[idx + grid + 1];
      const gy =
        -lum[idx - grid - 1] -
        2 * lum[idx - grid] -
        lum[idx - grid + 1] +
        lum[idx + grid - 1] +
        2 * lum[idx + grid] +
        lum[idx + grid + 1];
      const edge = Math.hypot(gx, gy) / 4;

      const r = pixels[idx * 4];
      const g = pixels[idx * 4 + 1];
      const b = pixels[idx * 4 + 2];
      const chromaDist = Math.hypot(r - meanR, g - meanG, b - meanB) * 0.55;

      // Center bias prior (gentle)
      const dx = (x - grid / 2) / (grid / 2);
      const dy = (y - grid / 2) / (grid / 2);
      const center = Math.max(0.45, 1.0 - 0.35 * (dx * dx + dy * dy));

      raw[idx] = (edge * 0.65 + chromaDist * 0.35) * center;
    }
  }

  // Optional DETR spatial attention boost
  if (detections && detections.length > 0 && img.width > 0 && img.height > 0) {
    for (const det of detections) {
      const x0 = Math.max(0, Math.floor((det.box.xmin / img.width) * grid));
      const y0 = Math.max(0, Math.floor((det.box.ymin / img.height) * grid));
      const x1 = Math.min(grid - 1, Math.ceil((det.box.xmax / img.width) * grid));
      const y1 = Math.min(grid - 1, Math.ceil((det.box.ymax / img.height) * grid));
      const cx = (x0 + x1) / 2;
      const cy = (y0 + y1) / 2;
      const rx = Math.max(1, (x1 - x0) / 2);
      const ry = Math.max(1, (y1 - y0) / 2);
      for (let y = y0; y <= y1; y++) {
        for (let x = x0; x <= x1; x++) {
          const dist = ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2;
          const gauss = Math.exp(-dist * 1.4) * det.score;
          raw[y * grid + x] += gauss * 140;
        }
      }
    }
  }

  // Box blur (2 passes) for smooth Grad-CAM-like blobs
  let cur = raw;
  for (let pass = 0; pass < 3; pass++) {
    const next = new Float32Array(grid * grid);
    for (let y = 1; y < grid - 1; y++) {
      for (let x = 1; x < grid - 1; x++) {
        let sum = 0;
        for (let ky = -1; ky <= 1; ky++) {
          for (let kx = -1; kx <= 1; kx++) {
            sum += cur[(y + ky) * grid + (x + kx)];
          }
        }
        next[y * grid + x] = sum / 9;
      }
    }
    cur = next;
  }

  // Normalize [0, 1]
  let maxVal = 1e-6;
  let minVal = Infinity;
  for (let i = 0; i < cur.length; i++) {
    if (cur[i] > maxVal) maxVal = cur[i];
    if (cur[i] < minVal) minVal = cur[i];
  }
  const range = Math.max(1e-6, maxVal - minVal);

  const heatCanvas = document.createElement("canvas");
  heatCanvas.width = grid;
  heatCanvas.height = grid;
  const hctx = heatCanvas.getContext("2d");
  if (!hctx) return "";
  const out = hctx.createImageData(grid, grid);
  for (let i = 0; i < cur.length; i++) {
    const v = Math.pow((cur[i] - minVal) / range, 1.15);
    const [r, g, b] = jetColor(v);
    out.data[i * 4] = r;
    out.data[i * 4 + 1] = g;
    out.data[i * 4 + 2] = b;
    out.data[i * 4 + 3] = Math.round(Math.min(255, alpha * 255 * (0.3 + 0.7 * v)));
  }
  hctx.putImageData(out, 0, 0);

  // Upscale smoothly to natural aspect ratio (capped at 640px)
  const scale = Math.min(1, 640 / Math.max(img.width, img.height));
  const dw = Math.max(1, Math.round(img.width * scale));
  const dh = Math.max(1, Math.round(img.height * scale));
  const finalCanvas = document.createElement("canvas");
  finalCanvas.width = dw;
  finalCanvas.height = dh;
  const fctx = finalCanvas.getContext("2d");
  if (!fctx) return "";
  fctx.imageSmoothingEnabled = true;
  fctx.imageSmoothingQuality = "high";
  fctx.drawImage(heatCanvas, 0, 0, dw, dh);
  return finalCanvas.toDataURL("image/png");
}

/**
 * Returns natural dimensions of an image src for accurate bounding box scaling.
 */
export async function getImageDimensions(src: string): Promise<{ width: number; height: number }> {
  const img = await loadImage(src);
  return { width: img.naturalWidth || img.width, height: img.naturalHeight || img.height };
}
