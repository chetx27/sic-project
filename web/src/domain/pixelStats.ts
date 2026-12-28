export interface PixelStats {
  width: number;
  height: number;
  megapixels: number;
  aspectRatio: string;
  orientation: "landscape" | "portrait" | "square";
  meanR: number;
  meanG: number;
  meanB: number;
  meanLuminance: number;
  rmsContrast: number;
  histogram: number[]; // 24 normalized bins [0, 1]
}

function gcd(a: number, b: number): number {
  let x = Math.abs(Math.round(a));
  let y = Math.abs(Math.round(b));
  while (y !== 0) {
    const t = y;
    y = x % y;
    x = t;
  }
  return x || 1;
}

/**
 * Computes real image pixel statistics locally via an offscreen canvas.
 * Downsamples to max 256px on the long edge to keep main-thread work fast.
 */
export async function computePixelStats(src: string): Promise<PixelStats> {
  const img = await new Promise<HTMLImageElement>((resolve, reject) => {
    const el = new Image();
    el.crossOrigin = "anonymous";
    el.onload = () => resolve(el);
    el.onerror = () => reject(new Error("Could not decode image for pixel analysis."));
    el.src = src;
  });

  const w = img.naturalWidth;
  const h = img.naturalHeight;
  const scale = Math.min(1, 256 / Math.max(w, h, 1));
  const sw = Math.max(1, Math.round(w * scale));
  const sh = Math.max(1, Math.round(h * scale));

  const canvas = document.createElement("canvas");
  canvas.width = sw;
  canvas.height = sh;
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("Canvas 2D context unavailable.");
  ctx.drawImage(img, 0, 0, sw, sh);

  const { data } = ctx.getImageData(0, 0, sw, sh);
  const count = sw * sh;
  const bins = new Array<number>(24).fill(0);
  let sumR = 0;
  let sumG = 0;
  let sumB = 0;
  let sumL = 0;
  let sumL2 = 0;

  for (let i = 0; i < data.length; i += 4) {
    const r = data[i];
    const g = data[i + 1];
    const b = data[i + 2];
    const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    sumR += r;
    sumG += g;
    sumB += b;
    sumL += lum;
    sumL2 += lum * lum;
    const bin = Math.min(23, Math.floor((lum / 256) * 24));
    bins[bin] += 1;
  }

  const meanL = sumL / count;
  const variance = Math.max(0, sumL2 / count - meanL * meanL);
  const maxBin = Math.max(1, ...bins);
  const d = gcd(w, h);
  const ar = w / d <= 32 && h / d <= 32 ? `${w / d}:${h / d}` : (w / Math.max(1, h)).toFixed(2) + ":1";

  return {
    width: w,
    height: h,
    megapixels: Number(((w * h) / 1_000_000).toFixed(2)),
    aspectRatio: ar,
    orientation: w === h ? "square" : w > h ? "landscape" : "portrait",
    meanR: Math.round(sumR / count),
    meanG: Math.round(sumG / count),
    meanB: Math.round(sumB / count),
    meanLuminance: Math.round(meanL),
    rmsContrast: Math.round(Math.sqrt(variance)),
    histogram: bins.map((v) => Number((v / maxBin).toFixed(3))),
  };
}
