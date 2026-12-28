async function loadImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => resolve(img);
    img.onerror = () =>
      reject(new Error("Could not load image into canvas (CORS or invalid file)."));
    img.src = src;
  });
}

/**
 * Generates a compact thumbnail data URL for temporary Phase 1 storage.
 * Full Blob storage in IndexedDB (Dexie) is planned for Phase 4.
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
  if (!ctx) {
    throw new Error("Canvas 2D context unavailable while generating thumbnail.");
  }
  ctx.drawImage(img, 0, 0, w, h);
  return canvas.toDataURL("image/jpeg", 0.78);
}

/**
 * Returns natural dimensions of an image source for bounding-box coordinate scaling.
 */
export async function getImageDimensions(
  src: string
): Promise<{ width: number; height: number }> {
  const img = await loadImage(src);
  return {
    width: img.naturalWidth || img.width,
    height: img.naturalHeight || img.height,
  };
}
