// Browser shim for `canvas` required by prismarine-viewer/viewer/lib/entities.js
export function createCanvas(width = 300, height = 150) {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  return canvas;
}

export default { createCanvas };
