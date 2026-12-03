/**
 * Copies prebuilt off-the-shelf Minecraft assets from `prismarine-viewer/public/`
 * into `web_demo/public/` so Vite serves and bundles them into `dist/` for GitHub Pages.
 * No custom atlases, meshers, or textures are generated here.
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, '..');
const pvPublic = path.join(rootDir, 'node_modules', 'prismarine-viewer', 'public');
const outPublic = path.join(rootDir, 'public');

function ensureDir(dir) {
  fs.mkdirSync(dir, { recursive: true });
}

function copyFile(src, dst) {
  if (!fs.existsSync(src)) {
    throw new Error(`Missing prismarine-viewer asset: ${src}`);
  }
  ensureDir(path.dirname(dst));
  fs.copyFileSync(src, dst);
}

function copyDir(src, dst) {
  if (!fs.existsSync(src)) {
    throw new Error(`Missing prismarine-viewer directory: ${src}`);
  }
  fs.cpSync(src, dst, { recursive: true, force: true });
}

// 1. Prismarine-viewer chunk meshing Web Worker
copyFile(path.join(pvPublic, 'worker.js'), path.join(outPublic, 'worker.js'));

// 2. Block atlas & blockStates for 1.20.1 (prismarine-viewer's 1.20.x target for 1.20.4)
copyFile(path.join(pvPublic, 'textures', '1.20.1.png'), path.join(outPublic, 'textures', '1.20.1.png'));
copyFile(path.join(pvPublic, 'blocksStates', '1.20.1.json'), path.join(outPublic, 'blocksStates', '1.20.1.json'));

// 3. Entity textures (prismarine-viewer Entities uses textures/1.16.4/... by default)
copyDir(path.join(pvPublic, 'textures', '1.16.4'), path.join(outPublic, 'textures', '1.16.4'));

console.log('[prepare-assets] Copied prismarine-viewer worker.js, 1.20.1 block atlas/states, and entity textures into public/');
