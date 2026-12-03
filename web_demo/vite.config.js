import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { defineConfig } from 'vite';
import { nodePolyfills } from 'vite-plugin-node-polyfills';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const utilsWebPath = path.resolve(
  __dirname,
  'node_modules/prismarine-viewer/viewer/lib/utils.web.js'
);
const canvasShimPath = path.resolve(__dirname, 'src/shims/canvas.js');

// Compute the exact set of minecraft-data JSON files needed for 1.20.4 playback
const dataPathsFile = path.resolve(
  __dirname,
  'node_modules/minecraft-data/minecraft-data/data/dataPaths.json'
);
const dataPaths = JSON.parse(fs.readFileSync(dataPathsFile, 'utf8'));
const excludedKeys = new Set(['recipes', 'language', 'commands', 'loginPacket', 'proto']);
const allowedMcDataFiles = new Set([
  'dataPaths.json',
  'pc/common/features.json',
  'pc/common/legacy.json',
  'pc/common/protocolVersions.json',
  'pc/common/versions.json',
  'bedrock/common/versions.json',
  'bedrock/common/protocolVersions.json'
]);
for (const [key, dir] of Object.entries(dataPaths.pc['1.20.4'] || {})) {
  if (!excludedKeys.has(key) && dir) {
    allowedMcDataFiles.add(`${dir}/${key}.json`);
  }
}
// Also keep 1.20.1 blocks/version so McprPlayer can remap 1.20.4 -> 1.20.1 stateIds for prismarine-viewer's worker
for (const key of ['blocks', 'version', 'biomes']) {
  const dir = dataPaths.pc['1.20.1']?.[key];
  if (dir) allowedMcDataFiles.add(`${dir}/${key}.json`);
}

const EMPTY_JSON_ID = '\0empty-mcdata-json';

/**
 * 1. Mirrors prismarine-viewer's webpack browser shims (utils -> utils.web.js, canvas -> DOM canvas).
 * 2. Prunes minecraft-data to only the 1.20.4 JSONs required for playback (avoids bundling 180MB of legacy versions).
 */
function prismarineBrowserPlugin() {
  return {
    name: 'prismarine-viewer-browser-resolve',
    enforce: 'pre',
    resolveId(source, importer) {
      if (source === 'canvas') {
        return canvasShimPath;
      }
      if (
        importer &&
        importer.replace(/\\/g, '/').includes('prismarine-viewer/viewer/lib') &&
        (source === './utils' || source === '../utils' || source === './utils.js' || source === '../utils.js')
      ) {
        return utilsWebPath;
      }
      // Prune unused minecraft-data JSON files (keep only 1.20.4 + common metadata)
      if (source.endsWith('.json') && source.includes('minecraft-data/data/')) {
        const idx = source.indexOf('minecraft-data/data/');
        const rel = source.slice(idx + 'minecraft-data/data/'.length);
        if (!allowedMcDataFiles.has(rel)) {
          return EMPTY_JSON_ID;
        }
      }
      return null;
    },
    load(id) {
      if (id === EMPTY_JSON_ID) {
        return 'export default {};';
      }
      return null;
    },
    transform(code, id) {
      // Make protodef's Compiler.compile() safe under esbuild minification
      // (esbuild strips unused local `const native = this.native` before direct eval)
      if (id.replace(/\\/g, '/').endsWith('protodef/src/compiler.js')) {
        return code.replace(
          'return eval(code)()',
          "return (new Function('native', 'PartialReadError', 'return (' + code + ')()'))(native, PartialReadError)"
        );
      }
      return null;
    }
  };
}

export default defineConfig({
  base: './',
  define: {
    __dirname: JSON.stringify(''),
    __filename: JSON.stringify('')
  },
  plugins: [
    prismarineBrowserPlugin(),
    nodePolyfills({
      include: ['buffer', 'events', 'stream', 'util', 'process', 'path', 'zlib', 'assert', 'crypto', 'os'],
      globals: {
        Buffer: true,
        global: true,
        process: true
      }
    })
  ],
  resolve: {
    alias: {
      canvas: canvasShimPath,
      'prismarine-viewer/viewer/lib/utils': utilsWebPath,
      three: path.resolve(__dirname, 'node_modules/three')
    }
  },
  optimizeDeps: {
    esbuildOptions: {
      define: {
        global: 'globalThis'
      }
    }
  },
  build: {
    target: 'es2020',
    sourcemap: false,
    commonjsOptions: {
      transformMixedEsModules: true
    }
  }
});
