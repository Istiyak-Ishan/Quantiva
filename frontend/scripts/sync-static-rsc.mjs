// Materialize dot-flattened Next.js App Router RSC payload aliases inside frontend/out
// so both static HTTP servers and Tauri's asset protocol serve __next.<seg>.<route>.__PAGE__.txt without 404s.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const outDir = path.join(root, 'out');
const isTauriExport =
  process.env.NEXT_BUILD_TARGET === 'export' ||
  process.env.NEXT_BUILD_TARGET === 'tauri' ||
  Boolean(process.env.TAURI_ENV_PLATFORM);

if (!isTauriExport || !fs.existsSync(outDir)) {
  console.log('Skipping static RSC sync (not a static export build).');
  process.exit(0);
}

function walk(dir) {
  if (!fs.existsSync(dir)) return;
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      if (entry.name.startsWith('__next.')) {
        // Walk inside __next.<seg>/... to emit dot-flattened copies in parent directory `dir`
        const innerFiles = [];
        function collect(subDir, relParts) {
          for (const sub of fs.readdirSync(subDir, { withFileTypes: true })) {
            const p = path.join(subDir, sub.name);
            if (sub.isDirectory()) {
              collect(p, [...relParts, sub.name]);
            } else if (sub.isFile() && sub.name.endsWith('.txt')) {
              innerFiles.push({ src: p, flatName: [entry.name, ...relParts, sub.name].join('.') });
            }
          }
        }
        collect(full, []);
        for (const item of innerFiles) {
          fs.copyFileSync(item.src, path.join(dir, item.flatName));
        }
      } else {
        walk(full);
      }
    }
  }
}

walk(outDir);
console.log(`Synced static RSC aliases under ${outDir}`);
