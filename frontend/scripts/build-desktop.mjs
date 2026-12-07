// Cross-platform desktop static export helper for Tauri (works cleanly on Windows PowerShell & POSIX).
import { spawnSync } from 'node:child_process';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const env = { ...process.env, NEXT_BUILD_TARGET: 'export' };
const npxCmd = process.platform === 'win32' ? 'npx.cmd' : 'npx';

const buildRes = spawnSync(npxCmd, ['next', 'build'], {
  cwd: root,
  env,
  stdio: 'inherit',
  shell: process.platform === 'win32',
});
if (buildRes.status !== 0) {
  process.exit(buildRes.status ?? 1);
}

const syncRes = spawnSync(process.execPath, [path.join(root, 'scripts', 'sync-static-rsc.mjs')], {
  cwd: root,
  env,
  stdio: 'inherit',
});
process.exit(syncRes.status ?? 0);
