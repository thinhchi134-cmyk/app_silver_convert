// Compatibility entry point. The app and the standalone runner use the same split.
import { spawnSync } from 'node:child_process';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const input = process.argv[2];
if (!input) {
  console.error('Usage: node split_image_ocr_results.mjs <chunk/silver_filled.jsonl>');
  process.exit(2);
}
const result = spawnSync(process.env.SILVER_PYTHON || 'python',
  ['-m', 'core.processing.image_outputs', resolve(input)],
  { cwd: fileURLToPath(new URL('../', import.meta.url)), stdio: 'inherit' });
if (result.error) throw result.error;
process.exitCode = result.status ?? 1;
