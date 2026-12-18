import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { basename, dirname, join, resolve } from 'node:path';

const [inputArg] = process.argv.slice(2);
if (!inputArg) {
  console.error('Cách dùng: node split_image_ocr_results.mjs <thư-mục-lô-ảnh/silver_filled.jsonl>');
  process.exit(2);
}

const input = resolve(inputArg);
const output = dirname(input);
const part = /^(?:anh-(?:ocr|raster)-part|chunk)-(\d+)$/.exec(basename(output))?.[1] ?? '001';
const groups = new Map([
  [`anh-ocr-part-${part}.jsonl`, []],
  [`anh-khong-ocr-part-${part}.jsonl`, []],
  [`anh-ocr-can-kiem-tra-part-${part}.jsonl`, []],
]);
const [withText, withoutText, pending] = groups.keys();

for (const line of readFileSync(input, 'utf8').replace(/^\uFEFF/, '').split(/\r?\n/)) {
  if (!line.trim()) continue;
  const row = JSON.parse(line);
  const hasText = row.chunks?.some(chunk =>
    ['ocr', 'emf_text'].includes(chunk.provenance?.stage) && typeof chunk.content === 'string' && chunk.content.trim());
  const noText = (row.status === 'METADATA_ONLY' || (row.chunks ?? []).some(chunk => chunk.provenance?.stage === 'vlm')) &&
    row.detail?.includes('No OCR text passed the confidence filter.');
  const file = hasText ? withText : noText ? withoutText : pending;
  groups.get(file).push(line);
}

const files = [...groups].filter(([file, rows]) => file !== pending || rows.length);
for (const [file] of files) {
  if (existsSync(join(output, file))) throw new Error(`Output already exists: ${join(output, file)}`);
}
for (const [file, rows] of files) {
  writeFileSync(join(output, file), rows.length ? rows.join('\n') + '\n' : '', { flag: 'wx' });
  console.log(`${file}: ${rows.length} records`);
}
