import { createHash } from 'node:crypto';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { extname, join, resolve, win32 } from 'node:path';
import { isDeepStrictEqual } from 'node:util';

const [templateArg, outputArg, limitArg = '5000', uploadArg, startedArg, rawRoot] = process.argv.slice(2);
const limit = Number(limitArg);
if (!templateArg || !outputArg || !Number.isInteger(limit) || limit < 1 || limit > 5000) {
  console.error('Cách dùng: node split_silver_template.mjs <template.jsonl> <thư-mục-đầu-ra-mới> [số-dòng-mỗi-lô] [thời-điểm-tải-lên|-] [thời-điểm-bắt-đầu] [thư-mục-nguồn]');
  console.error('Số dòng mỗi lô từ 1 đến 5000, mặc định 5000. Dùng ISO 8601 cho thời điểm và dấu - để bỏ qua thời điểm tải lên.');
  process.exit(2);
}

const routes = [
  ['anh-ocr', '.jpg .jpeg .png .webp .bmp .tif .tiff .gif .jfif .ico .psd .emf .eps'],
  ['pdf', '.pdf'],
  ['xps', '.xps'],
  ['word-docx', '.docx .docm'],
  ['word-doc-chuyen-doi', '.doc'],
  ['bang-tinh', '.xlsx .xlsm .csv .tsv'],
  ['excel-xls-chuyen-doi', '.xls'],
  ['slide-pptx', '.pptx'],
  ['slide-ppt-chuyen-doi', '.ppt'],
  ['cad-dwg', '.dwg'],
  ['cad-dwg-doi-duoi', '.2pm .5pm'],
  ['cad-dxf', '.dxf'],
  ['cad-mau', '.dwt .dst'],
  ['cad-tai-nguyen', '.pcp .pc3 .ctb .stb .lin .pat .shx .fmp'],
  ['cad-vba', '.dvb'],
  ['nhat-ky-ky-thuat', '.err .wrn .slog .tlog .lst'],
  ['tep-tam-sao-luu', '.tmp .ebk .fbk .sbk'],
  ['phan-mem', '.exe .dll'],
  ['loi-tat', '.lnk .mas'],
  ['video', '.mp4'],
  ['bim-revit', '.rvt'],
  ['bim-ifc', '.ifc'],
  ['ky-thuat-dwf', '.dwf .dwfx'],
  ['bim-revit-thu-vien', '.rfa .rte'],
  ['cad-mo-hinh', '.dgn .skp'],
  ['mo-hinh-tinh-toan', '.edb .fdb .sdb .mcdx .cpt .mshx .sco'],
  ['van-ban-tinh-toan', '.$et .$2k .s2k .f2k .e2k'],
  ['deepex', '.deep .deepr'],
  ['matlab', '.m .asv .fig'],
  ['mathcad', '.xmcd'],
  ['email-outlook', '.msg'],
  ['tien-do-project', '.mpp'],
  ['co-so-du-lieu', '.db .sqlite .sqlite3 .mdb .accdb .ldb .sst .leveldb .rocksdb'],
  ['do-hoa-svg', '.svg'],
  ['illustrator-ai', '.ai'],
  ['archive', '.zip .rar .7z'],
  ['font', '.ttf .otf .ttc'],
  ['van-ban', '.txt .md .log .json .yaml .yml .xml .html .htm .py .sql .lsp .js .css .bat .cmd .ps1 .c .h .cpp .cs .java .ts .sh .ini .cfg'],
];
const routeByExtension = new Map(routes.flatMap(([route, extensions]) =>
  extensions.split(' ').map(extension => [extension, route])));
const routeOrder = new Map([...routes.map(([name]) => name), 'can-phan-loai']
  .map((name, index) => [name, index]));

function processingGroup(filePath) {
  // Chuẩn hóa tên tệp có ghi chú theo cùng quy tắc với bộ đọc Silver.
  const name = filePath.replace(/\s+\((?:unidentified image|unknown file|unidentified file)\)$/i, '').trim();
  if (win32.basename(name).toLowerCase() === 'current') return 'co-so-du-lieu';
  return routeByExtension.get(extname(name).toLowerCase()) ?? 'can-phan-loai';
}

function compare(left, right) {
  return left < right ? -1 : left > right ? 1 : 0;
}

function uploadTime(value, line) {
  if (typeof value !== 'string' ||
      !/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,3})?(?:Z|[+-]\d{2}:\d{2})$/.test(value) ||
      !Number.isFinite(Date.parse(value))) {
    throw new Error(`Line ${line}: expected uploaded_at or actual server upload time with timezone`);
  }
  const localDate = value.slice(0, 10);
  if (new Date(localDate).toISOString().slice(0, 10) !== localDate) {
    throw new Error(`Line ${line}: invalid server upload date`);
  }
  return new Date(value).toISOString();
}

function projectFolder(record, line) {
  const rootName = rawRoot ? win32.basename(rawRoot) : '';
  const filePath = record.file_path;
  let folders = [];
  if (!win32.isAbsolute(filePath) && !win32.parse(filePath).root) {
    const parts = filePath.split(/[\\/]+/).filter(part => part && part !== '.');
    if (!parts.includes('..')) folders = parts.slice(0, -1);
  } else if (rawRoot) {
    const relative = win32.relative(rawRoot, filePath);
    if (relative && !win32.isAbsolute(relative) && !relative.split('\\').includes('..')) {
      folders = relative.split('\\').slice(0, -1);
      if (!folders.length) folders = [rootName || 'nguon'];
    } else if (rootName) {
      // A historical template may reference a different drive or SMB share.
      const parts = filePath.slice(win32.parse(filePath).root.length).split(/[\\/]+/);
      const parents = parts.slice(0, -1);
      const matches = parents.flatMap((name, index) =>
        name.toLowerCase() === rootName.toLowerCase() ? [index] : []);
      if (matches.length === 1 && !parents.includes('..')) {
        folders = parents.slice(matches[0] + 1);
        if (!folders.length) folders = [rootName];
      }
    }
  }
  if (!folders.length && rootName && !win32.parse(filePath).root && !/[\\/]/.test(filePath)) {
    folders = [rootName];
  }
  let project = record.project_code ?? (folders[0]?.toLowerCase() === '_inbox_to-code'
    ? folders.slice(0, 2).join('/') : folders[0]);
  if (typeof project !== 'string' || !project.trim()) {
    // Template xuất từ máy chủ có thể trỏ UNC không nằm dưới thư mục nguồn đã chọn:
    // không đối chiếu máy chủ hay đuôi tệp, lấy folder gần cuối đường dẫn làm dự án.
    const parts = filePath.split(/[\\/]+/)
      .filter(part => part && part !== '.' && !/^[a-z]:$/i.test(part));
    const parents = parts.slice(0, -1);
    if (parents.length) project = parents[parents.length - 1];
  }
  if (typeof project !== 'string' || !project.trim()) {
    throw new Error(`Line ${line}: thiếu project_code và đường dẫn tệp không có thư mục cha.`);
  }
  const slug = project.toLowerCase().replace(/[^a-z0-9_-]+/g, '-').replace(/^[-_]+|[-_]+$/g, '');
  if (slug === project.toLowerCase() && slug.length <= 80 &&
      !/^(?:con|prn|aux|nul|com[1-9]|lpt[1-9])$/.test(slug)) return slug;
  const id = createHash('sha256').update(project.toLowerCase()).digest('hex').slice(0, 12);
  return `${slug.slice(0, 60) || 'project'}-${id}`;
}

const override = uploadArg && uploadArg !== '-' ? uploadTime(uploadArg, 'option') : null;
const startedAt = startedArg ? uploadTime(startedArg, 'option') : new Date().toISOString();

const input = resolve(templateArg);
const output = resolve(outputArg);
const source = readFileSync(input);
const groups = new Map();
const seen = new Map();
let duplicateCount = 0;
for (const [index, line] of source.toString('utf8').replace(/^\uFEFF/, '').split(/\r?\n/).entries()) {
  if (!line.trim()) continue;
  const record = JSON.parse(line);
  if (!record || !['document_id', 'version_id', 'file_path'].every(key =>
    typeof record[key] === 'string' && record[key].trim())) {
    throw new Error(`Line ${index + 1}: expected document_id, version_id and file_path`);
  }
  const identity = JSON.stringify([record.document_id, record.version_id]);
  if (seen.has(identity)) {
    if (!isDeepStrictEqual(seen.get(identity), record)) {
      throw new Error(`Line ${index + 1}: conflicting records for ${identity}`);
    }
    duplicateCount++;
    continue;
  }
  seen.set(identity, record);
  const route = processingGroup(record.file_path);
  const project = projectFolder(record, index + 1);
  const uploadedAt = uploadTime(record.uploaded_at ?? override ?? startedAt, index + 1);
  const timeSource = record.uploaded_at != null ? 'record' : override ? 'server_override' : 'run_start';
  const stamp = uploadedAt.replace(/[-:.]/g, '');
  const outputGroup = `${project}/${route}_${stamp}`;
  if (!groups.has(outputGroup)) groups.set(outputGroup, { route, project, uploadedAt, items: [] });
  const pathKey = record.file_path.replace(/\\/g, '/').toLowerCase();
  groups.get(outputGroup).items.push({ identity, pathKey, line, record, timeSource });
}
if (!seen.size) throw new Error('The template has no records');

const manifest = {
  source_template: input,
  source_sha256: createHash('sha256').update(source).digest('hex'),
  layout_version: 2,
  grouping: ['project', 'processing_group', 'uploaded_at'],
  upload_timezone: 'UTC',
  run_started_at: startedAt,
  batch_size_limit: limit,
  unique_records: seen.size,
  duplicate_records_skipped: duplicateCount,
  batches: [],
};

// Tạo thư mục mới để tránh dùng lại tên lô của lần chia trước.
mkdirSync(output);
const orderedGroups = [...groups].sort(([a, left], [b, right]) =>
  routeOrder.get(left.route) - routeOrder.get(right.route) || compare(a, b));
for (const [group, { route, project, uploadedAt, items }] of orderedGroups) {
  items.sort((a, b) => compare(a.pathKey, b.pathKey) || compare(a.identity, b.identity));
  for (let offset = 0; offset < items.length; offset += limit) {
    const part = String(offset / limit + 1).padStart(3, '0');
    const outputDir = `${group}/chunk-${part}`;
    const batchId = outputDir.replaceAll('/', ':');
    const file = `${group}/chunk-${part}.jsonl`;
    mkdirSync(join(output, group), { recursive: true });
    const batch = items.slice(offset, offset + limit);
    writeFileSync(join(output, file), batch.map(item => item.line).join('\n') + '\n', { flag: 'wx' });
    manifest.batches.push({
      batch_id: batchId,
      processing_group: route,
      project,
      uploaded_at: uploadedAt,
      upload_time_sources: [...new Set(batch.map(item => item.timeSource))].sort(),
      output_dir: outputDir,
      template_file: file,
      record_count: batch.length,
      records: batch.map(({ record: { document_id, version_id } }) => ({ document_id, version_id })),
    });
  }
}
writeFileSync(join(output, 'manifest.json'), JSON.stringify(manifest, null, 2) + '\n', { flag: 'wx' });
console.log(`${seen.size} records in ${manifest.batches.length} batches (${duplicateCount} duplicates skipped): ${output}`);
