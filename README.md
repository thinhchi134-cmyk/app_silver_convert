# Silver Extract

Ứng dụng Windows/PySide6 đọc tài liệu từ local hoặc SMB, trích xuất nội dung,
OCR ảnh/PDF, chuyển đổi định dạng được hỗ trợ, lập chỉ mục từ khóa và tạo
`upload_ready/`. Đầu vào là template Silver JSONL hoặc danh sách quét thư mục.
Runner xử lý theo dự án/lô, lưu checkpoint để tạm dừng và tiếp tục.

## 1. Cài đặt trên Windows

Dùng **Python 3.12 x64** và **Node.js trên PATH**. Các lệnh dưới đây là PowerShell,
chạy từ thư mục `app_silver_convert` của checkout này:

```powershell
Set-Location 'D:\silver app\newapp\app_silver_convert'
$silverPython = Join-Path $env:LOCALAPPDATA 'Programs\Python\Python312\python.exe'
& $silverPython --version
node --version
& $silverPython -m pip install --upgrade pip setuptools wheel
```

Đổi đường dẫn checkout/Python nếu cài ở nơi khác. Dùng cùng Python để cài và chạy.
Không cần `.env`; không phải cài lại mỗi lần mở app.

### Cài dependency chung

Đóng app trước khi cập nhật package. VietOCR hiện chạy CPU; cài PyTorch CPU trước
rồi cài bộ chung. Paddle vẫn có thể chạy GPU độc lập:

```powershell
& $silverPython -m pip install -r .\requirements-torch-cpu.txt
& $silverPython -m pip install -r .\requirements.txt
```

`requirements.txt` cài giao diện, pipeline, Office, CAD/SVG, ảnh lớn, IFC/Revit,
metadata, Access/RocksDB, PaddleOCR, AERO và VietOCR/PyTorch. Dependency pipeline
được khai báo tập trung trong `pipeline/pyproject.toml`.
VietOCR 0.3.13 phát hành trên PyPI ghim Pillow 10.2.0 và imgaug 0.4.0;
extra `ocr-vietnamese` giới hạn NumPy dưới 2 để tương thích imgaug.
Pip có thể đổi phiên bản đã cài để thỏa các ràng buộc này; hãy chạy `pip check`.
Đây là requirements theo khoảng phiên bản, chưa phải lockfile môi trường.

**Chọn thêm đúng một runtime Paddle dưới đây.** File chung không chọn CPU/GPU.

### GPU NVIDIA

```powershell
nvidia-smi
& $silverPython -m pip install -r .\requirements-gpu.txt
```

File GPU chọn `paddlepaddle-gpu==3.3.0` từ kho CUDA 12.9 chính thức. Chạy riêng
lệnh này: index pip áp dụng cho cả một lần gọi, không gộp file GPU/PyTorch CPU
với file chung. Nếu phiên bản GPU này đã cài thì pip giữ lại khi thỏa mãn.
Không cài thêm `paddlepaddle` CPU hoặc extra `pipeline[ocr-local]`.

Driver phải tương thích GPU/wheel. CUDA 12.9 GA đi kèm driver Windows từ 576.02;
kiểm tra tài liệu tương thích nếu dùng driver cũ hơn. Thấy GPU trong nvidia-smi
chưa xác nhận tính toán hoặc OCR thành công.
[Paddle Windows](https://github.com/PaddlePaddle/docs/blob/develop/docs/install/pip/windows-pip.md)
· [CUDA 12.9](https://docs.nvidia.com/cuda/archive/12.9.0/cuda-toolkit-release-notes/)

### CPU

Với môi trường chưa cài Paddle GPU:

```powershell
& $silverPython -m pip install -r .\requirements-cpu.txt
```

Chọn **CPU** trong app. Không cài hai runtime cùng môi trường vì cùng cung cấp
module `paddle`. Khi chuyển CPU/GPU, dùng môi trường riêng hoặc gỡ runtime cũ trước.

### Kiểm tra sau cài

```powershell
& $silverPython -m pip check
& $silverPython -c "import torch, torchvision, paddle, paddleocr, pymupdf, cv2, shapely, pyclipper, skimage; from vietocr.tool.predictor import Predictor; from PySide6.QtWidgets import QApplication; print('Import app/OCR/AERO OK')"
```

Nếu cài GPU, thử phép tính thật; nạp torch trước paddle theo workaround DLL Windows:

```powershell
& $silverPython -c "import torch; import paddle; print('Paddle:', paddle.__version__); print('CUDA:', paddle.is_compiled_with_cuda()); paddle.set_device('gpu:0'); print((paddle.to_tensor([1.0])+1).numpy())"
```

`CUDA: True` và `[2.]` xác nhận phép tính GPU. Sau đó thử vài ảnh/PDF scan;
import và tensor chưa xác nhận toàn bộ model OCR.

## 2. Công cụ ngoài Python và model

Pip không cài các ứng dụng/driver sau và không bảo đảm có đủ checkpoint:

| Công cụ | Dùng cho | Kiểm tra / thiết lập |
|---|---|---|
| Node.js | Chia template và tách kết quả OCR | `node --version` |
| Tesseract x64 + `vie`, `eng` | PDF scan, ensemble, đọc lại và fallback AERO | `--list-langs`; app tự dò hoặc chọn `.exe` |
| ODA File Converter | DWG/DWT và tệp chữ ký DWG tương thích | Chọn `ODAFileConverter.exe` hoặc để tự dò |
| LibreOffice | Chuyển Office đời cũ | Cài và kiểm tra `soffice` |
| Ollama + model | Mô tả ảnh, sửa dấu và agent | Dịch vụ local `127.0.0.1:11434` |
| Java | Microsoft Project qua MPXJ | `java -version`; `JAVA_HOME` nếu cần |
| FFmpeg / ffprobe | Metadata MOV/MP4 | `ffprobe -version` hoặc `SILVER_FFPROBE` |
| Access ODBC x64 | Đọc bảng Access | Driver cùng kiến trúc Python |
| Backend giải nén ngoài | RAR khi reader yêu cầu | WinRAR/UnRAR/7-Zip phù hợp; ZIP/7z có reader Python |

Tesseract thường ở vị trí sau; danh sách ngôn ngữ phải có `vie` và `eng`:

```powershell
& 'C:\Program Files\Tesseract-OCR\tesseract.exe' --list-langs
```

[Tesseract Windows](https://tesseract-ocr.github.io/tessdoc/Installation.html#windows)
· [Tessdata](https://github.com/tesseract-ocr/tessdata)
· [ODA](https://www.opendesign.com/guestfiles/oda_file_converter)

Với AI, cài [Ollama Windows](https://ollama.com/download/windows), mở dịch vụ rồi:

```powershell
ollama pull qwen3.5:4b
(Invoke-RestMethod 'http://127.0.0.1:11434/api/tags').models | Select-Object name
```

Đây là model mặc định trong code; có thể chọn model local khác phù hợp tác vụ.
Legacy Paddle/VietOCR có thể tải checkpoint lần đầu. AERO kiểm tra model cache;
thiếu model có thể fallback. Cache PaddleX mặc định theo job là
`data/cache/paddlex`; đặt `PADDLE_PDX_CACHE_HOME` trước khi mở app để dùng cache khác.
Package đã cài không đồng nghĩa checkpoint đã sẵn sàng.

## 3. Mở app và sử dụng

```powershell
.\run_silver_local.cmd
```

Nếu terminal ở `D:\silver app\newapp`, dùng `.\app_silver_convert\run_silver_local.cmd`.
Launcher gọi Python 3.12 tại `%LOCALAPPDATA%\Programs\Python\Python312\python.exe`.
Dùng Python khác thì mở `& $silverPython .\main.py`.
Trang Đầu vào ưu tiên `.venv-gpu\Scripts\python.exe` trong checkout nếu có;
dependency cũng phải cài vào Python đó nếu nó được dùng xử lý.

1. **Nguồn dữ liệu:** chọn local hoặc SMB có quyền đọc. Chọn root khớp đường dẫn
   template; không thêm lặp `03_PROJECTS` nếu cấu trúc thực tế không có.
   `inputs/03_PROJECTS` là dữ liệu mẫu, không phải nguồn công ty mặc định.
2. **Đầu vào:** chọn template hoặc để trống và nhập mã dự án để quét. Chế độ test
   đọc trực tiếp nguồn với giới hạn tệp. Trang có vùng cuộn, nút điều hướng cố định.
   Chọn CPU/GPU, công cụ, AERO và các tùy chọn AI.
3. **Xử lý:** chạy, xem log/tiến độ/bảng lỗi. Dừng sau tệp hoặc tạm dừng sau lô lưu
   trạng thái ở ranh giới an toàn. Dừng ngay ngắt tiến trình job/con sau xác nhận.
4. **Xuất kết quả:** chọn nơi lưu ngoài nguồn; mở kết quả và báo cáo lỗi.
   Job hoàn tất tạo `upload_ready/`; dữ liệu lô dở chưa phải gói bàn giao hoàn chỉnh.

Template server giữ ID đã cấp; quét thư mục sinh ID cục bộ theo thông tin tệp.
App đọc nguồn, ghi kết quả/chuyển đổi vào output/temp/cache. Tùy chọn SHA-256 so
nguồn trước/sau; `Source integrity: unchanged` là thành công. Tên trùng không
xác định duy nhất được báo `AMBIGUOUS`.

### OCR legacy và AERO V2

| Nhánh | Hoạt động |
|---|---|
| Legacy Paddle | `PP-OCRv5_server_det` + `latin_PP-OCRv5_mobile_rec`, CPU/GPU |
| Ensemble ảnh | Đối chiếu Paddle mobile/server và Tesseract tiếng Việt nếu có |
| Hybrid ảnh | VietOCR `vgg_seq2seq` CPU / Tesseract tiếng Anh; thiếu thư viện thì bỏ qua |
| AERO tùy chọn | Phát hiện vùng → tiền xử lý/tái dựng → nhận dạng → kiểm chứng/phục hồi → sắp xếp |
| PDF có chữ đọc được | Ưu tiên chữ có sẵn; có xử lý lỗi font |
| PDF cần OCR, AERO bật | Render trang rồi chạy AERO; lỗi/rỗng/bbox sai thì về legacy |

App bật các cờ legacy regions/ensemble/no-marks nếu chưa có biến môi trường ghi đè,
và bật hybrid. `content_no_marks` thêm bản không dấu, giữ `content` gốc.
AERO mặc định **tắt**; tích checkbox để dùng cho ảnh/PDF. Nó không thay reader
Word/Excel/DWG. EMF native vẫn qua legacy. Adapter mặc định dùng `paddle_rec` và
fallback `tesseract_rec`; checkbox không tự bật VietOCR làm engine AERO.
Khởi tạo adapter vẫn cần Paddle legacy. Bundled runtime dùng Tesseract, chặn AERO.

PDF AERO: tối đa 216 DPI, khoảng 20 triệu pixel/cạnh dài 6.000 pixel; lượt thử lại
tối đa 144 DPI/cạnh dài 2.600 pixel. Bản vẽ rất lớn bị giảm độ phân giải nên có thể
mất chữ nhỏ. PNG tạm tự xóa. Kết quả giữ số trang, bbox `pdf_pixels_216dpi` và
`provenance.aero`. `PARTIAL`/cờ review không bảo đảm chữ đã chính xác.

### Các tùy chọn AI

- **AI mô tả ảnh:** Ollama xem ảnh và đối chiếu OCR, có ngân sách lượt gọi.
- **LLM sửa dấu OCR:** hai lượt gán dấu/tìm chữ khuyết cho OCR ảnh, lưu audit.
- **Agent sửa font:** khôi phục bảng mã cũ VNI/TCVN3/SHX theo bằng chứng.
- **Agent mô tả file:** mô tả nội dung file kèm kiểm chứng.
- **Rà ngữ nghĩa:** xem lại chunk OCR bị cờ; **tìm file tương tự** so tên/đuôi.
- **AI sau mỗi lô:** hộp cấu hình vai trò, model và hạn mức Agent.

Các tùy chọn AI cần dịch vụ/model thực tế và tốn thêm tài nguyên.
Xem [AI](core/ai/README.md), [kiến trúc AERO](docs/ocr/ARCHITECTURE.md).

## 4. CLI, resume và SMB

Chạy từ thư mục app; thay nguồn/template bằng đường dẫn thật:

```powershell
& $silverPython -m core.processing.pipeline --template .\inputs\silver-template.jsonl --raw-root 'D:\DUONG_DAN_NGUON' --output .\data\output\job-moi --ocr-device gpu --aero
```

Quét thư mục, test 5 tệp; bỏ `--test-limit 5` để chạy luồng đầy đủ:

```powershell
& $silverPython -m core.processing.pipeline --project p123 --raw-root 'D:\DUONG_DAN_NGUON' --output .\data\output\test-p123 --ocr-device gpu --aero --test-limit 5
```

Xem cờ đầy đủ bằng `& $silverPython -m core.processing.pipeline --help`.
Các cờ khác gồm `--verify-source`, `--proposed-labels`, `--oda-path`,
`--tesseract-path`, `--tesseract-languages`, `--archive-temp-dir`, `--vlm`,
`--llm-diacritic`, `--font-agents`, `--file-describe`, `--semantic-review`.

Tiếp tục với cấu hình checkpoint:

```powershell
& $silverPython -m core.processing.pipeline --resume --output .\data\output\job-moi
```

App có **Tiếp tục job**. Lô hoàn thành được bỏ qua; bản ghi dở được giữ để tiếp tục.
Khi cần chạy lại lô, runner giữ dữ liệu cũ trong `interrupted/`. Resume dùng cấu
hình đã lưu, không tự lấy các checkbox mới. ZIP PARTIAL của job đã hoàn tất có thể
xử lý tiếp bằng `--retry-partial-zip --output <job>`.

SMB cần phiên có quyền share. Nếu Windows lỗi 1219 do kết nối bằng tài khoản khác:

```powershell
.\run_silver_smb.cmd 'DOMAIN\tai-khoan'
```

Nhập mật khẩu khi Windows hỏi, không lưu vào script. Trong cửa sổ mới dùng UNC
và để trống tài khoản nếu dùng phiên mạng đã mở. Ping chưa xác nhận quyền đọc.
Script cũ `pipeline/run_silver_batches.ps1` vẫn chạy batch; dùng app/runner Python
cho quản lý job, AERO, resume và các tùy chọn mới.

## 5. Cấu trúc code và kết quả

```text
main.py                         Khởi động GUI
app/                            Trang, component, QProcess worker
core/source/                    Local/SMB, quét, template, giải quyết đường dẫn
core/readers/                   Bộ đọc theo định dạng
core/converters/                CAD, SVG, archive, Revit, chuyển đổi
core/ocr/                       OCR legacy, ensemble, hybrid, đọc lại
core/aero/                      OCR V2, adapter ảnh/PDF
core/ai/                        Ollama và agent
core/processing/                Runner, job, checkpoint, chuẩn hóa, review
core/export/                    Xuất dữ liệu
pipeline/silver_transfer/       CLI fill/recover/finalize/index
tools/                          OCR/benchmark/chẩn đoán
tests/                          Test unit/tích hợp
docs/ocr/                       Thiết kế và quyết định AERO
data/jobs/<job-id>/              input/output/checkpoint/errors
data/output/<lan-chay>/          Dự án/nhóm/lô, upload_ready
data/cache/                     Cache model, font và AI
data/temp/                      Scratch job
data/logs/                      Log
```

Mỗi lô có `silver_filled.jsonl`; nhóm ảnh còn có JSONL tách ảnh OCR/không OCR.
`job_location.json` trỏ về hồ sơ job nếu output nằm ngoài nơi mặc định.
Chỉ mục từ khóa cần SQLite FTS5. Xem [gói upload](UPLOAD_READY.md),
[danh mục kết quả](RESULTS.md).

## 6. Định dạng đặc thù

IFC/Revit dùng IfcOpenShell/`rvt`; mức đọc phụ thuộc phiên bản và khả năng giải mã,
không bảo đảm lấy mọi dữ liệu BIM. [Chi tiết BIM](core/converters/revit/README.md).
CAD proxy có thể cần Object Enabler/export bằng phần mềm gốc; ODA không đọc được
mọi đối tượng. DST cần XML sidecar phù hợp. MPP cần Java/MPXJ. Video chỉ đọc metadata,
chưa tự chép lời; thiếu ffprobe thì MOV/MP4 chỉ có metadata cơ bản.

Access cần ODBC; RocksDB đã có trong requirements chung. Berkeley DB/LevelDB
là tùy chọn native, cài khi có dữ liệu tương ứng:

```powershell
& $silverPython -m pip install -r .\requirements-databases.txt
```

Có thể cài riêng một package nếu chỉ dùng một reader. Windows có thể cần build
tools/thư viện native/wheel phù hợp. ESE cần binding libesedb hoặc `esedbexport`
trên PATH/`SILVER_ESEDBEXPORT`. Thiếu reader/công cụ có thể chỉ ra metadata và lý do.
Google Vision là chế độ CLI tùy chọn: cài `google-cloud-vision` và cấu hình xác
thực riêng nếu dùng, không bắt buộc cho app mặc định.

## 7. Chẩn đoán và kiểm tra code

| Triệu chứng | Kiểm tra |
|---|---|
| Thiếu module paddle/vietocr/... | Cài bằng đúng Python trong log job, có thể khác Python GUI |
| Có GPU nhưng OCR lỗi | Tensor CUDA + OCR thật; kiểm tra driver/wheel/kiến trúc |
| AERO bật nhưng output dùng legacy | Kiểm tra cache model, dependency, lỗi inference/không có chữ đạt ngưỡng |
| Ollama không kết nối | Dịch vụ, model và cổng 11434 |
| `AMBIGUOUS`/không tìm thấy file | raw-root, template và tên trùng |
| `PARTIAL`/`METADATA_ONLY` | Đọc detail/provenance và báo cáo lỗi |
| Trang Đầu vào vẫn chật | Đóng/mở app để nhận vùng cuộn mới |

```powershell
& $silverPython -m pip check
& $silverPython -m unittest discover -s tests -p test_aero_integration.py -v
& $silverPython -m unittest discover -s tests -p 'test_pdf*.py' -v
```

Các test này dùng render PDF thật và runner OCR giả lập để kiểm tra tọa độ,
fallback, nối reader. Test inference/benchmark riêng cần checkpoint và phần cứng;
không dùng test giả lập để kết luận độ chính xác hay GPU OCR.
