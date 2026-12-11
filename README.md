# Chạy Silver Extract

Silver Extract dùng template Silver hoặc quét thư mục nguồn, trích xuất nội dung, lập chỉ mục từ khóa và tạo `upload_ready/`. Runner xử lý hết các lô của một dự án trước khi sang dự án kế tiếp. Các mã nhãn sẵn có được giữ nguyên.

## Chuẩn bị

- Cài Python 3.12 x64 cho tài khoản Windows và cài Node.js trên PATH. [Tải Python 3.12 cho Windows](https://www.python.org/downloads/release/python-31210/)
- Thư mục tài liệu gốc có thể ở ngoài gói, kể cả ổ khác, thư mục OneDrive đã đồng bộ hoặc đường dẫn UNC đọc được bằng tài khoản Windows. Dùng template JSONL nếu cần giữ ID và đường dẫn do hệ thống nguồn cấp. Chọn nơi xuất nằm ngoài thư mục nguồn.
- Cài LibreOffice để xử lý Office đời cũ và trình đọc RAR/7z phù hợp nếu lô có các định dạng đó.
- Chạy các lệnh PowerShell bên dưới từ thư mục `silver_extract_no_labels_code`.

Silver chạy trực tiếp bằng Python đã cài trên Windows. Trong PowerShell, trỏ tới đúng bản Python mà launcher sẽ dùng:

```powershell
$silverPython = Join-Path $env:LOCALAPPDATA 'Programs\Python\Python312\python.exe'
& $silverPython --version
node --version
```

Các thư viện được cài bằng `pip --user` cho tài khoản hiện tại. Nếu cài Python ở vị trí khác, chỉnh `$silverPython` theo đường dẫn thực tế và mở app bằng `& $silverPython .\main.py`.

| Công cụ | Cần khi nào |
|---|---|
| **ODA File Converter** | Chuyển bản vẽ DWG sang DXF. |
| **PaddleOCR và PaddlePaddle** | OCR ảnh và PDF scan. Chọn cài CPU hoặc GPU NVIDIA theo máy xử lý. |
| **Tesseract OCR** | Đọc PDF scan trước khi thử PaddleOCR. Cài thêm dữ liệu tiếng Việt và tiếng Anh. |
| **Ollama** | Cần khi bật **AI mô tả ảnh**. Cài Ollama rồi tải model nhận ảnh vào máy. |

### Cài ODA File Converter cho bản vẽ DWG

1. Tải bộ cài **Windows x64** và chạy trình cài đặt. [Trang tải ODA File Converter](https://www.opendesign.com/guestfiles/oda_file_converter)
2. Tìm `ODAFileConverter.exe` trong thư mục cài đặt. Lệnh sau tìm dưới các thư mục ODA mặc định. Nếu cài ở vị trí khác, gán trực tiếp đường dẫn đến tệp `.exe` cho `$odaExe`.

```powershell
$odaExe = Get-ChildItem -LiteralPath @('C:\Program Files\ODA', 'C:\Program Files (x86)\ODA') `
    -Filter ODAFileConverter.exe -File -Recurse -ErrorAction SilentlyContinue |
    Select-Object -First 1 -ExpandProperty FullName
$odaExe
```

Pipeline tự tìm ODA trên PATH và trong các thư mục cài đặt mặc định để chuyển DWG sang DXF. Có thể chỉ định tệp thực thi ở ô **ODA Converter**, bằng `--oda-path` với runner Python hoặc `-OdaPath` với script PowerShell.

### Cài PaddleOCR chạy CPU

Chọn mục CPU hoặc GPU theo máy xử lý. [Hướng dẫn cài PaddleOCR](https://www.paddleocr.ai/main/en/version3.x/installation.html)

```powershell
& $silverPython -m pip install --user setuptools '.\pipeline[recovery,ocr-local,large-images]'
& $silverPython -c "import paddle; from paddleocr import PaddleOCR; paddle.utils.run_check()"
```

### Cài PaddleOCR chạy GPU NVIDIA

Kiểm tra máy nhận GPU và driver bằng `nvidia-smi`. Ví dụ dưới đây dùng PaddlePaddle GPU 3.2.2 cho CUDA 12.6. Chọn bản CUDA phù hợp với GPU và driver của máy theo hướng dẫn Windows của PaddlePaddle. [Bảng cài đặt PaddlePaddle trên Windows](https://github.com/PaddlePaddle/docs/blob/develop/docs/install/pip/windows-pip_en.md)

Dùng Python đã cài trên Windows để cài `paddleocr` cùng `paddlepaddle-gpu`. Chọn một trong hai cách cài CPU hoặc GPU. Bản PaddlePaddle GPU cũng chạy được chế độ CPU trong app. [Tài liệu cài PaddleOCR 3.x](https://www.paddleocr.ai/main/en/version3.x/installation.html)

```powershell
nvidia-smi
& $silverPython -m pip install --user paddlepaddle-gpu==3.2.2 -i https://www.paddlepaddle.org.cn/packages/stable/cu126/
& $silverPython -m pip install --user setuptools '.\pipeline[recovery,large-images]' 'paddleocr>=3.3,<4'
& $silverPython -m pip check
& $silverPython -c "import paddle; from paddleocr import PaddleOCR; assert paddle.is_compiled_with_cuda() and paddle.device.cuda.device_count() > 0, 'CUDA GPU unavailable'; paddle.set_device('gpu:0'); print((paddle.to_tensor([1.0]) + 1).numpy())"
```

Nếu lệnh cuối in `[2.]`, PaddlePaddle đã thực thi phép tính trên GPU. Lần đầu chạy OCR cần mạng để tải model khi chưa có cache. Windows cần SQLite có FTS5 để tạo chỉ mục tìm kiếm từ khóa.

### Cài bộ đọc FIG MATLAB, Outlook MSG và Microsoft Project MPP

```powershell
& $silverPython -m pip install --user '.\pipeline[office-technical]'
```

MPP dùng MPXJ và cần Java cùng kiến trúc với Python. Nếu Java chưa được tự dò,
đặt `JAVA_HOME` đến thư mục cài Java trước khi mở app. DWT dùng ODA và ezdxf. Với DST
cần bản xuất XML, đặt cạnh nguồn với tên như `sheet-set.dst.xml`.

### Bật trích mã VBA, shortcut và metadata video

```powershell
$silverPython = Join-Path $env:LOCALAPPDATA 'Programs\Python\Python312\python.exe'
& $silverPython -m pip install --user '.\pipeline[file-metadata]'
```

DVB dùng oletools, còn LNK và MAS có chữ ký Shell Link dùng pylnk3.
MOV/MP4 tự dò `ffprobe` trong PATH và một số thư mục cài FFmpeg phổ biến. Nếu cài ở chỗ khác, đặt biến môi trường trước khi mở app:

```powershell
$env:SILVER_FFPROBE = 'C:\ffmpeg\bin\ffprobe.exe'
& $env:SILVER_FFPROBE -version
```

MOV/MP4 vẫn được ghi metadata tên và dung lượng khi thiếu ffprobe; khi có ffprobe, app bổ sung container, thời lượng, codec, độ phân giải, audio và tag sẵn có. App không tự chép lời nói trong video.
.2pm và .5pm dùng cùng ODA và ezdxf với DWG khi chữ ký khớp.

### Cài Tesseract OCR cho PDF scan

Tải bộ cài Windows x64 theo mục **Windows** trong tài liệu Tesseract. Chọn tiếng Việt và tiếng Anh trong bộ cài nếu có. Nếu thiếu, tải tệp `vie.traineddata` hoặc `eng.traineddata` và chép vào thư mục `tessdata` của bản cài. [Hướng dẫn cài Tesseract](https://tesseract-ocr.github.io/tessdoc/Installation.html#windows) · [Kho dữ liệu ngôn ngữ](https://github.com/tesseract-ocr/tessdata)

```powershell
$tesseract = 'C:\Program Files\Tesseract-OCR\tesseract.exe'
& $tesseract --version
& $tesseract --list-langs
```

Đổi `$tesseract` nếu cài ở vị trí khác. Danh sách ngôn ngữ cần có `vie` và `eng` để dùng thiết lập mặc định `vie+eng`. Để trống ô **Tesseract** nếu app có thể tìm qua PATH hoặc thư mục cài mặc định. Có thể chọn trực tiếp `tesseract.exe` nếu cần. Với PDF scan, vùng thiếu chữ đạt ngưỡng hoặc gặp lỗi khi dùng Tesseract sẽ được thử bằng PaddleOCR.

### Cài Ollama để mô tả ảnh

Cài Ollama cho Windows, mở từ Start Menu, rồi chạy các lệnh sau trong PowerShell mới. [Tải Ollama cho Windows](https://ollama.com/download/windows) · [Hướng dẫn thiết lập Windows](https://docs.ollama.com/windows)

```powershell
ollama pull qwen3.5:4b
(Invoke-RestMethod 'http://127.0.0.1:11434/api/tags').models | Select-Object name
```

Kết quả cần có `qwen3.5:4b`. Nếu không kết nối được cổng `11434`, kiểm tra Ollama đang chạy. Trong app, bật **AI mô tả ảnh**, để trống ô model để dùng mặc định và chọn **Thử tối đa 30 lượt** hoặc **Tất cả ảnh đủ điều kiện**. [Cách Silver dùng Ollama](core/ai/README.md)

## Chạy trên giao diện

Từ thư mục `silver_extract_no_labels_code`, cài giao diện bằng cùng Python đã cài các thư viện xử lý. App dùng Python khởi động app làm mặc định cho pipeline. Không cần tạo `.env` hay kích hoạt môi trường ảo.

```powershell
& $silverPython -m pip install --user -r requirements.txt
& $silverPython -c "from PySide6.QtWidgets import QApplication"
.\run_silver_local.cmd
```

`run_silver_local.cmd` gọi trực tiếp Python 3.12 cài cho tài khoản Windows. Nếu Python được cài ở vị trí khác, gọi tệp thực thi đó bằng đường dẫn đầy đủ, ví dụ `& 'C:\Python312\python.exe' .\main.py`.

### Mở Silver bằng tài khoản SMB riêng

Nếu Explorer đã kết nối máy chủ bằng một tài khoản khác và app báo lỗi Windows `1219`, mở một cửa sổ Silver với phiên xác thực mạng riêng:

```powershell
.\run_silver_smb.cmd 'DOMAIN\ai.read'
```

Thay `DOMAIN\ai.read` bằng tên đăng nhập mạng đầy đủ do IT cấp. Nhập mật khẩu khi Windows hỏi. Trong cửa sổ Silver mới, chọn **Máy chủ tệp (SMB)**, nhập UNC rồi để trống hai ô tài khoản và mật khẩu trước khi bấm **Đăng nhập / Kiểm tra kết nối**. Tiến trình xử lý của cửa sổ mới dùng cùng phiên mạng riêng. Bước kiểm tra quyền đọc mới xác nhận thông tin đăng nhập có dùng được với share.

1. **Nguồn dữ liệu** — chọn **Thư mục local** hoặc **Máy chủ tệp (SMB)**. Với SMB, nhập đường dẫn UNC đến thư mục được chia sẻ, ví dụ `\\VN1S020\TênShare\03_PROJECTS`. **Ping máy chủ** kiểm tra phản hồi mạng. **Đăng nhập / Kiểm tra kết nối** xác nhận quyền đọc thư mục. Điền tài khoản Windows, ví dụ `DOMAIN\tài-khoản`, và mật khẩu nếu cần, hoặc để trống để dùng phiên Windows hiện tại.
2. **Đầu vào** — chọn template hoặc nhập mã dự án để quét thư mục. Giữ ô **Python xử lý** mặc định và chọn **CPU** hoặc **GPU NVIDIA** theo bản PaddlePaddle đã cài. Nếu cần mô tả ảnh, bật **AI mô tả ảnh** và chọn phạm vi. [Hướng dẫn Ollama](core/ai/README.md)
3. **Xử lý** — bấm **Chạy xử lý**. App hiển thị tiến độ theo dự án, JSONL đang ghi và vừa lưu, bản ghi gần nhất và bảng lỗi cạnh log.
4. **Xuất kết quả** — chọn nơi lưu trước khi chạy. Sau khi hoàn tất, bấm **Mở kết quả** để vào `upload_ready`, hoặc **Mở báo cáo lỗi** để xem toàn bộ danh sách tệp chưa xử lý được. Bảng trên trang này hiển thị tối đa 200 mục.

### Định dạng đặc thù

- **SVG, DWG, Illustrator** — bước phục hồi dùng chung logic tìm nguồn với bước đọc ban đầu. SVG có thể tạo PNG, DWG có thể chuyển thành DXF qua ODA, Illustrator có thể trích nội dung nếu có PDF tương thích nhúng bên trong. Kết quả và lý do lỗi được gộp vào bản ghi Silver.
- **Database** — SQLite và Access giữ luồng hiện có. ESE đọc bảng/bản ghi bằng `pyesedb`, hoặc gọi `esedbexport` nếu có trong PATH/`SILVER_ESEDBEXPORT`. Berkeley DB đọc cặp khóa/giá trị bằng package `berkeleydb`, LevelDB đọc bản sao tạm của thư mục qua `plyvel`, còn RocksDB mở thư mục ở chế độ chỉ đọc qua `rocksdict`. Tệp `.ldb`/`.sst` thành phần chỉ ghi metadata; bản ghi `CURRENT` đại diện cho toàn bộ kho để tránh trích xuất lặp. Giá trị nhị phân nhỏ được mã hóa Base64, giá trị lớn chỉ ghi kích thước và SHA-256. Các bộ đọc giới hạn số bản ghi qua biến môi trường `SILVER_ESE_MAX_RECORDS`, `SILVER_BERKELEY_MAX_RECORDS`, `SILVER_KEYVALUE_MAX_RECORDS`; snapshot LevelDB mặc định tối đa 2 GiB, chỉnh bằng `SILVER_LEVELDB_SNAPSHOT_LIMIT_BYTES`. `.edb` được phân biệt giữa ESE và ETABS bằng header.

Để bật trích xuất bảng Access, cài Microsoft Access Database Engine ODBC driver có cùng kiến trúc 32/64-bit với Python, rồi cài phần phụ thuộc Python:

```powershell
& $silverPython -m pip install --user 'pyodbc>=5,<6'
```

Các engine database khác là tùy chọn. Cài từng package phù hợp với loại dữ liệu và môi trường Python đang chạy app:

```powershell
& $silverPython -m pip install --user 'berkeleydb>=18.1.8,<19'
& $silverPython -m pip install --user 'plyvel>=1.5,<2'
& $silverPython -m pip install --user 'rocksdict>=0.3,<1'
```

`plyvel`/`berkeleydb` có thể cần thư viện native phù hợp với Windows và phiên bản Python. Nếu package không cài được, app vẫn chạy và ghi metadata kèm thông báo thiếu reader. `pyesedb` thuộc dự án libesedb, thường cần bản build/binding khớp Python và Windows. Nếu dùng `esedbexport`, cài bộ công cụ libesedb rồi đặt chương trình trong PATH hoặc gán `$env:SILVER_ESEDBEXPORT` tới executable. Khi thiếu cả hai, ESE chỉ ghi metadata. Không cài package bằng một lệnh chung nếu máy không cần cả ba engine.
- **Revit và IFC** — RVT được đọc trực tiếp bằng binding `rvt-rs` (metadata và phần tử giải mã được, theo phiên bản); IFC được đọc trực tiếp bằng IfcOpenShell. Cài bộ đọc RVT bằng `& $silverPython -m pip install --user 'rvt>=0.29,<0.30'`. [Hướng dẫn BIM](core/converters/revit/README.md)

## Chạy bằng Python

Runner tìm tệp nguồn theo đường dẫn và dùng tên tệp khi có thể xác định một ứng viên duy nhất. `content_hash` từ template được giữ nguyên. Runner mặc định không tính SHA-256 để đối chiếu với hash do hệ thống nguồn tạo. Tên trùng chưa xác định được vẫn có trạng thái `AMBIGUOUS`.

```powershell
& $silverPython -m core.processing.pipeline --template .\inputs\silver-template.jsonl --raw-root .\inputs\03_PROJECTS
```

`core/source/manifest.py` đọc danh sách lô và kiểm tra đường dẫn. `core/processing/pipeline.py` điều phối các bước trích xuất, chuyển đổi và xuất JSONL qua các module trong `pipeline/silver_transfer/`. App và lệnh Python dùng chung runner này. Node.js vẫn chạy hai bước chia template và chia kết quả OCR. Có thể dùng `--manifest` với manifest đã tạo.

### Quét thư mục và tiếp tục job

Ở trang **Nguồn dữ liệu**, chọn thư mục tài liệu. Ở trang **Đầu vào**, để trống template và nhập **Mã dự án khi quét**. Mỗi lần quét gán một mã dự án cho cả thư mục. Chế độ quét tạo ID cục bộ từ đường dẫn, dung lượng và thời điểm sửa tệp. Dùng template Silver của server khi cần giữ các ID đã cấp.

Mỗi lần chạy từ app hoặc runner Python dùng cây dữ liệu sau.

```text
data/
├── jobs/<job-id>/
│   ├── input.jsonl
│   ├── output.jsonl
│   ├── checkpoint.json
│   └── errors.jsonl
├── temp/
├── cache/
├── output/<lần-chạy>/
│   ├── job_location.json
│   └── upload_ready/
└── logs/<job-id>.log
```

`temp/` chứa thư mục làm việc tạm của mỗi lần chạy và được dọn khi runner kết thúc bình thường. `cache/` là vị trí mặc định mới cho model PaddleX. Có thể đặt `PADDLE_PDX_CACHE_HOME` để dùng lại cache có sẵn. Nếu chọn nơi lưu kết quả ngoài `data/output/`, tệp `job_location.json` ở nơi đó chỉ tới hồ sơ job và log trong `data/`. Có thể chuyển `output.jsonl` sang mảng JSON bằng `& $silverPython -m core.export.json_exporter <output.jsonl> <output.json>`.

Bấm **Tạm dừng sau lô** ở trang **Xử lý** và đợi trạng thái **Đã tạm dừng**. Khi chọn lại cùng thư mục nguồn và template rồi bấm **Chạy xử lý**, app tìm job chưa hoàn tất gần nhất và cho chọn **Tiếp tục job cũ** hoặc **Tạo job mới**. Tiếp tục dùng lại cấu hình và thư mục kết quả đã lưu. Tạo job mới dùng các tùy chọn đang chọn trên giao diện. Có thể dùng nút **Tiếp tục job** để chọn trực tiếp thư mục kết quả cũ.

Runner tra checkpoint và bỏ qua lô đã lưu. Nếu job bị gián đoạn giữa lô, runner giữ kết quả dở trong `interrupted/` trước khi chạy lại lô đó. Với nguồn SMB, mở Silver bằng phiên có quyền đọc share trước khi tiếp tục.

**Dừng sau tệp** chờ bộ đọc hoặc Ollama xử lý xong tệp hiện tại rồi lưu trạng thái và cập nhật `data/jobs/<job-id>/output.jsonl`. Lần tiếp tục dùng lại các bản ghi đã lưu của lô dở. Nếu đang chuyển đổi hoặc tổng hợp theo lô, yêu cầu dừng được xét ở ranh giới an toàn tiếp theo. `upload_ready` được tạo khi hoàn tất job.

**Dừng ngay** yêu cầu xác nhận rồi ngắt tiến trình của job và các tiến trình con. Các lô đã có checkpoint vẫn dùng được. Khi tiếp tục, runner có thể chuyển dữ liệu dở sang `interrupted/` và chạy lại lô chưa hoàn tất.

```powershell
& $silverPython -m core.processing.pipeline --project p123 --raw-root .\inputs\03_PROJECTS --output .\outputs\job-p123 --ocr-device gpu
```

Để tiếp tục với thiết lập đã lưu, dùng `& $silverPython -m core.processing.pipeline --resume --output .\outputs\job-p123`.

Runner tự dò Tesseract. Có thể ghi đè bằng `--tesseract-path 'C:\Program Files\Tesseract-OCR\tesseract.exe' --tesseract-languages vie+eng`. Với runner Python, thời điểm dùng để đặt tên đầu ra ưu tiên `uploaded_at` của bản ghi, sau đó `--server-uploaded-at` và cuối cùng là thời điểm bắt đầu chạy.

## Chạy bằng script PowerShell cũ

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\pipeline\run_silver_batches.ps1 -Template .\inputs\silver-template.jsonl -RawRoot .\inputs\03_PROJECTS -OcrPython $silverPython
```

Lệnh trên mặc định dùng CPU. Để dùng bản PaddlePaddle GPU đã cài, chạy lệnh dưới đây. Bỏ dòng `-OdaPath $odaExe` và dấu nối dòng ngay trước đó nếu muốn để pipeline tự tìm ODA.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\pipeline\run_silver_batches.ps1 `
    -Template .\inputs\silver-template.jsonl -RawRoot .\inputs\03_PROJECTS `
    -OcrPython $silverPython -OcrDevice gpu `
    -OdaPath $odaExe
```

Dùng `-Output` để chọn thư mục đầu ra mới hoặc `-ProcessingGroup anh-ocr` để chạy thử riêng nhóm ảnh.

Pipeline ưu tiên `uploaded_at` của record, sau đó đến `-ServerUploadedAt` nếu được truyền, và cuối cùng dùng giờ bắt đầu chạy. Có thể chạy bằng `-Manifest` với manifest layout 2 đã chia sẵn. Manifest cũ vẫn chạy được các bước xử lý batch, còn bước tạo `upload_ready/` dùng layout 2.

Script PowerShell mặc định ghi vào `outputs/silver-batches-<giờ-chạy>/`. Dùng app hoặc runner Python cho luồng quản lý job, tạm dừng, tiếp tục và Ollama. Dữ liệu đầu vào, đầu ra và môi trường Python được loại khỏi Git qua `.gitignore`.

[Cấu trúc gói upload](UPLOAD_READY.md) · [Danh mục Results](RESULTS.md)
