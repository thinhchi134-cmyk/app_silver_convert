# Tạo caption ảnh cho data lake

Mục 05 và lệnh build mặc định xuất JSONL độc lập. Qwen trích quan sát, Python kiểm tra và ghép thành các câu ứng viên. SigLIP2 mã hóa ảnh và từng câu trong cùng không gian vector, sau đó xếp hạng bằng cosine. Tối đa bốn câu được giữ lại. Qwen dùng metadata chọn câu mở đầu trong hai câu dẫn đầu. Ngữ cảnh hồ sơ và nhận định thi công được ghép sau khi xếp hạng. Điểm tương đồng chỉ phản ánh độ phù hợp, không bảo đảm chi tiết là đúng. Vector chỉ tồn tại trong bộ nhớ khi chạy mặc định.

Nếu cần thử tìm kiếm nội bộ, thêm --index-vectors khi build. Hai lệnh search dưới đây chỉ áp dụng cho bộ dữ liệu đã tạo với tùy chọn đó.

Chạy PowerShell tại gốc repo với môi trường đã có dependencies của pipeline[images], Ollama chạy trên 127.0.0.1 cổng 11434 và model qwen3.5:4b. Google SigLIP2 và multilingual E5 small (chỉ cần E5 khi lập chỉ mục) dùng cache Hugging Face. Nếu chưa có cache, Transformers cần tải trọng số trước khi chạy offline.

```powershell
$env:PYTHONPATH="$PWD\pipeline"
$env:HF_HUB_OFFLINE="1"
$env:PYTHONUTF8="1"
.\.venv-gpu\Scripts\python -m silver_transfer images build inputs/vlm-smoke data/output/demo-new.jsonl
.\.venv-gpu\Scripts\python -m silver_transfer images search data/output/demo-new.jsonl --text "nhà mái đỏ" -k 5
.\.venv-gpu\Scripts\python -m silver_transfer images search data/output/demo-new.jsonl --image inputs/vlm-smoke/house.png
```

Đầu vào là một ảnh hoặc thư mục JPG, PNG, WebP, BMP, TIFF. Chỉ xử lý khung đầu tiên. Đầu ra phải là file mới. Mỗi ảnh thành công có một dòng gồm id, source_path, description, metadata và tools. Với --index-vectors, vector float32 và metadata chi tiết lưu riêng tại data/vectors/images.sqlite3 tính từ thư mục chạy lệnh. Có thể chỉ định cùng đường dẫn --store cho build và search. Khi chuyển máy cần sao chép cả SQLite để tìm kiếm. Dòng status=error giữ lỗi và không được tìm kiếm. Lệnh trả mã 1 nếu có lỗi. Kiểm tra trường error trước khi chạy lại với file mới.

Thêm --metadata metadata.json vào lệnh build để gắn thông tin đã biết. Khóa là đường dẫn tương đối dùng dấu /, hoặc tên file nếu đầu vào là một ảnh.

```json
{"house.png":{"project_name":"A","floor":"3","zone":"B","parent_document":"doc-01","uploaded_by":"user1"}}
```

Dùng --where project_name=A --where floor=3 khi search. So khớp chính xác các trường cấp cao nhất. Ngày chụp lấy từ EXIF khi có. Metadata cung cấp trực tiếp được ưu tiên. Không tự suy tên người từ đường dẫn.

Mỗi file trong pipeline/silver_transfer/templates là danh sách trường cho một category. Giá trị detail là chuỗi hoặc null. other nhận thêm trường động. Kiểm tra thủ công thông tin AI trước khi sử dụng. Điểm confidence do model tự báo. similar_to là ứng viên gần giống dựa trên dHash cách tối đa 4 bit, không dùng để tự xóa ảnh.

Truy vấn ảnh xếp hạng bằng tích vô hướng vector chuẩn hóa. Truy vấn chữ kết hợp thứ hạng từ SigLIP2 và E5 bằng reciprocal rank fusion. Lệnh đọc tuần tự JSONL và lấy vector theo id từ SQLite mỗi truy vấn, phù hợp thử nghiệm. Bảo vệ file đầu ra như ảnh nguồn vì có thể chứa tên người, đường dẫn và nội dung nội bộ.

## Kiểm tra quan sát trước khi viết mô tả

Lệnh build mặc định dùng qwen3.5:4b để chọn nhóm và trích các cụm từ kèm căn cứ trực quan. Mỗi nhóm chỉ dùng những trường có trong cả template và danh sách quy tắc LABELS hoặc FLAGS của image_observations.py. main_subject dùng chung cho mọi nhóm. Khi thêm trường mới cần thêm quy tắc ghép câu tương ứng.

Python loại các trường thiếu căn cứ, chứa số hoặc dấu hiệu suy diễn theo bộ lọc. Với quan sát uncertain và nhóm defect_inspection, qwen3.5:9b xem lại ảnh và chỉ có quyền chọn trong các trường đã qua lọc. Dùng --reviewer off để bỏ bước gọi model thứ hai và loại các trường cần xác minh. Nếu model thứ hai lỗi, app cũng bỏ các trường này. Khi thiếu thông tin, phần mô tả ghi “Chưa đủ căn cứ để mô tả ảnh.”

Khi bật --index-vectors, SQLite lưu observations, rejected, review và requires_review trong metadata. Embedding văn bản dùng đúng phần description xuất ra JSONL. Độ chắc chắn và căn cứ do model tự báo nên vẫn cần kiểm tra thủ công khi dùng kết quả cho quyết định kỹ thuật.


## Ảnh công trường với template_renderer_v3

Bộ đọc ưu tiên vật thể ở tiền cảnh, giữa ảnh, phía sau và cấu tạo chi tiết. Khi bật kiểm tra 9B, nếu 4B có ít nhất hai trường theo vùng đã qua bộ lọc, 9B kiểm tra các trường này. Nếu thiếu, 9B đọc lại ảnh độc lập để tìm vật thể bị bỏ sót. Kết quả từ lần đọc độc lập được đánh dấu cần xem lại vì chưa có model thứ ba xác minh. Bật 9B có thể tăng thời gian xử lý ảnh công trường. Nhận định về móng, sàn hoặc hoàn thiện chỉ xuất hiện khi các trường phù hợp với quy tắc suy luận.


## Ngữ cảnh ảnh trong app

Trong mục 05, chọn ảnh hoặc thư mục. Tên file, thư mục, giờ sửa file, EXIF DateTimeOriginal, Artist và model máy ảnh được đọc tự động khi có. Chỉ mục tùy chọn lưu đường dẫn đầy đủ. JSONL chỉ hiển thị cây thư mục bắt đầu từ thư mục đã chọn hoặc thư mục cha nếu chọn một ảnh.

Nút **Chọn metadata** nhận JSON theo đường dẫn như trên hoặc JSONL như [file mẫu](image-metadata-example.jsonl). Dùng file_path tương đối với thư mục chọn, ví dụ 160104/DSC_0180.JPG khi chọn thư mục chứa 160104. Dùng ngày theo ISO 8601 kèm múi giờ. Trường hỗ trợ gồm project_name, project_code, work_item, zone, floor, uploaded_by, uploaded_at, captured_at và photographer. Dữ liệu được cung cấp ưu tiên hơn EXIF. Không dùng tên người sở hữu trên Windows hoặc thời gian sửa file làm thông tin upload.

Từ v10, app tách thông tin kỹ thuật, ngày tháng, người tải và nguồn từng trường vào metadata và metadata.sources. Description và chunks[].content giữ quan sát và thêm một câu về hồ sơ dự án khi có căn cứ. Tên file và thông tin thư mục gợi ý nội dung để quan sát. Nếu hạng mục chưa xuất hiện trong caption, một số nhóm ảnh có thêm lượt kiểm tra trực quan. Kết quả bổ sung sau xếp hạng nên không chiếm chỗ các câu đã chọn.

Mục 05 nhận thêm Link thư mục gốc, dùng kèm ảnh trên máy. Hỗ trợ đường dẫn UNC, đường dẫn đồng bộ và URL có tên thư mục, kể cả tham số id hoặc RootFolder của SharePoint. Không mở liên kết hoặc tải tệp. Với link chỉ có mã chia sẻ, dùng file metadata. Luồng batch tự đọc file_path gốc của bản ghi. Ví dụ P100-P051/P100-Hoa Binh Complex/180118_Ho boi khu B cho mã P100, tên Hoa Binh Complex, hồ bơi khu B. Dải mã và tiền tố ngày không được dùng làm tên dự án hay thời gian chụp. Trường khai báo trong manifest được ưu tiên khi mâu thuẫn. Không xác nhận vị trí thực tế chỉ từ hồ sơ lưu trữ.


## Dự đoán giai đoạn theo khu vực (v6)

Chỉ áp dụng cho construction_site. Các nhóm phục vụ tìm kiếm gồm chuẩn bị mặt bằng, thi công đất, thi công nền móng, thi công phần ngầm, thi công kết cấu, xây thô, lắp đặt cơ điện (MEP), chống thấm, hoàn thiện, thi công hạ tầng và cảnh quan.

Các quy tắc trong construction_phase.py thường cần hai trường quan sát khác nhau. Riêng đào đất có thể dùng một trường mô tả máy xúc kèm căn cứ trực quan cho thấy gầu nằm trong hoặc sát hố đất. Nếu không đủ dấu hiệu hoặc nhiều quy tắc cùng khớp thì bỏ câu dự đoán. Tên thư mục, ngày và hạng mục trong metadata không tham gia suy luận. Câu nhận định chỉ nói về khu vực nhìn thấy và được nối vào description sau khi xếp hạng. Các câu làm căn cứ được giữ trong tối đa bốn câu quan sát.

Các nhóm có thể diễn ra đồng thời tại các khu vực khác nhau. Kết quả là gợi ý tìm kiếm, không xác định tiến độ toàn công trình, tỷ lệ hoàn thành hoặc tình trạng nghiệm thu.


## Thứ tự caption v7

Cả luồng batch và mục 05 dùng chung bộ ghép caption. Chủ đề đứng đầu. Ảnh hiện trường có dự đoán giai đoạn hoặc ghi chưa đủ dấu hiệu, sau đó là góc chụp và các quan sát. Với ảnh phối cảnh và ảnh chụp tòa nhà, ưu tiên góc nhìn, chủ thể, cảnh vật xung quanh. Khi thiếu thông tin này, app có thể gọi thêm model để quan sát vị trí ở mép dưới ảnh, chân công trình và hai bên. Các trường thiếu căn cứ được bỏ qua. Không xác nhận công trình đã hoàn thành hay bàn giao chỉ từ mặt ngoài.


## Thứ tự mô tả cho 15 nhóm ảnh (v8)

Cả pipeline Silver và mục 05 dùng caption_profiles.py. Các nhóm đã biết bắt đầu bằng chủ đề. Với other, chủ thể quan sát được đứng đầu khi có. Thứ tự chọn trường dựa trên nhóm ảnh. Ví dụ, bản vẽ ưu tiên dạng bản vẽ, cấu kiện và cách biểu diễn. Logo ưu tiên biểu tượng, màu chủ đạo và nền. Ảnh lỗi ưu tiên vị trí, dấu hiệu và hình dạng dấu vết. Trường còn trống có thể được đọc bổ sung khi ảnh có ít hơn bốn trường đã kiểm tra, làm tăng thời gian chạy. Các nhận định giai đoạn chỉ áp dụng cho hiện trường thi công. Metadata kỹ thuật được lưu riêng từ v10.


## Thông tin chụp và tải ảnh (v11)

Sau câu mô tả hồ sơ, app ghép thêm thông tin đã xác nhận. Mẫu đầy đủ là “Nguyễn A chụp ảnh bằng SONY Xperia M2. Ảnh được tải lên lúc 09:30:45 (UTC+07:00) ngày 22/12/2026.” Khi thiếu tên, câu đầu là “Ảnh được chụp bằng SONY Xperia M2.” Trường Artist chỉ được ghi là tác giả EXIF khi không có photographer. Dùng photographer, camera và uploaded_at trong JSON/JSONL. Không suy ra tên người chụp từ uploaded_by. Giờ máy sửa file và thời điểm chạy batch không dùng làm giờ tải lên. Múi giờ giữ theo dữ liệu đầu vào.
