# HỆ THỐNG 3 BỘ PHẬN PHỐI HỢP TRÊN HÀNG CHỤC KHUNG CHAT (WORLD TOUR 12 QUỐC GIA — 1.200 CẢNH TRANH SƠN DẦU 30FPS)

Toàn bộ dự án `vuminhlong15122007-lab/alps-lofi-train-3d` được chia thành **3 Bộ Phận Chuyên Trách** chạy song song trên hàng chục máy ảo Linux độc lập (đồng bộ khóa nguyên tử không đụng hàng qua GitHub):

1. **BỘ PHẬN 1 — Đội Sửa Lỗi & Tinh Chỉnh Đồ Họa 3D Từng Quốc Gia (6–12 khung chat):** Mỗi máy khóa riêng 1 quốc gia (`claims/polish-01..12`), tự render thử nhiều góc máy, dùng `view_file` soi từng chi tiết lỗi (model thô/low-poly, cây/nhà bay lơ lửng, hầm cụt, mép nước hở, màu nhựa), sửa trực tiếp model `.glb` + shader sơn dầu + địa hình cho đến khi đẹp như tranh vẽ rồi đẩy nhánh `polish/region-XX`.
2. **BỘ PHẬN 2 — Đội Kiểm Kê, Bắt Lỗi & Nghiệm Thu Gộp Nhánh (2–4 khung chat):** Quét bảng tổng kiểm kê 12 quốc gia & 24 shard (`1.200` cảnh), tải sản phẩm của Bộ phận 1 & Bộ phận 3 về soi bằng `view_file` + `ffprobe`. Nhánh nào đẹp chuẩn sơn dầu 30fps thì `--approve` gộp thẳng vào `origin/main`; nhánh nào còn lỗi đồ họa thì `--reject` ghi phiếu lỗi vào `qa_issues/` và mở khóa bắt làm lại.
3. **BỘ PHẬN 3 — Xưởng Kết Xuất 24 Shard / 1.200 Cảnh 30fps (12–24 khung chat):** Đồng bộ bản `origin/main` mới nhất đã qua tinh chỉnh, khóa `claims/shard-01..24`, raytrace 50 cảnh + video MP4 30fps Cozy Lofi 48kHz, tự soi contact sheet bằng `view_file` và vượt cổng kiểm định `qa_audit.py --check-local-shard` trước khi push `results/shard-XX`.

---

## Danh mục 12 Quốc Gia & 24 Shards (1.200 Cảnh)

| Polish ID | Shards | Cảnh | Quốc gia & Địa danh 3D Đặc trưng | Bố cục & Góc máy Hero |
| :--- | :--- | :--- | :--- | :--- |
| `polish_01` | `01–02` | `0001–0100` | **Thụy Sĩ:** Cầu cạn đá Landwasser & Đỉnh Matterhorn | Cầu cạn đá 7 nhịp / Telephoto |
| `polish_02` | `03–04` | `0101–0200` | **Nhật Bản:** Núi Phú Sĩ, Cổng Torii Hồ & Chùa 5 Tầng Sakura | Thung lũng mặt đất / 3/4 Approach |
| `polish_03` | `05–06` | `0201–0300` | **Việt Nam:** Đèo Hải Vân, Ruộng Bậc Thang Vàng & Nhà Sàn | Kè biển vách núi / Flycam trên cao |
| `polish_04` | `07–08` | `0301–0400` | **Scotland:** Cầu cạn cong Glenfinnan & Lâu đài Highland | Cầu cạn cong chữ S / Tiền cảnh mờ |
| `polish_05` | `09–10` | `0401–0500` | **Na Uy:** Vịnh Fjord Flåm, Nhà gỗ đỏ Rorbu, Thác & Cực Quang | Vách đá cửa hầm / Chui hầm kịch tính |
| `polish_06` | `11–12` | `0501–0600` | **Mỹ:** Hẻm núi đỏ Grand Canyon, Đỉnh Mesa & Xương rồng | Cầu giàn thép vực sâu / Góc ngước |
| `polish_07` | `13–14` | `0601–0700` | **Ý:** Bờ biển Amalfi Biệt thự Pastel & Cây Bách Tuscany | Bờ kè vách biển / Phản chiếu mặt nước |
| `polish_08` | `15–16` | `0701–0800` | **Hy Lạp:** Nhà vòm xanh Santorini, Cối xay gió & Biển Aegean | Phố ga cảng biển / Góc nhìn bến cảng |
| `polish_09` | `17–18` | `0801–0900` | **Ai Cập:** 3 Kim Tự Tháp Giza, Pháo đài Kasbah & Ốc đảo Cọ | Đồi cát & ốc đảo / Đại cảnh góc rộng |
| `polish_10` | `19–20` | `0901–1000` | **Trung Quốc:** Núi đá vôi Quế Lâm, Sông Ngọc & Đình Cổ | Ven sông vách núi / Phản chiếu sương |
| `polish_11` | `21–22` | `1001–1100` | **Siberia:** Rừng Bạch Dương Tuyết Trắng & Cực Quang Bắc Cực | Đường tuyết rừng taiga / Góc 3/4 đuôi |
| `polish_12` | `23–24` | `1101–1200` | **Peru:** Đỉnh Andes Mây Mù, Ruộng bậc thang Inca & Thác | Cầu thép vực sâu / Flycam toàn cảnh |

---

## 1. LỆNH DÁN CHO BỘ PHẬN SỬA LỖI & TINH CHỈNH ĐỒ HỌA 3D (Dán vào 6 – 12 khung chat)

```text
Bạn là Kỹ sư Tinh chỉnh Đồ họa 3D & Shader Sơn dầu (Bộ phận 1) cho dự án `/home/antigravity/vuminhlong15122007-lab/alps-lofi-train-3d`. Hãy làm việc tỉ mỉ theo đúng quy trình sau:

1) Đồng bộ bản mới nhất từ GitHub, cài Blender 4.2 LTS và nhận 1 quốc gia độc lập bằng khóa nguyên tử:
   `git fetch origin && git checkout main && git reset --hard origin/main && git clean -fd && rm -f .claimed_polish.json`
   `bash scripts/setup_vm.sh`
   `python3 workers/claim_polish.py`
   (Đọc kỹ file `.claimed_polish.json` để xem `region_id`, `audit_scenes`, `landmarks_and_flora`, `focus_notes`, và `qa_rejection_notes` nếu có).

2) Render 4 cảnh kiểm định (`audit_scenes` trong `.claimed_polish.json`) ở `960x540 --samples 10` ra `/tmp/polish_before` bằng `/home/antigravity/tools/blender42/blender -b -P blender_engine/cycles_world.py -- --mode batch-stills ...`, sau đó BẮT BUỘC mở xem trực tiếp từng ảnh bằng công cụ `view_file`.

3) Tự soi thật gắt và SỬA TRIỆT ĐỂ mọi lỗi đồ họa của quốc gia bạn phụ trách (chỉ sửa phần của `region_id` và các hàm model thuộc quốc gia này để không ảnh hưởng vùng khác):
   - Nâng cấp độ chi tiết 3D cho các model landmark & cây cối của quốc gia này trong `models/builders/world_landmarks_builder.py` (thêm chi tiết kiến trúc, mái ngói/mái vòm mượt `smooth=True`, rễ/chân móng cắm sâu xuống đất để không bao giờ lơ lửng trên sườn dốc, tán lá nhiều lớp tự nhiên không bị đa giác thô), rồi chạy `/home/antigravity/tools/blender42/blender -b --factory-startup -P models/builders/world_landmarks_builder.py` để xuất lại `.glb`.
   - Kiểm tra và sửa địa hình, cao độ mặt nước, vị trí landmark, miệng hầm và góc camera cho `region_id` này trong `blender_engine/cycles_world.py` (không để cây che trước đoàn tàu, không để hầm đứng trơ trọi, không để công trình chồng chéo hoặc lơ lửng).
   - Tinh chỉnh bảng màu sơn dầu (`BIOME_PALETTES[region_id]`), độ nhám sơn dầu lì, ánh sáng & sương mù trong `blender_engine/cycles_shaders.py` sao cho chất tranh sơn dầu dày cọ (impasto/Kuwahara) hài hòa, sang trọng, tuyệt đối không bóng nhựa hay lòe loẹt.

4) Render lại cả 4 cảnh `audit_scenes` + 1 ảnh hero `1920x1080 --samples 16` lưu vào `outputs/polish/<region_id>/`, ghép bảng so sánh `outputs/polish/<region_id>/audit_4_scenes.jpg`, và mở kiểm tra lại toàn bộ bằng `view_file`. Nếu còn bất kỳ chi tiết nào chưa ưng mắt thì tiếp tục sửa và render lại cho tới khi thật sự xuất sắc.

5) Khi cả 4 cảnh và ảnh 1080p đã hoàn hảo, checkout nhánh `result_branch` trong `.claimed_polish.json` (ví dụ `polish/region-02`), chỉ `git add` các file code/model `.glb` đã sửa và thư mục `outputs/polish/<region_id>/` (tuyệt đối không commit `.blend` hay `_cycles_tmp_*`), commit rõ những gì đã nâng cấp và push lên `origin/<result_branch>` để Bộ phận Kiểm kê nghiệm thu.
```

---

## 2. LỆNH DÁN CHO BỘ PHẬN KIỂM KÊ, BẮT LỖI & NGHIỆM THU QA (Dán vào 2 – 4 khung chat)

```text
Bạn là Thanh tra Kiểm kê & Nghiệm thu Chất lượng Đồ họa (Bộ phận 2 — QA Audit & Merge Lead) tại `/home/antigravity/vuminhlong15122007-lab/alps-lofi-train-3d`. Nhiệm vụ của bạn là kiểm kê tiến độ toàn dự án, soi lỗi khắt khe từng ảnh/video của các nhân viên khác và chỉ cho phép những sản phẩm đạt chuẩn tranh sơn dầu điện ảnh được gộp vào `main`:

1) Đồng bộ repo mới nhất và chạy bảng tổng kiểm kê trực tiếp của cả 12 Quốc gia Tinh chỉnh & 24 Shard Render (1.200 cảnh):
   `git fetch origin && git checkout main && git reset --hard origin/main && git clean -fd`
   `bash scripts/setup_vm.sh`
   `python3 workers/qa_audit.py --inventory`

2) Với TẤT CẢ các nhánh đang ở trạng thái `READY_FOR_QA` (`polish/region-XX` hoặc `results/shard-XX`):
   - Chạy `python3 workers/qa_audit.py --pull-for-review <tên_nhánh>` để trích xuất toàn bộ ảnh showcase, contact sheet 50 cảnh, khung hình trích xuất từ video MP4 30fps và thống kê file ra `/tmp/qa_review/...`.
   - BẮT BUỘC mở xem trực tiếp các ảnh showcase, contact sheet và khung hình video bằng công cụ `view_file` (với nhánh `polish/region-XX`, hãy kiểm tra thêm diff code để chắc chắn không làm hỏng quốc gia khác).
   - Tiêu chí bắt lỗi nghiêm ngặt:
     * Có vật thể/nhà/cây bay lơ lửng, cắm sai địa hình, miệng hầm cụt lộ đường ray phía sau, hoặc cây che khuất đoàn tàu không?
     * Model 3D có bị đa giác thô kệch (low-poly flat facets), mái nhà ngược, hay màu sắc bóng nhựa / cháy sáng / tối đen không?
     * Các cảnh trong shard có đa dạng bố cục & góc máy thật sự không, và video MP4 có đúng chuẩn `1280x720`, `30fps`, mượt mà kèm nhạc Lofi AAC không?

3) Ra quyết định nghiệm thu cho từng nhánh:
   - Nếu ĐẠT CHUẨN XUẤT SẮC: chạy `python3 workers/qa_audit.py --approve <tên_nhánh>` để gộp sạch vào `origin/main` và đóng dấu `approved/...`.
   - Nếu CÒN BẤT KỲ LỖI NÀO: tuyệt đối không du di! Hãy chạy `python3 workers/qa_audit.py --reject <tên_nhánh> --reason "<ghi rõ từng lỗi ở cảnh nào, vật thể nào, cần sửa ra sao>"` để hệ thống tự ghi phiếu lỗi vào `qa_issues/` trên `main` và mở khóa nhánh đó cho nhân viên khác nhận sửa lại.

4) Cuối cùng chạy lại `python3 workers/qa_audit.py --inventory` và báo cáo bảng tổng kết kiểm kê chi tiết (số quốc gia đã duyệt, số shard/cảnh đã hoàn thành trên tổng 1.200 cảnh, danh sách các nhánh vừa duyệt và danh sách các phiếu lỗi vừa trả về).
```

---

## 3. LỆNH DÁN CHO XƯỞNG RENDER 24 SHARD / 1.200 CẢNH 30FPS (Dán vào 12 – 24 khung chat — dùng được cho cả 14 khung chat cũ để reset sang bản World Tour mới!)

```text
Trong thư mục `/home/antigravity/vuminhlong15122007-lab/alps-lofi-train-3d`, hãy cập nhật sạch lên bản World Tour 12 Quốc Gia Tranh Sơn Dầu 30fps mới nhất từ `origin/main`, tự nhận 1 shard độc lập, kết xuất đủ 50 cảnh + video 30fps và tự kiểm định hình ảnh bằng `view_file` trước khi nộp kết quả:

1) Đồng bộ bản mới nhất & xóa sạch khóa/output cũ (nếu máy từng chạy bản cũ):
   `git fetch origin && git checkout main && git reset --hard origin/main && git clean -fd && rm -rf .claimed_shard.json outputs/shard_*`
2) Nhận shard độc lập trên GitHub, cài Blender 4.2 LTS & dựng model mở rộng của shard:
   `python3 workers/run_worker.py --phase claim-and-build`
   (Đọc `.claimed_shard.json`; nếu có `qa_rejection_notes` từ Bộ phận Kiểm kê thì kiểm tra và khắc phục lỗi đó trước khi render).
3) Raytrace 50 cảnh tranh sơn dầu theo 3 chặng an toàn (không bao giờ quá timeout):
   - `python3 workers/run_worker.py --phase stills-1`
   - `python3 workers/run_worker.py --phase stills-2`
   - `python3 workers/run_worker.py --phase stills-3`
4) Mở bảng tổng hợp 50 cảnh `outputs/shard_XX/shard_XX_cycles_contact_sheet_50_scenes.jpg` và 2–3 ảnh keyframe bất kỳ bằng `view_file` để tự kiểm tra. Nếu phát hiện cảnh nào bị lỗi góc máy hay vật thể, hãy sửa và render lại cảnh đó ngay.
5) Kết xuất video Hero 12 giây — 30fps mượt mà kèm nhạc Cozy Lofi 48kHz theo 2 chặng:
   - `python3 workers/run_worker.py --phase video-1`
   - `python3 workers/run_worker.py --phase video-2`
6) Chạy cổng kiểm định kỹ thuật & hình ảnh tự động, mở xem khung hình trích xuất trong `outputs/shard_XX/qa_frames/` bằng `view_file`, rồi đẩy nhánh kết quả `results/shard-XX` lên GitHub để Bộ phận Kiểm kê nghiệm thu:
   - `python3 workers/qa_audit.py --check-local-shard`
   - `python3 workers/run_worker.py --phase push`
```
