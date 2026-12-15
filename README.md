# Alps Lofi Train 3D Studio (`alps-lofi-train-3d`) — 100% Pure Blender 4.2 LTS Cycles

Hệ thống dựng **Model 3D Blender chuẩn PBR (`.glb` & `.blend`)**, lắp ghép & raytrace **1.200+ cảnh đoàn tàu hơi nước xuyên dãy Alps (100% Pure Blender 4.2 LTS Cycles + Nishita Physical Sky + AgX + Intel OpenImageDenoise)** và kiến trúc **Render Farm Đa Máy Ảo (24 Multi-VM Atomic Shards qua GitHub)**.

---

## 1. Chuẩn đồ họa & nâng cấp trực tiếp từ bản gốc 75 giây

- **Giữ trọn 100% linh hồn đồ họa gốc (Blender Cycles Miniature Diorama):**
  - Bầu trời vật lý **Nishita Sky** + **Global Illumination** nhiều lần nảy sáng mềm dưới lòng vòm cầu + **AgX Color Management** + **Cycles Mist Pass** tạo sương mờ tự nhiên cho 3 tầng núi xa.
  - Địa hình hẻm núi chữ V **smooth-shaded mật độ cao (`260×230`)** kết hợp **Cycles Procedural 3D Noise + Voronoi Micro-Bump**: bên trái là đồi cỏ thảo nguyên xanh ô-liu mịn, bên phải là vách đá vôi Dolomite xám sáng tự nhiên kèm tảng đá gờ vách.
  - Dòng suối núi đá cuội vật lý có độ trong nhẹ, bọt ghềnh thác tự nhiên chảy xuyên qua nhịp cầu chính.
- **Nâng cấp chất lượng & quy mô gấp 10 lần:**
  - **60 bộ Model 3D chi tiết cao (>240.000 đa giác tổng):** Đầu máy hơi nước Thụy Sĩ `RhB G 4/5` (`21.696` đa giác, bánh nan hoa quay chuẩn động học, thanh truyền động Walschaerts, hộp khói đinh tán, đai đồng) + Toa than `tender_coal_rhb` (`11.396` đa giác) + 5 mẫu toa hành khách/bistro/panorama (`86.258` đa giác) + Cầu cạn khắc rời từng viên đá vòm voussoirs & keystone (`12.952` đa giác/nhịp), cầu thép Warren đinh tán, cầu gỗ có mái, cửa hầm đá xuyên núi, 16 loài cây thông/larch/tùng núi/đá tảng, 6 công trình làng gỗ Chalet & nhà ga Thụy Sĩ + **24 gói model mở rộng riêng theo từng Shard**.
  - **Khói hơi nước 3D Cycles Translucent/Fresnel mềm mại** nhả theo nhịp xình xịch của ống khói và tan dần trong gió thung lũng.
  - **Âm thanh 48kHz Stereo Cozy Lofi & Spatialized Steam Foley (`audio/lofi_train_synth.py`):** Fender Rhodes 7th/9th ấm áp, upright bass, guitar nylon, trống boom-bap nhẹ kết hợp tiếng xình xịch hơi nước ăn khớp vòng bánh (pan trái -> giữa -> phải), tiếng còi tàu đồng 3 âm vang nhẹ trong hẻm núi, tiếng suối róc rách và chim rừng Alps (0% tiếng nhiễu white-noise chói tai).

---

## 2. Cấu trúc thư mục

- `blender_engine/cycles_shaders.py` & `blender_engine/cycles_world.py`: Trái tim **Pure Blender 4.2 LTS Cycles Path-Traced Engine** (Nishita Sky, AgX, OIDN, Mist Compositor, Smooth Procedural Terrain/Water/Steam & Cropped Shadow-Catcher Video Accelerator).
- `models/bpy_core.py` & `models/builders/*.py`: Bộ dựng 36 model 3D cốt lõi (`models/glb/*.glb`).
- `models/shard_packs/build_shard_pack.py`: Bộ dựng 24 model 3D mở rộng chuyên biệt cho 24 máy ảo worker.
- `scenes/generate_catalog.py` & `scenes/catalog_1200.json`: Danh mục **1.200 cảnh độc lập** (`12 vùng Alps × 10 cấu trúc cầu/hầm × 10 thời tiết/ánh sáng`).
- `audio/lofi_train_synth.py`: Bộ tổng hợp nhạc Cozy Lofi + Foley tàu hơi nước 48kHz Stereo.
- `scripts/render_scene_video.py`: CLI xuất video MP4 Cycles 24fps + bảng kiểm định Cycles cho lô 50 cảnh.
- `workers/claim_shard.py`, `workers/run_worker.py`, `workers/status_board.py`: Hệ thống Render Farm phân tán 24 máy ảo tự nhận việc nguyên tử qua GitHub (`WORKER_PROMPT.md`).

---

## 3. Lệnh sử dụng nhanh

```bash
# 1. Cài đặt Blender 4.2 LTS chính thức (Cycles + AgX + OIDN) & FFmpeg
bash scripts/setup_vm.sh

# 2. Kết xuất ảnh tĩnh Master 1920x1080 bằng Blender 4.2 Cycles + lưu file .blend gốc
/home/antigravity/tools/blender42/blender -b -P blender_engine/cycles_world.py -- \
  --mode still --scene scene_0001 --width 1920 --height 1080 --samples 16 \
  --out outputs/cycles_showcase/scene_0001_master_1080p.png \
  --save-blend outputs/cycles_showcase/scene_0001_master.blend

# 3. Kết xuất Video MP4 Cycles Path-Traced kèm nhạc Cozy Lofi & tiếng tàu 48kHz
python3 scripts/render_scene_video.py --scene scene_0001 \
  --out outputs/cycles_showcase/scene_0001_cycles.mp4 --duration 14 --fps 20

# 4. Chạy chế độ Worker Đa Máy Ảo (mở 15-24 khung chat mới trong Project & xem WORKER_PROMPT.md)
python3 workers/run_worker.py
```
