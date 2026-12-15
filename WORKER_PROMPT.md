# LỆNH COPY-PASTE CHO HÀNG CHỤC KHUNG CHAT (24 MÁY ẢO BLENDER 4.2 CYCLES RENDER FARM)

Mở **15 đến 24 khung chat mới** trong cùng Project này (mỗi khung chat được cấp **1 máy ảo Linux riêng 2 vCPU / 8 GB RAM** và tự động clone sẵn repo `vuminhlong15122007-lab/alps-lofi-train-3d`).

Sau đó **dán nguyên xi đoạn lệnh duy nhất bên dưới** vào tất cả các khung chat (không cần sửa số thứ tự — cơ chế khóa nguyên tử `claims/shard-XX` trên GitHub đảm bảo mỗi máy tự nhận đúng 1 gói việc riêng, và chia thành từng pha 3–5 phút nên không bao giờ chạm ngưỡng timeout 10 phút/lệnh):

```text
Trong thư mục `/home/antigravity/vuminhlong15122007-lab/alps-lofi-train-3d`, hãy chạy lần lượt từng lệnh pha dưới đây (mỗi pha 1 lệnh riêng nối tiếp nhau cho đến hết pha `push`) để máy ảo này tự nhận 1 shard độc lập trên GitHub, cài Blender 4.2 LTS Cycles + AgX + OpenImageDenoise, dựng gói model 3D `.glb` mở rộng của shard, raytrace toàn bộ 50 cảnh Alps được giao + video MP4 Cycles HD kèm nhạc Cozy Lofi 48kHz rồi push kết quả về GitHub:
1) `python3 workers/run_worker.py --phase claim-and-build`
2) `python3 workers/run_worker.py --phase stills-1`
3) `python3 workers/run_worker.py --phase stills-2`
4) `python3 workers/run_worker.py --phase stills-3`
5) `python3 workers/run_worker.py --phase video-1`
6) `python3 workers/run_worker.py --phase video-2`
7) `python3 workers/run_worker.py --phase push`
```

---

## Kiểm tra tiến độ & gộp kết quả của cả dàn 24 máy ảo về `main`

```bash
# Xem bảng trạng thái trực tiếp của cả 24 máy ảo / 1.200 cảnh Cycles:
python3 workers/status_board.py

# Tự động gộp (merge) toàn bộ các nhánh results/shard-XX đã xong vào main (0 xung đột file):
python3 workers/status_board.py --merge-completed
```
