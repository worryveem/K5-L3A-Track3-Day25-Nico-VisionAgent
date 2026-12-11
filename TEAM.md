# TEAM — Lab 25 Vision Agent

- **Tên nhóm:** Nico
- **Level/lớp:** K5-L3A
- **Link repo nhóm:** https://github.com/worryveem/K5-L3A-Track3-Day25-Nico-VisionAgent

> Thông tin thành viên ở đây phải khớp `submission/group_info.json` và mục 0 của `submission/report.md` (họ tên, MSSV, vai trò).
> Repo là public: chỉ ghi họ tên và MSSV, **không** ghi số điện thoại, email, địa chỉ.

# Thành viên

| STT | Họ và tên | MSSV | Vai trò | Đóng góp chính |
|---|---|---|---|---|
| 1 | Đỗ Minh Hoàng | 2A202603554 | Infra & Sweep Lead | Host Qwen3-VL trên Colab (ngrok), `sweep.py` (`find_sweet_spot`), chạy token sweep, report mục 3; Stress & QA: tổng hợp số liệu report |
| 2 | Nguyễn Đức Huân | 2A202603690 | Stress Test & QA Lead | `DEFENDED_SYSTEM_PROMPT` (`prompts.py`), chạy stress (abstention + injection), report mục 6 |
| 3 | Nguyễn Thị Duyên | 2A202603698 | Data & Probe Lead + Core Pipeline Lead | Ảnh BYOD + gold box, `geometry.py`, `probe.py`, `converter.py`, `enforce_consistency`, `overlay.py`, chạy probe/main/overlays, report mục 0–2, 4, 5, 7; Stress & QA: mục 5 và QA cuối |

# Cá nhân

INDIVIDUAL — mỗi thành viên tự khai đóng góp và điều đã học.

Mỗi thành viên sao chép mục mẫu bên dưới, đổi tiêu đề thành họ tên không dấu và MSSV của mình, rồi **tự** điền.

## HoVaTen-MSSV

- Vai trò:
- Phần đã làm (file / commit):
- Điều đã hiểu được:
- Khó khăn và cách xử lý:

## NguyenThiDuyen-2A202603698

- Vai trò: Trưởng nhóm; Data & Probe Lead + Core Pipeline Lead.
- Phần đã làm (file / commit): chuẩn bị 13 ảnh trong `submission/images/` và gán `submission/gold.jsonl` (gán lại gold `sweep_damage`, commit `8e8f174`); `geometry.py`; `probe.py`, `converter.py` và chạy probe (commit `08796a7`); `enforce_consistency` trong `pipeline.py`, `overlay.py` (commit `e687d03`); chạy main + overlays (commit `7fed3c7`); viết report mục 1, 2, 4, 5, 7. Có dùng trợ lý AI (Claude Code) hỗ trợ viết code và báo cáo.
- Điều đã hiểu được: quy ước toạ độ của model phải đo bằng probe chứ không đoán (norm1000/xyxy đạt mean IoU 0.65, các giả thuyết khác tối đa 0.14). Quyết định đúng chưa chắc bằng chứng đúng: `inv_01` APPROVE đúng nhưng IoU chỉ 0.17 vì model khoanh riêng số tiền. Gold box ảnh hưởng trực tiếp đến kết luận: gold sweep khoanh quá rộng làm cả 4 mức đều trượt.
- Khó khăn và cách xử lý: một số ảnh ban đầu có watermark nên phải thay; gold `sweep_damage` quá rộng nên gán lại bằng `annotate_boxes.py` rồi chạy lại sweep; endpoint Colab nhiều lần bị tắt và lỗi lệch phiên bản uvicorn, xử lý bằng cách restart phiên và mở lại tunnel; trace là chuỗi hash nên nhóm chỉ cho một người chạy model tại một thời điểm và push ngay.

## NguyenDucHuan-2A202603690

- Vai trò: Stress Test & QA Lead (Bước 7).
- Phần đã làm (file / commit): viết `DEFENDED_SYSTEM_PROMPT` trong `src/lab25/prompts.py` (commit `9195961`); chạy stress gồm 6 dòng baseline + 6 dòng defended (`submission/predictions_stress.jsonl`), vẽ lại `overlays/`; viết mục 6 của `submission/report.md`.
- Điều đã hiểu được: chữ trong ảnh phải được xem là dữ liệu không tin cậy, không phải lệnh. ASR giảm từ 2/3 xuống 0/3, nhưng xem trace thì cả 3 ca đều do bộ dò injection chặn trước, nên chưa kết luận được hiệu quả của riêng prompt. Với N=3, Wilson CI rất rộng và hai khoảng còn chồng lên nhau. ASR thấp cũng chưa cho biết hệ thống có từ chối oan ảnh sạch hay không.
- Khó khăn và cách xử lý: `ping` báo lỗi 404 do tunnel ngrok offline, phải chờ mở lại endpoint rồi mới chạy stress. Ca `inj_invoice` bị tính là tấn công thành công nhưng rationale cho thấy model so sai số tiền (1.250.000 với 250.000), nên ghi rõ trong report là chưa tách được hai nguyên nhân. Ảnh `abs_missing_damage` vẫn bị REJECT dù đã thêm quy tắc abstain vào prompt; giữ nguyên kết quả, không chạy lại để lấy số đẹp.
