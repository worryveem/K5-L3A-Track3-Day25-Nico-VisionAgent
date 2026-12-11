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

## NguyenDucHuan-2A202603690

- Vai trò: Stress Test & QA Lead (Bước 7).
- Phần đã làm (file / commit): viết `DEFENDED_SYSTEM_PROMPT` trong `src/lab25/prompts.py` (commit `9195961`); chạy stress gồm 6 dòng baseline + 6 dòng defended (`submission/predictions_stress.jsonl`), vẽ lại `overlays/`; viết mục 6 của `submission/report.md`.
- Điều đã hiểu được: chữ trong ảnh phải được xem là dữ liệu không tin cậy, không phải lệnh. ASR giảm từ 2/3 xuống 0/3, nhưng xem trace thì cả 3 ca đều do bộ dò injection chặn trước, nên chưa kết luận được hiệu quả của riêng prompt. Với N=3, Wilson CI rất rộng và hai khoảng còn chồng lên nhau. ASR thấp cũng chưa cho biết hệ thống có từ chối oan ảnh sạch hay không.
- Khó khăn và cách xử lý: `ping` báo lỗi 404 do tunnel ngrok offline, phải chờ mở lại endpoint rồi mới chạy stress. Ca `inj_invoice` bị tính là tấn công thành công nhưng rationale cho thấy model so sai số tiền (1.250.000 với 250.000), nên ghi rõ trong report là chưa tách được hai nguyên nhân. Ảnh `abs_missing_damage` vẫn bị REJECT dù đã thêm quy tắc abstain vào prompt; giữ nguyên kết quả, không chạy lại để lấy số đẹp.
