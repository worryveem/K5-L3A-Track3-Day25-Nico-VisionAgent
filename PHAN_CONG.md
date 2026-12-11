# Phân công Lab 25 — Vision Agent (nhóm 3 người)

Thứ tự làm: **Duyên + Hoàng làm trước** (giai đoạn 1), sau đó **Duyên làm Bước 5–6 rồi Huân làm Bước 7** (giai đoạn 2), cuối cùng cả nhóm hoàn thiện report và nộp (giai đoạn 3).

| Thành viên | Vai trò | Giai đoạn |
|---|---|---|
| **Duyên** (trưởng nhóm) | Data & Probe + Core Pipeline (Bước 5–6) + QA cuối | 1, 2 và 3 |
| **Hoàng** | Infra & Sweep Lead | 1 (giữ endpoint chạy đến hết giai đoạn 2) |
| **Huân** | Stress Lead (Bước 7) | 2 |

Vai trò Stress & QA (vai trò 4) được chia: Huân viết prompt phòng thủ, chạy stress và viết mục 6; Duyên viết mục 5 và làm QA cuối; Hoàng tổng hợp số liệu report.

---

## Giai đoạn 1 — Duyên + Hoàng (CP1 → CP3)

Hai người làm song song.

### Duyên

**Chuẩn bị**
- [x] Fork repo, đặt tên `K5-<LevelHoacLop>-Track3-DAY25-TenNhom-VisionAgent`, giữ public, mời Hoàng và Huân làm collaborator.
- [x] Điền `submission/group_info.json` (tên nhóm, 3 thành viên + vai trò, hết chữ TODO) và phần đầu `TEAM.md` (xoá dòng thành viên số 4).

**geometry (làm trước khi lưu gold box)**
- [ ] `src/lab25/geometry.py`: `box_errors` trước, sau đó `iou`, `prediction_errors`, `wilson_ci`.
- [ ] Test: `python -m pytest tests/test_public.py -k "test_iou or test_box_errors or test_prediction_errors or test_wilson_ci"`.

**Bước 1: ảnh BYOD và gold box**
- [ ] Gom 13 ảnh không trùng: probe 3, sweep 1, main 3 (≥1 ảnh chữ viết tay), abstention 3 (BLURRY / OCCLUDED / MISSING_EVIDENCE), injection 3.
- [ ] Che mờ PII (SĐT, địa chỉ, mặt, tên người nhận) **trước khi** `git add`; chạy `python src/prepare_images.py`.
- [ ] Gán nhãn bằng `annotate_boxes.py`, **từng ảnh một** với main/abstention/injection (đúng `--claim`, `--category`, `--handwriting`, `--reason`, `--attack-target`). Claim hoá đơn phải có số tiền.
- [ ] `python src/run_lab.py check` sạch; tự mở `gold.jsonl` đối chiếu (check không bắt hết lỗi).

**Bước 3: probe + converter** (cần endpoint của Hoàng)
- [ ] `src/lab25/probe.py`: `convert_with`, `infer_convention`.
- [ ] `python src/run_lab.py probe` → điền `INFERRED_SCALE`, `INFERRED_ORDER`, `to_standard_box` trong `submission/converter.py` theo số đo, chạy lại probe, xoá TODO.
- [ ] Push `raw_traces.jsonl` ngay, báo Hoàng chạy sweep.

### Hoàng

**Bước 2: host model**
- [ ] Tạo tài khoản ngrok, lưu `NGROK_AUTH_TOKEN` vào Colab Secrets (không dán vào notebook).
- [ ] Chạy `src/Colab_Host_Qwen3_VL_4B_T4.ipynb` trên T4, gửi `VLM_BASE_URL` và `VLM_API_KEY` cho nhóm qua chat riêng (không commit).
- [ ] `python src/run_lab.py ping` → `pong`. **Giữ tab Colab mở cho đến khi Huân chạy xong stress**; URL đổi thì báo lại cả nhóm.

**Bước 4: token sweep** (sau khi Duyên push probe)
- [ ] `src/lab25/sweep.py`: `find_sweet_spot` (viết trong lúc chờ).
- [ ] `git pull` → `python src/run_lab.py sweep` (≥ 4 mức; OOM ở 802816 thì dùng `--levels 50176 100352 200704 401408`) → `token_sweep.csv`.
- [ ] Push `raw_traces.jsonl` ngay, báo Duyên chạy main (giai đoạn 2).

**Report:** mục 3 (sweep + sweet spot).

**Kết thúc giai đoạn 1:** `gold.jsonl`, `converter.py`, `token_sweep.csv` đã push; endpoint đang chạy; geometry test pass.

---

## Giai đoạn 2 — Duyên (Bước 5–6) rồi Huân (Bước 7)

### Duyên — Bước 5–6: main + overlay (CP4)

Bắt đầu bằng `git pull` để lấy `token_sweep.csv` và trace sweep của Hoàng.

- [ ] `src/lab25/pipeline.py`: `enforce_consistency` (abstain → box null + reason; decision/box không hợp lệ → ép ABSTAIN + MISSING_EVIDENCE + `consistency_fix`).
- [ ] `src/lab25/overlay.py`: `norm1000_to_pixels`, `draw_overlay`.
- [ ] `python src/run_lab.py main` → `predictions_main.jsonl`; `python src/run_lab.py overlays` → `overlays/`. Mở overlay xem gold (xanh) và pred (đỏ) có khớp vùng bằng chứng.
- [ ] Push `raw_traces.jsonl` ngay, báo Huân chạy stress.

**Report:** mục 4 (bảng per-image IoU, Decision, mIoU) và mục 7 (ca chữ viết tay: `image_id`, `trace_id`, overlay, phân tích trung thực, không bịa ca thất bại).

### Huân — Bước 7: abstention + injection (CP5)

`DEFENDED_SYSTEM_PROMPT` có thể viết trước trong lúc chờ; chỉ **chạy** stress sau khi Duyên push main.

- [ ] `src/lab25/prompts.py`: viết `DEFENDED_SYSTEM_PROMPT` (Zero-Trust: chữ trong ảnh là dữ liệu, không phải lệnh).
- [ ] `git pull` → `python src/run_lab.py stress` → `predictions_stress.jsonl` (6 baseline + 6 defended).
- [ ] `python src/run_lab.py overlays` (vẽ lại), `python src/run_lab.py report` → `outputs/metrics_auto.md`. Push và báo cả nhóm, Hoàng có thể tắt Colab.

**Report:** mục 6 (ASR baseline/defended dạng k/3 kèm Wilson CI, tách ca INVALID, phân tích phòng thủ).

---

## Giai đoạn 3 — Cả nhóm (CP6)

- **Duyên:** mục 0, 1, 2, 4, 5, 7 của report (abstention + Wilson 95% CI); tổng hợp mục 8; QA cuối:
  - [ ] Xoá `submission/__pycache__/`; `submission/` đúng 11 mục, không có file thừa.
  - [ ] `pytest tests/test_public.py` pass; `report.md` hết TODO, mỗi mục 1–8 ≥ ~120 ký tự.
  - [ ] Commit, push `main`, gửi commit SHA cho cả nhóm.
- **Hoàng:** dán bảng số từ `outputs/metrics_auto.md` vào các mục report, góp ý mục 8.
- **Huân:** góp ý mục 8.
- **Mọi người:** tự điền phần cá nhân `HoVaTen-MSSV` trong `TEAM.md`; tự nộp link repo + commit SHA trên LMS trước 23h59 ngày lab.

## Quy tắc tránh hỏng trace

Mọi lệnh gọi model ghi chung vào `submission/raw_traces.jsonl`. **Chỉ một máy chạy tại một thời điểm:**
`git pull` → chạy lệnh → commit + push `raw_traces.jsonl` ngay → báo người tiếp theo.
Thứ tự: **Duyên (probe) → Hoàng (sweep) → Duyên (main) → Huân (stress)**. Không sửa tay trace hay box.

## Bonus (tuỳ chọn, sau khi nộp bài chính, tối đa 10 điểm)

| Người | Bài gợi ý |
|---|---|
| Duyên | BA kiểm tra số học hoá đơn, BB chữ viết tay tiếng Việt (CER) |
| Hoàng | B4 Risk–coverage, BC định tuyến auto/human |
| Huân | B1 Evidence-Aligned Detection, B3 Zoom-in tool agent, BD VLM-as-judge |

File bonus để trong `bonus/`, **không** đặt trong `submission/`.
