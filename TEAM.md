# TEAM — Lab 25 Vision Agent

- **Tên nhóm:** hihihahahuhu (khớp `group_name` trong `submission/group_info.json`)
- **Level/lớp:** K5-L3A
- **Link repo nhóm:** https://github.com/harveybui888-max/K5-L3A-Track3-Day25-hihihahahuhu-VisionAgent

> Thông tin thành viên ở đây phải khớp `submission/group_info.json` và mục 0 của `submission/report.md` (họ tên, MSSV, vai trò).
> Repo là public: chỉ ghi họ tên và MSSV, **không** ghi số điện thoại, email, địa chỉ.

# Thành viên

| STT | Họ và tên | MSSV | Vai trò | Đóng góp chính |
|---|---|---|---|---|
| 1 | Đàm Tuấn Linh | 2A202603624 | Infra & Sweep Lead | Colab + ngrok, máy chạy model duy nhất, `find_sweet_spot`, token sweep, tích hợp |
| 2 | Bùi Quang Huy | 2A202603469 | Data & Probe Lead | 13 ảnh, che PII, `gold.jsonl`, convention probe, `converter.py` |
| 3 | Nguyễn Minh Đạt | 2A202603582 | Core Pipeline Lead | `geometry.py`, `enforce_consistency`, overlay, mục 7 chữ viết tay |
| 4 | Hoàng Bảo Nguyên | 2A202603384 | Stress Test & QA Lead | `group_info.json`, `DEFENDED_SYSTEM_PROMPT`, stress, report, QA |

Nhóm 3 người: xoá dòng 4 ở đây, trong `submission/group_info.json` và trong mục 0 của `submission/report.md`. Chia phần Stress Test & QA cho 3 người và ghi rõ trong cột đóng góp.

Data & Probe Lead viết `src/lab25/geometry.py` (kể cả `wilson_ci`) và Bước 3. Core Pipeline Lead viết `enforce_consistency`, chạy main/overlay, và soạn mục 7 (ca chữ viết tay) của report. Stress Test & QA Lead viết `DEFENDED_SYSTEM_PROMPT` và các mục còn lại của report.

# Cá nhân

INDIVIDUAL — mỗi thành viên tự khai đóng góp và điều đã học.

Mỗi thành viên sao chép mục mẫu bên dưới, đổi tiêu đề thành họ tên không dấu và MSSV của mình, rồi **tự** điền.

## BuiQuangHuy-2A202603469

- Vai trò: Data & Probe Lead
- Phần đã làm (file / commit): `submission/images/`, `submission/gold.jsonl`, `src/lab25/geometry.py`, `src/lab25/probe.py`
- Điều đã hiểu được: Quy ước box 0–1000, kiểm tra IoU/box, suy luận convention bằng dữ liệu probe thay vì đoán.
- Khó khăn và cách xử lý: Đối chiếu gold với ảnh trước khi chạy model, xác nhận số tiền invoice và sửa sai sót
  gold; giữ trace/probe thật làm căn cứ để chốt convention thay vì đoán.


## NguyenMinhDat-2A202603582

- Vai trò: Core Pipeline Lead — Geometry, pipeline và overlay theo phân công N3.
- Phần đã làm và kiểm chứng: `enforce_consistency`, `src/lab25/overlay.py`, 30 test biên
  `tests/test_person3.py`; code/test đã lên main tại `45c1ef5`. Tích hợp geometry/probe/
  converter/sweep của nhóm và review bản kết quả thật `dc3578b`.
- Kiểm thử: 90 test pass; dataset check OK. Kiểm tra đủ 25 trace hash chain/SHA ảnh,
  tái dựng 15 prediction từ raw response, xác minh auxiliary trace, latency và so sánh
  từng pixel của 15 overlay. Không chỉnh gold/prediction/trace.
- Review main: mIoU 0.2843, IoU@0.5 và strict joint 1/3, decision 3/3. Stress: correct
  abstention 1/3 ở cả hai nhánh; ASR 0/3 cả hai nhánh. Đã điền bảng/căn cứ cho N4 và
  hoàn tất mục 7 ca chữ viết tay pod_01, trace 8f5ec32bd85449ac.
- Phát hiện cần N1/N4 xác nhận: phạm vi gold inv_01/pod_01 và split abs_missing_damage.
- Điều đã hiểu được: Tôi hiểu cách chuẩn hóa box 0–1000, tính IoU và kiểm tra tính nhất
  quán giữa decision, abstain và box. Qua kiểm chứng kết quả, tôi thấy decision đúng
  chưa bảo đảm khoanh đúng bằng chứng; cần đối chiếu raw trace, overlay và gold.
- Khó khăn và cách xử lý: Khó nhất là phân biệt lỗi model với lỗi gold hoặc tọa độ.
  Tôi đối chiếu box và overlay của `pod_01`, ghi nhận bất đồng để N1/N4 xác nhận,
  không tự sửa kết quả. Tôi cũng kiểm tra output trước/sau consistency guard để
  phân biệt model tự abstain với pipeline ép abstain, kết hợp test biên và kiểm tra trace.


## DamTuanLinh-2A202603624

- Vai trò: Infra & Sweep Lead (Người 2 — Colab, sweep, máy chạy model duy nhất và tích hợp).
- Phần đã làm (file / commit): thiết lập môi trường `.venv`, host `Qwen/Qwen3-VL-4B-Instruct` 4-bit NF4 trên Google Colab GPU T4 + ngrok (`src/Colab_Host_Qwen3_VL_4B_T4.ipynb`); hoàn thiện `find_sweet_spot` trong `src/lab25/sweep.py` (`1db728a`); chạy probe vòng 1 (`cf7db82`, merge `aa6030c`); chạy `main`, `stress`, `overlays` và giữ chuỗi 25 trace liên tục trong `submission/raw_traces.jsonl` (`dc3578b`); bổ sung xác nhận hạ tầng/quantization và bảng telemetry mục 3 trong `submission/report.md`; kiểm tra tích hợp cuối (`check`, `report`, `pytest`).
- Điều đã hiểu được: cách triển khai OpenAI-compatible VLM endpoint trên GPU T4 với quantization 4-bit NF4, đo ảnh hưởng của `max_pixels` / visual tokens tới IoU để chọn sweet spot (`100352`), và duy trì một chuỗi hash `raw_traces.jsonl` hợp lệ khi chỉ một máy gọi model.
- Khó khăn và cách xử lý: lúc đầu gặp lỗi quyền push GitHub (HTTP 403) và chưa cấu hình git author local, đồng thời cần đồng bộ nhiều lượt merge từ các thành viên; đã xử lý bằng cách xác nhận quyền collaborator, cấu hình git identity cục bộ không chứa PII, luôn `pull --ff-only` trước mỗi lượt chạy và kiểm tra `check`, `ping`, `pytest` trước khi push.
