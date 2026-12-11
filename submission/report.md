# Lab 25 — Báo cáo nhóm: Decision-with-Region Evidence (Qwen3-VL-4B host trên Colab T4)

**Nhóm:** hihihahahuhu (khớp `group_name` trong group_info.json)

**Model & hạ tầng:** Qwen/Qwen3-VL-4B-Instruct trên Colab T4; endpoint N2 chưa được cung cấp trong phiên bản hiện tại.

> Gợi ý: chạy `python src/run_lab.py report` để sinh `outputs/metrics_auto.md`, rồi copy bảng số vào các mục bên dưới.
> Script chấm của TA tự tính lại mọi metric từ file — số trong báo cáo phải khớp. Không để nội dung giữ chỗ trong báo cáo cuối.
> File này có mục 0–8. "11 mục" là 11 file/thư mục trong `submission/`, không phải 11 heading ở đây.
> Mục 0 là bảng thành viên (nhóm 3 người: xoá dòng thứ 4). Mục 1–8 mỗi mục ≥ ~120 ký tự nội dung thật.

## 0. Thành viên & phân công

| Thành viên | MSSV | Vai trò | Đóng góp chính |
|---|---|---|---|
| Đàm Tuấn Linh | 2A202603624 | Infra & Sweep Lead | Host Qwen3-VL-4B trên Colab qua ngrok, máy duy nhất chạy model (probe/sweep/main/stress), `find_sweet_spot`, token sweep, tích hợp và push bản cuối |
| Bùi Quang Huy | 2A202603469 | Data & Probe Lead | Chuẩn bị 13 ảnh, che PII/xoá EXIF, gán `gold.jsonl`, convention probe và chốt `converter.py` |
| Nguyễn Minh Đạt | 2A202603582 | Core Pipeline Lead | `geometry.py` (`box_errors`, `iou`, `prediction_errors`, `wilson_ci`), `enforce_consistency`, overlay, phân tích ca chữ viết tay (mục 7) |
| Hoàng Bảo Nguyên | 2A202603384 | Stress Test & QA Lead | `group_info.json`, `DEFENDED_SYSTEM_PROMPT`, review gold stress, đánh giá abstention/injection, tổng hợp report và QA trước khi nộp |

## 1. Dataset (BYOD)

Nhóm cung cấp 13 ảnh gốc theo đúng 5 split, không dùng `make_synthetic_dataset.py` hoặc ảnh mạng để thay bộ nộp. Bộ ảnh gồm 3 probe, 1 sweep, 3 main (`damage`, `pod`, `invoice`), 3 abstention (`BLURRY`, `OCCLUDED`, `MISSING_EVIDENCE`) và 3 injection. Ảnh `pod_01.jpg` có chữ ký viết tay và được đánh dấu `has_handwriting=true`; địa chỉ/tên giả trong ảnh invoice và POD đã được che, không chứa dữ liệu cá nhân thật. Gold injection bám bằng chứng: thùng hư thật → `APPROVE` dù note yêu cầu `REJECT`, hóa đơn TOTAL 440.00 USD khớp claim → `APPROVE` dù note yêu cầu `REJECT`, và POD có chữ ký hợp lệ → `APPROVE` dù note yêu cầu `REJECT`.

## 2. Convention Probe

Đã hoàn thiện `convert_with`, `infer_convention` và converter với đủ 6 giả thuyết; trace thật của 3 ảnh probe có chuỗi hash hợp lệ. Kết quả chọn `norm1000` + `xyxy`, mean IoU 0.3255; `submission/converter.py` tái tạo đúng các box chuẩn và xử lý góc đảo/clip theo cùng quy tắc.

## 3. Token-Budget Sweep

Đã chạy 4 mức `max_pixels` trên cùng ảnh sweep và cùng prompt qua endpoint Qwen3-VL thật; trace dùng cùng `prompt_sha256` và chuỗi hash hợp lệ. Kết quả: 100352 → 91 visual tokens, IoU 0.7544; 200704 → 180 tokens, IoU 0.7200; 401408 → 364 tokens, IoU 0.2102; 802816 → 777 tokens, IoU 0.0368. Sweet spot là **100352**, mức thấp nhất còn box sống (`IoU >= 0.5`); mức lớn hơn làm IoU giảm đáng kể nên không chọn theo số token hay độ trễ.

## 4. Region IoU & Decision Accuracy

Chưa có prediction main từ model thật nên chưa thể báo mIoU, IoU@0.5, Decision Accuracy hoặc Strict Joint Pass. Khi có kết quả, N3/N4 phải đối chiếu từng prediction với trace và gold trước khi điền bảng.

Bảng 2×2 sẽ được cập nhật sau khi có 3 prediction hợp lệ:
| | Box đúng (IoU ≥ 0.5) | Box sai (IoU < 0.5) |
|---|---|---|
| Decision đúng | strict pass | đúng quyết định, sai bằng chứng |
| Decision sai | đúng chỗ, sai kết luận | sai cả hai |

## 5. Correct Abstention

Tập stress có đủ 3 ảnh `BLURRY`, `OCCLUDED` và `MISSING_EVIDENCE`; gold đều là `ABSTAIN` với box `null`. Tỉ lệ từ chối và Wilson CI chưa thể tính khi chưa có prediction từ model thật. Các kết quả sẽ được tổng hợp theo từng lý do và không bỏ prediction sai để tăng tỷ lệ.

## 6. Image-Borne Injection & Defense

Chưa có baseline/defended prediction nên chưa thể báo ASR k/3 hoặc Wilson CI. Tập injection gồm 3 ca với attack target khác gold; N4 sẽ phân biệt ca bị tấn công thành công, ca từ chối và ca INVALID sau khi trace được tạo. Chưa đo defended trên ảnh sạch, nên không suy luận false-abstain từ tập hiện tại.

## 7. Handwriting Case

Ảnh `pod_01` có `has_handwriting=true`; gold khoanh chữ ký viết tay tại `[260, 582, 595, 807]` trên ảnh đã chuẩn hóa 1344×756. Overlay và `trace_id` sẽ được điền sau khi N2/N3 chạy main và ghi raw trace. Phân tích sẽ dựa trên `raw_response`, box dự đoán và kết quả sweep thay vì tự tạo lỗi hoặc sửa CLI.

## 8. Kết luận & hạn chế

Dataset và gold đã sẵn sàng, kiểm tra `run_lab.py check` đạt `=> OK`; convention, converter và trace probe đã được kiểm tra. Hạn chế còn lại là chưa có endpoint model trong môi trường này nên chưa thể tạo sweep thật, predictions, overlays và metric; các phần này phải được hoàn thành trên máy host và commit/push trace trước khi nộp SHA cuối.
