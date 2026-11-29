# QuantiPhy với CAW-4B và JX QLoRA B

Để fine-tune 3 epoch với sampler inference JX (tối đa 32 frame, `max_pixels=262144`), dùng [`quantiphy_jx_qlora_b_full_32f_262144_3ep_t4.ipynb`](../../../notebooks/quantiphy_jx_qlora_b_full_32f_262144_3ep_t4.ipynb). Notebook bắt đầu train full sau bước chuẩn bị dữ liệu và model. Chọn checkpoint theo `teacher_dev`, rồi dùng cùng sampler để chấm base và adapter trên validation.

Khuyến nghị chạy 2 bước để tiết kiệm quota GPU và cố định 1 bộ split duy nhất cho mọi lượt thí nghiệm:
1. Chạy `notebooks/quantiphy_jx_prepare_cpu.ipynb` trên Kaggle với **CPU-only** và Internet để lọc trùng, chia `train`/`teacher_dev` và xuất `manifests/` ra `/kaggle/working/manifests`.
2. Gắn Output của notebook bước 1 làm Input cho `notebooks/quantiphy_jx_qlora_b_sanity_t4.ipynb` (GPU T4 ×2), điền đường dẫn vào `PREPARED_DIR` (ví dụ `/kaggle/input/.../manifests`). Khi `sanity/selection.json` có `status=PASS`, chạy `notebooks/quantiphy_jx_qlora_b_full_t4.ipynb` với cùng `PREPARED_DIR`. (Nếu để trống `PREPARED_DIR`, các notebook T4 vẫn tự chạy `prepare_jx_distill` như trước.) Dùng secret `GITHUB_TOKEN` nếu GitHub repo private. Các notebook mặc định đọc nhánh `main`.

Pipeline có ba entry point trong `code_as_world.kaggle.jx_distill`.

- `prepare_jx_distill` kiểm SHA-256 của teacher và metadata JX, ghép theo ID, audit video và tạo train/dev. Các ID giống nhau giữa test và validation có thể thuộc hai câu khác nhau. Chuẩn hoá video, câu hỏi và prior trước khi dùng ID chung làm bằng chứng. Các clip trùng tên chuẩn hoá, hash hoặc nhiều fingerprint khớp được gom thành nhóm. Dev lấy khoảng 10% nhóm video với seed 42. Tập huấn luyện có cả 2D và 3D.
- `train_jx_qlora_t4` dùng CAW-4B gốc với adapter LoRA mới, QLoRA NF4 double quantization và FP16. Hai GPU chạy DDP với batch hiệu dụng 16. Mỗi clip lấy tối đa 16 frame, ngân sách 131.072 pixel/frame, mục tiêu lấy mẫu 2 fps và giữ các mốc thời gian xuất hiện trong câu hỏi nếu có thể. Chỉ token đáp án và `<|im_end|>` đóng góp vào loss. MRA macro trên `teacher_dev` chọn checkpoint, rồi dùng coverage và checkpoint sớm hơn để phá hoà. Resume khôi phục adapter, optimizer, scheduler và FP16 scaler.
- `eval_jx_distill` khoá checkpoint trước khi chạy inference. Base và adapter dùng chung prompt, frame, precision, greedy và parser. Scoring mở ground truth sau khi cả hai bộ dự đoán đã được ghi. Report giữ ID 2607 và đủ 90 câu 3D từ 12 clip. Lần CAW cũ có 158 dự đoán, gồm 89 câu 3D. Report ghi riêng ba ID có khác biệt chính tả giữa hai revision là 2352, 2916 và 2917. Cả ba giữ nguyên clip, prior và đại lượng cần đo.

## Kiểm tra lọc trùng

Bật `PREPARE_ONLY` để xem `manifests/prepare.json`, `excluded_overlap.csv`, `overlap_candidates.json` và `video_inventory.json` trước khi chạy GPU. `video_inventory.json` có URL clip tại đúng revision. Fingerprint thử khung hình toàn cảnh và một số crop, nên có thể bỏ sót clip đã chỉnh sửa mạnh. Pipeline mặc định gom các cặp fingerprint nghi ngờ để ưu tiên tránh leakage. Có thể dùng `REVIEW_CSV` với ba cột `a,b,decision`. Giá trị `same` thêm một cặp trùng đã xác nhận. Giá trị `distinct` bỏ liên kết chỉ dựa trên fingerprint. Dùng cùng review và commit cho sanity, full và resume.

## Output

- `manifests/prepare.json` chứa số câu theo nhóm, hash nguồn và thống kê sau lọc.
- `sanity/selection.json` ghi trạng thái, evidence của hai GPU và peak VRAM.
- `training/selection.json` chứa checkpoint được chọn, hash adapter và MRA theo checkpoint.
- `evaluation/index.html` dẫn đến trace theo câu. `evaluation/evaluation.json` và `per_question.csv` có macro MRA, MRA theo nhóm, coverage, lỗi parse, chênh lệch từng câu và chi tiết 12 clip 3D. Trace lưu prompt, frame indices, timestamp, raw output và lý do parser từ chối đáp án. Câu validation thiếu đơn vị rõ ràng dùng số nguyên bản của benchmark, không áp dụng đổi đơn vị.

Để chạy tiếp từ một Kaggle Output đã lưu, điền `RESUME_DIR` trỏ đến thư mục chứa `sanity`, `training` hoặc `evaluation`. Giữ nguyên `SOURCE_REF` và review của lần chạy trước.
