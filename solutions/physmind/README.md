# PhysMind Local Integration (`solutions/physmind`)

Tích hợp **PhysMind** chạy hoàn toàn cục bộ với **Qwen3.5-9B BF16** (không phụ thuộc OpenRouter/OpenAI/Gemini) theo kiến trúc **repo fork riêng + Git submodule** trong `quantiphy_trannl`.

## 1. Kiến trúc & Phiên bản đã ghim (`manifest.json`)

| Thành phần | Nguồn / Giá trị | Ghi chú |
|---|---|---|
| Fork PhysMind | `https://github.com/leetranwyng/PhysMind.git` | Nhánh `quantiphy-local-qwen`, commit `d6bb32879ed67d3a981a68c985f465306534c21d` |
| Upstream gốc | `https://github.com/PIER-Lab/PhysMind.git` | Base SHA `f4e87cb2985a8ee5e037913e71be8a8eac7241d6` |
| Submodule path trong repo cha | `solutions/physmind/upstream` | Độc lập hoàn toàn với 6 submodule bên trong `third_party/*` |
| Local VLM | `Qwen/Qwen3.5-9B` (`bfloat16`) | Revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`, `do_sample=False`, `enable_thinking=False`, `num_frames=8` |
| MoGe-2 checkpoint | `microsoft/moge-2-vitl-normal` | Đã sửa trực tiếp trong fork (không monkey-patch/replace runtime, không sửa `third_party/*`) |
| Đối chứng `08b` | `notebooks/qpe/08b_physmind_qwen35_9b_colab.ipynb` | Giữ nguyên không sửa (baseline `10/16` exact, `16/16` `answer.direct_fallback` do lỗi `sam3_video_track_labels`) |

### 6 Third-party Submodules bên trong PhysMind (đã ghim, không chỉnh sửa)

1. `third_party/FoundationPose` — `b06d8c538e163d10055f05e9f8e4edeb0f27dafd`
2. `third_party/GeoCalib` — `982f625d822fbb2b50c65d123fd1362a5c01ec2c`
3. `third_party/MoGe` — `07444410f1e33f402353b99d6ccd26bd31e469e8`
4. `third_party/Video-Depth-Anything` — `4f5ae23172ba60fd7bc11ef671cca678842c7072`
5. `third_party/sam-3d-objects` — `f91db411c50efee93d8db7aeb323885650f6f722`
6. `third_party/sam3` — `c3a42ff67487eb489f74dce7a747477324734e44`

## 2. Lưu ý Bản quyền / Giấy phép (Quan trọng)

> **Cảnh báo kiểm toán giấy phép:** Tại commit gốc `f4e87cb2985a8ee5e037913e71be8a8eac7241d6`, repo upstream `PIER-Lab/PhysMind` **không có tệp `LICENSE`, `COPYING`, hay `NOTICE` ở thư mục gốc** (chỉ có `README.md` kèm trích dẫn bài báo arXiv).
>
> - **Không** áp dụng giấy phép của `quantiphy_trannl` cho mã nguồn bên trong `solutions/physmind/upstream`.
> - Mỗi submodule bên trong `third_party/*` tuân theo giấy phép gốc của tác giả tương ứng (đặc biệt `facebook/sam3` và `facebook/sam-3d-objects` yêu cầu chấp nhận gated license trên Hugging Face).
> - Không commit trọng số, dữ liệu, token (`HF_TOKEN`, API keys), hay artifact lớn vào bất kỳ repo Git nào.

## 3. Quy trình Push Fork & Gắn Submodule vào `quantiphy_trannl`

Hiện tại `solutions/physmind/upstream` đã được chuẩn bị sẵn thành một Git repository độc lập ở nhánh `quantiphy-local-qwen` (đã commit sạch, chưa push).

### Bước A — Tạo repo trống `PhysMind` trên GitHub (`leetranwyng/PhysMind`) và Push fork

```bash
cd solutions/physmind/upstream
git remote -v
# origin   https://github.com/leetranwyng/PhysMind.git
# upstream https://github.com/PIER-Lab/PhysMind.git

git push -u origin quantiphy-local-qwen
```

### Bước B — Gắn fork làm Git submodule trong `quantiphy_trannl`

Sau khi nhánh `quantiphy-local-qwen` đã có trên `https://github.com/leetranwyng/PhysMind.git`:

```bash
# Tại thư mục gốc repo quantiphy_trannl:
# Nếu solutions/physmind/upstream đang tồn tại cục bộ chưa đăng ký trong .gitmodules,
# di chuyển tạm ra ngoài rồi gắn submodule chuẩn để Git tự tạo .gitmodules + gitlink:
mv solutions/physmind/upstream ../_physmind_upstream_backup
git submodule add -b quantiphy-local-qwen https://github.com/leetranwyng/PhysMind.git solutions/physmind/upstream
git submodule update --init --recursive solutions/physmind/upstream
git add .gitmodules solutions/physmind/upstream solutions/physmind/manifest.json
git commit -m "Attach PhysMind local_qwen fork as submodule"
```

## 4. Checkout, Phát triển, Cập nhật & Rollback

### Checkout đầy đủ (bao gồm submodule lồng nhau)
```bash
git clone --recurse-submodules https://github.com/leetranwyng/quantiphy_trannl.git
# Hoặc trên bản clone đã có:
git submodule sync --recursive
git submodule update --init --recursive
```

### Cập nhật ghim phiên bản fork
```bash
cd solutions/physmind/upstream
# Sửa code, chạy test cục bộ:
python -m unittest tests.test_local_qwen_provider tests.test_pipeline_contracts tests.test_pipeline_module_profiles tests.test_cross_segment_identity tests.test_latest_debug_renderer tests.test_refined_friction_collision_appearance -v
git commit -am "<mo ta thay doi>"
git push origin quantiphy-local-qwen

# Quay về repo cha cập nhật gitlink + manifest.json:
cd ../../..
# Cập nhật commit_sha trong solutions/physmind/manifest.json
git add solutions/physmind/upstream solutions/physmind/manifest.json
git commit -m "Pin PhysMind submodule to <new-sha>"
```

### Rollback
```bash
git checkout <OLD_PARENT_SHA>
git submodule update --init --recursive
```

## 5. Chạy trên Colab A100 40 GB (`08c`)

Mở [`notebooks/qpe/08c_physmind_local_colab.ipynb`](../../notebooks/qpe/08c_physmind_local_colab.ipynb):
- Chế độ `MODE="smoke"`: kiểm tra CUDA extensions + T1 gọi `local_qwen` từ tiến trình con (không cần bất kỳ API key trả phí nào).
- Chế độ `MODE="t2_replay"`: chạy lại riêng bước `sam3_video_track_labels` bằng dữ liệu từ gói `08b` (`physmind_qwen_10000_zy6k0uxo.zip`) với ánh xạ lại đường dẫn ảnh (không đưa ground truth vào prompt).
- Chế độ `MODE="t3_subset"`: chạy thử CLEVRER scene `10000` trên nhóm câu hỏi `predictive,counterfactual` (có Q13 & Q14).
- Chế độ `MODE="t4_full"`: chạy đầy đủ 16 câu hỏi CLEVRER scene `10000` với `--strict-local --no-direct-fallback --no-persistent-workers --debug-artifacts`, đồng bộ Google Drive và tạo gói ZIP kèm kiểm tra CRC + SHA-256.

## 6. Tạo Báo cáo Chẩn đoán HTML (`tools/physmind/review.py`)

```bash
# Xem lại gói đối chứng 08b:
python tools/physmind/review.py --archive notebooks_results/physmind/physmind_qwen_10000_zy6k0uxo.zip --output visualization/PhysMind_10000_08b_check.html

# Xem báo cáo 08c và so sánh trực tiếp với 08b:
python tools/physmind/review.py --archive <path_to_08c_zip_or_dir> --baseline-archive notebooks_results/physmind/physmind_qwen_10000_zy6k0uxo.zip --output visualization/PhysMind_10000_08c_diagnostic.html
```
