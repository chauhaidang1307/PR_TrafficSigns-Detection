# Nhận diện biển báo giao thông Việt Nam (YOLOv8s, 56 lớp)

Hệ thống nhận diện 56 lớp biển báo giao thông Việt Nam bằng YOLOv8s. Ứng dụng hỗ trợ ảnh, video và nhận diện trên một vùng màn hình Windows.

| Phần | Thư mục | Nội dung |
|---|---|---|
| Project 1 | `Project_1_Backend/` | REST API (FastAPI): nạp model, nhận ảnh/video, trả kết quả JSON |
| Project 2 | `Project_2_Frontend/` | Giao diện Streamlit, **chỉ** giao tiếp với backend qua HTTP |
| Project 3 | `Project_3_Model/` | Chuẩn bị dữ liệu, huấn luyện trên Colab và phân tích năm checkpoint |

- [Báo cáo đồ án](report/BaoCao.docx) và [bản Markdown](report/BaoCao.md)
- [PowerPoint thuyết trình, 19 slide](report/ThuyetTrinh.pptx)
- [So sánh năm checkpoint](Project_3_Model/Phan_tich_ket_qua_huan_luyen.ipynb) và [phân tích EXP02 lật ngang](Project_3_Model/Phan_tich_EXP02_fliplr.ipynb)

---

## 1. Cấu trúc thư mục

```
├── Project_1_Backend/
│   ├── main.py                  # FastAPI app
│   ├── models.json              # danh sách model, model mặc định, chỉ số đánh giá
│   ├── class_names_vi.json      # tên tiếng Việt của 56 lớp
│   ├── weights/                 # baseline.pt, exp1_scratch.pt, exp2_copypaste.pt, exp2_final_fliplr0.pt, exp3_combined.pt
│   └── requirements.txt
├── Project_2_Frontend/
│   ├── app.py                   # Streamlit app
│   ├── screen_live.py           # nhận diện trực tiếp trên màn hình (Windows)
│   ├── tracker.py, viz.py       # làm mượt box, vẽ kết quả
│   ├── fonts/                   # DejaVuSans (vẽ chữ tiếng Việt)
│   ├── samples/signs/           # ảnh mẫu của từng lớp (chế độ "Tên biển")
│   └── requirements.txt
├── Project_3_Model/
│   ├── 00_Preprocessing_DINOv2.ipynb
│   ├── 01_Localized_Color_CLAHE.ipynb      # Thực nghiệm 1
│   ├── 02_Copy_Paste_RareClass.ipynb       # Thực nghiệm 2
│   ├── 03_Combined.ipynb                   # Thực nghiệm 3
│   ├── 04_Evaluation.ipynb                 # đánh giá thống nhất, chọn model
│   ├── Phan_tich_ket_qua_huan_luyen.ipynb
│   ├── Phan_tich_EXP02_fliplr.ipynb
│   ├── original_colab_notebooks/           # notebook tiền xử lý và huấn luyện trên Colab
│   └── requirements.txt
├── resources/
│   ├── results/                 # kết quả đã tính sẵn (DINOv2, đánh giá, log train)
│   └── dataset/                 # tự tạo khi có bộ dữ liệu, xem mục 2
└── report/
    ├── BaoCao.docx, BaoCao.md
    ├── ThuyetTrinh.pptx
    └── figures/
```

## 2. Dataset

Để chạy notebook cần ảnh gốc, lấy bộ `Original_TrafficSign_ClusterSplit` từ kho dữ liệu của nhóm. Giải nén theo cấu trúc sau hoặc đặt `TRAFFIC_SIGNS_DATASET` trỏ đến thư mục chứa `data.yaml`.

```
resources/dataset/Original_TrafficSign_ClusterSplit/
├── data.yaml
├── train/images, train/labels
├── valid/images, valid/labels
└── test/images,  test/labels
```

Đây là dataset gốc (Roboflow, 56 lớp, định dạng YOLO) **đã chia lại train/valid/test bằng DINOv2 + HDBSCAN** để giảm data leakage (xem `00_Preprocessing_DINOv2.ipynb`).
Để chạy ứng dụng, backend cần đủ năm tệp trọng số theo [models.json](Project_1_Backend/models.json). Dataset chỉ cần cho các notebook đọc ảnh và nhãn.

## 3. Cài đặt

Yêu cầu: Python 3.10 (đã kiểm tra với 3.10.11). GPU NVIDIA không bắt buộc (không có GPU thì chạy trên CPU, chậm hơn).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r Project_1_Backend\requirements.txt
pip install -r Project_2_Frontend\requirements.txt
pip install -r Project_3_Model\requirements.txt      # chỉ khi cần chạy notebook
```

Muốn dùng GPU: cài PyTorch bản CUDA theo hướng dẫn tại https://pytorch.org/get-started/locally/ trước khi cài các gói trên
(đã kiểm tra với `torch 2.6.0+cu124`).

## 4. Chạy hệ thống

Mở **hai** terminal từ thư mục gốc của project và kích hoạt `.venv` trong cả hai.

**Terminal 1 – Backend**

```powershell
cd Project_1_Backend
uvicorn main:app --host 127.0.0.1 --port 8000
```

Model được nạp **một lần** khi khởi động. Đợi dòng `Application startup complete`.
Tài liệu API: http://127.0.0.1:8000/docs

**Terminal 2 – Frontend**

```powershell
cd Project_2_Frontend
streamlit run app.py
```

Trình duyệt mở http://localhost:8501. Nếu backend chạy ở địa chỉ khác, đặt biến môi trường `BACKEND_URL` trước khi chạy
(ví dụ `$env:BACKEND_URL = "http://127.0.0.1:9000"`).

Nếu cổng 8000 đang được sử dụng, kiểm tra [trạng thái backend](http://127.0.0.1:8000/health). Có thể chạy backend ở cổng khác, ví dụ `--port 9000`, rồi đặt `BACKEND_URL` tương ứng ở terminal frontend.

## 5. API (Project 1)

| Phương thức | Endpoint | Mô tả |
|---|---|---|
| GET | `/health` | Trạng thái server, thiết bị (GPU/CPU), các model đã nạp |
| GET | `/model-info` | Kiến trúc, 56 lớp (kèm tên tiếng Việt), model mặc định, chỉ số đánh giá từng model |
| POST | `/predict` | Nhận diện trên **một ảnh** |
| POST | `/predict-video` | Nhận diện trên **video** (theo từng frame) |
| PUT | `/class-names-vi` | _(phụ, quản trị)_ Cập nhật tên tiếng Việt của các lớp; tự sao lưu file cũ |
| GET | `/docs` | Tài liệu API tự sinh (Swagger UI) |

Tham số query của `/predict` và `/predict-video`:

| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `model` | `exp2` | `baseline` \| `exp1` \| `exp2` \| `exp2_fliplr0` \| `exp3` |
| `clahe` | theo model | Bật/tắt CLAHE trước khi suy luận (mặc định: tắt) |
| `conf` | `0.25` | Ngưỡng confidence |
| `iou` | `0.7` | Ngưỡng IoU của NMS |
| `frame_stride`, `max_frames` | `1`, `300` | Chỉ cho video: xử lý 1 frame mỗi N frame, tối đa bao nhiêu frame (≤ 600) |

Ví dụ:

```powershell
curl.exe -X POST "http://127.0.0.1:8000/predict?model=exp2&conf=0.25" -F "file=@anh.jpg"
```

Kết quả thật trên một ảnh của tập test (RTX 3050 Laptop; giữ 1 trong 3 biển phát hiện được):

```json
{
  "model": "exp2", "model_name": "EXP2 - Copy-Paste lớp hiếm", "clahe": false,
  "image": {"width": 640, "height": 640}, "num_detections": 3,
  "detections": [{"class_id": 45, "class_name": "W-207c", "class_name_vi": "Giao nhau với đường không ưu tiên",
                  "confidence": 0.9324, "bbox_xyxy": [324.7, 288.5, 337.6, 306.8]}],
  "timing": {"clahe_ms": 0.0, "model_ms": 38.17, "total_ms": 38.17, "fps": 26.2}
}
```

`fps = 1000 / (clahe_ms + model_ms)`, đo phía server, không gồm thời gian upload và giải mã ảnh.
Lần gọi đầu sau khi GPU nghỉ có thể chậm hơn nhiều.
Ảnh hoặc video không đọc được, hay tên model sai → HTTP 400 kèm thông báo.

## 6. Giao diện (Project 2)

Thanh bên: chọn **model** (mặc định EXP2), bật/tắt **CLAHE**, **ngưỡng confidence**, **chế độ**, và **tracking**.

| Chế độ | Chức năng |
|---|---|
| Ảnh | Nhận diện một ảnh; tuỳ chọn so sánh tất cả model trên cùng ảnh. Hiện thời gian xử lý và FPS |
| Video | Gửi video tới backend, phát lại video đã vẽ box và tên biển, bảng tổng hợp các biển xuất hiện |
| Màn hình (live) | _(chỉ Windows)_ Chụp liên tục một vùng màn hình, vẽ box và tên biển **trực tiếp lên màn hình** |
| Tên biển | Xem ảnh mẫu và sửa tên tiếng Việt của 56 lớp; bấm **Lưu** để ghi vào backend |

Màu box thể hiện **độ tin cậy** (≥ 50% xanh lá, 25–50% cam, < 25% đỏ), **không** phải đúng/sai.

**Chế độ live:**
- Bấm **Bật nhận diện live**, kéo chuột chọn vùng video rồi nhấn **Enter** (Enter ngay = cả màn hình). Chọn vùng nhỏ thì biển to hơn khi đưa vào model và FPS cao hơn.
- Thoát: nút **Dừng** trên app hoặc **Ctrl+Shift+Q**.
- Mặc định lớp phủ bị ẩn khỏi ảnh chụp màn hình, nên Discord/OBS cũng không thấy. Muốn livestream thì bật **"Hiện overlay khi chia sẻ màn hình"** và chia sẻ **toàn màn hình**.
- **Tracking** (mặc định bật cho video và live) nối kết quả giữa các khung để box bớt giật. Box có thể trễ nhẹ và còn hiện thêm khoảng 3 khung sau khi biển biến mất.

## 7. Model và kết quả

Năm checkpoint YOLOv8s được huấn luyện từ đầu trên Colab T4. Bảng dưới dùng kết quả **chấm lại** cùng điều kiện trên RTX 3050 Laptop, với `model.val` của Ultralytics 8.4.225, ảnh đầu vào 640, validation 1.931 ảnh và test 961 ảnh.

| Model | Thực nghiệm | CLAHE lúc suy luận | Valid mAP50 / mAP50-95 | Test mAP50 / mAP50-95 |
|---|---|---|---|---|
| `baseline` | Baseline (split đã sửa leakage) | không | 0.8799 / 0.7584 | 0.8926 / 0.7556 |
| `exp1` | EXP01 Scratch: Localized Color (CLAHE) | không | 0.8831 / 0.7590 | 0.8926 / 0.7533 |
| **`exp2`** | **EXP02 Copy-Paste, `fliplr=0.5` (mặc định)** | không | 0.8774 / 0.7675 | 0.8893 / 0.7670 |
| `exp2_fliplr0` | EXP02 Copy-Paste, `fliplr=0` | không | 0.8686 / 0.7582 | 0.9011 / 0.7636 |
| `exp3` | EXP3: Kết hợp CLAHE + Copy-Paste | không | 0.8684 / 0.7574 | 0.8866 / 0.7694 |

- **Chọn bản demo.** EXP02 `fliplr=0.5` dẫn đầu mAP50–95 trên validation (0.7675). EXP03 dẫn đầu chỉ số này trên test (0.7694).
- **Biển đối xứng.** Trên 675 hộp thuộc nhóm kiểm tra, hai bản EXP02 lần lượt nhầm đối xứng 7 và 13 lần. Sáu lỗi tăng thêm tập trung ở hai khung hình gốc.
- **Demo Live.** Cả hai bản nhận đủ 6 loại biển trên clip thử khi bật Tracking và đặt confidence 65%. Thời gian P-130 xuất hiện liên tục dài nhất là 3,30–3,37 giây với `fliplr=0.5` và 0,47 giây với `fliplr=0`.
- **Nguồn số liệu.** Bảng dùng kết quả chấm lại theo cùng quy trình. Log Colab của EXP02 `fliplr=0` ghi đỉnh validation 0.7587 và lần test trên T4 ghi 0.7640 cho mAP50–95.

## 8. Notebook (Project 3)

Chạy Jupyter **từ thư mục `Project_3_Model`** (notebook dùng đường dẫn tương đối tới thư mục cha):

```powershell
cd Project_3_Model
jupyter notebook
```

| Notebook | Nội dung |
|---|---|
| `00_Preprocessing_DINOv2` | Thống kê dữ liệu, phát hiện leakage của split gốc, chia lại bằng DINOv2 + HDBSCAN, lỗi nhãn W-235 |
| `01_Localized_Color_CLAHE` | Thực nghiệm 1: tăng cường màu cục bộ bằng CLAHE |
| `02_Copy_Paste_RareClass` | Thực nghiệm 2: copy-paste bổ sung lớp hiếm |
| `03_Combined` | Thực nghiệm 3: kết hợp hai phương pháp |
| `04_Evaluation` | Đánh giá thống nhất, bootstrap CI, phân tích cặp biển trái/phải, chọn model |
| `Phan_tich_ket_qua_huan_luyen` | So sánh năm checkpoint, tập con dữ liệu, lớp hiếm và đường cong train |
| `Phan_tich_EXP02_fliplr` | Đối chiếu EXP02 lật ngang 0.5 và 0.0 theo cặp biển, frame gốc và hai lượt Live |

- Các notebook phân tích 01–03 có thể đọc kết quả sẵn với `RUN_TRAIN = False`. Log nằm trong `resources/results/training_logs/`.
- Các notebook Colab nằm trong [original_colab_notebooks](Project_3_Model/original_colab_notebooks). Để tái lập EXP02 lật ngang bằng 0, dùng [EXP2_CopyPaste_fliplr0.ipynb](Project_3_Model/original_colab_notebooks/EXP2_CopyPaste_fliplr0.ipynb). Notebook mount Drive, lưu `last.pt` và tiếp tục từ checkpoint còn trạng thái huấn luyện.
- Các kết quả tính lâu (embedding DINOv2, `model.val`, bootstrap…) đã lưu sẵn trong `resources/results/`, nên chạy lại không phải tính lại.
- Notebook 00–04 cần dataset đã giải nén. Có thể chạy từ gốc project hoặc Project_3_Model. Nếu dataset nằm ngoài vị trí mặc định, đặt `TRAFFIC_SIGNS_DATASET` tới thư mục chứa data.yaml.
- Hai notebook Phan_tich có dữ liệu nhúng và chạy bằng pandas, Matplotlib.

## 9. Hạn chế đã biết

- **Cặp biển trái/phải.** Các lỗi nhầm phụ thuộc vào lớp và khung hình. Kết quả của hai bản EXP02 trên tập kiểm tra hiện tại chưa đủ để kết luận tác động của lật ngang đối với mọi cặp biển.
- **Lớp W-235 ("Đường đôi") bị gán nhãn nhầm** trong dataset gốc: cả 5 mẫu thực chất là biển "Trẻ em" (W-225). Ứng dụng hiển thị W-235 là "Trẻ em".
- Một số mã lớp của dataset khác mã QCVN 41:2024: P-245a = W.245a, R-407a = I.407a, R-409 = I.409, R-425 = I.425, R-434 = I.434a.
- **Rò rỉ theo video nguồn.** Chia theo cụm giảm số frame gốc xuất hiện ở nhiều tập từ 1.517 còn 3, nhưng 169/216 video nguồn vẫn xuất hiện ở nhiều tập. Hiệu năng trên video mới cần được đo riêng.
- Tên tiếng Việt dựa trên QCVN 41:2024/BGTVT, một số tên được rút gọn (xem `_source` trong `class_names_vi.json`).
