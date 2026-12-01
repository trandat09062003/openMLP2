# Xử Lý Video Song Song Theo Từng Khung Hình Với OpenMP Và OpenCV

Đồ án môn học **Lập trình song song** – Trường Công nghệ Thông tin & Truyền thông, Đại học Bách Khoa Hà Nội (HUST).

Dự án triển khai mô hình xử lý video song song trên đa nhân CPU bằng **C++17 kết hợp OpenMP và thư viện OpenCV 4**, hỗ trợ bóc tách thời gian thực thi từng giai đoạn (`T_read`, `T_process`, `T_write`) để đánh giá chính xác hiệu năng tăng tốc (Speedup) và hiệu suất song song (Efficiency).

---

## 1. Bản chất bài toán & Kiến trúc xử lý

### 1.1. Tính chất song song của luồng Video
Trong một pipeline xử lý video gồm 3 công đoạn:
1. **Đọc & Giải mã (`cv::VideoCapture::read`):** Do cấu trúc nén liên khung hình (I/P/B-frame) của chuẩn H.264/MP4, việc giải mã frame từ luồng video đầu vào có tính phụ thuộc tuần tự.
2. **Xử lý ảnh trên từng khung hình (`process_single_frame`):** Các bộ lọc không gian (Sobel, Gaussian Blur, Bilateral Filter, Histogram Equalization) tác động độc lập lên từng frame $i$. Đây là bài toán song song tự nhiên (**Embarrassingly Parallel**).
3. **Mã hóa & Ghi đĩa (`cv::VideoWriter::write`):** Phải ghi các frame ra file theo đúng thứ tự thời gian $0, 1, \dots, N-1$.

### 1.2. Kiến trúc Batch / Chunk Processing
Để cân bằng giữa mức độ song song hóa và dung lượng bộ nhớ RAM khi xử lý video dài, chương trình áp dụng cơ chế xử lý theo lô (mặc định `batch_size = 64` frames):
1. Đọc tuần tự $B$ frames vào `std::vector<cv::Mat> batch_inputs`.
2. Phân phối $B$ frames cho các luồng CPU bằng chỉ thị OpenMP:
   ```cpp
   cv::setNumThreads(1); // Tắt đa luồng nội bộ của OpenCV để đo thuần OpenMP
   #pragma omp parallel for schedule(dynamic)
   for (int i = 0; i < current_batch_size; ++i) {
       batch_outputs[i] = process_single_frame(batch_inputs[i], filter_type);
   }
   ```
   Sử dụng `schedule(dynamic)` giúp cân bằng tải tốt hơn khi thời gian xử lý giữa các frame có sự chênh lệch nhẹ.
3. Ghi tuần tự `batch_outputs` ra `VideoWriter` theo đúng chỉ số $i$.

---

## 2. Cấu trúc thư mục

```text
├── video_openmp.cpp          # Mã nguồn C++ chính (OpenMP + OpenCV, tích hợp profile T_read/T_process/T_write)
├── Xu_Ly_Video_OpenMP.ipynb  # Jupyter Notebook chạy thực nghiệm và trực quan hóa
├── generate_sample_video.py  # Script tạo video mẫu HD 720p (180 frames, 30 FPS)
├── run_benchmark.py          # Script Python tự động đo benchmark và vẽ biểu đồ
├── setup_and_run.sh          # Script cài đặt môi trường và chạy trên Linux
├── Makefile                  # Cấu hình biên dịch g++ (-O3 -fopenmp -std=c++17)
└── README.md                 # Tài liệu kỹ thuật và phân tích thực nghiệm
```

---

## 3. Các bộ lọc ảnh hỗ trợ

| Mã | Tên bộ lọc | Cơ chế xử lý OpenCV | Đặc điểm tải CPU |
| :---: | :--- | :--- | :--- |
| `1` | `FILTER_SOBEL_EDGES` | Chuyển ảnh xám $\to$ Gaussian 3x3 $\to$ Đạo hàm Sobel X, Y $\to$ Tổng hợp biên | Nhẹ |
| `2` | `FILTER_GAUSSIAN_BLUR` | Làm mờ Gaussian kernel `15x15` lặp 3 lần liên tiếp trên mỗi frame | Trung bình |
| `3` | `FILTER_CARTOON` | `medianBlur(7)` + `adaptiveThreshold` kết hợp `bilateralFilter(9, 75, 75)` | **Nặng** |
| `4` | `FILTER_GRAYSCALE` | Chuyển ảnh xám + cân bằng lược đồ xám (`equalizeHist`) | Nhẹ |

---

## 4. Hướng dẫn biên dịch và thực thi

### 4.1. Cài đặt thư viện (Ubuntu / Debian)
```bash
sudo apt-get update
sudo apt-get install -y build-essential libomp-dev libopencv-dev pkg-config
```

### 4.2. Biên dịch
```bash
make clean && make
```

### 4.3. Chạy thử nghiệm
```bash
# Cú pháp: ./video_omp [video_đầu_vào] [video_đầu_ra] [mã_bộ_lọc]
./video_omp crack_win.mp4 output_sobel.mp4 1
./video_omp crack_win.mp4 output_blur.mp4 2
./video_omp crack_win.mp4 output_cartoon.mp4 3
```
*(Nếu truyền chuỗi rỗng `""` vào `[video_đầu_ra]`, chương trình sẽ bỏ qua bước ghi đĩa để đo thuần tốc độ đọc và xử lý).*

---

## 5. Kết quả thực nghiệm & Phân tích chi tiết

### 5.1. Cấu hình thực nghiệm
* **Hệ thống:** Server Linux, CPU **24 luồng** (`omp_get_max_threads() = 24`).
* **Dữ liệu kiểm thử thực tế:** Video `crack_win.mp4` (kích thước `360x640`, `30 FPS`, tổng cộng **2,490 frames**).
* **Quy trình đo:** Chạy lần lượt với $1, 2, 4, 8$ luồng OpenMP. Chỉ lần chạy cuối cùng (8 luồng) thực hiện ghi file kết quả ra ổ đĩa (`write_to_disk = true`).

### 5.2. Số liệu đo đạc theo từng bộ lọc

#### A. Bộ lọc 1: Sobel Edges (Tải nhẹ)
| Số luồng | Thời gian (s) | Tốc độ (FPS) | Speedup | Hiệu suất (Efficiency) | Ghi chú |
| :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | `1.3455 s` | `1850.62 FPS` | `1.00x` | `100.0%` | Đọc trực tiếp từ đĩa lần đầu |
| 2 | `0.9273 s` | `2685.20 FPS` | **`1.45x`** | `72.55%` | |
| 4 | `0.7059 s` | `3527.48 FPS` | **`1.91x`** | `47.65%` | Đạt đỉnh tốc độ xử lý |
| 8 | `3.3323 s` | `747.24 FPS` | `0.40x` | `5.05%` | Bao gồm thời gian ghi đĩa `output_sobel.mp4` |

#### B. Bộ lọc 2: Gaussian Blur 15x15 x3 (Tải trung bình)
| Số luồng | Thời gian (s) | Tốc độ (FPS) | Speedup | Hiệu suất (Efficiency) |
| :---: | :---: | :---: | :---: | :---: |
| 1 | `2.4128 s` | `1032.02 FPS` | `1.00x` | `100.0%` |
| 2 | `2.2127 s` | `1125.33 FPS` | `1.09x` | `54.52%` |
| 4 | `1.9918 s` | `1250.15 FPS` | `1.21x` | `30.28%` |
| 8 | `3.4573 s` | `720.22 FPS` | `0.70x` | `8.72%` |

#### C. Bộ lọc 3: Cartoon Effect (Tải nặng CPU)
| Số luồng | Thời gian (s) | Tốc độ (FPS) | Speedup | Hiệu suất (Efficiency) |
| :---: | :---: | :---: | :---: | :---: |
| 1 | `22.6098 s` | `110.13 FPS` | `1.00x` | `100.0%` |
| 2 | `12.2997 s` | `202.44 FPS` | **`1.84x`** | `91.91%` |
| 4 | `7.0125 s` | `355.08 FPS` | **`3.22x`** | `80.61%` |
| 8 | `7.9879 s` | `311.72 FPS` | `2.83x` | `35.38%` |

### 5.3. Phân tích các hiện tượng thực nghiệm

1. **Tác động của Định luật Amdahl (Amdahl's Law):**
   * Với bộ lọc nhẹ như **Sobel**, thời gian giải mã tuần tự từng frame (`T_read`) chiếm tỷ trọng lớn trong tổng thời gian. Do đó, dù tăng từ 1 lên 4 luồng, Speedup bị chặn ở mức `1.91x`.
   * Ngược lại, với bộ lọc nặng CPU như **Cartoon** (`bilateralFilter` có độ phức tạp tính toán cao trên từng pixel), tỷ trọng phần song song `T_process` áp đảo hoàn toàn `T_read`. Nhờ vậy, khi tăng lên 2 và 4 luồng, hệ thống đạt Speedup gần tuyến tính (**`1.84x`** với hiệu suất `91.91%` ở 2 luồng; **`3.22x`** với hiệu suất `80.61%` ở 4 luồng).

2. **Tại sao mốc 8 luồng có thời gian dài hơn mốc 4 luồng?**
   * Trong hàm `main()`, để tiết kiệm I/O cho các lần đo trước, chỉ có lần chạy cuối cùng (`8` luồng) mới bật cờ ghi video kết quả ra ổ đĩa (`write_to_disk = true`).
   * Việc mã hóa H.264/MP4 và ghi 2,490 frames xuống ổ đĩa (`T_write`) chạy tuần tự và tốn thêm khoảng `2.5s - 3.0s`. Điều này làm tổng thời gian của mốc 8 luồng tăng lên (ví dụ từ `0.70s` lên `3.33s` ở Sobel).
   * Để đánh giá công bằng hiệu năng thuần của OpenMP mà không bị lẫn chi phí I/O đĩa, phiên bản mới của `video_openmp.cpp` đã bổ sung bộ đếm `omp_get_wtime()` bóc tách riêng **`T_read`**, **`T_process (OpenMP)`** và **`T_write`**.

3. **Ảnh hưởng của OS Page Cache:**
   * Khi chạy lần đầu (1 luồng), hệ điều hành đọc file `.mp4` từ ổ đĩa vào RAM Page Cache. Từ lần chạy thứ 2 trở đi (2, 4, 8 luồng), dữ liệu được đọc trực tiếp từ RAM Cache nên `T_read` giảm đáng kể.
