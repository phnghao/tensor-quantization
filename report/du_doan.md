# Dự Đoán Khoa Học Trước Thí Nghiệm (Pre-Experiment Predictions)

- **Dự án:** A2 — Phân tích số học độ nhạy với outlier trong lượng tử hóa trọng số INT8 (Weight-Only Quantization): Per-Tensor vs. Per-Channel trên BERT-Tiny (SST-2)
- **Thời điểm ghi nhận (trước khi chạy thí nghiệm):** `2026-12-22T20:36:00+07:00`
- **Cấu hình tham chiếu:** `config.yaml` (`seed=42`, `num_bits=8`, `clip_percentile=99.9` [tức phân vị $99.9\%$ / $Q_{0.999}$], `kappa_values=[1, 2, 5, 10, 25, 100]`, `patterns=[single, row_concentrated, spread_rows, same_column]`, `num_outliers=10`, `spread_row_counts=[1, 2, 4, 8, 16, 32, 64, 128]`, các lớp mục tiêu: `encoder.layer.0.intermediate.dense.weight` và `encoder.layer.1.output.dense.weight`).

---

## 1. Các Giả Thuyết Nghiên Cứu (H1–H6)

### H1 — Hiệu ứng lan truyền sai số và vùng chết (dead zone) của INT8-PT do outlier tập trung
- **Phát biểu:** Outlier tập trung ở một số ít channel (`single` hoặc `row_concentrated`) làm **INT8-PT** (Per-Tensor) phóng đại hệ số tỷ lệ chung $s = \max |W| / 127$, từ đó làm tăng mạnh sai số làm tròn và **tỷ lệ phần tử bị ép về 0 (`dead_zone_fraction`)** trên toàn bộ các channel bình thường không bị nhiễm outlier.
- **Cách kiểm chứng:** Đo tách biệt `mse_non_outlier`, `mse_clean_channels`, `max_ae`, `mae`, `relative_frobenius` và `dead_zone_fraction`, đồng thời đối chiếu với đường cơ sở không tiêm outlier ($\kappa = 1$ / clean).
- **Dự đoán định lượng:** Nếu một outlier làm $\max |W|$ tăng $\kappa$ lần so với biên độ bình thường, bước lượng tử $s$ tăng khoảng $\kappa$ lần, kéo theo sai số làm tròn (phương sai $\approx s^2 / 12$) trên các phần tử sạch tăng theo bậc bình phương $O(\kappa^2)$ (tức tăng $\approx 100\times$ khi $\kappa=10$ và $\approx 10{,}000\times$ khi $\kappa=100$, cho đến khi trọng số sạch bị làm tròn về $0$ và `dead_zone_fraction` tiến dần về gần $1.0$).

### H2 — Khả năng cô lập sai số theo channel của INT8-PC (`dim=0`)
- **Phát biểu:** **INT8-PC** (`dim=0`, mỗi hàng $i \in \{0, \dots, C_{\text{out}}-1\}$ có một scale riêng $s_i = \max_j |W_{i,j}| / 127$) hạn chế hoàn toàn sự lan truyền sai số sang các channel sạch khác.
- **Cách kiểm chứng:** Tính vector MSE theo từng channel ($\text{MSE}_i$ cho từng hàng $i$), tách nhóm hàng sạch và hàng nhiễm outlier.
- **Dự đoán định lượng:** Trên các hàng sạch, $\text{MSE}_i$ của INT8-PC giữ nguyên ở mức cơ sở sạch ($\sim 10^{-7}$–$10^{-6}$ tùy biên độ tầng) bất kể $\kappa$ tăng từ $1$ lên $100$. Ngược lại, chỉ những hàng chứa outlier mới chịu bước lượng tử lớn $s_i$. Do đó tỷ số $\text{MSE}_{\text{clean}}(\text{PT}) / \text{MSE}_{\text{clean}}(\text{PC})$ tăng xấp xỉ theo $\kappa^2$.

### H3 — Suy giảm lợi thế của INT8-PC khi outlier lan rộng nhiều channel (CX2)
- **Phát biểu:** Khi số channel (hàng) chứa outlier tăng lên (thí nghiệm nghịch **CX2**, quét `spread_row_counts` $\in \{1, 2, 4, 8, 16, 32, 64, 128\}$), lợi thế của INT8-PC so với INT8-PT giảm dần tỷ lệ nghịch với số hàng bị nhiễm.
- **Cách kiểm chứng:** Đo `mse_total`, `mse_non_outlier`, và accuracy SST-2 của INT8-PT và INT8-PC theo số hàng bị nhiễm $k$ (với cùng biên độ outlier $\kappa$ cố định).
- **Dự đoán chi tiết cho CX2:**
  - Nếu lớp có $C_{\text{out}}$ hàng và $k$ hàng bị nhiễm (mỗi hàng bị nhiễm đều có $\max |W_{i,\cdot}| \approx \kappa \cdot w_{\max}$), thì tỷ lệ trọng số bình thường còn được bảo vệ bởi scale nhỏ của INT8-PC là $1 - k / C_{\text{out}}$.
  - Suy ra $\text{MSE}_{\text{non-outlier}}(\text{PC}) \approx \frac{k}{C_{\text{out}}} \cdot \text{MSE}_{\text{non-outlier}}(\text{PT}) + \left(1 - \frac{k}{C_{\text{out}}}\right) \cdot \text{MSE}_{\text{clean}}$.
  - **Ngưỡng mất lợi thế:**
    - Với `encoder.layer.1.output.dense.weight` ($C_{\text{out}} = 128$): lợi thế giảm một nửa tại $k = 64$ ($50\%$ hàng bị nhiễm), gần như triệt tiêu từ $k \ge 96$ và **bằng nhau hoàn toàn** khi $k = 128$ ($100\%$ hàng bị nhiễm, mọi $s_i \approx s_{\text{PT}}$).
    - Với `encoder.layer.0.intermediate.dense.weight` ($C_{\text{out}} = 512$): tại $k = 128$, tỷ lệ hàng bị nhiễm là $128/512 = 25\%$, nên INT8-PC vẫn giữ được khoảng $75\%$ phần sạch (MSE tổng thể thấp hơn PT khoảng $\approx 4\times$), nhưng đường cong MSE của PC tiến gần tuyến tính về phía PT theo $k$.

### H4 — Tương đương giữa INT8-PT và INT8-PC khi các channel có cùng dải động (CX4)
- **Phát biểu:** Trong thí nghiệm tổng hợp **CX4** khi các channel được sinh với cùng phân phối và dải động đồng nhất (Gaussian/Uniform đồng nhất, không có outlier dị biệt giữa các hàng), INT8-PT và INT8-PC cho kết quả sai số lượng tử hóa và chất lượng đầu ra gần tương đương nhau.
- **Cách kiểm chứng:** So sánh MSE, sai số tương đối, và chênh lệch scale giữa các hàng $\max_i s_i / \min_i s_i$ trên ma trận tổng hợp có dải động đồng nhất.
- **Dự đoán định lượng:** Với phân phối đồng nhất trên mỗi hàng dài $C_{\text{in}}$ đủ lớn ($C_{\text{in}} \ge 128$), $\max_j |W_{i,j}|$ tập trung quanh cùng một giá trị kỳ vọng, nên $s_i \approx s_{\text{PT}}$. Chênh lệch MSE giữa PT và PC dự kiến nhỏ ($< 10\%$–$20\%$), khẳng định ưu thế của PC đến từ **tính dị chất dải động giữa các channel**, không phải tự thân phép chia trục.

### H5 — Chi phí lưu trữ metadata Scale của INT8-PC
- **Phát biểu:** INT8-PC phát sinh thêm chi phí lưu trữ metadata cho vector scale gồm $C_{\text{out}}$ giá trị `float32` ($4 \cdot C_{\text{out}}$ byte lý thuyết) thay vì chỉ $1$ giá trị `float32` ($4$ byte) như INT8-PT.
- **Cách kiểm chứng:** Đo trực tiếp dung lượng file thực tế trên ổ cứng qua `os.path.getsize` (tách riêng file `.pt` chứa trọng số `int8` và file `.json` chứa scale metadata trong `benchmark.py`).
- **Dự đoán định lượng:**
  - Chi phí tăng thêm lý thuyết trên mỗi lớp là $4 \cdot (C_{\text{out}} - 1)$ byte (với $C_{\text{out}} = 512$ là $2{,}044$ byte $\approx 2\text{ KB}$; với $C_{\text{out}} = 128$ là $508$ byte). Khi lưu ở định dạng `.json` dễ đọc, phần overhead text có thể lớn hơn số byte nhị phân thô, nhưng vẫn rất nhỏ so với toàn bộ trọng số.
  - Tỷ lệ phụ trội lý thuyết so với payload `int8` ($C_{\text{out}} \times C_{\text{in}}$ byte) là $\frac{4}{C_{\text{in}}}$: với $C_{\text{in}} = 128$ là $3.125\%$, với $C_{\text{in}} = 512$ là $0.781\%$. So với FP32 ($4 \times C_{\text{out}} \times C_{\text{in}}$ byte), cả INT8-PT và INT8-PC đều giảm kích thước lưu trữ xấp xỉ $\sim 4\times$ (còn $\sim 25\%$–$26\%$ dung lượng FP32).

### H6 — Độ trễ suy luận của Weight-Only Fake Quantization
- **Phát biểu:** Vì mô phỏng **Weight-Only Fake Quantization** giải lượng tử hóa trọng số về `float32` ($\hat{W} = s \cdot q$) rồi vẫn thực hiện phép nhân ma trận `FP32` trên CPU/PyTorch, nên các phương án INT8 (PT/PC/PT-clip/PC-axis1) **không làm suy luận nhanh hơn FP32**.
- **Cách kiểm chứng:** Đo thời gian suy luận (`median_s` và `iqr_s`) bằng `torch.inference_mode()` trên tập validation SST-2 (có warm-up trước khi đo lặp nhiều lần) cho các phương án `fp32`, `fp16`, `int8_pt`, `int8_pc`, `int8_pt_clip`, `int8_pc_axis1`.
- **Dự đoán định lượng:** Thời gian suy luận của các biến thể fake-quant INT8 xấp xỉ bằng `fp32` (chênh lệch trong biên độ nhiễu đo đạc $\pm 5\%$–$10\%$, hoặc chậm hơn nhẹ nếu tính toán fake-quantize diễn ra trong forward pass). `fp16` trên CPU cũng không kỳ vọng tăng tốc đáng kể (thậm chí có thể chậm hơn `fp32` nếu CPU thiếu tập lệnh tăng tốc FP16 gốc và phải ép kiểu nội bộ).

---

## 2. Dự Đoán Bổ Sung Cho Các Phương Án & Thí Nghiệm Chuyên Sâu

### 2.1. Thí nghiệm nghịch CX3 — Outlier cùng cột (`same_column`)
- **Cơ chế:** Các outlier được tiêm vào **cùng một cột** $j^*$ qua nhiều hàng khác nhau.
- **Dự đoán:**
  - **INT8-PC (`dim=0`, theo hàng):** Mất hoàn toàn lợi thế cô lập trên tất cả các hàng bị nhiễm, vì mọi hàng chứa $(i, j^*)$ đều có $\max_j |W_{i,j}|$ bị kéo lên bởi cột $j^*$. Nếu số hàng bị nhiễm bằng $C_{\text{out}}$, PC `dim=0` cho sai số gần như trùng với PT.
  - **INT8-PC-axis1 (`dim=1`, theo cột):** Cô lập được hoàn toàn cột $j^*$ — chỉ duy nhất 1 scale $s_{j^*}$ bị phóng đại, còn toàn bộ $C_{\text{in}} - 1$ cột còn lại giữ nguyên độ chính xác cao.
  - **Hệ quả thực nghiệm:** Trên mẫu `same_column`, `int8_pc_axis1` sẽ có `mse_non_outlier` thấp hơn `int8_pc` (`dim=0`) nhiều bậc độ lớn (tỷ lệ nghịch với $\kappa^2$).

### 2.2. INT8-PT-clip (`clip_percentile=99.9`)
- **Cơ chế:** Cắt ngưỡng giá trị tuyệt đối tại phân vị $99.9\%$ ($c = Q_{0.999}(|W|)$) trước khi tính scale $s = c / 127$, tạo ra phân rã sai số chính xác $e_{\text{total}} = e_{\text{clip}} + e_{\text{round}}$ trên hai tập phần tử rời nhau (trọng số nằm trong $[-c, c]$ chỉ chịu $e_{\text{round}}$, trọng số vượt ngưỡng chịu $e_{\text{clip}}$ với $e_{\text{round}} = 0$ tại biên).
- **Dự đoán định tính & định lượng:**
  - Khi số outlier thưa hơn $0.1\%$ tổng số phần tử của tensor (ví dụ `num_outliers = 10` trên ma trận $512 \times 128 = 65{,}536$ phần tử, chiếm $0.015\% < 0.1\%$, hoặc trên $128 \times 512$ cũng là $0.015\%$), ngưỡng $Q_{0.999}(|W|)$ sẽ **cắt bỏ toàn bộ outlier**, giúp scale $s$ quay về gần mức sạch.
  - Kết quả: `mse_non_outlier` của `int8_pt_clip` giảm mạnh hàng nghìn lần so với `int8_pt` (tiến gần mức sạch), **nhưng** tạo ra `mse_clip` rất lớn tại đúng $10$ vị trí outlier ($\sum (|w_{\text{outlier}}| - c)^2$), khiến `mse_total` của `int8_pt_clip` có thể còn cao hơn `int8_pt` ở $\kappa$ lớn.
  - Nếu ngưỡng $99.9\%$ cắt luôn cả một số phần tử đuôi bình thường (chiếm $\le 0.1\%$), một lượng nhỏ `e_clip` xuất hiện ở phần đuôi, nhưng lợi ích trên $99.9\%$ trọng số còn lại vẫn áp đảo về mặt sai số làm tròn.

### 2.3. Độ phức tạp tính toán lý thuyết (Time & Memory Complexity)
- **Phân tích thuật toán:** Với tensor kích thước $N = C_{\text{out}} \times C_{\text{in}}$ phần tử:
  - Tìm trị tuyệt đối cực đại (`amax` toàn cục cho PT hoặc `amax` theo trục cho PC) duyệt qua đúng $N$ phần tử $\implies \Theta(N)$ phép toán.
  - Chia scale, làm tròn, cắt ngưỡng `[-127, 127]` và nhân ngược giải lượng tử hóa duyệt qua từng phần tử $\implies \Theta(N)$ phép toán.
  - Với `PT-clip`, việc tính phân vị (`quantile`) có thể dùng chọn nhanh (quickselect) $O(N)$ hoặc sắp xếp $O(N \log N)$ tùy cài đặt; nhưng với PT và PC chuẩn, độ phức tạp thời gian là **$O(N)$** và bộ nhớ đỉnh lưu các tensor trung gian (input, scaled, rounded/int8, output) là **$O(N)$**.
- **Dự đoán thực nghiệm (Scaling Law):** Khi đo thời gian thực thi và bộ nhớ cấp phát theo kích thước tensor $N$ tăng dần trên thang log-log, hồi quy tuyến tính $\log T = \alpha \log N + \beta$ và $\log M = \gamma \log N + \delta$ cho độ dốc lý thuyết kỳ vọng **$\alpha \approx 1.0$** và **$\gamma \approx 1.0$** (trong vùng kích thước đủ lớn để chi phí khởi tạo khung PyTorch không lấn át).
