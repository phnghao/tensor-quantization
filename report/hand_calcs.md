# Ghi chú tính tay --- INT8

Với ma trận trọng số của một lớp `nn.Linear` trong PyTorch, quy ước kích
thước là:

$$
W \in \mathbb{R}^{C_{\text{out}} \times C_{\text{in}}}
$$

Trong đó:

-   $C_{\text{out}}$: số lượng output features.
-   $C_{\text{in}}$: số lượng input features.

Dự án sử dụng lượng tử hóa đối xứng INT8 với:

$$
q_{\max}=127
$$

Miền giá trị nguyên được sử dụng là:

$$
q \in [-127,127]
$$

Các phép tính scale và lượng tử hóa được thực hiện trên trọng số ở dạng
số thực. Trường hợp scale bằng 0 được xử lý riêng để tránh phép chia cho
0.

## 1. INT8 Per-Tensor (INT8-PT)

INT8-PT sử dụng một scale chung cho toàn bộ ma trận trọng số. Scale được
xác định từ giá trị tuyệt đối lớn nhất của tensor:

$$
s = \frac{\max_{i,j}|W_{ij}|}{127}
$$

Với $s>0$, từng phần tử được lượng tử hóa theo công thức:

$$
q_{ij} =
\mathrm{clip}_{[-127,127]}
\left(
\mathrm{round}\left(\frac{W_{ij}}{s}\right)
\right)
$$

Giá trị trọng số sau tái tạo:

$$
\widehat{W}_{ij} = s q_{ij}
$$

Nếu toàn bộ ma trận trọng số bằng 0, scale được quy ước bằng 0 và ma
trận sau tái tạo vẫn bằng 0.

Do chỉ sử dụng một scale chung, giá trị lớn nhất trong toàn bộ ma trận
có thể chi phối độ phân giải lượng tử hóa của những phần tử có độ lớn
nhỏ hơn.

## 2. INT8 Per-Channel theo Output Channel (`dim=0`)

Đối với INT8-PC, mỗi output channel sử dụng một scale riêng.

Vì trọng số của `nn.Linear` có kích thước:

$$
W \in \mathbb{R}^{C_{\text{out}} \times C_{\text{in}}}
$$

mỗi hàng của ma trận tương ứng với một output channel. Do đó, lượng tử
hóa theo output channel sử dụng `dim=0` để xác định scale riêng cho từng
hàng.

Scale của output channel thứ $i$:

$$
s_i = \frac{\max_j |W_{ij}|}{127}
$$

Với $s_i>0$, các phần tử trong hàng thứ $i$ được lượng tử hóa:

$$
q_{ij} =
\mathrm{clip}_{[-127,127]}
\left(
\mathrm{round}\left(\frac{W_{ij}}{s_i}\right)
\right)
$$

Giá trị sau tái tạo:

$$
\widehat{W}_{ij} = s_i q_{ij}
$$

Mỗi hàng có một scale riêng, vì vậy số lượng scale bằng số output
features:

$$
\text{Number of scales} = C_{\text{out}}
$$

Nếu một hàng chứa toàn số 0, scale của hàng đó được quy ước bằng 0 và
hàng sau tái tạo vẫn bằng 0.

Cách lượng tử hóa này giúp hạn chế ảnh hưởng của những giá trị có độ lớn
lớn ở một output channel lên độ phân giải lượng tử hóa của các output
channel khác.

## 3. Đối chứng lượng tử hóa sai trục (`dim=1`)

Ngoài phương pháp INT8-PC chính theo `dim=0`, dự án sử dụng `dim=1` làm
phương án đối chứng để đánh giá ảnh hưởng của việc lựa chọn trục lượng
tử hóa.

Với `dim=1`, mỗi cột của ma trận trọng số sử dụng một scale riêng:

$$
s_j = \frac{\max_i |W_{ij}|}{127}
$$

Mỗi cột tương ứng với một input feature.

Các phần tử trong cột thứ $j$ được lượng tử hóa:

$$
q_{ij} =
\mathrm{clip}_{[-127,127]}
\left(
\mathrm{round}\left(\frac{W_{ij}}{s_j}\right)
\right)
$$

Giá trị sau tái tạo:

$$
\widehat{W}_{ij} = s_j q_{ij}
$$

Nếu một cột chứa toàn số 0, scale của cột đó được quy ước bằng 0 và cột
sau tái tạo vẫn bằng 0.

**Lưu ý:** `dim=1` chỉ là phương án đối chứng thực nghiệm, không phải
định nghĩa INT8-PC chính của dự án. Phương pháp INT8-PC được đánh giá
chính thức vẫn phải sử dụng `dim=0`, tương ứng với output channel.

## 4. Ví dụ minh họa

Xét ma trận trọng số:

$$
W =
\begin{bmatrix}
1 & -2 \\
100 & 50
\end{bmatrix}
$$

Ma trận có:

$$
C_{\text{out}}=2,\qquad C_{\text{in}}=2
$$

### 4.1. Đối với INT8-PT

Giá trị tuyệt đối lớn nhất của toàn bộ ma trận là:

$$
\max_{i,j}|W_{ij}|=100
$$

Scale chung:

$$
s = \frac{100}{127}
\approx 0.787402
$$

Toàn bộ phần tử trong ma trận sử dụng scale này.

Do scale được xác định bởi giá trị lớn nhất là 100, các giá trị nhỏ hơn
như 1 và -2 chỉ sử dụng một phần nhỏ miền biểu diễn INT8.

### 4.2. Đối với INT8-PC (`dim=0`)

Mỗi hàng sử dụng một scale riêng.

Hàng thứ nhất:

$$
s_0 = \frac{\max(1,2)}{127}
= \frac{2}{127}
\approx 0.015748
$$

Hàng thứ hai:

$$
s_1 = \frac{\max(100,50)}{127}
= \frac{100}{127}
\approx 0.787402
$$

Như vậy:

$$
\mathbf{s} = (s_0, s_1)^T
= \left(\frac{2}{127}, \frac{100}{127}\right)^T
$$

Hàng thứ nhất không còn bị chi phối bởi giá trị lớn nhất ở hàng thứ hai.
Các giá trị nhỏ trong hàng thứ nhất có thể tận dụng tốt hơn miền biểu
diễn INT8.

### 4.3. Nhận xét

Ví dụ cho thấy sự khác biệt về cách xác định scale:

-   INT8-PT: một scale chung cho toàn bộ ma trận.
-   INT8-PC (`dim=0`): mỗi output channel có một scale riêng.
-   Đối chứng `dim=1`: mỗi input channel có một scale riêng.

Việc sử dụng scale riêng theo output channel có thể giảm sai số lượng tử
hóa khi các hàng có phân bố giá trị hoặc độ lớn khác nhau.

## 5. Phân biệt công thức và kết quả thực nghiệm

Các phương trình và ví dụ trong tài liệu này trình bày cơ sở toán học
của INT8-PT, INT8-PC và phương án đối chứng `dim=1`. Đây là phần giải
thích thuật toán, không phải kết quả đo thực nghiệm trên mô hình
BERT-Tiny.

Kết quả thực nghiệm được lưu trong thư mục `results/`, bao gồm:

-   `results/tables/`: các bảng số liệu về sai số lượng tử hóa, phân
    tích theo channel, counter-experiments và Bootstrap Confidence
    Interval.
-   `results/figures/`: các biểu đồ phân tích kết quả thực nghiệm.
-   Các file kết quả FP32 và FP16 được lưu trực tiếp trong thư mục
    `results/`.

Các kết quả này được sử dụng để đánh giá sự khác biệt giữa INT8-PT và
INT8-PC trên những layer được lựa chọn của mô hình BERT-Tiny với tập dữ
liệu SST-2.