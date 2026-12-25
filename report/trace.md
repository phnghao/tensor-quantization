# Trace

## 1. Mục đích

Tài liệu này mô tả mối liên hệ giữa các hạng mục thực nghiệm, mã nguồn triển khai và tệp kết quả đầu ra của đồ án:

**Tensor Quantization - Numerical Analysis of Outlier Sensitivity in INT8 Weight-Only Quantization: Per-Tensor vs. Per-Channel on BERT-Tiny (SST-2).**

Tài liệu Trace được sử dụng để:

- Xác định mã nguồn liên quan đến từng hạng mục thực nghiệm.
- Xác định hàm thực hiện và vị trí lưu các tệp kết quả.
- Đối chiếu kết quả trong báo cáo với dữ liệu thực nghiệm đã tạo.
- Hỗ trợ kiểm tra tính nhất quán và khả năng tái lập của thí nghiệm.
- Phân biệt module tính toán, module điều phối và module ghi kết quả.

Tài liệu bao quát toàn bộ đồ án, bao gồm chuẩn bị mô hình, đánh giá FP32, FP16, lượng tử hóa INT8, phân tích outlier và các thí nghiệm bổ sung.

## 2. Chuẩn bị dữ liệu và mô hình

| Hạng mục | Mã nguồn | Tệp kết quả đầu ra |
|---|---|---|
| Tải và chuẩn bị mô hình BERT-Tiny | `scripts/prepare_artifacts.py` | `data/checkpoints/bert_tiny_sst2_clean/` |
| Chuẩn bị tokenizer | `scripts/prepare_artifacts.py` | `data/checkpoints/bert_tiny_sst2_clean/` |
| Fine-tuning mô hình trên SST-2 | `scripts/prepare_artifacts.py` | `data/checkpoints/bert_tiny_sst2_clean/` |
| Chuẩn bị tập validation | `scripts/prepare_artifacts.py` | `data/sst2_validation.jsonl` |
| Lưu metadata huấn luyện | `scripts/prepare_artifacts.py` | `data/checkpoints/bert_tiny_sst2_clean/training_metadata.json` |
| Lưu manifest và thông tin kiểm tra tệp | `scripts/prepare_artifacts.py` | `data/MANIFEST.json` |

Checkpoint BERT-Tiny sau fine-tuning được sử dụng làm mô hình đầu vào cho các thí nghiệm tiếp theo.

Tập validation được lưu riêng để bảo đảm các phương pháp đánh giá sử dụng cùng một tập dữ liệu.

## 3. Các thí nghiệm nền

Các thí nghiệm nền cung cấp kết quả tham chiếu để đánh giá ảnh hưởng của độ chính xác biểu diễn trọng số.

Module điều phối và ghi các kết quả trong nhóm này là `src/a2q/experiments.py`.

| Hạng mục | Hàm thực nghiệm | Mã nguồn ghi kết quả | Tệp kết quả đầu ra |
|---|---|---|---|
| Thống kê trọng số mô hình sạch | `run_tensor_statistics()` | `src/a2q/experiments.py` | `results/tensor_stats_clean.csv` |
| FP32 baseline | `run_fp32_baseline()` | `src/a2q/experiments.py` | `results/fp32_metrics.json` |
| FP32 stability | `run_fp32_stability()` | `src/a2q/experiments.py` | `results/fp32_stability.json` |
| FP16 weight statistics | `run_fp16_experiment()` | `src/a2q/experiments.py` | `results/fp16_weight_stats.csv` |
| FP16 evaluation | `run_fp16_experiment()` | `src/a2q/experiments.py` | `results/fp16_metrics.json` |
| FP32 logits | `run_fp32_baseline()` | `src/a2q/experiments.py` | `results/fp32_logits.pt` |
| FP32 predictions | `run_fp32_baseline()` | `src/a2q/experiments.py` | `results/fp32_predictions.pt` |
| FP16 logits | `run_fp16_experiment()` | `src/a2q/experiments.py` | `results/fp16_logits.pt` |
| FP16 predictions | `run_fp16_experiment()` | `src/a2q/experiments.py` | `results/fp16_predictions.pt` |

Các kết quả được sử dụng như sau:

- FP32 là baseline để so sánh với các phương pháp giảm độ chính xác.
- FP32 stability kiểm tra tính nhất quán của logits, predictions và thứ tự mẫu giữa các lần suy luận.
- FP16 weight statistics thống kê sai số phát sinh khi chuyển trọng số từ FP32 sang FP16.
- FP16 evaluation đánh giá chất lượng dự đoán sau khi chuyển đổi trọng số.
- Logits và predictions được lưu để phục vụ việc đối chiếu kết quả giữa các phương pháp.

## 4. Lượng tử hóa INT8 Per-Tensor và Per-Channel

| Hạng mục | Module triển khai | Module điều phối thực nghiệm | Kết quả đầu ra |
|---|---|---|---|
| Lượng tử hóa INT8 Per-Tensor | `src/a2q/quant.py` | `src/a2q/experiments.py` | Trọng số lượng tử hóa và kết quả được sử dụng trong các thí nghiệm |
| Lượng tử hóa INT8 Per-Channel | `src/a2q/quant.py` | `src/a2q/experiments.py` | Trọng số lượng tử hóa và kết quả được sử dụng trong các thí nghiệm |
| Phân tích sai số lượng tử hóa | `src/a2q/error_analysis.py` | `src/a2q/experiments.py` | Dữ liệu phân tích sai số được sử dụng trong đánh giá |
| Benchmark các phương pháp lượng tử hóa | `src/a2q/benchmark.py` | `src/a2q/experiments.py` | Các chỉ số hiệu năng và thời gian suy luận |
| Phân tích trọng số ngoại lệ | `src/a2q/outliers.py` | `src/a2q/experiments.py` | Dữ liệu và cấu hình outlier phục vụ thí nghiệm |

Các phương pháp lượng tử hóa được sử dụng để khảo sát ảnh hưởng của cách tính scale đến sai số biểu diễn trọng số.

- Per-Tensor sử dụng một scale chung cho toàn bộ tensor trọng số.
- Per-Channel sử dụng scale riêng cho từng channel theo trục được xác định.
- Phân tích sai số được sử dụng để đánh giá mức độ sai lệch sau lượng tử hóa.
- Benchmark phục vụ việc đánh giá chi phí tính toán và thời gian suy luận.
- Phân tích outlier khảo sát ảnh hưởng của các trọng số có độ lớn bất thường.

Các module trong bảng trên có thể cung cấp phép tính hoặc kết quả trung gian cho những thí nghiệm khác. Không phải module nào cũng tạo một tệp kết quả độc lập trong thư mục `results/`.

## 5. Phân tích INT8 Per-Channel và sai số theo output channel

Module điều phối nhóm thực nghiệm này là `src/a2q/experiments.py`, thông qua hàm `run_channel_error_analysis()`.

| Hạng mục | Module tính toán | Hàm điều phối và ghi kết quả | Tệp kết quả đầu ra |
|---|---|---|---|
| INT8-PC theo `dim=0` | `src/a2q/int8_pc.py` | `run_int8_pc_experiment()` | Kết quả lượng tử hóa được sử dụng trong phân tích |
| Đối chứng INT8-PC theo `dim=1` | `src/a2q/int8_pc.py` | `run_int8_pc_experiment()` | Kết quả lượng tử hóa đối chứng |
| Sai số MSE theo output channel | `src/a2q/channel_errors.py` | `run_channel_error_analysis()` | `results/tables/channel_error_detail.csv` |
| Tổng hợp sai số theo channel | `src/a2q/channel_errors.py` | `run_channel_error_analysis()` | `results/tables/channel_error_summary.csv` |
| Sai số đầu ra của một lớp Linear | `src/a2q/channel_errors.py` | `run_channel_error_analysis()` | `results/tables/single_layer_output_error.csv` |
| Trực quan hóa sai số theo channel | `src/a2q/plots.py` | `run_quantization_plots()` | `results/figures/channel_mse_*.png` |

Trong đó, `run_channel_error_analysis()` gọi các phép tính phân tích sai số, tổng hợp dữ liệu thành các danh sách kết quả và ghi ba bảng CSV thông qua `write_table_csv()`.

Với ma trận trọng số:

\[
W \in \mathbb{R}^{C_{\text{out}} \times C_{\text{in}}},
\]

INT8 Per-Channel chính thức sử dụng `dim=0`, tương ứng với việc tính scale riêng cho từng output channel.

Cụ thể, scale của output channel thứ \(i\) được xác định theo:

\[
s_i = \frac{\max_j |W_{ij}|}{127}.
\]

Phương pháp `dim=1` được sử dụng làm đối chứng để khảo sát ảnh hưởng của việc lựa chọn trục lượng tử hóa khác với trục output channel.

Phân tích được thực hiện trên hai lớp mục tiêu:

- `encoder.layer.0.intermediate.dense.weight`
- `encoder.layer.1.output.dense.weight`

Các bảng kết quả cung cấp sai số chi tiết và thống kê tổng hợp để so sánh Per-Tensor với Per-Channel.

## 6. Counter-experiments: CX2 và CX3

| Hạng mục | Module tính toán | Hàm điều phối thực nghiệm | Tệp kết quả đầu ra |
|---|---|---|---|
| CX2 - Thay đổi số hàng chứa outlier | `src/a2q/counterexperiments.py` | `run_counterexperiments()` | `results/tables/cx2_spread_rows.csv` |
| CX3 - Outlier tập trung cùng một cột | `src/a2q/counterexperiments.py` | `run_counterexperiments()` | `results/tables/cx3_same_column.csv` |
| Biểu đồ CX2 | `src/a2q/plots.py` | `run_quantization_plots()` | `results/figures/cx2_*.png` |
| Biểu đồ CX3 | `src/a2q/plots.py` | `run_quantization_plots()` | `results/figures/cx3_*.png` |

### 6.1. CX2 - Spread rows

CX2 thay đổi số lượng hàng chứa outlier để khảo sát ảnh hưởng của mức độ phân tán outlier đến sai số lượng tử hóa.

Các giá trị số hàng được khai báo trong `config.yaml`:

\[
[1,2,4,8,16,32,64,128].
\]

Thí nghiệm so sánh sai số của Per-Tensor và Per-Channel khi số lượng output channel chịu ảnh hưởng bởi outlier thay đổi.

### 6.2. CX3 - Same column

CX3 đặt các outlier tập trung trong cùng một cột của ma trận trọng số.

Thí nghiệm so sánh:

- INT8 Per-Tensor.
- INT8 Per-Channel theo `dim=0`.
- INT8 Per-Channel theo `dim=1` làm phương pháp đối chứng.

Mục tiêu là khảo sát ảnh hưởng của vị trí và hướng phân bố outlier đến sai số lượng tử hóa.

Các kết quả định lượng được lưu trong bảng CSV; các biểu đồ tương ứng được lưu trong `results/figures/`.

## 7. Phân tích độ bất định bằng Bootstrap

| Hạng mục | Module tính toán | Hàm điều phối thực nghiệm | Tệp kết quả đầu ra |
|---|---|---|---|
| Paired Bootstrap Confidence Interval | `src/a2q/uncertainty.py` | `run_uncertainty_analysis()` | `results/tables/bootstrap_pc_vs_pt.csv` |

Paired Bootstrap được sử dụng để đánh giá độ bất định của chênh lệch sai số giữa Per-Tensor và Per-Channel.

Các tham số thực nghiệm được lấy từ `config.yaml`:

| Tham số | Giá trị |
|---|---:|
| Bootstrap samples | 2000 |
| Confidence level | 0.95 |
| Random seed | 42 |

Chênh lệch sai số được xác định theo:

\[
\Delta = \operatorname{MSE}_{PT}
- \operatorname{MSE}_{PC}.
\]

Trong đó:

- \(\Delta > 0\): Per-Channel có MSE thấp hơn Per-Tensor.
- \(\Delta < 0\): Per-Tensor có MSE thấp hơn Per-Channel.
- Khoảng tin cậy không chứa 0: dữ liệu Bootstrap cho thấy chênh lệch có dấu khác 0 ở mức tin cậy tương ứng.

Bootstrap được thực hiện theo cặp trên các output channel tương ứng giữa hai phương pháp.

## 8. Biểu đồ thực nghiệm

| Hạng mục | Module trực quan hóa | Hàm điều phối | Tệp kết quả đầu ra |
|---|---|---|---|
| MSE theo output channel - lớp thứ nhất | `src/a2q/plots.py` | `run_quantization_plots()` | `results/figures/channel_mse_bert_encoder_layer_0_intermediate_dense.png` |
| MSE theo output channel - lớp thứ hai | `src/a2q/plots.py` | `run_quantization_plots()` | `results/figures/channel_mse_bert_encoder_layer_1_output_dense.png` |
| Các biểu đồ CX2 | `src/a2q/plots.py` | `run_quantization_plots()` | `results/figures/cx2_*.png` |
| Các biểu đồ CX3 | `src/a2q/plots.py` | `run_quantization_plots()` | `results/figures/cx3_*.png` |

Các biểu đồ được tạo từ kết quả thực nghiệm và phục vụ việc trực quan hóa:

- Sai số MSE giữa Per-Tensor và Per-Channel.
- Ảnh hưởng của số lượng hàng chứa outlier.
- Ảnh hưởng của outlier tập trung cùng một cột.
- Sự khác biệt giữa trục lượng tử hóa chính thức và trục đối chứng.

## 9. Cấu hình và tính tái lập

Các thí nghiệm sử dụng cấu hình chung trong `config.yaml`.

| Thành phần | Tham số cấu hình |
|---|---|
| Random seed | `settings.seed` |
| Số luồng CPU | `settings.cpu_threads` |
| Chế độ offline | `settings.offline_mode` |
| Các lớp mục tiêu | `outliers.target_layers` |
| Các giá trị kappa | `outliers.kappa_values` |
| Các dạng phân bố outlier | `outliers.patterns` |
| Số lượng outlier | `outliers.num_outliers` |
| Số hàng trong CX2 | `outliers.spread_row_counts` |
| Số bit lượng tử hóa | `quantization.num_bits` |
| Các phương pháp lượng tử hóa | `quantization.methods` |
| Số lần benchmark | `evaluation.benchmark_runs` |
| Số lần warmup | `evaluation.warmup_runs` |
| Số mẫu Bootstrap | `evaluation.bootstrap_samples` |
| Mức tin cậy | `evaluation.confidence_level` |

Các nguyên tắc tái lập:

1. Sử dụng cùng checkpoint và tập validation đã chuẩn bị.
2. Sử dụng random seed được khai báo trong cấu hình.
3. Các lớp mục tiêu được lấy từ `outliers.target_layers`.
4. Các tham số thực nghiệm được quản lý tập trung trong `config.yaml`.
5. Kết quả phân tích và biểu đồ được lưu thành tệp để phục vụ kiểm tra.
6. Khi thay đổi cấu hình, cần ghi nhận tham số đã thay đổi để phân biệt các lần chạy.

## 10. Luồng thực nghiệm tổng thể

Luồng thực nghiệm của đồ án được tổ chức theo các giai đoạn:

1. Chuẩn bị mô hình BERT-Tiny và dữ liệu SST-2.
2. Fine-tuning mô hình và lưu checkpoint.
3. Thống kê trọng số của mô hình sạch.
4. Thực hiện FP32 baseline và kiểm tra tính ổn định.
5. Thực hiện thí nghiệm FP16.
6. Thực hiện các phương pháp lượng tử hóa INT8.
7. Phân tích ảnh hưởng của outlier đến sai số lượng tử hóa.
8. Phân tích sai số theo output channel.
9. Thực hiện counter-experiments CX2 và CX3.
10. Đánh giá độ bất định bằng Paired Bootstrap.
11. Tổng hợp kết quả và tạo biểu đồ.

Module điều phối các thí nghiệm được đặt tại:

`src/a2q/experiments.py`

Các hàm điều phối chính:

| Hàm | Nhiệm vụ |
|---|---|
| `run_tensor_statistics()` | Thống kê trọng số mô hình sạch |
| `run_fp32_baseline()` | Thực hiện FP32 baseline |
| `run_fp32_stability()` | Kiểm tra tính ổn định FP32 |
| `run_fp16_experiment()` | Thực hiện thí nghiệm FP16 |
| `run_int8_pc_experiment()` | Thực hiện thí nghiệm INT8-PC |
| `run_channel_error_analysis()` | Phân tích sai số theo channel |
| `run_counterexperiments()` | Thực hiện CX2 và CX3 |
| `run_uncertainty_analysis()` | Phân tích độ bất định bằng Bootstrap |
| `run_quantization_plots()` | Tạo các biểu đồ thực nghiệm |
| `run_all()` | Điều phối toàn bộ quy trình thực nghiệm |

Các module chuyên biệt đảm nhiệm những phép tính và phân tích tương ứng trong từng giai đoạn. `experiments.py` chịu trách nhiệm kết nối các module và điều phối quá trình tạo kết quả.

## 11. Cấu trúc tệp kết quả đầu ra

Các tệp kết quả thực nghiệm đã được tạo và kiểm tra trong thư mục `results/`:

```text
results/
├── fp32_logits.pt
├── fp32_metrics.json
├── fp32_predictions.pt
├── fp32_stability.json
│
├── fp16_logits.pt
├── fp16_metrics.json
├── fp16_predictions.pt
├── fp16_weight_stats.csv
│
├── tensor_stats_clean.csv
│
├── figures/
│   ├── channel_mse_bert_encoder_layer_0_intermediate_dense.png
│   ├── channel_mse_bert_encoder_layer_1_output_dense.png
│   ├── cx2_bert_encoder_layer_0_intermediate_dense_k*.png
│   ├── cx2_bert_encoder_layer_1_output_dense_k*.png
│   ├── cx3_bert_encoder_layer_0_intermediate_dense_k*.png
│   └── cx3_bert_encoder_layer_1_output_dense_k*.png
│
└── tables/
    ├── bootstrap_pc_vs_pt.csv
    ├── channel_error_detail.csv
    ├── channel_error_summary.csv
    ├── cx2_spread_rows.csv
    ├── cx3_same_column.csv
    └── single_layer_output_error.csv
```

Danh sách trên phản ánh các tệp đã được kiểm tra trong thư mục `results/`. Các tensor hoặc kết quả trung gian chỉ tồn tại trong bộ nhớ không được liệt kê như tệp kết quả độc lập.

## 12. Phạm vi và nguyên tắc truy vết

Trace bao quát toàn bộ đồ án, không giới hạn ở một thành viên hoặc một module riêng lẻ.

Khi đối chiếu mã nguồn và kết quả, cần phân biệt:

- **Module triển khai:** chứa phép tính hoặc thuật toán chuyên biệt.
- **Module điều phối:** gọi các phép tính và tổ chức thực nghiệm.
- **Module ghi kết quả:** thực hiện thao tác lưu tệp như `write_table_csv()`, `torch.save()` hoặc `savefig()`.
- **Tệp kết quả đầu ra:** tệp thực tế được tạo và lưu trong thư mục dữ liệu hoặc kết quả.

Một tệp kết quả có thể được tạo từ nhiều module phối hợp. Ngược lại, một module có thể tham gia nhiều thí nghiệm mà không trực tiếp tạo ra tệp kết quả độc lập.

Vì vậy, việc truy vết cần dựa trên luồng gọi hàm và thao tác ghi tệp thực tế, thay vì chỉ dựa vào tên module hoặc tên hạng mục nghiên cứu.

## 13. Tài liệu báo cáo

| Tài liệu | Đường dẫn | Vai trò |
|---|---|---|
| Hand calculations | `report/hand_calcs.md` | Bản nháp các phép tính thủ công liên quan đến INT8-PC |
| Traceability | `report/trace.md` | Truy vết yêu cầu, phương pháp, mã nguồn, thí nghiệm và tệp kết quả |
| Báo cáo đồ án (bản nguồn) | `report/bao_cao.md` | Báo cáo chính thức, gồm 8 mục bắt buộc, tối đa 12 trang |
| Báo cáo đồ án (PDF) | `report/bao_cao.pdf` | Bản PDF được xuất từ báo cáo nguồn |