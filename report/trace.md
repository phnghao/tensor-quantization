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

| Hạng mục | Mã nguồn | Tệp đầu ra |
|---|---|---|
| Tải và chuẩn bị mô hình BERT-Tiny | `scripts/prepare_artifacts.py` | `data/checkpoints/bert_tiny_sst2_clean/` |
| Chuẩn bị tokenizer | `scripts/prepare_artifacts.py` | `data/checkpoints/bert_tiny_sst2_clean/` |
| Fine-tuning mô hình trên SST-2 | `scripts/prepare_artifacts.py` | `data/checkpoints/bert_tiny_sst2_clean/` |
| Chuẩn bị tập validation | `scripts/prepare_artifacts.py` | `data/sst2_validation.jsonl` |
| Lưu metadata huấn luyện | `scripts/prepare_artifacts.py` | `data/checkpoints/bert_tiny_sst2_clean/training_metadata.json` |
| Lưu manifest và thông tin kiểm tra tệp | `scripts/prepare_artifacts.py` | `data/MANIFEST.json` |

Checkpoint BERT-Tiny sau fine-tuning được sử dụng làm mô hình đầu vào cho các thí nghiệm tiếp theo.

Tập validation được lưu riêng để bảo đảm các phương pháp đánh giá sử dụng cùng một tập dữ liệu và thứ tự mẫu.

## 3. Các thí nghiệm nền

Các thí nghiệm nền cung cấp kết quả tham chiếu để đánh giá ảnh hưởng của độ chính xác biểu diễn trọng số.

Module điều phối các thí nghiệm trong nhóm này là `src/a2q/experiments.py`.

| Hạng mục | Hàm thực nghiệm | Module thực hiện | Nội dung kết quả |
|---|---|---|---|
| Thống kê trọng số mô hình sạch | `run_tensor_statistics()` | `src/a2q/experiments.py` | Thống kê phân phối trọng số |
| FP32 baseline | `run_fp32_baseline()` | `src/a2q/experiments.py` | Accuracy, F1, loss và kết quả suy luận |
| FP32 stability | `run_fp32_stability()` | `src/a2q/experiments.py` | Kiểm tra tính nhất quán logits và predictions |
| FP16 weight statistics | `run_fp16_experiment()` | `src/a2q/experiments.py` | Thống kê trọng số sau chuyển đổi FP16 |
| FP16 evaluation | `run_fp16_experiment()` | `src/a2q/experiments.py` | Các chỉ số đánh giá FP16 |

Các kết quả được sử dụng như sau:

- FP32 là baseline để so sánh với các phương pháp giảm độ chính xác.
- FP32 stability kiểm tra tính nhất quán của logits, predictions và thứ tự mẫu giữa các lần suy luận.
- FP16 weight statistics thống kê sự thay đổi của trọng số khi chuyển từ FP32 sang FP16.
- FP16 evaluation đánh giá chất lượng dự đoán sau khi chuyển đổi trọng số.

Các kết quả của nhóm thí nghiệm nền được sử dụng làm cơ sở đánh giá và đối chiếu với các phương pháp lượng tử hóa.

## 4. Lượng tử hóa INT8 Per-Tensor và Per-Channel

| Hạng mục | Module triển khai | Module điều phối thực nghiệm | Nội dung kết quả |
|---|---|---|---|
| Lượng tử hóa INT8 Per-Tensor | `src/a2q/quant.py` | `src/a2q/experiments.py` | Trọng số sau lượng tử hóa |
| Lượng tử hóa INT8 Per-Channel | `src/a2q/int8_pc.py` | `src/a2q/experiments.py` | Trọng số sau lượng tử hóa |
| Phân tích sai số lượng tử hóa | `src/a2q/error_analysis.py` | `src/a2q/experiments.py` | Các chỉ số sai số |
| Benchmark các phương pháp lượng tử hóa | `src/a2q/benchmark.py` | `src/a2q/experiments.py` | Các chỉ số hiệu năng |
| Phân tích trọng số ngoại lệ | `src/a2q/outliers.py` | `src/a2q/experiments.py` | Dữ liệu và cấu hình outlier |

Các phương pháp lượng tử hóa được sử dụng để khảo sát ảnh hưởng của cách tính scale đến sai số biểu diễn trọng số.

- Per-Tensor sử dụng một scale chung cho toàn bộ tensor trọng số.
- Per-Channel sử dụng scale riêng cho từng channel theo trục được xác định.
- Phân tích sai số đánh giá mức độ sai lệch sau lượng tử hóa.
- Benchmark phục vụ đánh giá chi phí tính toán và hiệu năng.
- Phân tích outlier khảo sát ảnh hưởng của các trọng số có độ lớn bất thường.

Các module trên phối hợp để cung cấp phép tính và kết quả trung gian cho các thí nghiệm.

## 5. Phân tích INT8 Per-Channel và sai số theo output channel

Module điều phối nhóm thực nghiệm này là `src/a2q/experiments.py`.

| Hạng mục | Module tính toán | Hàm điều phối | Tệp kết quả |
|---|---|---|---|
| INT8-PC theo `dim=0` | `src/a2q/int8_pc.py` | `run_int8_pc_experiment()` | Kết quả lượng tử hóa dùng trong phân tích |
| Đối chứng INT8-PC theo `dim=1` | `src/a2q/int8_pc.py` | `run_int8_pc_experiment()` | Kết quả lượng tử hóa đối chứng |
| Sai số MSE theo output channel | `src/a2q/channel_errors.py` | `run_channel_error_analysis()` | `results/tables/channel_error_detail.csv` |
| Tổng hợp sai số theo channel | `src/a2q/channel_errors.py` | `run_channel_error_analysis()` | `results/tables/channel_error_summary.csv` |
| Sai số đầu ra của một lớp Linear | `src/a2q/channel_errors.py` | `run_channel_error_analysis()` | `results/tables/single_layer_output_error.csv` |
| Trực quan hóa sai số theo channel | `src/a2q/plots.py` | `run_quantization_plots()` | `results/figures/channel_mse_*.png` |

Trong đó, `run_channel_error_analysis()` thực hiện các phép tính phân tích sai số, tổng hợp dữ liệu và ghi ba bảng CSV.

Với ma trận trọng số có kích thước \(C_{\text{out}} \times C_{\text{in}}\):

$$
W \in \mathbb{R}^{C_{\text{out}} \times C_{\text{in}}}
$$

INT8 Per-Channel chính thức sử dụng `dim=0`, tương ứng với việc tính scale riêng cho từng output channel.

Scale của output channel thứ \(i\) được xác định theo:

$$
s_i = \frac{\max_j |W_{ij}|}{127}
$$

Phương pháp `dim=1` được sử dụng làm đối chứng để khảo sát ảnh hưởng của việc lựa chọn trục lượng tử hóa khác với trục output channel.

Phân tích được thực hiện trên hai lớp mục tiêu:

- `encoder.layer.0.intermediate.dense.weight`
- `encoder.layer.1.output.dense.weight`

Các bảng kết quả cung cấp sai số chi tiết và thống kê tổng hợp để so sánh Per-Tensor với Per-Channel.

## 6. Counter-experiments: CX2 và CX3

| Hạng mục | Module tính toán | Hàm điều phối | Tệp kết quả |
|---|---|---|---|
| CX2 - Thay đổi số hàng chứa outlier | `src/a2q/counterexperiments.py` | `run_counterexperiments()` | `results/tables/cx2_spread_rows.csv` |
| CX3 - Outlier tập trung cùng một cột | `src/a2q/counterexperiments.py` | `run_counterexperiments()` | `results/tables/cx3_same_column.csv` |
| Biểu đồ CX2 | `src/a2q/plots.py` | `run_quantization_plots()` | `results/figures/cx2_*.png` |
| Biểu đồ CX3 | `src/a2q/plots.py` | `run_quantization_plots()` | `results/figures/cx3_*.png` |

### 6.1. CX2 - Spread rows

CX2 thay đổi số lượng hàng chứa outlier để khảo sát ảnh hưởng của mức độ phân tán outlier đến sai số lượng tử hóa.

Các giá trị số hàng được khai báo trong `config.yaml`:

$$
[1, 2, 4, 8, 16, 32, 64, 128]
$$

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

| Hạng mục | Module tính toán | Hàm điều phối | Tệp kết quả |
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

$$
\Delta = \mathrm{MSE}_{PT} - \mathrm{MSE}_{PC}
$$

Trong đó:

- Khi $\Delta > 0$: Per-Channel có MSE thấp hơn Per-Tensor.
- Khi $\Delta < 0$: Per-Tensor có MSE thấp hơn Per-Channel.
- Khoảng tin cậy không chứa 0: kết quả Bootstrap cho thấy chênh lệch có dấu khác 0 ở mức tin cậy tương ứng.

Bootstrap được thực hiện theo cặp trên các output channel tương ứng giữa hai phương pháp.

## 8. Biểu đồ thực nghiệm

| Hạng mục | Module trực quan hóa | Hàm điều phối | Tệp kết quả |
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

Các hình ảnh được lưu dưới định dạng PNG trong `results/figures/`.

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
5. Các bảng dữ liệu và biểu đồ được lưu thành tệp để phục vụ kiểm tra.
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
| `run_outlier_and_int8_pt_experiments()` | Thực hiện thí nghiệm outlier và so sánh INT8 |
| `run_int8_pc_experiment()` | Thực hiện thí nghiệm INT8-PC |
| `run_channel_error_analysis()` | Phân tích sai số theo channel |
| `run_counterexperiments()` | Thực hiện CX2 và CX3 |
| `run_uncertainty_analysis()` | Phân tích độ bất định bằng Bootstrap |
| `run_quantization_plots()` | Tạo các biểu đồ thực nghiệm |
| `run_all()` | Điều phối toàn bộ quy trình thực nghiệm |

Các module chuyên biệt đảm nhiệm những phép tính và phân tích tương ứng trong từng giai đoạn. `experiments.py` chịu trách nhiệm kết nối các module và điều phối quá trình tạo kết quả.

## 11. Cấu trúc thư mục kết quả

Thư mục `results/` lưu trữ các kết quả được tạo ra trong quá trình thực nghiệm. Các kết quả được tổ chức thành ba nhóm: tệp kết quả nền và metadata, bảng dữ liệu thực nghiệm, biểu đồ trực quan hóa.

Cấu trúc thư mục:

```text
results/
├── config_used.yaml
├── ket_qua.csv
├── injection_log.json
├── run_meta.json
├── fp16_logits.pt
├── fp16_metrics.json
├── fp16_predictions.pt
├── fp16_weight_stats.csv
├── fp32_logits.pt
├── fp32_metrics.json
├── fp32_predictions.pt
├── fp32_stability.json
├── tensor_stats_clean.csv
│
├── tables/
│   ├── pt_vs_pc_on_outliers.csv
│   ├── channel_error_detail.csv
│   ├── channel_error_summary.csv
│   ├── single_layer_output_error.csv
│   ├── cx2_spread_rows.csv
│   ├── cx3_same_column.csv
│   └── bootstrap_pc_vs_pt.csv
│
└── figures/
    ├── channel_mse_bert_encoder_layer_0_intermediate_dense.png
    ├── channel_mse_bert_encoder_layer_1_output_dense.png
    ├── cx2_bert_encoder_layer_0_intermediate_dense_k*.png
    ├── cx2_bert_encoder_layer_1_output_dense_k*.png
    ├── cx3_bert_encoder_layer_0_intermediate_dense_k*.png
    └── cx3_bert_encoder_layer_1_output_dense_k*.png
```

### 11.1. Kết quả nền và metadata

Các tệp nằm trực tiếp trong `results/` lưu thông tin cấu hình, metadata của lần chạy, nhật ký thực nghiệm và kết quả đánh giá mô hình.

| Tệp kết quả | Nội dung |
|---|---|
| `config_used.yaml` | Bản cấu hình được sử dụng trong lần chạy thực nghiệm, phục vụ đối chiếu các tham số đã thiết lập. |
| `ket_qua.csv` | Bảng tổng hợp kết quả thực nghiệm của các phương pháp và cấu hình được khảo sát. |
| `injection_log.json` | Nhật ký quá trình chèn outlier, lưu thông tin các lần chèn và cấu hình liên quan. |
| `run_meta.json` | Metadata của lần chạy, bao gồm thời điểm thực nghiệm, cấu hình, môi trường và thông tin tổng hợp quá trình chạy. |
| `fp16_logits.pt` | Logits của mô hình FP16 trên tập dữ liệu đánh giá. |
| `fp16_metrics.json` | Các chỉ số đánh giá mô hình FP16. |
| `fp16_predictions.pt` | Nhãn dự đoán của mô hình FP16. |
| `fp16_weight_stats.csv` | Thống kê trọng số của mô hình FP16. |
| `fp32_logits.pt` | Logits của mô hình FP32 trên tập dữ liệu đánh giá. |
| `fp32_metrics.json` | Các chỉ số đánh giá mô hình FP32. |
| `fp32_predictions.pt` | Nhãn dự đoán của mô hình FP32. |
| `fp32_stability.json` | Kết quả kiểm tra tính ổn định của mô hình FP32. |
| `tensor_stats_clean.csv` | Thống kê các tensor trọng số của mô hình sạch trước khi thực hiện các thí nghiệm lượng tử hóa. |

### 11.2. Tables

Thư mục `results/tables/` lưu bảy bảng dữ liệu định lượng phục vụ phân tích và so sánh kết quả thực nghiệm.

| Tệp kết quả | Nội dung |
|---|---|
| `pt_vs_pc_on_outliers.csv` | Kết quả so sánh Per-Tensor và Per-Channel trong các thí nghiệm có chèn outlier. |
| `channel_error_detail.csv` | Sai số chi tiết theo từng output channel. |
| `channel_error_summary.csv` | Thống kê tổng hợp sai số theo output channel. |
| `single_layer_output_error.csv` | Sai số đầu ra của một lớp Linear sau lượng tử hóa. |
| `cx2_spread_rows.csv` | Kết quả thí nghiệm CX2 - Spread rows, khảo sát ảnh hưởng của số lượng hàng chứa outlier. |
| `cx3_same_column.csv` | Kết quả thí nghiệm CX3 - Same column, khảo sát ảnh hưởng của outlier tập trung trong cùng một cột. |
| `bootstrap_pc_vs_pt.csv` | Kết quả phân tích độ bất định bằng phương pháp Paired Bootstrap khi so sánh Per-Channel và Per-Tensor. |

### 11.3. Figures

Thư mục `results/figures/` lưu các biểu đồ trực quan hóa kết quả thực nghiệm dưới định dạng PNG.

Các nhóm biểu đồ gồm:

- **Channel MSE:** Hai biểu đồ thể hiện MSE theo output channel tương ứng với hai lớp Linear mục tiêu.
- **CX2 - Spread rows:** Các biểu đồ khảo sát ảnh hưởng của số lượng hàng chứa outlier đối với sai số lượng tử hóa.
- **CX3 - Same column:** Các biểu đồ khảo sát ảnh hưởng của việc tập trung outlier trong cùng một cột.

Các biểu đồ được phân chia theo lớp mục tiêu, loại thí nghiệm và giá trị kappa để thuận tiện cho việc đối chiếu và phân tích kết quả.


## 12. Phạm vi và nguyên tắc truy vết

Trace bao quát toàn bộ đồ án, không giới hạn ở một thành viên hoặc một module riêng lẻ.

Khi đối chiếu mã nguồn và kết quả, cần phân biệt:

- **Module triển khai:** chứa phép tính hoặc thuật toán chuyên biệt.
- **Module điều phối:** gọi các phép tính và tổ chức thực nghiệm.
- **Module ghi kết quả:** thực hiện thao tác lưu tệp như `write_table_csv()` hoặc `savefig()`.
- **Tệp kết quả đầu ra:** bảng CSV hoặc hình ảnh thực nghiệm được lưu trong `results/tables/` và `results/figures/`.

Một tệp kết quả có thể được tạo từ nhiều module phối hợp. Ngược lại, một module có thể tham gia nhiều thí nghiệm mà không trực tiếp tạo ra một tệp kết quả độc lập.

Việc truy vết cần dựa trên luồng gọi hàm và thao tác ghi tệp thực tế, thay vì chỉ dựa vào tên module hoặc tên hạng mục nghiên cứu.

## 13. Tài liệu báo cáo

| Tài liệu | Đường dẫn | Vai trò |
|---|---|---|
| Dự đoán kết quả | `report/du_doan.md` | Trình bày giả thuyết và kết quả dự kiến trước khi thực hiện thí nghiệm |
| Phân công công việc | `report/phan_cong.md` | Mô tả phạm vi công việc và nhiệm vụ của các thành viên |
| Hand calculations | `report/hand_calcs.md` | Trình bày các phép tính thủ công liên quan đến INT8 |
| Traceability | `report/trace.md` | Truy vết yêu cầu, phương pháp, mã nguồn, thí nghiệm và tệp kết quả |
| Báo cáo đồ án | `report/bao_cao.pdf` | Báo cáo chính thức của đồ án, gồm 8 mục theo yêu cầu và không vượt quá 12 trang |

Các tài liệu trên bổ trợ cho nhau trong việc mô tả quá trình thực hiện, kiểm tra tính nhất quán và trình bày kết quả của đồ án.