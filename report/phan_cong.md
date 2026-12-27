# PHÂN CÔNG CÔNG VIỆC

## 1. Dữ liệu và hạ tầng mô hình

**Thành viên:** Võ Đoàn Nguyên Lộc

**MSSV:** 23110098

**Phạm vi phụ trách:**
- Chuẩn bị checkpoint BERT-Tiny đã fine-tune trên SST-2 và các artifact dữ liệu cần thiết.
- Xây dựng manifest chứa mã SHA-256 để kiểm tra tính toàn vẹn của dữ liệu.
- Xây dựng tài liệu mô tả nguồn dữ liệu, nguồn gốc và giấy phép sử dụng.
- Triển khai các module đọc mô hình, đọc dữ liệu và thống kê tensor.
- Đảm bảo các thành phần dữ liệu có thể được sử dụng offline và tái lập.
- Chuẩn bị FP32 baseline đối chứng dữ liệu.
- Lượng tử hóa FP16. 

**Các tệp phụ trách:**
- `scripts/prepare_artifacts.py`
- `src/a2q/model_io.py`
- `src/a2q/data_io.py`
- `src/a2q/tensor_stats.py`
- `src/a2q/fp16.py`
- `src/a2q/evaluate.py`
- `data/MANIFEST.json`
- `data/README_data.md`

**Kết quả bàn giao:**
- Checkpoint mô hình và dữ liệu SST-2 đã được chuẩn bị.
- Manifest SHA-256 và tài liệu nguồn dữ liệu.
- Các module hỗ trợ tải mô hình, dữ liệu và thống kê tensor.
- Kiểm tra được tính độc lập của bản sao mô hình thông qua `clone_model()`.

## 2. Outlier, lượng tử hóa Per-Tensor và thực nghiệm chính

**Thành viên:** Phạm Ngọc Hào

**MSSV:** 23110146

**Phạm vi phụ trách:**
- Xây dựng các phương pháp tạo outlier gồm `single`, `row_concentrated`, `spread_rows` và `same_column`.
- Triển khai lượng tử hóa INT8 Per-Tensor (INT8-PT) và INT8-PT có clipping.
- Phân tích sai số lượng tử hóa, bao gồm sai số do clipping và rounding.
- Đánh giá các chỉ số sai số như MaxAE, MAE, MSE và Relative Frobenius Error.
- Đo kích thước lưu trữ thực tế và thời gian suy luận trên CPU.
- Tích hợp các thành phần thực nghiệm vào pipeline chạy toàn bộ đồ án.

**Các tệp phụ trách:**
- `src/a2q/outliers.py`
- `src/a2q/quant.py`
- `src/a2q/error_analysis.py`
- `src/a2q/benchmark.py`
- `src/a2q/experiments.py`
- `scripts/run_all.py`
- `tests/test_outliers.py`
- `tests/test_quant.py`
- `tests/test_error_analysis.py`

**Tài liệu phụ trách:**
- `report/du_doan.md`
- `report/phan_cong.md`
- `README.md`

**Kết quả bàn giao:**
- Các phương pháp tạo outlier và lượng tử hóa INT8-PT.
- Các phép đo và phân tích sai số.
- Kết quả benchmark về thời gian suy luận và kích thước lưu trữ.
- Pipeline thực nghiệm và các tệp kết quả theo cấu hình.
- Các kiểm thử cho những module phụ trách.

## 3. Lượng tử hóa Per-Channel và phân tích bổ sung

**Thành viên:** Hà Văn Lộc  

**MSSV:** 23110179

**Phạm vi phụ trách:**
- Triển khai lượng tử hóa INT8 Per-Channel (INT8-PC) theo trục chính `dim=0`.
- Triển khai phương án đối chứng INT8-PC theo `dim=1`.
- Phân tích sai số theo từng channel và sai số đầu ra tại các layer được lựa chọn.
- Thực hiện các thí nghiệm nghịch CX2 và CX3 để khảo sát ảnh hưởng của phân bố outlier.
- Sử dụng paired Bootstrap để ước lượng khoảng tin cậy cho chênh lệch sai số.
- Xây dựng biểu đồ minh họa và tổng hợp kết quả phân tích.

**Các tệp phụ trách:**
- `src/a2q/int8_pc.py`
- `src/a2q/channel_errors.py`
- `src/a2q/counterexperiments.py`
- `src/a2q/uncertainty.py`
- `src/a2q/plots.py`
- `tests/test_int8_pc.py`
- `tests/test_uncertainty.py`

**Tài liệu phụ trách:**
- `report/hand_calcs.md`
- `report/trace.md`

**Kết quả bàn giao:**
- Module lượng tử hóa INT8-PC.
- Kết quả phân tích sai số theo channel.
- Kết quả các thí nghiệm CX2 và CX3.
- Khoảng tin cậy Bootstrap.
- Các biểu đồ và bảng kết quả phục vụ báo cáo.
