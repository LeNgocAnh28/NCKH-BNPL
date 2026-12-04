# BÁO CÁO KIỂM TOÁN DỮ LIỆU SHED 2025

**Nhóm nghiên cứu:** N05 — Đề tài *Thiết kế và đánh giá mô hình học máy trên đồ thị Item–Domain trong phân loại tình trạng từng chậm thanh toán BNPL tự báo cáo*  
**Thành viên thực hiện:** Lê Ngọc Ánh (Mục 2.2)  
**Nguồn dữ liệu:** Survey of Household Economics and Decisionmaking (SHED) — Federal Reserve Board  
**Notebook thực nghiệm đối chứng:** `notebooks/02_data_2025/SHED2025_Audit.ipynb`  
**Bảng đối chiếu chi tiết:** `results/02_data_2025/tables/Bang_doi_chieu_SHED_2024_2025.xlsx`

---

## 1. Mục tiêu và nguyên tắc kiểm toán

- **Mục tiêu:** Đánh giá chất lượng, cấu trúc, tính tương thích với SHED 2024 và mức độ độc lập người tham gia của bộ dữ liệu **SHED 2025**, từ đó kết luận khả năng sử dụng SHED 2025 làm **tập kiểm định chuyển năm (Temporal Validation)**.
- **Nguyên tắc:** SHED 2025 **không** được sử dụng để huấn luyện, lựa chọn biến hay tối ưu siêu tham số mô hình; dữ liệu chỉ dùng để kiểm tra khả năng duy trì hiệu quả của mô hình phát triển trên SHED 2024.

---

## 2. Tổng quan bộ dữ liệu SHED 2025

| Chỉ tiêu | SHED 2024 (`SHED2024.csv`) | SHED 2025 (`SHED2025.csv`) | Chênh lệch (2025 vs 2024) |
| :--- | ---: | ---: | ---: |
| Tổng số bản ghi (người tham gia) | 12.295 | 12.934 | +639 (+5,20%) |
| Tổng số biến (cột) | 751 | 815 | +64 (+8,52%) |
| Biến định danh (`shedid`) | Đầy đủ (12.295 duy nhất) | Đầy đủ (12.934 duy nhất) | Tương thích |
| Biến trọng số (`weight`) | Đầy đủ (12.295 hợp lệ) | Đầy đủ (12.934 hợp lệ) | Tương thích |
| Tổng số biến cần thiết (11 biến) | Có đủ 11/11 | Có đủ 11/11 | Đạt 100% |

Cả hai bộ dữ liệu đều có đầy đủ 11 biến phục vụ bài toán: biến lọc mẫu (`BNPL1`), biến mục tiêu (`BNPL3`), 7 biến đầu vào (`ppage`, `ppeduc5`, `pphhsize`, `ppmarit5`, `ppemploy`, `ppinc7`, `I9`), mã định danh (`shedid`) và trọng số khảo sát (`weight`).

---

## 3. Kiểm tra `BNPL1`, `BNPL3` và số lượng mẫu hợp lệ

1. **Ý nghĩa và cơ chế lọc câu hỏi:**
   - `BNPL1`: *"In the past year, have you used a 'Buy Now, Pay Later' service to buy something?"* (Có sử dụng dịch vụ BNPL trong 12 tháng qua hay không).
   - `BNPL3`: *"In the past year, have you ever been late making a payment for something you bought using a Buy Now Pay Later service?"* (Có từng chậm thanh toán BNPL trong 12 tháng qua hay không).
   - Những người trả lời `BNPL1 = No` không được hỏi câu `BNPL3`, nên giá trị `BNPL3` bị trống (`NaN`) mang tính cấu trúc và **tuyệt đối không được gán mặc định bằng `0`**.
2. **Định dạng lưu trữ:** Trong cả hai file CSV, `BNPL1` và `BNPL3` đều lưu dưới dạng chuỗi (`'No'`, `'Yes'`), tương ứng mã `0` và `1` trong codebook.
3. **Số lượng mẫu hợp lệ và phân bố biến mục tiêu (trước khi loại trùng giữa hai năm):**

| Bộ dữ liệu | Tổng bản ghi | Không dùng BNPL (`BNPL1=0`) | Mẫu BNPL hợp lệ (`BNPL1=1`) | Chưa từng chậm (`BNPL3=0`) | Từng chậm (`BNPL3=1`) | Tỷ lệ chậm (không trọng số) | Tỷ lệ chậm (có trọng số `weight`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **SHED 2024** | 12.295 | 10.625 | **1.670** | 1.312 (78,56%) | 358 (21,44%) | 21,44% | 23,63% |
| **SHED 2025 (Gốc)** | 12.934 | 10.930 | **2.004** | 1.517 (75,70%) | 487 (24,30%) | 24,30% | 25,78% |

> **Nhận xét mất cân bằng nhãn:** Lớp mục tiêu `BNPL3 = 1` chiếm tỷ lệ 21,44% (2024) và 24,30% (2025). Do dữ liệu mất cân bằng vừa phải, nhóm cần đánh giá mô hình bằng các chỉ số phù hợp như **Average Precision (AP)**, **Recall**, **F1-score**, **ROC-AUC**, **Brier Score** và **Log Loss** thay vì chỉ dùng Accuracy.

---

## 4. Kiểm toán chất lượng dữ liệu SHED 2025

| Tiêu chí kiểm tra | Kết quả trên SHED 2024 (n = 1.670) | Kết quả trên SHED 2025 (n = 2.004) | Đánh giá |
| :--- | :--- | :--- | :--- |
| Giá trị thiếu ở 7 biến đầu vào | 0 ô thiếu (100% đầy đủ) | 0 ô thiếu (100% đầy đủ) | **Đạt** |
| Kiểu dữ liệu thực tế | `ppage`, `pphhsize`: `int64`; 5 biến còn lại: `str` | Giống hệt SHED 2024 | **Đạt** |
| Tỷ lệ dữ liệu nội suy (`_iflag`) | `bnpl1`: 0,48%; `bnpl3`: 0,72%; `i9`: 0,48% | `bnpl1`: 0,35%; `bnpl3`: 0,40%; `i9`: 0,15% | **Rất thấp (< 1%)** |
| Thiếu ID / Trùng lặp nội bộ từng năm | 0 thiếu ID, 0 trùng ID, 0 dòng trùng | 0 thiếu ID, 0 trùng ID, 0 dòng trùng | **Đạt** |
| Tính hợp lệ của `weight` | 1.670/1.670 hợp lệ (`min=0,1788`, `max=3,5159`) | 2.004/2.004 hợp lệ (`min=0,3319`, `max=3,4882`) | **Đạt** |

---

## 5. Bảng đối chiếu 9 biến giữa SHED 2024 và SHED 2025

*(Chi tiết đối chiếu câu hỏi và mã hóa codebook được lưu thêm tại file Excel `Bang_doi_chieu_SHED_2024_2025.xlsx`.)*

| Biến | Ý nghĩa | SHED 2024 | SHED 2025 | Tương thích? |
| :--- | :--- | :--- | :--- | :--- |
| `BNPL1` | Sử dụng BNPL trong 12 tháng qua | Câu hỏi giống hệt; codebook `0=No, 1=Yes`, CSV `'No'/'Yes'`; `1.670` Yes / `10.625` No | Câu hỏi giống hệt; codebook `0=No, 1=Yes`, CSV `'No'/'Yes'`; `2.004` Yes / `10.930` No | **Có (100%)** |
| `BNPL3` | Từng chậm thanh toán BNPL | Chỉ hỏi khi `BNPL1=1`; codebook `0=No, 1=Yes`; `358` Yes (21,44%) / `1.312` No | Chỉ hỏi khi `BNPL1=1`; codebook `0=No, 1=Yes`; `487` Yes (24,30%) / `1.517` No *(còn `387` Yes = 24,01% sau loại trùng)* | **Có (100%)** |
| `ppage` | Tuổi | `int64`, toàn tập `[18, 97]`, mẫu BNPL `[18, 92]`, 0 missing | `int64`, toàn tập `[18, 98]`, mẫu BNPL `[18, 91]`, 0 missing | **Có (100%)** |
| `ppeduc5` | Trình độ học vấn (5 nhóm) | 5 nhóm từ *No high school diploma or GED* đến *Master’s degree or higher*, 0 missing | 5 nhóm giống hệt 100%, 0 missing | **Có (100%)** |
| `pphhsize` | Quy mô hộ gia đình | `int64`, toàn tập `[1, 10]`, mẫu BNPL `[1, 10]`, 0 missing | `int64`, toàn tập `[1, 12]`, mẫu BNPL `[1, 11]`, 0 missing | **Có** *(mở rộng nhẹ ở hộ 11 người)* |
| `ppmarit5` | Tình trạng hôn nhân (5 nhóm) | 5 nhóm (*Now married*, *Widowed*, *Divorced*, *Separated*, *Never married*), 0 missing | 5 nhóm giống hệt 100%, 0 missing | **Có (100%)** |
| `ppemploy` | Tình trạng việc làm (3 nhóm) | 3 nhóm (*Working full-time*, *Working part-time*, *Not working*), 0 missing | 3 nhóm giống hệt 100%, 0 missing | **Có (100%)** |
| `ppinc7` | Thu nhập hộ gia đình (7 bậc) | 7 khoảng từ *Less than $10,000* đến *$150,000 or more*, 0 missing | 7 khoảng giống hệt 100%, 0 missing | **Có (100%)** |
| `I9` | Mức độ biến động thu nhập | Câu hỏi giống hệt; 3 mức (*Roughly the same...*, *Occasionally varies...*, *Varies quite often...*), 0 missing | Câu hỏi và 3 mức giống hệt 100%, 0 missing | **Có (100%)** |

### So sánh cách mã hóa và nội dung câu hỏi khảo sát
- Đối chiếu hai tài liệu `SHED_2024codebook.pdf` và `SHED_2025codebook.pdf` cho thấy **toàn bộ câu hỏi và danh mục đáp án của 9 biến đều giữ nguyên giữa hai năm**.
- Lưu ý kỹ thuật: Codebook mô tả các biến phân loại bằng mã số (`0/1`, `1..5`, `1..3`, `1..7`), trong khi file CSV public lưu dưới dạng **nhãn chữ tiếng Anh** (và biến `ppeduc5` dùng dấu nháy cong `’` trong `"Master’s degree or higher"` ở cả hai năm). Khi chạy thử bộ từ điển ánh xạ chuẩn (`CODEBOOK_MAPPINGS`) trong `SHED2025_Audit.ipynb`, **100% giá trị ở cả hai năm đều ánh xạ thành công với `0` giá trị lạ**.

---

## 6. Kiểm tra trùng lặp người tham gia giữa SHED 2024 và SHED 2025

Vì SHED có cơ chế khảo sát lặp lại một phần người tham gia qua các năm (panel), kiểm toán đã đối chiếu cột mã định danh `shedid` giữa hai bộ dữ liệu:

| Phạm vi đối chiếu | Số ID 2024 | Số ID 2025 | Số ID trùng | Tỷ lệ trùng trên tập 2025 |
| :--- | ---: | ---: | ---: | ---: |
| Toàn bộ bộ dữ liệu (`df2024` vs `df2025`) | 12.295 | 12.934 | **4.420** | 34,17% |
| Mẫu BNPL hợp lệ (`sample2024` vs `sample2025`) | 1.670 | 2.004 | **392** | **19,56%** |
| Mẫu BNPL 2025 từng tham gia khảo sát 2024 (`df2024` vs `sample2025`) | 12.295 | 2.004 | **630** | 31,44% |

**Kiểm chứng tính chất trùng người và nguy cơ rò rỉ dữ liệu:**
- Kiểm tra chênh lệch tuổi (`ppage_2025 - ppage_2024`) trên **392** người trùng trong mẫu BNPL cho thấy **376/392 người tăng đúng `+1` tuổi** (cộng thêm 11 người giữ nguyên tuổi `0`, 4 người `+2`, 1 người `-1` do thời điểm khảo sát/sinh nhật) — xác nhận chắc chắn `shedid` là mã định danh xuyên suốt các năm.
- Trên nhóm 392 người này, trong 89 người từng chậm thanh toán năm 2024 có **61 người tiếp tục chậm thanh toán năm 2025 (~68,5%)**; ngược lại trong 303 người không chậm năm 2024 có 264 người vẫn không chậm năm 2025. Nếu giữ nhóm trùng trong tập kiểm định chuyển năm, mô hình có nguy cơ bị **rò rỉ người tham gia (respondent leakage)**.

**Quy mô tập kiểm định SHED 2025 sau khi loại trùng:**

| Tập dữ liệu | Tổng mẫu | Không chậm (`0`) | Chậm thanh toán (`1`) | Tỷ lệ chậm (không trọng số) | Tỷ lệ chậm (có trọng số) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| SHED 2024 (Mẫu phát triển) | 1.670 | 1.312 | 358 | 21,44% | 23,63% |
| SHED 2025 (Gốc — chưa loại trùng) | 2.004 | 1.517 | 487 | 24,30% | 25,78% |
| **SHED 2025 (Sạch — loại 392 ID trùng `sample2024`)** | **1.612** | **1.225** | **387** | **24,01%** | **25,62%** |
| SHED 2025 (Chặt — loại toàn bộ 630 ID từng ở `df2024`) | 1.374 | 1.034 | 340 | 24,75% | 26,59% |

---

## 7. Đề xuất phương án đồng nhất dữ liệu (Data Harmonization)

Để đảm bảo quy trình tiền xử lý, Baseline và GAT áp dụng nhất quán từ SHED 2024 sang SHED 2025:

1. **Áp dụng chung từ điển mã hóa theo Codebook:** Chuẩn hóa chuỗi (xóa khoảng trắng hai đầu, đưa dấu nháy cong `’` về `'`) rồi ánh xạ 5 biến phân loại (`ppeduc5`, `ppmarit5`, `ppemploy`, `ppinc7`, `I9`) và 2 biến nhị phân (`BNPL1`, `BNPL3`) sang cùng bộ mã số cố định của codebook cho cả hai năm.
2. **Không làm rò rỉ tham số chuẩn hóa:** Với `ppage` và `pphhsize` (cùng các biến thứ tự nếu chuẩn hóa), chỉ `fit` bộ biến đổi (`StandardScaler`, `OneHotEncoder`, v.v.) trên tập huấn luyện của SHED 2024 rồi `transform` sang tập Validation/Test 2024 và tập kiểm định SHED 2025.
3. **Lọc loại bỏ trùng lặp chuyển năm:** Loại **392** bản ghi trong `sample2025` có `shedid` trùng với `sample2024` để giữ **1.612 mẫu độc lập** làm tập kiểm định chuyển năm chính thức (có thể chạy kiểm tra độ nhạy bổ sung trên tập 1.374 mẫu chặt hơn).
4. **Không đưa biến hệ thống vào đặc trưng `X`:** Tuyệt đối chỉ dùng `shedid` để đối chiếu loại trùng và `weight` để thống kê/đánh giá có trọng số, không đưa hai biến này vào tập đặc trưng đầu vào.

---

## 8. Kết luận về khả năng sử dụng SHED 2025 kiểm định chuyển năm

Bộ dữ liệu **SHED 2025 hoàn toàn khả thi và đạt tiêu chuẩn để làm tập kiểm định chuyển năm (Temporal Validation)** cho mô hình phát triển trên SHED 2024, vì:
- Đầy đủ 11/11 biến nghiên cứu cần thiết với câu hỏi và danh mục đáp án tương thích 100% so với SHED 2024.
- Chất lượng dữ liệu sạch: `0%` giá trị thiếu trên cả 7 biến đầu vào, tỷ lệ nội suy `< 1%`, trọng số khảo sát hợp lệ.
- Sau khi xử lý loại bỏ 392 người tham gia trùng lặp với mẫu BNPL 2024 để chống rò rỉ dữ liệu, SHED 2025 vẫn còn **1.612 mẫu độc lập** (gồm **387** trường hợp chậm thanh toán, chiếm **24,01%**), đủ lớn và đáng tin cậy để đánh giá khả năng khái quát hóa theo thời gian của cả mô hình Baseline lẫn GAT.
