# NCKH-BNPL | N05 Research Project

## 1. Giới thiệu

Dự án nghiên cứu khoa học của nhóm N05, ngành Hệ thống thông tin quản lý, Học viện Ngân hàng.

**Đề tài:** Thiết kế và đánh giá mô hình học máy trên đồ thị Item–Domain trong phân loại tình trạng từng chậm thanh toán BNPL tự báo cáo.

Nghiên cứu tập trung vào việc biểu diễn dữ liệu khảo sát dưới dạng đồ thị Item–Domain, ứng dụng các phương pháp học máy trên đồ thị và đánh giá giá trị của cấu trúc đồ thị trong bài toán phân loại tình trạng chậm thanh toán Buy Now, Pay Later (BNPL) tự báo cáo.

## 2. Mục tiêu nghiên cứu

- Khai thác và xử lý dữ liệu khảo sát liên quan đến BNPL.
- Xây dựng phương pháp biểu diễn dữ liệu dưới dạng đồ thị Item–Domain.
- Thiết kế và triển khai mô hình học máy trên đồ thị.
- So sánh với các phương pháp học máy đối chứng.
- Đánh giá hiệu quả, độ ổn định và khả năng khái quát hóa của mô hình.
- Kiểm chứng giá trị bổ sung của cấu trúc đồ thị đối với bài toán nghiên cứu.
- Đảm bảo tính minh bạch và khả năng tái lập kết quả thực nghiệm.

## 3. Thành viên nghiên cứu

| STT | Họ và tên          |
| --- | ------------------ |
| 1   | Lê Ngọc Ánh        |
| 2   | Phan Kim Chi       |
| 3   | Nguyễn Hoài Thương |
| 4   | Ngô Huyền Anh      |
| 5   | Lê Quỳnh Anh       |

**Đơn vị:** Học viện Ngân hàng.

**Chuyên ngành:** Hệ thống thông tin quản lý.

## 4. Dữ liệu nghiên cứu

Nghiên cứu sử dụng dữ liệu từ Survey of Household Economics and Decisionmaking (SHED) do Federal Reserve công bố.

- SHED 2024: Dữ liệu phát triển và đánh giá mô hình.
- SHED 2025: Dữ liệu kiểm định chuyển năm nếu đáp ứng các điều kiện tương thích.

Nguồn dữ liệu chính thức:
https://www.federalreserve.gov/consumerscommunities/shed_data.htm

Dữ liệu gốc và dữ liệu đã xử lý được quản lý riêng, không lưu trực tiếp trên GitHub.

Các quy trình lựa chọn mẫu, mã hóa biến, tiền xử lý và kiểm định dữ liệu được lưu trong mã nguồn và tài liệu kỹ thuật của dự án.

## 5. Công nghệ sử dụng

- Python
- Visual Studio Code
- Jupyter Notebook
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- PyTorch
- PyTorch Geometric
- Git
- GitHub

Danh sách thư viện và phiên bản sử dụng được quản lý thông qua file requirements.txt và các tài liệu cài đặt liên quan.

## 6. Cấu trúc dự án

```text
NCKH-BNPL/
|
|-- data/
|   |-- raw/
|   |   |-- SHED2024/
|   |   |-- SHED2025/
|   |-- processed/
|
|-- notebooks/
|   |-- 01_data_2024/
|   |-- 02_data_2025/
|   |-- 03_baseline/
|   |-- 04_graph_builder/
|   |-- 05_gat/
|
|-- src/
|   |-- preprocessing/
|   |-- models/
|   |-- graph/
|   |-- evaluation/
|
|-- configs/
|-- results/
|-- figures/
|-- tests/
|-- docs/
|
|-- .gitignore
|-- requirements.txt
|-- README.md
```

| Thư mục           | Chức năng                               |
| ----------------- | --------------------------------------- |
| data/raw          | Lưu dữ liệu gốc                         |
| data/processed    | Lưu dữ liệu đã xử lý                    |
| notebooks         | Khám phá dữ liệu, học tập và thử nghiệm |
| src/preprocessing | Mã nguồn tiền xử lý dữ liệu             |
| src/models        | Mã nguồn các mô hình nghiên cứu         |
| src/graph         | Xây dựng và xử lý đồ thị                |
| src/evaluation    | Đánh giá và so sánh mô hình             |
| configs           | Cấu hình và tham số thực nghiệm         |
| results           | Kết quả thực nghiệm                     |
| figures           | Biểu đồ và hình minh họa                |
| tests             | Kiểm thử mã nguồn                       |
| docs              | Tài liệu kỹ thuật và hướng dẫn          |
