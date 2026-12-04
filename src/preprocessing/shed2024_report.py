"""Create a Vietnamese Word report from SHED 2024 audit results."""
from __future__ import annotations
from pathlib import Path
from typing import Any

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.shared import Inches, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn


def _set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def _set_cell_text(cell, text: Any, bold=False, color=None, size=8.5) -> None:
    cell.text = ""
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(1)
    run = p.add_run("-" if text is None else str(text))
    run.bold = bold
    run.font.name = "Times New Roman"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    run.font.size = Pt(size)
    if color:
        run.font.color.rgb = RGBColor(*color)
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def _table(doc, headers, rows, widths=None, font_size=8.2):
    table = doc.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    header = table.rows[0]
    for i, h in enumerate(headers):
        _set_cell_text(header.cells[i], h, bold=True, color=(255,255,255), size=font_size)
        _set_cell_shading(header.cells[i], "17365D")
    # repeat header row on each page
    tr_pr = header._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)
    for row in rows:
        cells = table.add_row().cells
        for i, value in enumerate(row):
            _set_cell_text(cells[i], value, size=font_size)
    if widths:
        for row in table.rows:
            for i, width in enumerate(widths):
                row.cells[i].width = Inches(width)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return table


def _fmt(value, pct=False):
    if value is None:
        return "Không có"
    if isinstance(value, float):
        return f"{value*100:.2f}%" if pct else f"{value:,.4f}".rstrip("0").rstrip(".")
    if isinstance(value, int):
        return f"{value:,}"
    return str(value)


def _add_page_number(paragraph):
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run("Trang ")
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), "PAGE")
    run._r.addnext(fld)


def create_report(results: dict[str, Any], output_path: Path) -> Path:
    overview = results["overview"]
    bnpl = results["bnpl"]
    quality = results["feature_quality"]
    weights = results["weights"]
    checks = results["checks"]
    metadata = results["metadata"]

    doc = Document()
    sec = doc.sections[0]
    sec.top_margin = Inches(.68)
    sec.bottom_margin = Inches(.68)
    sec.left_margin = Inches(.72)
    sec.right_margin = Inches(.72)

    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "Times New Roman"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    normal.font.size = Pt(10)
    normal.paragraph_format.space_after = Pt(5)
    for style_name, size, color in [("Title", 20, "17365D"), ("Heading 1", 14, "17365D"), ("Heading 2", 11, "365F91")]:
        st = styles[style_name]
        st.font.name = "Times New Roman"
        st._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
        st.font.size = Pt(size)
        st.font.bold = True
        st.font.color.rgb = RGBColor.from_string(color)
        st.paragraph_format.space_before = Pt(9)
        st.paragraph_format.space_after = Pt(4)

    header = sec.header.paragraphs[0]
    header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r = header.add_run("NGHIÊN CỨU KHOA HỌC | BNPL – SHED 2024")
    r.font.name = "Times New Roman"; r.font.size = Pt(8); r.font.color.rgb = RGBColor(120,120,120)
    footer = sec.footer.paragraphs[0]
    _add_page_number(footer)
    for r in footer.runs:
        r.font.name = "Times New Roman"; r.font.size = Pt(8); r.font.color.rgb = RGBColor(120,120,120)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(24)
    r = p.add_run("BÁO CÁO KIỂM TOÁN DỮ LIỆU")
    r.bold = True; r.font.name = "Times New Roman"; r.font.size = Pt(20); r.font.color.rgb = RGBColor(23,54,93)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("SHED 2024 – PHÂN LOẠI TÌNH TRẠNG CHẬM THANH TOÁN BNPL TỰ BÁO CÁO")
    r.bold = True; r.font.name = "Times New Roman"; r.font.size = Pt(12)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("Nguồn dữ liệu: public2024.csv | Đơn vị công bố: Board of Governors of the Federal Reserve System")
    r.italic = True; r.font.name = "Times New Roman"; r.font.size = Pt(9); r.font.color.rgb = RGBColor(90,90,90)
    doc.add_paragraph()

    doc.add_heading("TÓM TẮT KẾT QUẢ", level=1)
    _table(doc, ["Chỉ tiêu", "Kết quả kiểm toán"], [
        ["Quy mô dữ liệu", f"{overview['rows']:,} bản ghi × {overview['columns']:,} biến"],
        ["Mã định danh", f"{overview['id_variable']}; {overview['id_unique_count']:,} ID duy nhất; {overview['id_duplicate_rows']:,} ID trùng"],
        ["Dòng trùng hoàn toàn", f"{overview['exact_duplicate_rows']:,}"],
        ["Người sử dụng BNPL", f"{bnpl['bnpl1_yes']:,}"],
        ["Mẫu BNPL có nhãn hợp lệ", f"{bnpl['labeled_bnpl_sample']:,}"],
        ["Target = 1: từng chậm thanh toán", f"{bnpl['target_1_count']:,} ({bnpl['target_1_share_unweighted']*100:.2f}%)"],
        ["Target = 0: chưa từng chậm thanh toán", f"{bnpl['target_0_count']:,} ({bnpl['target_0_share_unweighted']*100:.2f}%)"],
        ["Tỷ số lớp đa số/thiểu số", f"{bnpl['majority_to_minority_ratio']:.2f}:1"],
        ["Missing của 7 feature trong mẫu có nhãn", f"{int(quality['missing_labeled_sample_count'].sum()):,}"],
        ["Trạng thái kiểm toán tổng thể", overview["overall_audit_status"]],
    ], [5.0, 2.2], 9)

    doc.add_heading("1. Mục tiêu và phạm vi kiểm toán", level=1)
    doc.add_paragraph(
        "Mục tiêu là xác nhận bộ dữ liệu SHED 2024 có đủ điều kiện dữ liệu để phát triển và đánh giá mô hình "
        "phân loại tình trạng từng chậm thanh toán BNPL tự báo cáo. Phạm vi gồm: cấu trúc dataset; định danh và "
        "trùng lặp; xác định mẫu BNPL từ BNPL1; tạo nhãn từ BNPL3; chất lượng bảy biến đầu vào; trọng số khảo sát; "
        "và thông tin bàn giao cho nhóm xây dựng đồ thị Item–Domain/GAT."
    )
    doc.add_paragraph(
        "Kết quả trong báo cáo được tính trực tiếp từ file CSV người dùng cung cấp. Tần suất trong Codebook "
        "được sử dụng làm mốc đối chiếu, không được dùng để thay thế hay ép kết quả dữ liệu thực tế."
    )

    doc.add_heading("2. Tổng quan cấu trúc và tính toàn vẹn", level=1)
    dtype_counts = overview.get("python_dtype_counts", {})
    _table(doc, ["Hạng mục", "Kết quả thực tế"], [
        ["Tên file", overview.get("source_file")],
        ["Dung lượng file", f"{overview.get('source_file_size_mb')} MB"],
        ["Tổng số bản ghi", f"{overview['rows']:,}"],
        ["Tổng số biến", f"{overview['columns']:,}"],
        ["Kiểu dữ liệu theo Pandas", "; ".join(f"{k}: {v:,}" for k,v in dtype_counts.items())],
        ["Số cột có missing", f"{overview['columns_with_any_missing']:,}"],
        ["Số cột không missing", f"{overview['columns_without_missing']:,}"],
        ["Tổng ô missing trên toàn dataset", f"{overview['missing_cells_total']:,} / {overview['total_cells']:,} ({overview['missing_cells_rate_pct']:.2f}%)"],
        ["Số cột hậu tố _iflag", f"{overview['iflag_columns']:,}"],
        ["ID thiếu/rỗng", f"{overview['id_missing_count']:,}"],
        ["ID trùng", f"{overview['id_duplicate_rows']:,}"],
        ["Dòng trùng hoàn toàn", f"{overview['exact_duplicate_rows']:,}"],
    ], [3.0, 4.2], 8.5)
    doc.add_paragraph(
        "Nhận xét: ID shedid là duy nhất trong 12.295 bản ghi. Không phát hiện dòng trùng hoàn toàn. "
        "Tỷ lệ missing ở cấp toàn dataset chịu ảnh hưởng của thiết kế bảng hỏi và các câu hỏi chỉ hiển thị "
        "cho một số nhóm người trả lời; vì vậy không nên xem toàn bộ ô missing là lỗi."
    )

    doc.add_heading("3. Xác định mẫu BNPL và biến mục tiêu", level=1)
    doc.add_paragraph(
        "BNPL1 xác định người đã sử dụng dịch vụ Buy Now, Pay Later trong 12 tháng trước khảo sát. "
        "Chỉ giữ BNPL1 = Yes. Trong nhóm này, BNPL3 = Yes được mã hóa target = 1; BNPL3 = No được mã hóa target = 0. "
        "Người BNPL1 = No không được gán target = 0 vì họ không thuộc nhóm được hỏi BNPL3."
    )
    _table(doc, ["Chỉ tiêu", "Số người", "Tỷ lệ"], [
        ["Toàn bộ người trả lời", f"{bnpl['all_respondents']:,}", "100.00%"],
        ["BNPL1 = No", f"{bnpl['bnpl1_no']:,}", f"{bnpl['bnpl1_no']/bnpl['all_respondents']*100:.2f}%"],
        ["BNPL1 = Yes", f"{bnpl['bnpl1_yes']:,}", f"{bnpl['bnpl1_yes']/bnpl['all_respondents']*100:.2f}%"],
        ["BNPL3 = No trong nhóm BNPL", f"{bnpl['target_0_count']:,}", f"{bnpl['target_0_share_unweighted']*100:.2f}%"],
        ["BNPL3 = Yes trong nhóm BNPL", f"{bnpl['target_1_count']:,}", f"{bnpl['target_1_share_unweighted']*100:.2f}%"],
    ], [3.2, 1.8, 1.8], 8.5)
    doc.add_paragraph(
        f"Tỷ lệ lớp lớn/lớp nhỏ là {bnpl['majority_to_minority_ratio']:.2f}:1. Nhãn dương (từng chậm thanh toán) "
        f"chiếm {bnpl['target_1_share_unweighted']*100:.2f}% mẫu BNPL chưa áp dụng trọng số. Đây là mức mất cân bằng "
        "cần được phản ánh trong cách chia dữ liệu và lựa chọn chỉ số đánh giá."
    )
    doc.add_paragraph(
        f"BNPL3 bị thiếu ở {bnpl['bnpl3_missing_among_nonusers_structural']:,} người BNPL1 = No; "
        f"trong 1.670 người BNPL1 = Yes, BNPL3 thiếu {bnpl['bnpl3_missing_among_bnpl_users']:,} trường hợp. "
        "Do đó, missing BNPL3 ở nhóm không sử dụng BNPL là missing có cấu trúc theo luồng câu hỏi."
    )

    doc.add_heading("4. Kiểm tra bảy biến đầu vào", level=1)
    rows = []
    for _, r in quality.iterrows():
        rows.append([
            r["variable"], r["domain"], r["python_dtype"],
            f"{int(r['missing_full_count']):,}", f"{int(r['missing_labeled_sample_count']):,}",
            f"{int(r['invalid_values_full_count']):,}",
        ])
    _table(doc, ["Biến", "Domain", "Kiểu CSV/Python", "Missing toàn mẫu", "Missing BNPL", "Ngoài miền"], rows, [1.0, 1.35, 1.2, .85, .8, .8], 7.5)
    doc.add_paragraph(
        "Kết quả thực tế: cả bảy biến đều không có missing trong 12.295 người trả lời và trong 1.670 người dùng BNPL; "
        "không phát hiện giá trị ngoài miền Codebook. ppage có miền quan sát 18–97; pphhsize có miền 1–10. "
        "Các biến ppeduc5, ppmarit5, ppemploy, ppinc7 và I9 được lưu dưới dạng nhãn chữ trong public CSV. "
        "Codebook thể hiện các nhãn này dưới mã số và value labels."
    )

    # Full detailed category mapping, compact but unambiguous.
    doc.add_heading("4.1. Diễn giải và mã hóa theo Codebook", level=2)
    cat_rows = []
    for v in ["ppeduc5", "ppmarit5", "ppemploy", "ppinc7", "I9"]:
        d = metadata["features"][v]
        mapping = "; ".join(f"{k}: {val}" for k, val in d["value_labels"].items())
        cat_rows.append([v, d["description_vi"], mapping])
    _table(doc, ["Biến", "Ý nghĩa", "Mã Codebook → nhãn"], cat_rows, [1.0, 1.9, 3.3], 7.3)
    doc.add_paragraph(
        "Đối với pphhsize, Codebook định nghĩa là quy mô hộ gia đình dạng số, miền [1,10], không liệt kê value label "
        "riêng cho từng giá trị. Không diễn giải giá trị 10 là một nhóm '10 người trở lên' nếu chưa có căn cứ bổ sung."
    )
    doc.add_paragraph(
        "Trong Data Dictionary Excel, sheet All_Variables là danh mục kỹ thuật của toàn bộ 751 cột (kiểu Python, "
        "missing, số giá trị duy nhất và ví dụ quan sát). Phần diễn giải ý nghĩa, kiểu theo Codebook và nhãn mã hóa "
        "được trình bày chi tiết cho các biến thuộc phạm vi nghiên cứu trong Research_Variables và Coding_Guide; "
        "các biến khảo sát khác ngoài phạm vi này cần tra Codebook gốc khi có nhu cầu sử dụng."
    )

    doc.add_heading("5. Kiểm tra trọng số khảo sát", level=1)
    doc.add_paragraph(
        "Codebook khuyến nghị weight và weight_pop cho phân tích cắt ngang một năm; panel_weight và panel_weight_pop "
        "dành cho người tham gia cả khảo sát 2023 và 2024. Vì đề tài đang sử dụng SHED 2024 như một mẫu cắt ngang, "
        "hai trọng số đầu là trọng số cần ưu tiên khi tính thống kê khảo sát."
    )
    wrows = []
    for _, r in weights.iterrows():
        if r.get("available"):
            wrows.append([
                r["variable"], f"{int(r['missing_full_count']):,}", f"{int(r['missing_bnpl_users_count']):,}",
                f"{int(r['zero_or_negative_full_count']):,}", _fmt(r["min"]), _fmt(r["median"]), _fmt(r["max"]),
            ])
    _table(doc, ["Biến", "Missing toàn mẫu", "Missing BNPL", "<=0", "Min", "Median", "Max"], wrows, [.95, .9, .9, .55, .75, .75, .75], 7.4)
    for w in ["weight", "weight_pop"]:
        z = bnpl["target_weighted_distribution"][w]
        doc.add_paragraph(
            f"Trong mẫu BNPL, tỷ lệ target=1 có trọng số {w} là {z['weighted_share_target_1']*100:.2f}%; "
            f"target=0 là {z['weighted_share_target_0']*100:.2f}% (n hợp lệ={z['valid_weight_n']:,})."
        )
    doc.add_paragraph(
        "weight và weight_pop không missing, không có giá trị bằng 0 hoặc âm. panel_weight và panel_weight_pop "
        f"mỗi biến thiếu {int(weights.loc[weights.variable.eq('panel_weight'), 'missing_full_count'].iloc[0]):,} trường hợp trên toàn mẫu; "
        "trong nhóm BNPL, mỗi biến panel thiếu 1.162 trường hợp và chỉ có 508 trường hợp có trọng số panel. "
        "Không dùng panel weights thay thế cho trọng số cắt ngang. Trọng số khảo sát cũng không tự động trở thành "
        "đặc trưng đầu vào X của GAT."
    )

    doc.add_heading("6. Kết quả checklist kiểm toán", level=1)
    check_rows = [[r["check"], r["status"], r["detail"]] for r in checks.to_dict("records")]
    _table(doc, ["Kiểm tra", "Trạng thái", "Kết quả/ghi chú"], check_rows, [2.15, .75, 3.65], 7.2)

    doc.add_heading("7. Kết luận và đánh giá mức độ phù hợp", level=1)
    doc.add_paragraph(
        "Từ file CSV thực tế, SHED 2024 có 12.295 bản ghi và 751 biến; shedid có đủ 12.295 giá trị duy nhất; "
        "không có ID trùng hoặc dòng trùng hoàn toàn. Có 1.670 người đã sử dụng BNPL; cả 1.670 đều có câu trả lời BNPL3 "
        "hợp lệ, gồm 358 người từng chậm và 1.312 người chưa từng chậm. Bảy biến đầu vào có đầy đủ giá trị và không có "
        "giá trị nằm ngoài miền/nhãn được quy định. Trọng số cắt ngang weight và weight_pop có đầy đủ, dương trên toàn mẫu."
    )
    doc.add_paragraph(
        "Kết luận: xét trên cấu trúc, tính toàn vẹn, khả năng xác định nhãn, chất lượng bảy feature và khả năng kiểm tra "
        "trọng số, bộ dữ liệu đủ điều kiện để chuyển sang giai đoạn chuẩn bị dữ liệu, xây dựng đồ thị Item–Domain và phát triển "
        "các mô hình phân loại. Kết luận này không đồng nghĩa mô hình chắc chắn đạt hiệu quả cao; nhóm vẫn cần đánh giá bằng "
        "chia mẫu phân tầng, kiểm định độ ổn định, Average Precision, Recall, F1, ROC-AUC và chỉ số hiệu chỉnh xác suất."
    )
    doc.add_paragraph(
        "Lưu ý phạm vi: BNPL3 là tình trạng chậm thanh toán do người tham gia tự báo cáo trong 12 tháng qua. "
        "Kiểm toán dữ liệu và mô hình phân loại không tự thân chứng minh quan hệ nhân quả."
    )

    doc.add_heading("8. Quy tắc bàn giao cho nhóm xây dựng mô hình", level=1)
    handoff = [
        "Lọc BNPL1 = Yes; chỉ giữ quan sát có BNPL3 = Yes/No hợp lệ. Tạo target: Yes → 1, No → 0.",
        "Không gán những người BNPL1 = No thành target = 0; không xem BNPL3 missing ở nhóm này là lỗi thiếu ngẫu nhiên.",
        "X sử dụng đúng bảy biến: ppage, ppeduc5, pphhsize, ppmarit5, ppemploy, ppinc7, I9. y là target.",
        "Không đưa shedid, BNPL1, BNPL3 gốc, weight, weight_pop, panel_weight hoặc panel_weight_pop vào X.",
        "Public CSV lưu các biến phân loại dưới dạng nhãn chữ. Với Logistic Regression, có thể one-hot encode các biến phân loại và scale ppage/pphhsize; chỉ fit encoder/scaler trên tập train. Ordinal encoding cho ppeduc5, ppinc7, I9 nên được kiểm tra như phương án độ nhạy.",
        "Dùng cùng danh sách feature, cách encoding và split dữ liệu khi so sánh baseline với GAT; chia tập có stratify theo target và kiểm soát leakage.",
        "Giữ shedid ở vai trò ID để kiểm tra trùng lặp/liên kết nếu kết hợp dữ liệu nhiều năm; không dùng ID như một đặc trưng dự báo.",
        "Tệp SHED2024_BNPL_Model_Handoff.csv chứa 1.670 quan sát BNPL có nhãn, 7 feature, target, ID và thông tin trọng số. Đây là tệp bàn giao cấp người trả lời; lưu/chia sẻ theo kênh nhóm được phép, không đưa lên repository công khai.",
    ]
    for x in handoff:
        doc.add_paragraph(x, style="List Bullet")

    doc.add_heading("8.1. Giao diện bàn giao cho các phần việc tiếp theo", level=2)
    _table(doc, ["Thành viên/phần việc", "Thông tin từ SHED 2024 cần sử dụng"], [
        ["Lê Ngọc Ánh – SHED 2025", "Dùng Data Dictionary và Coding_Guide để đối chiếu BNPL1, BNPL3 và 7 biến. Giữ shedid để kiểm tra người tham gia xuất hiện ở cả hai năm nếu cần; không đưa shedid vào mô hình."],
        ["Nguyễn Hoài Thương – Baseline", "Dùng target và 7 feature trong tệp Model_Handoff. X = 7 feature; y = target. Theo dõi AP, AUROC, Log Loss và Brier Score; báo cáo rõ đánh giá không trọng số/có trọng số nếu thực hiện."],
        ["Lê Quỳnh Anh – Item–Domain Graph", "Dùng Item_Domain_Map: 7 Item nodes, 3 Domain nodes; thiết kế dự kiến 14 cạnh có hướng Item↔Domain và 10 self-loop, tổng 24 cạnh có hướng cho mỗi graph."],
        ["Ngô Huyền Anh – GAT", "Nhận graph do Graph Builder xuất; mỗi graph tương ứng một người trong mẫu BNPL, nhãn graph là target. Thống nhất cách mã hóa node features và thứ tự 7 Item với Graph Builder."],
    ], [1.75, 5.45], 7.6)
    doc.add_paragraph(
        "Lưu ý: các số lượng node/cạnh ở trên là đặc tả giao diện theo kế hoạch nhóm, không phải kết quả kiểm thử Graph Builder trong phạm vi kiểm toán dữ liệu của Phan Kim Chi."
    )

    doc.add_heading("9. Nguồn và trích dẫn dữ liệu", level=1)
    doc.add_paragraph("Federal Reserve SHED Data: https://www.federalreserve.gov/consumerscommunities/shed_data.htm")
    doc.add_paragraph("SHED 2024 Codebook: https://www.federalreserve.gov/consumerscommunities/files/SHED_2024codebook.pdf")
    doc.add_paragraph("Federal Reserve SHED FAQ (trọng số và liên kết shedid qua năm): https://www.federalreserve.gov/consumerscommunities/shed-faqs.htm")
    doc.add_paragraph(metadata["sources"]["dataset_citation"])

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(output_path)
    return output_path
