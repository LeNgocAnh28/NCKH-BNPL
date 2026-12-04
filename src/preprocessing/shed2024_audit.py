"""Reproducible audit for the 2024 SHED BNPL late-payment study.

The Federal Reserve public CSV uses human-readable labels for several categorical
variables (e.g. Yes/No), while the PDF Codebook documents numeric codes + labels.
This module accepts both representations and never modifies the source CSV.

Run from the repository root:
    python -m src.preprocessing.shed2024_audit --data data/raw/public2024.csv
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "configs" / "shed2024_audit_metadata.json"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "results" / "01_data_2024"


def load_metadata(config_path: Path = CONFIG_PATH) -> dict[str, Any]:
    if not config_path.exists():
        raise FileNotFoundError(f"Không tìm thấy metadata config: {config_path}")
    return json.loads(config_path.read_text(encoding="utf-8"))


def find_dataset(data_path: str | Path | None = None) -> Path:
    explicit = data_path or os.getenv("SHED2024_CSV")
    if explicit:
        p = Path(explicit).expanduser()
        if not p.is_absolute():
            p = PROJECT_ROOT / p
        if not p.is_file():
            raise FileNotFoundError(f"Không tìm thấy CSV: {p}")
        return p.resolve()
    candidates = [
        PROJECT_ROOT / "data" / "raw" / "public2024.csv",
        PROJECT_ROOT / "data" / "raw" / "SHED2024.csv",
        PROJECT_ROOT / "notebooks" / "01_data_2024" / "public2024.csv",
    ]
    for p in candidates:
        if p.is_file():
            return p.resolve()
    roots = [PROJECT_ROOT / "data", PROJECT_ROOT / "notebooks" / "01_data_2024"]
    matches = []
    for root in roots:
        if root.exists():
            matches += [p for p in root.rglob("*.csv") if "public2024" in p.name.lower()]
    if len(matches) == 1:
        return matches[0].resolve()
    if len(matches) > 1:
        raise FileNotFoundError("Tìm thấy nhiều CSV public2024; hãy truyền rõ --data.")
    raise FileNotFoundError(
        "Chưa tìm thấy public2024.csv. Đặt file tại data/raw/public2024.csv "
        "hoặc chạy với --data <đường_dẫn_csv>."
    )


def read_dataset(csv_path: Path) -> pd.DataFrame:
    """Read CSV while preserving the respondent ID as a string."""
    try:
        data = pd.read_csv(
            csv_path, low_memory=False, dtype={"shedid": "string", "CaseID": "string", "caseid": "string"},
            encoding="utf-8-sig"
        )
    except UnicodeDecodeError:
        data = pd.read_csv(
            csv_path, low_memory=False, dtype={"shedid": "string", "CaseID": "string", "caseid": "string"},
            encoding="latin-1"
        )
    data.columns = [str(c).strip() for c in data.columns]
    return data


def _norm_text(series: pd.Series) -> pd.Series:
    return series.astype("string").str.strip().str.casefold()


def normalize_binary(series: pd.Series) -> pd.Series:
    """Convert Yes/No labels or Codebook 1/0 values to nullable 1/0."""
    norm = _norm_text(series)
    mapping = {"yes": 1, "no": 0, "1": 1, "1.0": 1, "0": 0, "0.0": 0, "true": 1, "false": 0}
    result = norm.map(mapping)
    return pd.to_numeric(result, errors="coerce")


def _round(value: Any, digits: int = 6) -> float | None:
    if value is None or pd.isna(value):
        return None
    return round(float(value), digits)


def _binary_invalid_count(series: pd.Series) -> int:
    mapped = normalize_binary(series)
    return int((series.notna() & mapped.isna()).sum())


def _feature_valid_mask(series: pd.Series, definition: dict[str, Any]) -> pd.Series:
    """True when non-missing values match a valid numeric code or CSV label."""
    text = _norm_text(series)
    if "valid_min" in definition:
        numeric = pd.to_numeric(series, errors="coerce")
        return numeric.notna() & numeric.between(definition["valid_min"], definition["valid_max"]) & (numeric % 1 == 0)
    labels = {str(x).strip().casefold() for x in definition.get("csv_labels", [])}
    numeric = pd.to_numeric(series, errors="coerce")
    codes = {float(x) for x in definition.get("valid_codes", [])}
    # Accept both the documented numeric codes (including 1.0-style imports)
    # and the exact human-readable CSV labels.
    return text.isin(labels) | numeric.isin(codes)


def _weighted_distribution(sample: pd.DataFrame, weight_col: str) -> dict[str, Any]:
    if weight_col not in sample.columns:
        return {"weight_variable": weight_col, "available": False}
    w = pd.to_numeric(sample[weight_col], errors="coerce")
    valid = w.notna() & np.isfinite(w) & (w > 0) & sample["target"].isin([0, 1])
    work = pd.DataFrame({"target": sample.loc[valid, "target"], "weight": w.loc[valid]})
    total = float(work["weight"].sum())
    yes = float(work.loc[work.target.eq(1), "weight"].sum())
    no = float(work.loc[work.target.eq(0), "weight"].sum())
    if not total:
        return {"weight_variable": weight_col, "available": True, "valid_weight_n": int(valid.sum()), "weighted_share_target_1": None, "weighted_share_target_0": None}
    return {
        "weight_variable": weight_col,
        "available": True,
        "valid_weight_n": int(valid.sum()),
        "weighted_total": _round(total, 4),
        "weighted_target_1_total": _round(yes, 4),
        "weighted_target_0_total": _round(no, 4),
        "weighted_share_target_1": _round(yes / total, 6),
        "weighted_share_target_0": _round(no / total, 6),
    }


def _dictionary_rows(df: pd.DataFrame, metadata: dict[str, Any], quality: pd.DataFrame, id_col: str | None) -> pd.DataFrame:
    known: dict[str, dict[str, Any]] = {}
    roles: dict[str, tuple[str, str]] = {}
    for var, d in metadata["features"].items():
        known[var] = d
        roles[var] = ("Feature", d.get("domain", ""))
    for var, d in metadata["other_variables"].items():
        known[var] = d
        roles[var] = (d.get("role", "Audit/context"), "")
    qmap = {r["variable"]: r for r in quality.to_dict("records")}
    records = []
    for var in df.columns:
        d = known.get(var, {})
        role, domain = roles.get(var, ("Survey variable", ""))
        vals = df[var].dropna()
        sample_values = [] if var == id_col else [str(v) for v in vals.drop_duplicates().head(4).tolist()]
        if d.get("value_labels"):
            labels = "; ".join(f"{k}={v}" for k, v in d["value_labels"].items())
        elif d.get("valid_min") is not None:
            labels = f"[{d['valid_min']}, {d['valid_max']}]"
        else:
            labels = ""
        records.append({
            "variable_name": var,
            "description_vi": d.get("description_vi", "Chưa mô tả riêng trong phạm vi kiểm toán; tra Codebook SHED 2024"),
            "codebook_type": d.get("codebook_type", "Không xác định trong phạm vi biến nghiên cứu"),
            "python_dtype": str(df[var].dtype),
            "missing_count_full": int(df[var].isna().sum()),
            "missing_rate_full_pct": _round(df[var].isna().mean() * 100, 4),
            "unique_nonmissing": int(df[var].nunique(dropna=True)),
            "observed_examples": " | ".join(sample_values),
            "codebook_codes_and_labels": labels,
            "role": role,
            "domain": domain,
            "model_status": "Không dùng làm X" if role in {"ID", "Điều kiện lọc mẫu", "Biến mục tiêu", "Trọng số khảo sát cho phân tích cắt ngang một năm", "Trọng số ước lượng tổng thể dân số", "Trọng số phân tích panel", "Trọng số dân số cho phân tích panel", "Audit/context"} else "Feature dự kiến" if role == "Feature" else "Ngoài phạm vi 7 feature; không tự động dùng",
            "notes": d.get("notes", ""),
        })
    return pd.DataFrame(records)


def run_audit(df: pd.DataFrame, metadata: dict[str, Any] | None = None, source_path: Path | None = None) -> dict[str, Any]:
    metadata = metadata or load_metadata()
    features = metadata["features"]
    required = ["BNPL1", "BNPL3", *features.keys()]
    missing_required = [v for v in required if v not in df.columns]
    if missing_required:
        raise ValueError("CSV thiếu các cột bắt buộc: " + ", ".join(missing_required))

    n_rows, n_cols = df.shape
    id_col = next((c for c in metadata.get("id_candidates", []) if c in df.columns), None)
    if id_col:
        ids = df[id_col].astype("string").str.strip()
        id_missing = int(ids.isna().sum() + ids.eq("").fillna(False).sum())
        id_dup_rows = int(ids[ids.notna() & ids.ne("")].duplicated().sum())
        id_unique = int(ids[ids.notna() & ids.ne("")].nunique())
    else:
        id_missing = id_dup_rows = id_unique = None
    exact_dup = int(df.duplicated().sum())
    missing_by_col = df.isna().sum()
    total_cells = int(n_rows * n_cols)
    missing_cells = int(missing_by_col.sum())

    bnpl1 = normalize_binary(df["BNPL1"])
    bnpl3 = normalize_binary(df["BNPL3"])
    bnpl_yes = bnpl1.eq(1)
    bnpl_no = bnpl1.eq(0)
    bnpl_users = df.loc[bnpl_yes].copy()
    bnpl_users_target = bnpl3.loc[bnpl_yes]
    valid_target = bnpl_users_target.isin([0, 1])
    sample = bnpl_users.loc[valid_target.to_numpy()].copy()
    sample["target"] = bnpl_users_target.loc[valid_target].astype(int).to_numpy()
    n0 = int(sample["target"].eq(0).sum())
    n1 = int(sample["target"].eq(1).sum())
    n_labeled = len(sample)
    majority = max(n0, n1) if n_labeled else 0
    minority = min(n0, n1) if n_labeled else 0
    ratio = majority / minority if minority else None

    # Feature checks compare observed CSV strings OR numeric codebook values against Codebook-valid values.
    qrows = []
    for var, definition in features.items():
        s = df[var]
        s_users = bnpl_users[var]
        s_sample = sample[var]
        valid_full = _feature_valid_mask(s, definition)
        invalid_full = s.notna() & ~valid_full
        valid_users = _feature_valid_mask(s_users, definition)
        invalid_users = s_users.notna() & ~valid_users
        valid_sample = _feature_valid_mask(s_sample, definition)
        invalid_sample = s_sample.notna() & ~valid_sample
        numeric = pd.to_numeric(s, errors="coerce")
        numeric_range = ""
        observed_min = observed_max = None
        if "valid_min" in definition:
            numeric_range = f"[{definition['valid_min']}, {definition['valid_max']}]"
            observed_min = _round(numeric.min())
            observed_max = _round(numeric.max())
        else:
            numeric_range = "; ".join(definition.get("csv_labels", []))
        qrows.append({
            "variable": var,
            "description": definition["description_vi"],
            "domain": definition["domain"],
            "codebook_type": definition["codebook_type"],
            "python_dtype": str(s.dtype),
            "valid_values_or_range": numeric_range,
            "missing_full_count": int(s.isna().sum()),
            "missing_full_rate_pct": _round(s.isna().mean() * 100, 4),
            "missing_bnpl1_users_count": int(s_users.isna().sum()),
            "missing_bnpl1_users_rate_pct": _round(s_users.isna().mean() * 100 if len(s_users) else None, 4),
            "missing_labeled_sample_count": int(s_sample.isna().sum()),
            "missing_labeled_sample_rate_pct": _round(s_sample.isna().mean() * 100 if len(s_sample) else None, 4),
            "unique_values_full": int(s.nunique(dropna=True)),
            "unique_values_bnpl_users": int(s_users.nunique(dropna=True)),
            "observed_min_full": observed_min,
            "observed_max_full": observed_max,
            "invalid_values_full_count": int(invalid_full.sum()),
            "invalid_values_bnpl_users_count": int(invalid_users.sum()),
            "invalid_values_labeled_sample_count": int(invalid_sample.sum()),
            "model_type_guidance": definition.get("model_type", "Review"),
            "notes": definition.get("notes", ""),
        })
    feature_quality = pd.DataFrame(qrows)

    # All-column completeness overview.
    all_vars = pd.DataFrame({
        "variable": df.columns,
        "python_dtype": [str(df[c].dtype) for c in df.columns],
        "missing_count": [int(missing_by_col[c]) for c in df.columns],
        "missing_rate_pct": [_round(missing_by_col[c] / n_rows * 100, 4) for c in df.columns],
        "unique_nonmissing": [int(df[c].nunique(dropna=True)) for c in df.columns],
        "is_iflag_column": [str(c).endswith("_iflag") for c in df.columns],
    })

    # Survey weights: numeric summaries for full data and BNPL users.
    weight_names = ["weight", "weight_pop", "panel_weight", "panel_weight_pop"]
    weight_rows = []
    for var in weight_names:
        if var not in df.columns:
            weight_rows.append({"variable": var, "available": False})
            continue
        w = pd.to_numeric(df[var], errors="coerce")
        w_nonmiss = w.dropna()
        w_users = pd.to_numeric(bnpl_users[var], errors="coerce")
        weight_rows.append({
            "variable": var,
            "available": True,
            "missing_full_count": int(w.isna().sum()),
            "missing_full_rate_pct": _round(w.isna().mean() * 100, 4),
            "nonmissing_full_count": int(w.notna().sum()),
            "missing_bnpl_users_count": int(w_users.isna().sum()),
            "nonmissing_bnpl_users_count": int(w_users.notna().sum()),
            "zero_or_negative_full_count": int((w.notna() & (w <= 0)).sum()),
            "min": _round(w_nonmiss.min()),
            "p25": _round(w_nonmiss.quantile(.25)),
            "median": _round(w_nonmiss.median()),
            "mean": _round(w_nonmiss.mean()),
            "p75": _round(w_nonmiss.quantile(.75)),
            "max": _round(w_nonmiss.max()),
            "sum_full": _round(w_nonmiss.sum(), 4),
            "sum_bnpl_users": _round(w_users.sum(), 4),
        })
    weights = pd.DataFrame(weight_rows)

    weighted = {w: _weighted_distribution(sample, w) for w in ["weight", "weight_pop"]}
    target_weighted = weighted

    # Category frequencies for each of the seven inputs, full file and BNPL group.
    dist_rows = []
    for var in features:
        for group_name, group_df in [("Toàn bộ dataset", df), ("Người dùng BNPL", bnpl_users)]:
            vc = group_df[var].value_counts(dropna=False)
            denom = len(group_df)
            for value, count in vc.items():
                dist_rows.append({
                    "variable": var,
                    "domain": features[var]["domain"],
                    "sample_group": group_name,
                    "value": "[MISSING]" if pd.isna(value) else str(value),
                    "count": int(count),
                    "percent": _round(count / denom * 100 if denom else None, 4),
                })
    feature_distributions = pd.DataFrame(dist_rows)

    # Audit checks.
    checks: list[dict[str, str]] = []
    def add(name: str, ok: bool, detail: str, status: str | None = None) -> None:
        checks.append({"check": name, "status": status or ("PASS" if ok else "REVIEW"), "detail": detail})

    add("CSV có dữ liệu", n_rows > 0, f"Tổng {n_rows:,} dòng × {n_cols:,} cột.", "PASS" if n_rows > 0 else "FAIL")
    expected_rows = int(metadata.get("dataset_expected_rows", 0))
    add("Số bản ghi khớp Codebook", not expected_rows or n_rows == expected_rows,
        f"Thực tế {n_rows:,}; mốc tham chiếu {expected_rows:,}.")
    add("Các biến nghiên cứu tồn tại", not missing_required,
        "Đã tìm thấy BNPL1, BNPL3 và đủ 7 feature." if not missing_required else "Thiếu: " + ", ".join(missing_required),
        "PASS" if not missing_required else "FAIL")
    add("Có biến định danh", id_col is not None, f"ID được chọn: {id_col or 'không có'}.", "PASS" if id_col else "FAIL")
    if id_col:
        add("ID không thiếu", id_missing == 0, f"ID thiếu/rỗng: {id_missing:,}.")
        add("ID không trùng", id_dup_rows == 0, f"ID trùng sau lần xuất hiện đầu tiên: {id_dup_rows:,}.")
    add("Không có dòng trùng hoàn toàn", exact_dup == 0, f"Dòng trùng hoàn toàn: {exact_dup:,}.")
    bnpl1_invalid = _binary_invalid_count(df["BNPL1"])
    bnpl3_invalid_users = _binary_invalid_count(df.loc[bnpl_yes, "BNPL3"])
    bnpl3_nonuser_nonmissing = int(df.loc[bnpl_no, "BNPL3"].notna().sum())
    add("BNPL1 chỉ có giá trị Yes/No hoặc code 1/0", bnpl1_invalid == 0, f"Giá trị không nhận diện: {bnpl1_invalid:,}.")
    expected_bnpl1 = metadata.get("expected_bnpl1", {})
    n_yes, n_no = int(bnpl_yes.sum()), int(bnpl_no.sum())
    add("Tần suất BNPL1 khớp mốc Codebook", n_yes == expected_bnpl1.get("Yes") and n_no == expected_bnpl1.get("No"),
        f"CSV: Yes={n_yes:,}, No={n_no:,}; tham chiếu: Yes=1,670, No=10,625.")
    add("BNPL3 trong nhóm BNPL được mã hóa hợp lệ", bnpl3_invalid_users == 0 and int(bnpl_users_target.isna().sum()) == 0,
        f"BNPL1=Yes: BNPL3 thiếu={int(bnpl_users_target.isna().sum()):,}, giá trị lạ={bnpl3_invalid_users:,}.")
    add("BNPL3 không được gán nhãn cho người không dùng BNPL", bnpl3_nonuser_nonmissing == 0,
        f"BNPL3 có câu trả lời trong BNPL1=No: {bnpl3_nonuser_nonmissing:,}; nhóm này không được gán target=0.")
    expected_bnpl3 = metadata.get("expected_bnpl3_within_bnpl_users", {})
    add("Tần suất BNPL3 khớp mốc Codebook", int((sample.target == 0).sum()) == expected_bnpl3.get("No") and int((sample.target == 1).sum()) == expected_bnpl3.get("Yes"),
        f"CSV: No={n0:,}, Yes={n1:,}; tham chiếu: No=1,312, Yes=358.")
    add("Bảy feature không thiếu trong mẫu có nhãn", int(feature_quality["missing_labeled_sample_count"].sum()) == 0,
        f"Tổng ô thiếu trên 7 feature trong mẫu BNPL có nhãn: {int(feature_quality['missing_labeled_sample_count'].sum()):,}.")
    add("Bảy feature không có giá trị ngoài Codebook", int(feature_quality["invalid_values_full_count"].sum()) == 0,
        f"Tổng giá trị không hợp lệ trên 7 feature: {int(feature_quality['invalid_values_full_count'].sum()):,}.")
    core_weights_present = all(w in df.columns for w in ["weight", "weight_pop"])
    core_weights_ok = core_weights_present and all(int(weights.loc[weights.variable.eq(w), "missing_full_count"].iloc[0]) == 0 and int(weights.loc[weights.variable.eq(w), "zero_or_negative_full_count"].iloc[0]) == 0 for w in ["weight", "weight_pop"])
    add("Có trọng số cắt ngang hợp lệ", core_weights_ok,
        "weight và weight_pop có mặt, không thiếu và dương trên toàn mẫu." if core_weights_ok else "Kiểm tra sự tồn tại, missing và dấu của weight/weight_pop.")
    panel_note = "panel_weight và panel_weight_pop chỉ dành cho mẫu panel 2023–2024; missing được thống kê, không dùng thay trọng số cắt ngang."
    add("Tình trạng trọng số panel được ghi nhận", all(w in df.columns for w in ["panel_weight", "panel_weight_pop"]), panel_note,
        "PASS" if all(w in df.columns for w in ["panel_weight", "panel_weight_pop"]) else "REVIEW")

    statuses = {c["status"] for c in checks}
    overall_status = "FAIL" if "FAIL" in statuses else "REVIEW" if "REVIEW" in statuses else "PASS"
    total_rows_cells = n_rows * n_cols
    overview = {
        "source_file": source_path.name if source_path else "public2024.csv",
        "source_file_size_mb": _round(source_path.stat().st_size / (1024 * 1024), 3) if source_path and source_path.exists() else None,
        "rows": n_rows,
        "columns": n_cols,
        "total_cells": total_rows_cells,
        "missing_cells_total": missing_cells,
        "missing_cells_rate_pct": _round(missing_cells / total_rows_cells * 100, 4),
        "columns_with_any_missing": int((missing_by_col > 0).sum()),
        "columns_without_missing": int((missing_by_col == 0).sum()),
        "python_dtype_counts": df.dtypes.astype(str).value_counts().to_dict(),
        "iflag_columns": int(sum(str(c).endswith("_iflag") for c in df.columns)),
        "id_variable": id_col,
        "id_unique_count": id_unique,
        "id_missing_count": id_missing,
        "id_duplicate_rows": id_dup_rows,
        "exact_duplicate_rows": exact_dup,
        "overall_audit_status": overall_status,
    }
    bnpl_stats = {
        "all_respondents": n_rows,
        "bnpl1_yes": n_yes,
        "bnpl1_no": n_no,
        "bnpl1_missing": int(bnpl1.isna().sum()),
        "bnpl1_invalid": bnpl1_invalid,
        "bnpl3_missing_full": int(df["BNPL3"].isna().sum()),
        "bnpl3_missing_among_nonusers_structural": int(df.loc[bnpl_no, "BNPL3"].isna().sum()),
        "bnpl3_nonmissing_among_nonusers": bnpl3_nonuser_nonmissing,
        "bnpl3_missing_among_bnpl_users": int(bnpl_users_target.isna().sum()),
        "bnpl3_invalid_among_bnpl_users": bnpl3_invalid_users,
        "labeled_bnpl_sample": n_labeled,
        "target_0_count": n0,
        "target_1_count": n1,
        "target_0_share_unweighted": _round(n0 / n_labeled if n_labeled else None, 6),
        "target_1_share_unweighted": _round(n1 / n_labeled if n_labeled else None, 6),
        "majority_to_minority_ratio": _round(ratio, 6),
        "target_weighted_distribution": target_weighted,
        "structural_missing_note": "BNPL3 thiếu ở BNPL1=No là thiếu theo luồng câu hỏi; không gán các trường hợp này thành target=0.",
    }
    dictionary = _dictionary_rows(df, metadata, feature_quality, id_col)
    return {
        "metadata": metadata,
        "overview": overview,
        "bnpl": bnpl_stats,
        "feature_quality": feature_quality,
        "all_variables_quality": all_vars,
        "weights": weights,
        "feature_distributions": feature_distributions,
        "checks": pd.DataFrame(checks),
        "dictionary": dictionary,
        "model_sample": sample,
        "source_path": str(source_path) if source_path else None,
    }




def _write_formatted_workbook(path: Path, sheets: dict[str, pd.DataFrame]) -> None:
    """Write readable multi-sheet Excel workbooks with wrapped text and fitted row heights."""
    path.parent.mkdir(parents=True, exist_ok=True)
    width_overrides = {
        "BNPL_Statistics": [38, 16, 16, 48],
        "Feature_Quality": [15, 40, 22, 17, 42, 17, 18, 18, 18, 22, 28],
        "Model_Handoff": [22, 30, 76],
        "Research_Variables": [16, 42, 32, 16, 16, 18, 18, 42, 62, 24, 22, 26, 58],
        "Item_Domain_Map": [24, 16, 48, 30, 34],
        "Coding_Guide": [16, 16, 60, 56],
        "Survey_Weights": [20, 12, 14, 14, 16, 16, 16, 18, 14, 14, 14, 14, 14, 14, 18, 18],
        "Sources": [26, 66, 54],
    }
    with pd.ExcelWriter(path, engine="xlsxwriter") as writer:
        workbook = writer.book
        header_fmt = workbook.add_format({
            "bold": True, "font_color": "#FFFFFF", "bg_color": "#17365D",
            "text_wrap": True, "valign": "vcenter", "border": 1,
        })
        body_fmt = workbook.add_format({"text_wrap": True, "valign": "top", "border": 1})
        integer_fmt = workbook.add_format({"num_format": "#,##0", "valign": "top", "border": 1})
        decimal_fmt = workbook.add_format({"num_format": "#,##0.0000", "valign": "top", "border": 1})
        percentage_fmt = workbook.add_format({"num_format": "0.00", "valign": "top", "border": 1})
        for sheet_name, frame in sheets.items():
            safe = sheet_name[:31]
            out = frame.copy()
            out.to_excel(writer, sheet_name=safe, index=False, startrow=0)
            ws = writer.sheets[safe]
            ws.freeze_panes(1, 0)
            if len(out.columns):
                ws.autofilter(0, 0, max(len(out), 1), len(out.columns) - 1)
            ws.set_row(0, 42, header_fmt)
            overrides = width_overrides.get(safe, [])
            widths: list[float] = []
            for col_idx, col_name in enumerate(out.columns):
                values = out[col_name].head(150).fillna("").astype(str).tolist()
                width = overrides[col_idx] if col_idx < len(overrides) else max([len(str(col_name))] + [min(len(v), 60) for v in values]) + 2
                width = min(max(float(width), 12), 80)
                widths.append(width)
                if pd.api.types.is_integer_dtype(out[col_name]):
                    fmt = integer_fmt
                elif pd.api.types.is_numeric_dtype(out[col_name]):
                    name_lower = str(col_name).lower()
                    fmt = percentage_fmt if ("rate" in name_lower or "pct" in name_lower or "tỷ lệ" in name_lower or "share" in name_lower) else decimal_fmt
                else:
                    fmt = body_fmt
                ws.set_column(col_idx, col_idx, width, fmt)
            # Keep counts as integers in the BNPL summary; the class ratio is decimal.
            if safe == "BNPL_Statistics":
                ws.set_column(1, 1, widths[1], integer_fmt)
                ws.write_number(8, 1, float(out.iloc[7, 1]), decimal_fmt)
            # XlsxWriter wraps text but does not auto-fit row height. Estimate row height
            # so long coding labels and handoff instructions remain visible after rerun.
            for row_idx, row in enumerate(out.itertuples(index=False, name=None), start=1):
                max_lines = 1
                for col_idx, value in enumerate(row):
                    if value is None or (isinstance(value, float) and math.isnan(value)):
                        continue
                    text = str(value)
                    approx_chars_per_line = max(widths[col_idx] * 0.92, 10)
                    lines = max(1, math.ceil(len(text) / approx_chars_per_line))
                    max_lines = max(max_lines, min(lines, 6))
                ws.set_row(row_idx, min(max(20, 15 * max_lines + 4), 94))


def export_excel_workbooks(results: dict[str, Any], output_dir: Path) -> dict[str, Path]:
    """Create the two required deliverable workbooks from the current audit run."""
    tables_dir = output_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    metadata = results["metadata"]
    bnpl = results["bnpl"]
    overview = results["overview"]
    dictionary = results["dictionary"].copy()
    quality = results["feature_quality"].copy()
    weights = results["weights"].copy()
    checks = results["checks"].copy()
    distributions = results["feature_distributions"].copy()

    # The all-variable dictionary is technical for variables outside the research scope;
    # the research tab gives detailed, Codebook-backed definitions for the variables used.
    research_names = [
        metadata.get("id_candidates", ["shedid"])[0], "BNPL1", "BNPL3",
        *metadata["features"].keys(), "weight", "weight_pop", "panel_weight", "panel_weight_pop",
    ]
    research_dictionary = dictionary[dictionary["variable_name"].isin(research_names)].copy()
    research_dictionary["variable_order"] = research_dictionary["variable_name"].map(
        {name: i for i, name in enumerate(research_names)}
    )
    research_dictionary = research_dictionary.sort_values("variable_order").drop(columns="variable_order")

    domain_rows = []
    for domain, variables in metadata.get("domains", {}).items():
        for variable in variables:
            definition = metadata["features"][variable]
            domain_rows.append({
                "Domain": domain,
                "Item_node": variable,
                "Ý nghĩa": definition["description_vi"],
                "Kiểu/biểu diễn gợi ý": definition.get("model_type", "Review"),
                "Kiểu CSV thực tế": definition.get("csv_type_expected", ""),
            })
    domain_map = pd.DataFrame(domain_rows)

    coding_rows = []
    for variable, definition in metadata.get("other_variables", {}).items():
        for code, label in definition.get("value_labels", {}).items():
            coding_rows.append({"variable": variable, "Codebook_code": code, "CSV_label_or_valid_value": label,
                                "description": definition.get("description_vi", "")})
    for variable, definition in metadata["features"].items():
        labels = definition.get("value_labels", {})
        if labels:
            for code, label in labels.items():
                coding_rows.append({"variable": variable, "Codebook_code": code, "CSV_label_or_valid_value": label,
                                    "description": definition["description_vi"]})
        else:
            value_range = ""
            if "valid_min" in definition:
                value_range = f"{definition['valid_min']}–{definition['valid_max']}"
            coding_rows.append({"variable": variable, "Codebook_code": value_range,
                                "CSV_label_or_valid_value": "Giá trị số hợp lệ trong public CSV",
                                "description": definition["description_vi"]})

    target_1 = bnpl["target_1_count"]
    target_0 = bnpl["target_0_count"]
    handoff_rows = [
        ["Đối tượng", "Điều kiện lọc", "Chỉ giữ BNPL1 = Yes (Codebook code 1)."],
        ["Nhãn", "target = 1", "BNPL3 = Yes (Codebook code 1): từng chậm thanh toán."],
        ["Nhãn", "target = 0", "BNPL3 = No (Codebook code 0): chưa từng chậm thanh toán."],
        ["Quy mô", "Số quan sát có nhãn", f"{bnpl['labeled_bnpl_sample']:,} người; target=0: {target_0:,}; target=1: {target_1:,}."],
        ["X", "7 biến đầu vào", ", ".join(metadata["features"].keys())],
        ["ID", "shedid", "Giữ làm khóa định danh/đối chiếu năm; không đưa vào X."],
        ["Không dùng làm X", "BNPL1, BNPL3", "BNPL1 là điều kiện lọc; BNPL3 là nguồn tạo target."],
        ["Không dùng làm X", "weight, weight_pop, panel_weight, panel_weight_pop", "Giữ riêng cho phân tích/đánh giá có trọng số khi phù hợp."],
        ["Encoding baseline", "Khởi đầu an toàn", "One-hot các biến phân loại; scale ppage và pphhsize bằng thống kê fit trên tập train. Có thể kiểm tra ordinal encoding cho ppeduc5, ppinc7, I9 như phân tích độ nhạy."],
        ["Tránh leakage", "Quy trình", "Chia train/validation/test có stratify theo target; chỉ fit encoder/scaler trên train; áp dụng cùng split và quy tắc encoding cho baseline và GAT."],
        ["Graph Builder", "Item nodes", "7 Item nodes theo thứ tự: ppage, ppeduc5, pphhsize, ppmarit5, ppemploy, ppinc7, I9."],
        ["Graph Builder", "Domain nodes", "3 Domain nodes: Nhân khẩu học; Nguồn lực kinh tế; Biến động thu nhập."],
        ["Graph Builder", "Cấu trúc cạnh kỳ vọng", "14 cạnh có hướng Item↔Domain (7 cặp hai chiều) + 10 self-loop = 24 cạnh có hướng/đồ thị."],
        ["GAT", "Nhãn đồ thị", "Mỗi đồ thị tương ứng một người BNPL; nhãn đồ thị là target của người đó."],
        ["GAT", "Đầu vào", "Graph Builder cần xuất node features cùng edge_index; thống nhất dimension/encoding với thành viên phụ trách GAT."],
        ["SHED 2025", "Liên kết năm", "Giữ shedid để kiểm tra overlap respondent nếu dùng cả hai năm; không dùng shedid làm feature dự báo."],
        ["Missing", "BNPL3 ở nhóm không dùng", f"{bnpl['bnpl3_missing_among_nonusers_structural']:,} missing có cấu trúc do không thuộc nhóm được hỏi; không gán target=0."],
    ]
    handoff_sheet = pd.DataFrame(handoff_rows, columns=["Hạng mục", "Thành phần", "Quy tắc bàn giao / ghi chú"])
    sources = pd.DataFrame([
        {"Nguồn": "SHED Data page", "URL": metadata["sources"]["data_page"], "Sử dụng": "Trang tải dataset và Codebook."},
        {"Nguồn": "SHED 2024 Codebook", "URL": metadata["sources"]["codebook"], "Sử dụng": "Định nghĩa biến, value labels và trọng số."},
        {"Nguồn": "Dataset citation", "URL": "https://doi.org/10.17016/datasets.002", "Sử dụng": metadata["sources"]["dataset_citation"]},
        {"Nguồn": "Federal Reserve SHED FAQ", "URL": "https://www.federalreserve.gov/consumerscommunities/shed-faqs.htm", "Sử dụng": "Giải thích trọng số và cách dùng shedid liên kết người trả lời qua các năm."},
    ])
    all_variables = dictionary.copy()
    data_dictionary_path = tables_dir / "Data_Dictionary_2024.xlsx"
    _write_formatted_workbook(data_dictionary_path, {
        "All_Variables": all_variables,
        "Research_Variables": research_dictionary,
        "Item_Domain_Map": domain_map,
        "Coding_Guide": pd.DataFrame(coding_rows),
        "Survey_Weights": weights,
        "Model_Handoff": handoff_sheet,
        "Sources": sources,
    })

    overview_rows = []
    for key, value in overview.items():
        if key == "python_dtype_counts":
            value = "; ".join(f"{k}: {v}" for k, v in value.items())
        overview_rows.append({"Chỉ tiêu": key, "Giá trị": value})
    weighted_rows = []
    for weight_name, wd in bnpl["target_weighted_distribution"].items():
        for metric, value in wd.items():
            weighted_rows.append({"Trọng số": weight_name, "Chỉ tiêu": metric, "Giá trị": value})
    bnpl_rows = [
        {"Chỉ tiêu": "Tổng số người khảo sát", "Số lượng": bnpl["all_respondents"], "Tỷ lệ (%)": 100.0, "Ghi chú": "Toàn bộ dataset."},
        {"Chỉ tiêu": "BNPL1 = No", "Số lượng": bnpl["bnpl1_no"], "Tỷ lệ (%)": bnpl["bnpl1_no"] / bnpl["all_respondents"] * 100, "Ghi chú": "Không dùng BNPL; không gán target=0."},
        {"Chỉ tiêu": "BNPL1 = Yes", "Số lượng": bnpl["bnpl1_yes"], "Tỷ lệ (%)": bnpl["bnpl1_yes"] / bnpl["all_respondents"] * 100, "Ghi chú": "Mẫu nghiên cứu BNPL."},
        {"Chỉ tiêu": "BNPL3 missing toàn dataset", "Số lượng": bnpl["bnpl3_missing_full"], "Tỷ lệ (%)": bnpl["bnpl3_missing_full"] / bnpl["all_respondents"] * 100, "Ghi chú": "Thiếu có cấu trúc ở người BNPL1=No."},
        {"Chỉ tiêu": "BNPL3 missing trong BNPL1=Yes", "Số lượng": bnpl["bnpl3_missing_among_bnpl_users"], "Tỷ lệ (%)": 0.0, "Ghi chú": "Không thiếu nhãn trong mẫu BNPL."},
        {"Chỉ tiêu": "BNPL3 = No / target=0", "Số lượng": target_0, "Tỷ lệ (%)": bnpl["target_0_share_unweighted"] * 100, "Ghi chú": "Chưa từng chậm thanh toán."},
        {"Chỉ tiêu": "BNPL3 = Yes / target=1", "Số lượng": target_1, "Tỷ lệ (%)": bnpl["target_1_share_unweighted"] * 100, "Ghi chú": "Từng chậm thanh toán."},
        {"Chỉ tiêu": "Tỷ số lớp đa số/thiểu số", "Số lượng": bnpl["majority_to_minority_ratio"], "Tỷ lệ (%)": None, "Ghi chú": "Tính trên tần suất không trọng số."},
    ]
    for row in weighted_rows:
        if row["Chỉ tiêu"] in {"weighted_share_target_0", "weighted_share_target_1"}:
            bnpl_rows.append({"Chỉ tiêu": f"{row['Chỉ tiêu']} ({row['Trọng số']})", "Số lượng": None,
                              "Tỷ lệ (%)": float(row["Giá trị"]) * 100 if row["Giá trị"] is not None else None,
                              "Ghi chú": "Tỷ lệ có trọng số khảo sát."})
    sample_stats_path = tables_dir / "Sample_Statistics_2024.xlsx"
    # Keep the Excel view concise enough to read without horizontal scrolling through
    # every diagnostic field; the complete 21-column audit remains available in CSV.
    quality_excel_columns = [
        "variable", "description", "domain", "python_dtype", "valid_values_or_range",
        "missing_full_count", "missing_full_rate_pct",
        "missing_labeled_sample_count", "missing_labeled_sample_rate_pct",
        "invalid_values_labeled_sample_count", "model_type_guidance",
    ]
    quality_excel = quality[[c for c in quality_excel_columns if c in quality.columns]].copy()
    quality_excel = quality_excel.rename(columns={
        "variable": "Biến",
        "description": "Ý nghĩa",
        "domain": "Domain",
        "python_dtype": "Kiểu CSV/Python",
        "valid_values_or_range": "Miền/nhãn hợp lệ",
        "missing_full_count": "Missing toàn mẫu (n)",
        "missing_full_rate_pct": "Missing toàn mẫu (%)",
        "missing_labeled_sample_count": "Missing mẫu BNPL (n)",
        "missing_labeled_sample_rate_pct": "Missing mẫu BNPL (%)",
        "invalid_values_labeled_sample_count": "Ngoài miền mẫu BNPL (n)",
        "model_type_guidance": "Gợi ý biểu diễn mô hình",
    })
    _write_formatted_workbook(sample_stats_path, {
        "Dataset_Overview": pd.DataFrame(overview_rows),
        "BNPL_Statistics": pd.DataFrame(bnpl_rows),
        "Feature_Quality": quality_excel,
        "Survey_Weights": weights,
        "Audit_Checklist": checks,
        "Feature_Distributions": distributions,
    })
    return {"data_dictionary_xlsx": data_dictionary_path, "sample_statistics_xlsx": sample_stats_path}


def export_results(results: dict[str, Any], output_dir: Path = DEFAULT_OUTPUT_DIR) -> dict[str, Path]:
    tables = output_dir / "tables"
    figures = output_dir / "figures"
    reports = output_dir / "reports"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    names = {
        "all_variables_quality": "All_Variables_Quality_SHED2024.csv",
        "feature_quality": "Feature_Quality_SHED2024.csv",
        "weights": "Survey_Weight_Statistics_SHED2024.csv",
        "feature_distributions": "Feature_Distributions_SHED2024.csv",
        "checks": "Audit_Checklist_SHED2024.csv",
        "dictionary": "Data_Dictionary_SHED2024.csv",
    }
    outputs: dict[str, Path] = {}
    for key, filename in names.items():
        p = tables / filename
        results[key].to_csv(p, index=False, encoding="utf-8-sig")
        outputs[key] = p

    # Compact sample table with target and all fields needed by downstream model/audit.
    sample_cols = [results["metadata"].get("id_candidates", ["shedid"])[0], "BNPL1", "BNPL3", "target", *results["metadata"]["features"].keys(), "weight", "weight_pop", "panel_weight", "panel_weight_pop"]
    sample_cols = [c for c in sample_cols if c in results["model_sample"].columns]
    handoff_path = tables / "SHED2024_BNPL_Model_Handoff.csv"
    results["model_sample"][sample_cols].to_csv(handoff_path, index=False, encoding="utf-8-sig")
    outputs["model_handoff"] = handoff_path

    summary_rows = []
    for section in ["overview", "bnpl"]:
        for key, value in results[section].items():
            if key == "target_weighted_distribution":
                continue
            summary_rows.append({"section": section, "metric": key, "value": json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value})
    summary_path = tables / "SHED2024_Audit_Summary.csv"
    pd.DataFrame(summary_rows).to_csv(summary_path, index=False, encoding="utf-8-sig")
    outputs["summary"] = summary_path

    json_path = output_dir / "SHED2024_Audit_Run.json"
    serializable = {
        "overview": results["overview"],
        "bnpl": results["bnpl"],
        "weights": results["weights"].replace({np.nan: None}).to_dict("records"),
        "checks": results["checks"].to_dict("records"),
        "feature_quality": results["feature_quality"].replace({np.nan: None}).to_dict("records"),
        "source_file": Path(results["source_path"]).name if results.get("source_path") else None,
    }
    json_path.write_text(json.dumps(serializable, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    outputs["json"] = json_path

    try:
        import matplotlib.pyplot as plt
        bnpl = results["bnpl"]
        fig, ax = plt.subplots(figsize=(7.2, 4.2))
        ax.bar(["Chưa từng chậm (0)", "Từng chậm (1)"], [bnpl["target_0_count"], bnpl["target_1_count"]])
        ax.set_title("SHED 2024 – Phân bố nhãn BNPL trong mẫu người dùng")
        ax.set_ylabel("Số người (không trọng số)")
        for i, val in enumerate([bnpl["target_0_count"], bnpl["target_1_count"]]):
            ax.text(i, val, f"{val:,}", ha="center", va="bottom")
        fig.tight_layout()
        p = figures / "BNPL_Target_Distribution_SHED2024.png"
        fig.savefig(p, dpi=180, bbox_inches="tight")
        plt.close(fig)
        outputs["target_figure"] = p

        q = results["feature_quality"]
        fig, ax = plt.subplots(figsize=(7.2, 4.2))
        ax.bar(q["variable"], q["missing_labeled_sample_count"])
        ax.set_title("Missing của 7 feature trong mẫu BNPL có nhãn")
        ax.set_ylabel("Số giá trị thiếu")
        fig.tight_layout()
        p = figures / "Feature_Missingness_SHED2024.png"
        fig.savefig(p, dpi=180, bbox_inches="tight")
        plt.close(fig)
        outputs["feature_missing_figure"] = p
    except ImportError:
        pass

    # Generate report if python-docx is installed.
    try:
        from src.preprocessing.shed2024_report import create_report
        report_path = reports / "Bao_cao_kiem_toan_du_lieu_SHED_2024.docx"
        create_report(results, report_path)
        outputs["report"] = report_path
    except ImportError as exc:
        print(f"Không sinh được DOCX vì thiếu thư viện: {exc}")

    try:
        outputs.update(export_excel_workbooks(results, output_dir))
    except ImportError as exc:
        print(f"Không sinh được XLSX vì thiếu thư viện: {exc}. Hãy cài XlsxWriter.")
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Kiểm toán dữ liệu SHED 2024 cho nghiên cứu BNPL.")
    parser.add_argument("--data", default=None, help="Đường dẫn CSV public2024.csv")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT_DIR), help="Thư mục xuất kết quả")
    args = parser.parse_args()
    path = find_dataset(args.data)
    data = read_dataset(path)
    result = run_audit(data, source_path=path)
    outputs = export_results(result, Path(args.output))
    print("\n=== SHED 2024 AUDIT ===")
    print(f"CSV: {path}")
    print(f"Shape: {data.shape[0]:,} rows × {data.shape[1]:,} columns")
    print(f"Overall status: {result['overview']['overall_audit_status']}")
    print(f"BNPL users: {result['bnpl']['bnpl1_yes']:,}; late={result['bnpl']['target_1_count']:,}; not late={result['bnpl']['target_0_count']:,}")
    print("Outputs:")
    for name, out in outputs.items():
        print(f"  {name}: {out}")


if __name__ == "__main__":
    main()
