"""Train a graph-level GAT classifier on the SHED 2024 BNPL Item-Domain graphs.

Run from the project root (recommended):
    python train_gat.py

Optional:
    python train_gat.py --epochs 300 --batch-size 32 --seed 42
    python train_gat.py --dataset results/04_graph_builder/tables/graph_dataset.pt

Expected graph format:
    - one PyTorch Geometric Data object per BNPL respondent
    - x: [10, 23]
    - edge_index: [2, 24]
    - y: [1], with values 0 or 1
    - node indices 7, 8, 9 are Domain nodes D1, D2, D3

The script does not modify the source graph dataset. It creates model checkpoints,
metrics, split indices, training history, and test predictions under results/05_gat/.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from sklearn.model_selection import train_test_split

from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GATConv


# -----------------------------
# Project and graph specification
# -----------------------------

EXPECTED_NODES = 10
EXPECTED_FEATURES = 23
EXPECTED_EDGES = 24

DOMAIN_NODE_IDS = (7, 8, 9)

DEFAULT_DATASET_RELATIVE = Path(
    "results/04_graph_builder/tables/graph_dataset.pt"
)

DEFAULT_OUTPUT_RELATIVE = Path("results/05_gat")


# Seven Item-Domain links:
# I1-I4 -> D1
# I5-I6 -> D2
# I7 -> D3

ITEM_DOMAIN_PAIRS = (
    (0, 7),
    (1, 7),
    (2, 7),
    (3, 7),
    (4, 8),
    (5, 8),
    (6, 9),
)

EXPECTED_EDGE_SET = {
    edge
    for item_id, domain_id in ITEM_DOMAIN_PAIRS
    for edge in (
        (item_id, domain_id),
        (domain_id, item_id),
    )
}

EXPECTED_EDGE_SET.update(
    (node_id, node_id)
    for node_id in range(EXPECTED_NODES)
)


# -----------------------------
# Reproducibility and paths
# -----------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def find_project_root(
    explicit_root: str | None = None
) -> Path:

    """Find the project folder containing results/04_graph_builder/..."""

    if explicit_root:

        root = Path(explicit_root).expanduser().resolve()

        expected = root / DEFAULT_DATASET_RELATIVE

        if not expected.is_file():

            raise FileNotFoundError(
                f"Không tìm thấy dataset tại {expected}. "
                "Hãy kiểm tra --project-root hoặc dùng --dataset."
            )

        return root

    search_starts = [
        Path.cwd().resolve(),
        Path(__file__).resolve().parent,
    ]

    seen: set[Path] = set()

    for start in search_starts:

        for candidate in (start, *start.parents):

            if candidate in seen:
                continue

            seen.add(candidate)

            if (candidate / DEFAULT_DATASET_RELATIVE).is_file():
                return candidate

    raise FileNotFoundError(
        "Không tìm thấy results/04_graph_builder/tables/graph_dataset.pt. "
        "Hãy chạy script từ thư mục dự án hoặc truyền --dataset / --project-root."
    )


def resolve_path(
    value: str | None,
    root: Path,
    default_relative: Path
) -> Path:

    if value is None:
        return root / default_relative

    path = Path(value).expanduser()

    if path.is_absolute():
        return path.resolve()

    return (root / path).resolve()


# -----------------------------
# Dataset loading and validation
# -----------------------------

def load_graph_dataset(dataset_path: Path) -> list[Data]:

    if not dataset_path.is_file():
        raise FileNotFoundError(
            f"Không tìm thấy graph dataset: {dataset_path}"
        )

    # weights_only=False is needed because this file contains PyG Data objects.

    try:

        dataset = torch.load(
            dataset_path,
            map_location="cpu",
            weights_only=False,
        )

    except TypeError:

        # Compatibility with older PyTorch releases.

        dataset = torch.load(
            dataset_path,
            map_location="cpu"
        )

    if not isinstance(dataset, (list, tuple)):

        raise TypeError(
            "graph_dataset.pt phải chứa list/tuple các đối tượng "
            "PyTorch Geometric Data. "
            f"Kiểu nhận được: {type(dataset).__name__}"
        )

    if len(dataset) < 20:

        raise ValueError(
            f"Dataset chỉ có {len(dataset)} đồ thị; "
            "số lượng quá ít để chia train/validation/test."
        )

    checked: list[Data] = []

    for index, graph in enumerate(dataset):

        if not isinstance(graph, Data):

            raise TypeError(
                f"Phần tử {index} không phải "
                "torch_geometric.data.Data: "
                f"{type(graph).__name__}"
            )

        if (
            graph.x is None
            or tuple(graph.x.shape)
            != (EXPECTED_NODES, EXPECTED_FEATURES)
        ):

            shape = (
                None
                if graph.x is None
                else tuple(graph.x.shape)
            )

            raise ValueError(
                f"Graph {index}: x phải có shape (10, 23), "
                f"nhận được {shape}."
            )

        if (
            graph.edge_index is None
            or tuple(graph.edge_index.shape)
            != (2, EXPECTED_EDGES)
        ):

            shape = (
                None
                if graph.edge_index is None
                else tuple(graph.edge_index.shape)
            )

            raise ValueError(
                f"Graph {index}: edge_index phải có "
                f"shape (2, 24), nhận được {shape}."
            )

        if graph.y is None or graph.y.numel() != 1:

            raise ValueError(
                f"Graph {index}: y phải chứa đúng một nhãn đồ thị."
            )

        if not torch.isfinite(graph.x).all().item():

            raise ValueError(
                f"Graph {index}: x chứa NaN hoặc Inf."
            )

        label = int(graph.y.view(-1)[0].item())

        if label not in (0, 1):

            raise ValueError(
                f"Graph {index}: nhãn phải là 0 hoặc 1, "
                f"nhận được {label}."
            )

        edge_list = [
            tuple(map(int, edge))
            for edge in graph.edge_index.t().tolist()
        ]

        if (
            len(set(edge_list)) != EXPECTED_EDGES
            or set(edge_list) != EXPECTED_EDGE_SET
        ):

            raise ValueError(
                f"Graph {index}: edge_index không khớp cấu trúc "
                "Item-Domain đã định nghĩa "
                "(7 cặp hai chiều + 10 self-loop). "
                "Không tiếp tục train để tránh dùng sai graph."
            )

        # Clone to avoid in-place changes to the loaded source objects.

        checked.append(
            Data(
                x=graph.x.detach().clone().to(
                    dtype=torch.float32
                ),

                edge_index=graph.edge_index.detach().clone().to(
                    dtype=torch.long
                ),

                y=graph.y.detach().clone().view(1).to(
                    dtype=torch.long
                ),
            )
        )

    return checked


def get_labels(dataset: list[Data]) -> np.ndarray:

    return np.asarray(
        [
            int(graph.y.item())
            for graph in dataset
        ],
        dtype=np.int64
    )


def print_dataset_summary(
    dataset: list[Data],
    dataset_path: Path
) -> None:

    labels = get_labels(dataset)

    counts = np.bincount(
        labels,
        minlength=2
    )

    print("\n========== DATASET SUMMARY ==========")

    print(f"Dataset: {dataset_path}")

    print(f"Số đồ thị: {len(dataset):,}")

    print(
        f"Mỗi đồ thị: {EXPECTED_NODES} nodes, "
        f"{EXPECTED_EDGES} edges, "
        f"{EXPECTED_FEATURES} features/node"
    )

    print(
        f"Target 0 (chưa từng chậm): "
        f"{counts[0]:,} ({counts[0] / len(dataset):.2%})"
    )

    print(
        f"Target 1 (từng chậm):      "
        f"{counts[1]:,} ({counts[1] / len(dataset):.2%})"
    )

    print(
        f"Tỷ lệ lớp đa số/thiểu số: "
        f"{counts.max() / counts.min():.2f}:1"
    )


# -----------------------------
# Stratified train/validation/test split
# -----------------------------

def make_splits(
    labels: np.ndarray,
    seed: int,
    train_ratio: float = 0.70,
    validation_ratio: float = 0.15,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:

    if not (
        0 < train_ratio < 1
        and 0 < validation_ratio < 1
    ):

        raise ValueError(
            "Tỷ lệ train và validation phải nằm trong khoảng (0, 1)."
        )

    if train_ratio + validation_ratio >= 1:

        raise ValueError(
            "Tổng tỷ lệ train + validation phải nhỏ hơn 1."
        )

    all_indices = np.arange(len(labels))

    train_idx, remainder_idx = train_test_split(
        all_indices,
        test_size=(1.0 - train_ratio),
        random_state=seed,
        stratify=labels,
    )

    validation_fraction_of_remainder = (
        validation_ratio / (1.0 - train_ratio)
    )

    val_idx, test_idx = train_test_split(
        remainder_idx,
        test_size=(
            1.0 - validation_fraction_of_remainder
        ),
        random_state=seed,
        stratify=labels[remainder_idx],
    )

    # Defensive checks: no overlap and all records are assigned exactly once.

    train_set, val_set, test_set = map(
        set,
        (train_idx, val_idx, test_idx)
    )

    if (
        train_set & val_set
        or train_set & test_set
        or val_set & test_set
    ):

        raise RuntimeError(
            "Phát hiện trùng chỉ số giữa các tập dữ liệu."
        )

    if len(train_set | val_set | test_set) != len(labels):

        raise RuntimeError(
            "Có graph chưa được phân vào train/validation/test."
        )

    return train_idx, val_idx, test_idx


def print_split_summary(
    labels: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
) -> None:

    print("\n========== STRATIFIED DATA SPLIT ==========")

    for name, indices in (
        ("Train", train_idx),
        ("Validation", val_idx),
        ("Test", test_idx)
    ):

        counts = np.bincount(
            labels[indices],
            minlength=2
        )

        print(
            f"{name:10s}: n={len(indices):4d} | "
            f"class 0={counts[0]:4d} | "
            f"class 1={counts[1]:4d}"
        )


# -----------------------------
# GAT graph classifier
# -----------------------------

class ItemDomainGAT(nn.Module):

    """Two GAT layers followed by mean pooling over D1, D2, and D3."""

    def __init__(
        self,
        in_channels: int = EXPECTED_FEATURES,
        hidden_channels: int = 16,
        graph_channels: int = 32,
        heads: int = 4,
        dropout: float = 0.20,
    ) -> None:

        super().__init__()

        self.dropout = dropout

        # The graph builder already inserts one self-loop for each node.
        # Disable automatic self-loop insertion to avoid duplicating them.

        self.gat1 = GATConv(
            in_channels=in_channels,
            out_channels=hidden_channels,
            heads=heads,
            concat=True,
            dropout=dropout,
            add_self_loops=False,
        )

        self.gat2 = GATConv(
            in_channels=hidden_channels * heads,
            out_channels=graph_channels,
            heads=heads,
            concat=False,
            dropout=dropout,
            add_self_loops=False,
        )

        self.classifier = nn.Sequential(

            nn.Linear(
                graph_channels,
                graph_channels // 2
            ),

            nn.ReLU(),

            nn.Dropout(dropout),

            nn.Linear(
                graph_channels // 2,
                2
            ),
        )

    def forward(self, batch: Any) -> torch.Tensor:

        x = batch.x

        edge_index = batch.edge_index

        x = self.gat1(
            x,
            edge_index
        )

        x = F.elu(x)

        x = F.dropout(
            x,
            p=self.dropout,
            training=self.training
        )

        x = self.gat2(
            x,
            edge_index
        )

        x = F.elu(x)

        # PyG Batch.ptr gives each graph's starting node offset.
        # This pools local Domain nodes 7, 8, 9 separately for every graph.

        if (
            not hasattr(batch, "ptr")
            or batch.ptr.numel() != batch.num_graphs + 1
        ):

            raise RuntimeError(
                "Batch thiếu ptr hợp lệ để thực hiện Domain Pooling."
            )

        domain_local_ids = torch.tensor(
            DOMAIN_NODE_IDS,
            dtype=torch.long,
            device=x.device
        )

        domain_global_ids = (
            batch.ptr[:-1].view(-1, 1)
            + domain_local_ids.view(1, -1)
        ).reshape(-1)

        domain_embeddings = x[
            domain_global_ids
        ].view(
            batch.num_graphs,
            len(DOMAIN_NODE_IDS),
            -1
        )

        graph_embeddings = domain_embeddings.mean(
            dim=1
        )

        return self.classifier(
            graph_embeddings
        )


# -----------------------------
# Training and evaluation utilities
# -----------------------------

def safe_roc_auc(
    y_true: np.ndarray,
    probabilities: np.ndarray
) -> float | None:

    if np.unique(y_true).size < 2:
        return None

    return float(
        roc_auc_score(
            y_true,
            probabilities
        )
    )


def compute_metrics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:

    predictions = (
        probabilities >= threshold
    ).astype(np.int64)

    cm = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    )

    try:

        ap = float(
            average_precision_score(
                y_true,
                probabilities
            )
        )

    except ValueError:

        ap = None

    return {

        "threshold": float(threshold),

        "n": int(len(y_true)),

        "accuracy": float(
            accuracy_score(
                y_true,
                predictions
            )
        ),

        "precision_class_1": float(
            precision_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),

        "recall_class_1": float(
            recall_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),

        "f1_class_1": float(
            f1_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),

        "roc_auc": safe_roc_auc(
            y_true,
            probabilities
        ),

        "average_precision": ap,

        "confusion_matrix_labels_0_1": cm.tolist(),
    }


def choose_threshold_by_validation_f1(
    y_true: np.ndarray,
    probabilities: np.ndarray,
) -> float:

    """Choose a decision threshold on validation only; never inspect test labels."""

    candidates = np.unique(
        np.concatenate(
            (
                [0.0, 0.5, 1.0],
                probabilities
            )
        )
    )

    best_threshold = 0.5

    best_f1 = -1.0

    for threshold in candidates:

        prediction = (
            probabilities >= threshold
        ).astype(np.int64)

        score = f1_score(
            y_true,
            prediction,
            zero_division=0
        )

        if score > best_f1:

            best_f1 = float(score)

            best_threshold = float(threshold)

    return best_threshold


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict[str, Any]:

    is_training = optimizer is not None

    model.train(is_training)

    total_loss = 0.0

    total_graphs = 0

    all_labels: list[np.ndarray] = []

    all_probabilities: list[np.ndarray] = []

    for batch in loader:

        batch = batch.to(device)

        if is_training:

            optimizer.zero_grad(
                set_to_none=True
            )

        with torch.set_grad_enabled(is_training):

            logits = model(batch)

            labels = batch.y.view(-1)

            loss = criterion(
                logits,
                labels
            )

            if is_training:

                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=2.0
                )

                optimizer.step()

        number_of_graphs = int(
            batch.num_graphs
        )

        total_loss += (
            float(loss.detach().item())
            * number_of_graphs
        )

        total_graphs += number_of_graphs

        probabilities = torch.softmax(
            logits.detach(),
            dim=1
        )[:, 1]

        all_labels.append(
            labels.detach().cpu().numpy()
        )

        all_probabilities.append(
            probabilities.cpu().numpy()
        )

    if total_graphs == 0:

        raise RuntimeError(
            "DataLoader không trả về đồ thị nào."
        )

    y_true = np.concatenate(
        all_labels
    )

    y_prob = np.concatenate(
        all_probabilities
    )

    return {

        "loss": total_loss / total_graphs,

        "y_true": y_true,

        "probabilities": y_prob,

        "metrics": compute_metrics(
            y_true,
            y_prob,
            threshold=0.5
        ),
    }


def write_csv(
    path: Path,
    rows: list[dict[str, Any]],
    fieldnames: list[str]
) -> None:

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with path.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        writer.writerows(rows)


def json_safe(value: Any) -> Any:

    if isinstance(value, dict):

        return {
            str(key): json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):

        return [
            json_safe(item)
            for item in value
        ]

    if isinstance(value, np.integer):

        return int(value)

    if isinstance(value, np.floating):

        value = float(value)

    if isinstance(value, float) and not np.isfinite(value):

        return None

    if isinstance(value, Path):

        return str(value)

    return value


# -----------------------------
# Main training function
# -----------------------------

def train(args: argparse.Namespace) -> None:

    set_seed(args.seed)

    project_root = (
        find_project_root(args.project_root)
        if args.dataset is None
        else (
            Path(args.project_root).expanduser().resolve()
            if args.project_root
            else Path.cwd().resolve()
        )
    )

    dataset_path = resolve_path(
        args.dataset,
        project_root,
        DEFAULT_DATASET_RELATIVE
    )

    output_dir = resolve_path(
        args.output,
        project_root,
        DEFAULT_OUTPUT_RELATIVE
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    dataset = load_graph_dataset(
        dataset_path
    )

    labels = get_labels(
        dataset
    )

    class_counts = np.bincount(
        labels,
        minlength=2
    )

    if np.any(class_counts == 0):

        raise ValueError(
            "Dataset phải có cả hai lớp 0 và 1. "
            f"Phân bố hiện tại: {class_counts.tolist()}"
        )

    print_dataset_summary(
        dataset,
        dataset_path
    )

    train_idx, val_idx, test_idx = make_splits(
        labels,
        seed=args.seed,
        train_ratio=args.train_ratio,
        validation_ratio=args.validation_ratio,
    )

    print_split_summary(
        labels,
        train_idx,
        val_idx,
        test_idx
    )

    train_graphs = [
        dataset[int(index)]
        for index in train_idx
    ]

    val_graphs = [
        dataset[int(index)]
        for index in val_idx
    ]

    test_graphs = [
        dataset[int(index)]
        for index in test_idx
    ]

    loader_generator = torch.Generator()

    loader_generator.manual_seed(
        args.seed
    )

    train_loader = DataLoader(
        train_graphs,
        batch_size=args.batch_size,
        shuffle=True,
        generator=loader_generator,
        num_workers=0,
    )

    val_loader = DataLoader(
        val_graphs,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    test_loader = DataLoader(
        test_graphs,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available() and not args.cpu
        else "cpu"
    )

    print(
        f"\nThiết bị huấn luyện: {device}"
    )

    # Class weights are calculated from TRAIN labels only.

    train_counts = np.bincount(
        labels[train_idx],
        minlength=2
    ).astype(np.float32)

    class_weights = (
        len(train_idx) / (2.0 * train_counts)
    )

    class_weight_tensor = torch.tensor(
        class_weights,
        dtype=torch.float32,
        device=device
    )

    print(
        f"Class weights (train only): "
        f"class 0={class_weights[0]:.4f}, "
        f"class 1={class_weights[1]:.4f}"
    )

    model = ItemDomainGAT(
        in_channels=EXPECTED_FEATURES,
        hidden_channels=args.hidden_channels,
        graph_channels=args.graph_channels,
        heads=args.heads,
        dropout=args.dropout,
    ).to(device)

    criterion = nn.CrossEntropyLoss(
        weight=class_weight_tensor
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=8,
    )

    best_val_ap = -float("inf")

    best_val_loss = float("inf")

    best_epoch = 0

    patience_counter = 0

    best_state: dict[str, torch.Tensor] | None = None

    history_rows: list[dict[str, Any]] = []

    print("\n========== TRAINING ==========")

    for epoch in range(
        1,
        args.epochs + 1
    ):

        train_result = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer
        )

        val_result = run_epoch(
            model,
            val_loader,
            criterion,
            device,
            optimizer=None
        )

        val_ap = val_result["metrics"]["average_precision"]

        if val_ap is None:

            raise RuntimeError(
                "Không tính được Average Precision trên validation."
            )

        scheduler.step(
            val_ap
        )

        history_rows.append({

            "epoch": epoch,

            "train_loss": train_result["loss"],

            "validation_loss": val_result["loss"],

            "validation_average_precision": val_ap,

            "validation_roc_auc": val_result["metrics"]["roc_auc"],

            "validation_f1_at_0_5": val_result["metrics"]["f1_class_1"],

            "learning_rate": optimizer.param_groups[0]["lr"],
        })

        is_better = (
            val_ap > best_val_ap + args.min_delta
        ) or (
            abs(val_ap - best_val_ap) <= args.min_delta
            and val_result["loss"] < best_val_loss
        )

        if is_better:

            best_val_ap = float(
                val_ap
            )

            best_val_loss = float(
                val_result["loss"]
            )

            best_epoch = epoch

            patience_counter = 0

            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

        else:

            patience_counter += 1

        if (
            epoch == 1
            or epoch % 10 == 0
            or is_better
        ):

            print(
                f"Epoch {epoch:03d}/{args.epochs} | "
                f"train_loss={train_result['loss']:.4f} | "
                f"val_loss={val_result['loss']:.4f} | "
                f"val_AP={val_ap:.4f} | "
                f"val_F1@0.5={val_result['metrics']['f1_class_1']:.4f}"
                + (
                    " | best"
                    if is_better
                    else ""
                )
            )

        if patience_counter >= args.patience:

            print(
                f"Early stopping tại epoch {epoch}; "
                f"best epoch={best_epoch}."
            )

            break

    if best_state is None:

        raise RuntimeError(
            "Không tạo được checkpoint tốt nhất từ validation."
        )

    model.load_state_dict(
        best_state
    )

    model.to(device)

    # Select a decision threshold using validation labels only.

    best_val_result = run_epoch(
        model,
        val_loader,
        criterion,
        device,
        optimizer=None
    )

    validation_threshold = choose_threshold_by_validation_f1(
        best_val_result["y_true"],
        best_val_result["probabilities"],
    )

    # Evaluate the held-out test set after model/threshold selection.

    test_result = run_epoch(
        model,
        test_loader,
        criterion,
        device,
        optimizer=None
    )

    test_metrics_at_05 = test_result["metrics"]

    test_metrics_at_validation_threshold = compute_metrics(
        test_result["y_true"],
        test_result["probabilities"],
        threshold=validation_threshold,
    )

    # Also calculate validation metrics at the selected threshold.

    validation_metrics_at_selected_threshold = compute_metrics(
        best_val_result["y_true"],
        best_val_result["probabilities"],
        threshold=validation_threshold,
    )

    # Save trained model and run metadata.

    model_path = (
        output_dir / "best_gat_model.pt"
    )

    checkpoint = {

        "model_state_dict": best_state,

        "model_config": {

            "in_channels": EXPECTED_FEATURES,

            "hidden_channels": args.hidden_channels,

            "graph_channels": args.graph_channels,

            "heads": args.heads,

            "dropout": args.dropout,

            "domain_node_ids": list(DOMAIN_NODE_IDS),
        },

        "best_epoch": best_epoch,

        "validation_threshold": validation_threshold,

        "seed": args.seed,
    }

    torch.save(
        checkpoint,
        model_path
    )

    # Save training history.

    history_path = (
        output_dir / "training_history.csv"
    )

    write_csv(
        history_path,
        history_rows,
        [
            "epoch",
            "train_loss",
            "validation_loss",
            "validation_average_precision",
            "validation_roc_auc",
            "validation_f1_at_0_5",
            "learning_rate",
        ],
    )

    # Save split indices.

    split_path = (
        output_dir / "split_indices.json"
    )

    split_payload = {

        "seed": args.seed,

        "train_indices": train_idx.tolist(),

        "validation_indices": val_idx.tolist(),

        "test_indices": test_idx.tolist(),
    }

    split_path.write_text(
        json.dumps(
            split_payload,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    # Save test predictions.

    prediction_rows = []

    for graph_index, true_label, probability in zip(
        test_idx.tolist(),
        test_result["y_true"].tolist(),
        test_result["probabilities"].tolist(),
    ):

        prediction_rows.append({

            "graph_index": int(graph_index),

            "target_true": int(true_label),

            "probability_target_1": float(probability),

            "prediction_threshold_0_5": int(
                probability >= 0.5
            ),

            "prediction_validation_threshold": int(
                probability >= validation_threshold
            ),
        })

    predictions_path = (
        output_dir / "test_predictions.csv"
    )

    write_csv(
        predictions_path,
        prediction_rows,
        [
            "graph_index",
            "target_true",
            "probability_target_1",
            "prediction_threshold_0_5",
            "prediction_validation_threshold",
        ],
    )

    # Save metrics.

    metrics_payload = {

        "dataset_path": str(dataset_path),

        "number_of_graphs": len(dataset),

        "label_counts": {
            "0": int(class_counts[0]),
            "1": int(class_counts[1]),
        },

        "split_sizes": {
            "train": len(train_idx),
            "validation": len(val_idx),
            "test": len(test_idx),
        },

        "split_label_counts": {

            name: {
                "0": int(np.sum(labels[idx] == 0)),
                "1": int(np.sum(labels[idx] == 1)),
            }

            for name, idx in (
                ("train", train_idx),
                ("validation", val_idx),
                ("test", test_idx)
            )
        },

        "model_config": checkpoint["model_config"],

        "training_config": {

            "seed": args.seed,

            "epochs_requested": args.epochs,

            "epochs_completed": len(history_rows),

            "best_epoch": best_epoch,

            "patience": args.patience,

            "batch_size": args.batch_size,

            "learning_rate": args.learning_rate,

            "weight_decay": args.weight_decay,

            "class_weights_from_train": {
                "0": float(class_weights[0]),
                "1": float(class_weights[1]),
            },
        },

        "validation": {

            "loss": float(best_val_result["loss"]),

            "metrics_at_threshold_0_5": best_val_result["metrics"],

            "threshold_selected_by_validation_f1": validation_threshold,

            "metrics_at_selected_threshold": validation_metrics_at_selected_threshold,
        },

        "test_unweighted": {

            "loss": float(test_result["loss"]),

            "metrics_at_threshold_0_5": test_metrics_at_05,

            "metrics_at_validation_selected_threshold": test_metrics_at_validation_threshold,
        },

        "note": (
            "Các metric trong báo cáo này là không trọng số. Survey weights "
            "không được đưa vào X và chưa được sử dụng trong loss hoặc metric. "
            "Threshold được chọn trên validation, không sử dụng nhãn test "
            "để chọn threshold."
        ),
    }

    metrics_path = (
        output_dir / "metrics.json"
    )

    metrics_path.write_text(
        json.dumps(
            json_safe(metrics_payload),
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    # Print final results.

    print("\n========== FINAL RESULTS ==========")

    print(
        f"Best epoch: {best_epoch}"
    )

    print(
        f"Validation-selected threshold: "
        f"{validation_threshold:.4f}"
    )

    print(
        "\nTEST – threshold 0.50 (không trọng số)"
    )

    for key in (
        "accuracy",
        "precision_class_1",
        "recall_class_1",
        "f1_class_1",
        "roc_auc",
        "average_precision"
    ):

        print(
            f"{key:24s}: {test_metrics_at_05[key]}"
        )

    print(
        "\nTEST – threshold chọn từ validation (không trọng số)"
    )

    for key in (
        "accuracy",
        "precision_class_1",
        "recall_class_1",
        "f1_class_1",
        "roc_auc",
        "average_precision"
    ):

        print(
            f"{key:24s}: "
            f"{test_metrics_at_validation_threshold[key]}"
        )

    print(
        "\nConfusion matrix [ [TN, FP], [FN, TP] ]:"
    )

    print(
        test_metrics_at_validation_threshold[
            "confusion_matrix_labels_0_1"
        ]
    )

    print(
        "\n========== SAVED FILES =========="
    )

    for path in (
        model_path,
        history_path,
        split_path,
        predictions_path,
        metrics_path
    ):

        print(path)


# -----------------------------
# Command-line arguments
# -----------------------------

def build_parser() -> argparse.ArgumentParser:

    parser = argparse.ArgumentParser(
        description=(
            "Huấn luyện GAT phân loại tình trạng chậm thanh toán BNPL "
            "từ graph_dataset.pt."
        )
    )

    parser.add_argument(
        "--project-root",
        default=None,
        help="Thư mục gốc NCKH-BNPL."
    )

    parser.add_argument(
        "--dataset",
        default=None,
        help=(
            "Đường dẫn graph_dataset.pt; "
            "mặc định tự tìm trong project."
        )
    )

    parser.add_argument(
        "--output",
        default=None,
        help="Thư mục kết quả; mặc định results/05_gat."
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=300
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=30
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=32
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.001
    )

    parser.add_argument(
        "--weight-decay",
        type=float,
        default=5e-4
    )

    parser.add_argument(
        "--hidden-channels",
        type=int,
        default=16
    )

    parser.add_argument(
        "--graph-channels",
        type=int,
        default=32
    )

    parser.add_argument(
        "--heads",
        type=int,
        default=4
    )

    parser.add_argument(
        "--dropout",
        type=float,
        default=0.20
    )

    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.70
    )

    parser.add_argument(
        "--validation-ratio",
        type=float,
        default=0.15
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    parser.add_argument(
        "--min-delta",
        type=float,
        default=1e-5
    )

    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Buộc chạy CPU dù CUDA khả dụng."
    )

    return parser


# -----------------------------
# Entry point
# -----------------------------

def main() -> None:

    parser = build_parser()

    args = parser.parse_args()

    try:

        train(args)

    except Exception as exc:

        print(
            f"\nERROR: {exc}",
            file=sys.stderr
        )

        raise


if __name__ == "__main__":

    main()