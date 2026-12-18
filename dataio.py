"""Đọc/ghi nhãn và các file CSV (manifest, log) — dùng chung cho thu thập, nhập lượt quay và huấn luyện.
Chỉ dùng thư viện chuẩn, nên train.py (môi trường không có MediaPipe/OpenCV) cũng import được.
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

# Ngưỡng chất lượng một lượt quay, dùng chung cho collect_data.py, import_web_takes.py và prepare_visl.py.
MIN_HAND_RATIO = 0.5       # tỉ lệ khung thấy ít nhất một bàn tay
MIN_POSE_RATIO = 0.8       # tỉ lệ khung thấy người


def load_labels(path: Path) -> list[dict]:
    """labels.json → danh sách nhãn xếp theo id. ValueError nếu id/slug trùng hoặc slug sai dạng."""
    labels = json.loads(Path(path).read_text(encoding="utf-8"))
    ids = [l["id"] for l in labels]
    slugs = [l["slug"] for l in labels]
    if len(set(ids)) != len(ids) or len(set(slugs)) != len(slugs):
        raise ValueError(f"{path}: id hoặc slug bị trùng.")
    for l in labels:
        if not re.fullmatch(r"[a-z0-9_]+", l["slug"]):
            raise ValueError(f"{path}: slug '{l['slug']}' chỉ được gồm a-z, 0-9 và dấu gạch dưới.")
    return sorted(labels, key=lambda l: l["id"])


def read_csv(path: Path) -> list[dict]:
    """Mọi dòng của file CSV (có hoặc không có BOM); file chưa có thì trả về danh sách rỗng."""
    path = Path(path)
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, fields: list[str], rows: list[dict], bom: bool = True) -> None:
    """Ghi lại cả file. Cột thừa trong rows bị bỏ, cột thiếu để trống."""
    with Path(path).open("w", newline="", encoding="utf-8-sig" if bom else "utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def append_csv(path: Path, fields: list[str], row: dict, bom: bool = True) -> None:
    """Thêm một dòng; file chưa có thì tạo kèm dòng tiêu đề (BOM để Excel đọc đúng tiếng Việt).
    File đã có thì ghi theo đúng các cột của dòng tiêu đề sẵn có (cột mới bị bỏ qua, cột thiếu để trống),
    để thêm cột vào `fields` không làm lệch các dòng cũ."""
    path = Path(path)
    new = not path.exists()
    if not new:
        with path.open(newline="", encoding="utf-8-sig") as f:
            fields = next(csv.reader(f), None) or fields
    with path.open("a", newline="", encoding="utf-8-sig" if new and bom else "utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)
