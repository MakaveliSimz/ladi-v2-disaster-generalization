"""Run every split-integrity and leakage check, and write results/integrity_report.json.

Usage: .venv/Scripts/python -P src/check_integrity.py
Exit code 0 = PASS, 1 = FAIL. Also includes negative tests confirming the guards trip.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ladi import config as C
from ladi import integrity
from ladi.data import LadiDevDataset, build_transforms, fold_split, load_dev_index
from ladi.utils import write_json


def expect_failure(name: str, fn) -> dict:
    try:
        fn()
    except integrity.IntegrityError as e:
        return {"guard": name, "tripped": True, "message": str(e)[:200]}
    return {"guard": name, "tripped": False}


def main() -> int:
    try:
        index = load_dev_index()
        report = integrity.run_all(index)
    except integrity.IntegrityError as e:
        print(f"FAIL: {e}")
        return 1

    test_label = C.LABEL_DIR / "ladi_v2a_labels_test_resized.csv"   # path only; never opened
    asg = integrity.read_assignments()
    a_test_id = sorted(integrity.test_image_ids(asg))[0]
    tr, va = fold_split(index, 0)
    neg = [
        expect_failure("test label file blocked", lambda: integrity.guard_label_path(test_label)),
        expect_failure("train_full label file blocked",
                       lambda: integrity.guard_label_path(C.LABEL_DIR / "ladi_v2a_labels_train_full_resized.csv")),
        expect_failure("test row rejected by Dataset",
                       lambda: LadiDevDataset(index.head(1).assign(split="test"), build_transforms(False))),
        expect_failure("non-cache image dir rejected",
                       lambda: LadiDevDataset(index.head(1), build_transforms(False), cache_dir=C.ROOT / "data")),
        expect_failure("event-group overlap detected",
                       lambda: integrity.check_fold_split(tr, va.assign(event_group=tr.event_group.iloc[0]), 0)),
        expect_failure("test id in index detected",
                       lambda: integrity.check_dev_index(index.assign(image_id=index.image_id.where(index.index != 0, a_test_id)), asg)),
    ]
    report["negative_tests"] = neg
    ok = all(n["tripped"] for n in neg)
    report["status"] = "PASS" if ok else "FAIL"
    write_json(C.ROOT / "results" / "integrity_report.json", report)
    print(f"{report['status']}: {report['dev_index']}  cache={report['cache']}  leakage={report['hash_leakage']}")
    for f in report["folds"]:
        print(f"  fold {f['fold']}: train={f['train']} val={f['val']} val_event_groups={f['val_event_groups']}")
    for n in neg:
        print(f"  guard [{'OK' if n['tripped'] else 'NOT TRIPPED'}] {n['guard']}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
