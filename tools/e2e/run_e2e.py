"""Unified 4-Tier Opaque-Box E2E Test Runner for actor-studio (Python + Node Playwright)."""
from __future__ import annotations

import argparse
import json
import os
import py_compile
import subprocess
import sys
import time
import unittest
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.e2e.e2e_common import E2E_DIR, EVIDENCE_DIR, run_dry_run_self_checks

TIER_MODULES = {
    "1": ("tools.e2e.test_tier1_features", E2E_DIR / "test_tier1_features.py"),
    "2": ("tools.e2e.test_tier2_boundaries", E2E_DIR / "test_tier2_boundaries.py"),
    "3": ("tools.e2e.test_tier3_pairwise", E2E_DIR / "test_tier3_pairwise.py"),
    "4": ("tools.e2e.test_tier4_scenarios", E2E_DIR / "test_tier4_scenarios.py"),
}

ALL_PY_FILES = [
    E2E_DIR / "e2e_common.py",
    E2E_DIR / "run_e2e.py",
    E2E_DIR / "test_tier1_features.py",
    E2E_DIR / "test_tier2_boundaries.py",
    E2E_DIR / "test_tier3_pairwise.py",
    E2E_DIR / "test_tier4_scenarios.py",
]

ALL_FEATURES = ("F2", "F3", "F4", "F5", "F6", "F7", "F8", "F9", "F10", "F11", "F12")
PY_FEATURES = ("F2", "F3", "F4", "F6", "F7", "F8", "F9", "F11", "F12")


class StructuredTestResult(unittest.TestResult):
    def __init__(self):
        super().__init__()
        self.records: list[dict[str, Any]] = []
        self._starts: dict[str, float] = {}

    def _meta_for(self, test: unittest.TestCase) -> dict[str, Any]:
        method_name = getattr(test, "_testMethodName", "")
        method = getattr(test, method_name, None)
        meta = getattr(method, "_e2e_meta", None)
        if isinstance(meta, dict):
            return dict(meta)
        return {
            "id": method_name or test.id(),
            "tier": 0,
            "feature": "UNKNOWN",
            "name": method_name or test.id(),
        }

    def startTest(self, test: unittest.TestCase) -> None:
        super().startTest(test)
        self._starts[test.id()] = time.perf_counter()

    def _elapsed_ms(self, test: unittest.TestCase) -> float:
        t0 = self._starts.pop(test.id(), time.perf_counter())
        return round((time.perf_counter() - t0) * 1000.0, 2)

    def addSuccess(self, test: unittest.TestCase) -> None:
        super().addSuccess(test)
        meta = self._meta_for(test)
        self.records.append({**meta, "runner": "python", "status": "pass", "detail": "OK", "duration_ms": self._elapsed_ms(test)})

    def addFailure(self, test: unittest.TestCase, err) -> None:
        super().addFailure(test, err)
        meta = self._meta_for(test)
        msg = self._exc_info_to_string(err, test)
        self.records.append({**meta, "runner": "python", "status": "fail", "detail": msg.strip(), "duration_ms": self._elapsed_ms(test)})

    def addError(self, test: unittest.TestCase, err) -> None:
        super().addError(test, err)
        meta = self._meta_for(test)
        msg = self._exc_info_to_string(err, test)
        self.records.append({**meta, "runner": "python", "status": "fail", "detail": msg.strip(), "duration_ms": self._elapsed_ms(test)})

    def addSkip(self, test: unittest.TestCase, reason: str) -> None:
        super().addSkip(test, reason)
        meta = self._meta_for(test)
        status = "pending_milestone" if str(reason).startswith("PENDING_MILESTONE:") else "fail"
        self.records.append({**meta, "runner": "python", "status": status, "detail": str(reason), "duration_ms": self._elapsed_ms(test)})


def _iter_tests(suite: unittest.TestSuite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from _iter_tests(item)
        else:
            yield item


def run_python_suites(selected_tiers: list[str]) -> list[dict[str, Any]]:
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    for t in selected_tiers:
        mod_name, _ = TIER_MODULES[t]
        mod = __import__(mod_name, fromlist=["*"])
        suite.addTests(loader.loadTestsFromModule(mod))

    result = StructuredTestResult()
    suite.run(result)
    return result.records


def run_node_suite(tier: str, mode: str, base_url: str) -> tuple[int, list[dict[str, Any]], str]:
    web_runner = E2E_DIR / "run_web_e2e.mjs"
    if not web_runner.is_file():
        return 1, [], f"Missing Node runner: {web_runner}"
    cmd = [
        "node",
        "tools/e2e/run_web_e2e.mjs",
        "--tier",
        tier,
        "--mode",
        mode,
        "--base-url",
        base_url,
        "--json",
    ]
    proc = subprocess.run(cmd, check=False, cwd=str(ROOT), capture_output=True, text=True, encoding="utf8", timeout=600)
    raw_out = proc.stdout.strip()
    if not raw_out:
        return proc.returncode or 1, [], f"Node runner produced empty stdout. stderr={proc.stderr.strip()}"
    try:
        parsed = json.loads(raw_out)
    except json.JSONDecodeError:
        # Try last JSON line if extra diagnostic lines appeared
        parsed = None
        for line in reversed(raw_out.splitlines()):
            line = line.strip()
            if line.startswith("{") and line.endswith("}"):
                try:
                    parsed = json.loads(line)
                    break
                except json.JSONDecodeError:
                    continue
        if parsed is None:
            return proc.returncode or 1, [], f"Invalid JSON from Node runner: {raw_out[:400]} | stderr={proc.stderr.strip()}"
    rows = []
    for r in parsed.get("results", []):
        rows.append({**r, "runner": "node"})
    return proc.returncode, rows, proc.stderr.strip()


def check_count_gates(records: list[dict[str, Any]], py_only: bool, tier: str = "all") -> list[str]:
    errors: list[str] = []
    id_counts = Counter(str(r.get("id", "")) for r in records)
    empty_count = id_counts.pop("", 0)
    if empty_count:
        errors.append(f"Found {empty_count} test record(s) with empty id")
    dup_ids = sorted(tid for tid, cnt in id_counts.items() if cnt > 1)
    if dup_ids:
        errors.append(f"Duplicate test ids: {dup_ids}")

    by_tier: dict[int, list[dict[str, Any]]] = {1: [], 2: [], 3: [], 4: []}
    for r in records:
        t = int(r.get("tier", 0))
        if t in by_tier:
            by_tier[t].append(r)

    tiers_to_check = (1, 2, 3, 4) if tier == "all" else (int(tier),)
    if py_only:
        if 1 in tiers_to_check:
            if len(by_tier[1]) < 44:
                errors.append(f"Tier 1 Python count {len(by_tier[1])} < 44")
            t1_feat = Counter(r["feature"] for r in by_tier[1])
            for feat in PY_FEATURES:
                min_f = 4 if feat == "F6" else 5
                if t1_feat[feat] < min_f:
                    errors.append(f"Tier 1 Python feature {feat} count {t1_feat[feat]} < {min_f}")
        if 2 in tiers_to_check:
            if len(by_tier[2]) < 45:
                errors.append(f"Tier 2 Python count {len(by_tier[2])} < 45")
            t2_feat = Counter(r["feature"] for r in by_tier[2])
            for feat in PY_FEATURES:
                if t2_feat[feat] < 5:
                    errors.append(f"Tier 2 Python feature {feat} count {t2_feat[feat]} < 5")
        if 3 in tiers_to_check and len(by_tier[3]) < 9:
            errors.append(f"Tier 3 Python count {len(by_tier[3])} < 9")
        if 4 in tiers_to_check and len(by_tier[4]) < 4:
            errors.append(f"Tier 4 Python count {len(by_tier[4])} < 4")
    else:
        if 1 in tiers_to_check:
            if len(by_tier[1]) < 55:
                errors.append(f"Tier 1 count {len(by_tier[1])} < 55")
            t1_feat = Counter(r["feature"] for r in by_tier[1])
            for feat in ALL_FEATURES:
                if t1_feat[feat] < 5:
                    errors.append(f"Tier 1 feature {feat} count {t1_feat[feat]} < 5")
        if 2 in tiers_to_check:
            if len(by_tier[2]) < 55:
                errors.append(f"Tier 2 count {len(by_tier[2])} < 55")
            t2_feat = Counter(r["feature"] for r in by_tier[2])
            for feat in ALL_FEATURES:
                if t2_feat[feat] < 5:
                    errors.append(f"Tier 2 feature {feat} count {t2_feat[feat]} < 5")
        if 3 in tiers_to_check:
            pw_count = sum(1 for r in by_tier[3] if str(r.get("id", "")).startswith("T3_PW_"))
            reg_count = sum(1 for r in by_tier[3] if str(r.get("id", "")).startswith("T3_REG_"))
            if pw_count < 11:
                errors.append(f"Tier 3 pairwise count {pw_count} < 11")
            if reg_count < 4:
                errors.append(f"Tier 3 regression count {reg_count} < 4")
        if 4 in tiers_to_check and len(by_tier[4]) < 6:
            errors.append(f"Tier 4 scenario count {len(by_tier[4])} < 6")
    return errors


def compile_check_python_files() -> list[str]:
    errs: list[str] = []
    for path in ALL_PY_FILES:
        try:
            py_compile.compile(str(path), doraise=True)
        except py_compile.PyCompileError as exc:
            errs.append(f"py_compile failed for {path.name}: {exc}")
    return errs


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="actor-studio 4-Tier Opaque-Box E2E Runner")
    parser.add_argument("--tier", choices=["1", "2", "3", "4", "all"], default="all")
    parser.add_argument("--mode", choices=["dry-run", "live"], default="live")
    parser.add_argument("--base-url", default="http://127.0.0.1:8764")
    parser.add_argument("--udp-port", type=int, default=9765)
    parser.add_argument("--py-only", action="store_true", help="Run Python suites only and skip Node runner")
    parser.add_argument("--json-out", default=None, help="Output JSON report path")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    os.environ["ACTOR_E2E_MODE"] = args.mode
    os.environ["ACTOR_E2E_BASE_URL"] = args.base_url.rstrip("/")
    os.environ["ACTOR_E2E_UDP_PORT"] = str(args.udp_port)

    t_start = time.perf_counter()
    selected_tiers = ["1", "2", "3", "4"] if args.tier == "all" else [args.tier]

    compile_errors = compile_check_python_files()
    self_check_report: dict[str, Any] = {}
    self_check_errors: list[str] = []
    if args.mode == "dry-run":
        try:
            self_check_report = run_dry_run_self_checks()
        except (AssertionError, OSError, ValueError, TypeError, KeyError, json.JSONDecodeError, RuntimeError) as exc:
            self_check_errors.append(f"dry-run self-check failed: {exc}")

    py_records = run_python_suites(selected_tiers)
    node_records: list[dict[str, Any]] = []
    node_rc = 0
    node_stderr = ""
    if not args.py_only:
        node_rc, node_records, node_stderr = run_node_suite(args.tier, args.mode, args.base_url.rstrip("/"))

    all_records = py_records + node_records
    gate_errors = check_count_gates(all_records, py_only=args.py_only, tier=args.tier)

    status_counts = Counter(r["status"] for r in all_records)
    tier_breakdown = {}
    for t in (1, 2, 3, 4):
        sub = [r for r in all_records if int(r.get("tier", 0)) == t]
        tier_breakdown[f"tier{t}"] = {
            "total": len(sub),
            "pass": sum(1 for r in sub if r["status"] == "pass"),
            "fail": sum(1 for r in sub if r["status"] == "fail"),
            "pending_milestone": sum(1 for r in sub if r["status"] == "pending_milestone"),
        }

    ok = True
    if compile_errors or self_check_errors or gate_errors:
        ok = False
    if status_counts["fail"] > 0:
        ok = False
    if args.mode == "live" and status_counts["pending_milestone"] > 0:
        ok = False
    if not args.py_only and node_rc != 0:
        ok = False

    report = {
        "mode": args.mode,
        "tier": args.tier,
        "base_url": args.base_url.rstrip("/"),
        "udp_port": args.udp_port,
        "py_only": args.py_only,
        "passed": ok,
        "duration_s": round(time.perf_counter() - t_start, 3),
        "summary": {
            "total": len(all_records),
            "pass": status_counts["pass"],
            "fail": status_counts["fail"],
            "pending_milestone": status_counts["pending_milestone"],
            "python_total": len(py_records),
            "node_total": len(node_records),
            "node_rc": node_rc,
        },
        "tier_breakdown": tier_breakdown,
        "compile_errors": compile_errors,
        "self_check_errors": self_check_errors,
        "gate_errors": gate_errors,
        "self_checks": self_check_report,
        "node_stderr": node_stderr,
        "results": all_records,
    }

    out_path: Path | None = None
    if args.json_out:
        out_path = Path(args.json_out)
        if not out_path.is_absolute():
            out_path = ROOT / out_path
    elif args.mode == "live":
        out_path = EVIDENCE_DIR / "e2e-report.json"

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8")

    print(
        f"[E2E] mode={args.mode} tier={args.tier} py_only={args.py_only} "
        f"total={len(all_records)} pass={status_counts['pass']} "
        f"fail={status_counts['fail']} pending={status_counts['pending_milestone']} "
        f"status={'PASS' if ok else 'FAIL'}"
    )
    for t_key, b in tier_breakdown.items():
        if b["total"]:
            print(f"  {t_key}: total={b['total']} pass={b['pass']} fail={b['fail']} pending={b['pending_milestone']}")
    for err in compile_errors + self_check_errors + gate_errors:
        print(f"  [ERROR] {err}")
    if status_counts["fail"] > 0:
        for r in all_records:
            if r["status"] == "fail":
                print(f"  [FAIL] {r['id']} ({r['runner']}): {r['detail'][:240]}")
    if out_path is not None:
        print(f"  Report written to: {out_path}")

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
