"""Rebuilds benchmark.xlsx (next to the CSV) from bench_runs.csv. Raw data is never modified.
Usage: python tools/make_report.py [path/to/bench_runs.csv]
"""
import csv
import os
import statistics
import sys
from collections import defaultdict

from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter

CSV_PATH = sys.argv[1] if len(sys.argv) > 1 else "data/output/result/bench_runs.csv"
XLSX_PATH = os.path.join(os.path.dirname(CSV_PATH) or ".", "benchmark.xlsx")
MODE_ORDER = {"seq": 0, "omp": 1, "mpi": 2, "mpi-local": 3}

INT_COLS = ("megapixels", "pixels", "procs", "threads", "K", "rep", "iterations", "correct", "hw_threads")
FLOAT_COLS = ("e2e_ms", "scatter_ms", "compute_ms")

SUMMARY_HEADER = [
    "Image", "MP", "K", "Mode", "Procs", "Threads", "Runs",
    "E2E mean (ms)", "E2E median (ms)", "E2E min (ms)", "E2E std (ms)",
    "Compute mean (ms)", "Compute median (ms)", "Scatter median (ms)",
    "Speedup (e2e)", "Efficiency (e2e)", "Speedup (compute)", "Efficiency (compute)",
    "Iterations (median)", "All correct",
]


def load():
    with open(CSV_PATH, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in INT_COLS:
            r[k] = int(r[k])
        for k in FLOAT_COLS:
            r[k] = float(r[k])
    return rows


def stats(vals):
    return {
        "mean": statistics.mean(vals),
        "median": statistics.median(vals),
        "min": min(vals),
        "std": statistics.stdev(vals) if len(vals) > 1 else 0.0,
    }


def r4(x):
    return None if x is None else round(x, 4)


def build_summary(rows, per_image):
    """Groups runs and computes stats. per_image=False pools every image set together."""
    groups = defaultdict(list)
    for r in rows:
        img = r["image"] if per_image else "ALL IMAGES"
        groups[(img, r["megapixels"], r["K"], r["mode"], r["procs"], r["threads"])].append(r)

    # Baseline = sequential median for the same image + size + K
    base = {}
    for (img, mp, k, mode, p, t), rs in groups.items():
        if mode == "seq":
            base[(img, mp, k)] = (
                statistics.median(x["e2e_ms"] for x in rs),
                statistics.median(x["compute_ms"] for x in rs),
            )

    out = []
    for key in sorted(groups, key=lambda k: (k[0], k[1], k[2], MODE_ORDER.get(k[3], 9), k[4], k[5])):
        img, mp, k, mode, p, t = key
        rs = groups[key]
        e = stats([x["e2e_ms"] for x in rs])
        c = stats([x["compute_ms"] for x in rs])
        workers = p if mode.startswith("mpi") else t if mode == "omp" else 1
        b = base.get((img, mp, k))
        s_e = b[0] / e["median"] if b and e["median"] > 0 else None
        s_c = b[1] / c["median"] if b and c["median"] > 0 else None
        out.append([
            img, mp, k, mode, p, t, len(rs),
            r4(e["mean"]), r4(e["median"]), r4(e["min"]), r4(e["std"]),
            r4(c["mean"]), r4(c["median"]),
            r4(statistics.median(x["scatter_ms"] for x in rs)),
            r4(s_e), r4(s_e / workers if s_e else None),
            r4(s_c), r4(s_c / workers if s_c else None),
            statistics.median(x["iterations"] for x in rs),
            "yes" if all(x["correct"] == 1 for x in rs) else "NO",
        ])
    return out


def write_sheet(wb, title, header, data):
    ws = wb.create_sheet(title)
    ws.append(header)
    for cell in ws[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="305496")
    for row in data:
        ws.append(row)
    ws.freeze_panes = "A2"
    for col in ws.columns:
        width = max(len(str(c.value)) if c.value is not None else 0 for c in col)
        ws.column_dimensions[get_column_letter(col[0].column)].width = min(width + 2, 40)


def main():
    if not os.path.exists(CSV_PATH):
        print("No raw data yet:", CSV_PATH)
        return 1
    rows = load()

    wb = Workbook()
    wb.remove(wb.active)
    write_sheet(wb, "Summary", SUMMARY_HEADER, build_summary(rows, per_image=True))
    write_sheet(wb, "Combined", SUMMARY_HEADER, build_summary(rows, per_image=False))
    raw_header = list(rows[0].keys())
    write_sheet(wb, "Raw", raw_header, [[r[k] for k in raw_header] for r in rows])

    try:
        wb.save(XLSX_PATH)
    except PermissionError:
        print(f"Close {XLSX_PATH} in Excel and re-run: python tools/make_report.py {CSV_PATH}")
        return 1
    print(f"Report updated: {XLSX_PATH} ({len(rows)} runs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())