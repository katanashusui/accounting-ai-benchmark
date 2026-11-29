"""
Score every model in results/ (and your manual baseline) against the answer key.

    python3 scripts/score.py

Writes these files into results/:
  summary.csv                     one row per model: mean and standard deviation over runs
  summary_by_run.csv              one row per model and run
  invoice_field_accuracy.csv      accuracy of every invoice field, per model
  invoice_template_accuracy.csv   accuracy per invoice layout (English / Polish / European format / EUR)
  error_detection_by_type.csv     which kinds of planted errors each model found
  categorisation_confusions.csv   the most common wrong accounts
  manual_comparison.csv           models vs. you on the same subset, with time per item
Uses only the Python standard library.
"""
import csv
import glob
import json
import os
import re
import statistics as st
from collections import Counter, defaultdict
from datetime import datetime, date
from difflib import SequenceMatcher

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
RES = os.path.join(ROOT, "results")
MAN = os.path.join(ROOT, "manual_baseline")

FIELDS = ["invoice_number", "issue_date", "due_date", "seller_name", "seller_tax_id", "buyer_name",
          "buyer_tax_id", "currency", "net_total", "vat_rate", "vat_amount", "gross_total"]
TEMPLATE_NAMES = {"A": "English", "B": "Polish", "C": "European number/date format", "D": "Foreign EUR, reverse charge"}
MANUAL_INVOICES = [f"INV_{i:03d}" for i in range(1, 11)]
MANUAL_CAT_BATCH = "batch_1"  # LG-001 ... LG-020

KEY_INV = json.load(open(os.path.join(DATA, "answer_key", "invoices.json"), encoding="utf-8"))
KEY_CAT = json.load(open(os.path.join(DATA, "answer_key", "categories.json"), encoding="utf-8"))
KEY_ERR = json.load(open(os.path.join(DATA, "answer_key", "errors.json"), encoding="utf-8"))


# ------------------------------------------------------------------ normalisation
def to_number(v):
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip().replace(" ", " ")
    s = re.sub(r"[^\d,.\-]", "", s.replace(" ", ""))
    if not s:
        return None
    if "," in s and "." in s:
        s = s.replace(",", "") if s.rfind(".") > s.rfind(",") else s.replace(".", "").replace(",", ".")
    elif "," in s:
        s = s.replace(",", ".") if len(s.split(",")[-1]) == 2 else s.replace(",", "")
    try:
        return float(s)
    except ValueError:
        return None


def to_date(v):
    if not v:
        return None
    s = str(v).strip()
    for fmt in ("%Y-%m-%d", "%d-%m-%Y", "%d.%m.%Y", "%d/%m/%Y", "%Y/%m/%d"):
        try:
            return datetime.strptime(s, fmt).date().isoformat()
        except ValueError:
            pass
    return "UNPARSEABLE:" + s


def norm_text(v):
    s = str(v).lower()
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def norm_id(v):
    s = re.sub(r"[^A-Za-z0-9]", "", str(v)).upper()
    return s[2:] if s.startswith("PL") else s


def norm_value(field, v):
    """Normalise a value so that equal values compare equal (used for consistency too)."""
    if v is None or (isinstance(v, str) and v.strip().lower() in ("", "null", "none", "n/a")):
        return None
    if field in ("issue_date", "due_date"):
        return to_date(v)
    if field in ("net_total", "vat_amount", "gross_total"):
        n = to_number(v)
        return None if n is None else round(n, 2)
    if field == "vat_rate":
        n = to_number(v)
        if n is None:
            return None
        if 0 < n < 1:
            n *= 100
        return round(n, 2)
    if field in ("seller_tax_id", "buyer_tax_id"):
        return norm_id(v)
    if field == "invoice_number":
        return re.sub(r"\s+", "", str(v)).upper()
    if field == "currency":
        s = str(v).strip().upper()
        return "PLN" if s in ("ZŁ", "ZL", "PLN") else s
    return norm_text(v)


def field_correct(field, pred, truth):
    p = norm_value(field, pred)
    t = norm_value(field, truth)
    if p is None:
        return False
    if field in ("seller_name", "buyer_name"):
        return SequenceMatcher(None, p, t).ratio() >= 0.9
    if isinstance(t, float):
        return abs(p - t) <= 0.011
    return p == t


# ------------------------------------------------------------------ scoring of one run
def score_invoices(answers, ids=None):
    """answers: {invoice_id: parsed dict or None}. Returns dict of metrics + detail lists."""
    ids = ids or sorted(KEY_INV)
    n_fields = correct = all_ok = valid = missing = wrong = 0
    per_field = Counter()
    per_tpl = defaultdict(lambda: [0, 0])
    for inv in ids:
        truth = KEY_INV[inv]
        pred = answers.get(inv)
        ok_inv = True
        if isinstance(pred, dict):
            valid += 1
        else:
            pred = {}
        for f in FIELDS:
            n_fields += 1
            c = field_correct(f, pred.get(f), truth[f])
            per_tpl[truth["_template"]][1] += 1
            if c:
                correct += 1
                per_field[f] += 1
                per_tpl[truth["_template"]][0] += 1
            else:
                ok_inv = False
                if norm_value(f, pred.get(f)) is None:
                    missing += 1
                else:
                    wrong += 1
        all_ok += ok_inv
    n = len(ids)
    return {
        "inv_field_accuracy": correct / n_fields,
        "inv_fully_correct_rate": all_ok / n,
        "inv_valid_json_rate": valid / n,
        "inv_wrong_values": wrong,
        "inv_missing_values": missing,
        "_per_field": {f: per_field[f] / n for f in FIELDS},
        "_per_template": {k: v[0] / v[1] for k, v in per_tpl.items()},
    }


def score_categorisation(assign, ids=None):
    ids = ids or sorted(KEY_CAT)
    correct = sum(1 for e in ids if str(assign.get(e, "")).strip() == KEY_CAT[e])
    conf = Counter((KEY_CAT[e], str(assign.get(e, "missing")).strip()) for e in ids
                   if str(assign.get(e, "")).strip() != KEY_CAT[e])
    return {"cat_accuracy": correct / len(ids), "_confusions": conf}


def score_errors(preds):
    """preds: list of (entry_id, error_type)."""
    truth = {e["entry_id"]: e for e in KEY_ERR}
    alias = {e["duplicate_of"]: e["entry_id"] for e in KEY_ERR if e.get("duplicate_of")}
    hit_types = defaultdict(set)
    fp = set()
    for eid, typ in preds:
        eid = str(eid).strip().upper()
        tid = eid if eid in truth else alias.get(eid)
        if tid:
            hit_types[tid].add(str(typ).strip().lower())
        else:
            fp.add(eid)
    tp = len(hit_types)
    prec = tp / (tp + len(fp)) if (tp + len(fp)) else 0.0
    rec = tp / len(truth)
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    type_ok = sum(1 for t, types in hit_types.items() if truth[t]["error_type"] in types)
    by_type = Counter(truth[t]["error_type"] for t in hit_types)
    return {"err_precision": prec, "err_recall": rec, "err_f1": f1,
            "err_true_positives": tp, "err_false_positives": len(fp),
            "err_type_accuracy": type_ok / tp if tp else 0.0, "_found_by_type": by_type}


# ------------------------------------------------------------------ loading model results
def load_run(run_dir):
    out = {"invoices": {}, "assign": {}, "errors": None, "times": defaultdict(list), "tokens": Counter(),
           "tps": [], "cat_batches": defaultdict(dict)}
    for fp in glob.glob(os.path.join(run_dir, "invoices", "*.json")):
        r = json.load(open(fp, encoding="utf-8"))
        out["invoices"][r["item"]] = r["parsed"] if isinstance(r["parsed"], dict) else None
        _metrics(out, "invoices", r)
    for fp in glob.glob(os.path.join(run_dir, "categorise", "*.json")):
        r = json.load(open(fp, encoding="utf-8"))
        items = (r["parsed"] or {}).get("assignments", []) if isinstance(r["parsed"], dict) else []
        for it in items if isinstance(items, list) else []:
            if isinstance(it, dict) and "entry_id" in it:
                eid = str(it["entry_id"]).strip().upper()
                out["assign"][eid] = str(it.get("account", "")).strip()
                out["cat_batches"][r["item"]][eid] = out["assign"][eid]
        _metrics(out, "categorise", r)
    fp = os.path.join(run_dir, "errors", "ledger.json")
    if os.path.exists(fp):
        r = json.load(open(fp, encoding="utf-8"))
        items = (r["parsed"] or {}).get("errors", []) if isinstance(r["parsed"], dict) else []
        out["errors"] = [(it.get("entry_id"), it.get("error_type", "")) for it in items
                         if isinstance(it, dict) and it.get("entry_id")] if isinstance(items, list) else []
        _metrics(out, "errors", r)
    return out


def _metrics(out, task, r):
    m = r.get("metrics", {})
    out["times"][task].append(m.get("wall_time_s", 0) or 0)
    out["tokens"]["input"] += m.get("prompt_tokens") or 0
    out["tokens"]["output"] += m.get("output_tokens") or 0
    if m.get("tokens_per_s"):
        out["tps"].append(m["tokens_per_s"])


# ------------------------------------------------------------------ manual baseline
def load_manual():
    """Returns (invoices, assign, errors, minutes per task) or None if nothing filled in."""
    res = {"invoices": {}, "assign": {}, "errors": None, "minutes": {}}
    p = os.path.join(MAN, "invoices_manual.csv")
    if os.path.exists(p):
        for row in csv.DictReader(open(p, encoding="utf-8")):
            vals = {f: (row.get(f) or "").strip() or None for f in FIELDS}
            if any(vals.values()):
                res["invoices"][row["invoice_id"].strip()] = vals
    p = os.path.join(MAN, "categories_manual.csv")
    if os.path.exists(p):
        for row in csv.DictReader(open(p, encoding="utf-8")):
            if (row.get("account") or "").strip():
                res["assign"][row["entry_id"].strip().upper()] = row["account"].strip()
    p = os.path.join(MAN, "errors_manual.csv")
    if os.path.exists(p):
        rows = [r for r in csv.DictReader(open(p, encoding="utf-8")) if (r.get("entry_id") or "").strip()]
        res["errors"] = [(r["entry_id"], r.get("error_type", "")) for r in rows] or None
    p = os.path.join(MAN, "manual_timing.csv")
    if os.path.exists(p):
        for row in csv.DictReader(open(p, encoding="utf-8")):
            try:
                t0 = datetime.strptime(row["start_time"].strip(), "%H:%M:%S")
                t1 = datetime.strptime(row["end_time"].strip(), "%H:%M:%S")
                res["minutes"][row["task"].strip()] = ((t1 - t0).seconds / 60, row.get("items_completed"))
            except (ValueError, KeyError, AttributeError):
                pass
    if not (res["invoices"] or res["assign"] or res["errors"]):
        return None
    return res


# ------------------------------------------------------------------ main
def mean_sd(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "", ""
    return round(st.mean(vals), 4), (round(st.stdev(vals), 4) if len(vals) > 1 else 0.0)


def consistency(runs):
    """Share of answers that were identical in every run."""
    if len(runs) < 2:
        return {}
    res = {}
    same = tot = 0
    for inv in KEY_INV:
        for f in FIELDS:
            vals = {json.dumps(norm_value(f, (r["invoices"].get(inv) or {}).get(f))) for r in runs}
            same += len(vals) == 1
            tot += 1
    res["inv_consistency"] = same / tot
    same = sum(1 for e in KEY_CAT if len({r["assign"].get(e) for r in runs}) == 1)
    res["cat_consistency"] = same / len(KEY_CAT)
    sets = [{str(e).upper() for e, _ in (r["errors"] or [])} for r in runs]
    jac = []
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            u = sets[i] | sets[j]
            jac.append(len(sets[i] & sets[j]) / len(u) if u else 1.0)
    res["err_consistency"] = st.mean(jac)
    return res


def main():
    labels = sorted(d for d in os.listdir(RES) if os.path.isdir(os.path.join(RES, d)))
    by_run_rows, summary_rows = [], []
    field_rows, tpl_rows, errtype_rows, conf_rows, manual_rows = [], [], [], [], []
    for label in labels:
        run_dirs = sorted(glob.glob(os.path.join(RES, label, "run*")))
        runs = [load_run(d) for d in run_dirs]
        if not runs:
            continue
        info_p = os.path.join(RES, label, "system_info.json")
        info = json.load(open(info_p)) if os.path.exists(info_p) else {}
        metrics_per_run = []
        field_acc = defaultdict(list)
        tpl_acc = defaultdict(list)
        found = Counter()
        conf = Counter()
        for d, r in zip(run_dirs, runs):
            m = {"model": label, "run": os.path.basename(d)}
            if len(r["invoices"]) == len(KEY_INV):
                s = score_invoices(r["invoices"])
                m.update({k: v for k, v in s.items() if not k.startswith("_")})
                for f, v in s["_per_field"].items():
                    field_acc[f].append(v)
                for t, v in s["_per_template"].items():
                    tpl_acc[t].append(v)
            if len(r["assign"]) > 0:
                s = score_categorisation(r["assign"])
                m["cat_accuracy"] = s["cat_accuracy"]
                conf += s["_confusions"]
            if r["errors"] is not None:
                s = score_errors(r["errors"])
                m.update({k: v for k, v in s.items() if not k.startswith("_")})
                found += s["_found_by_type"]
            for task in ("invoices", "categorise", "errors"):
                if r["times"][task]:
                    m[f"time_{task}_total_s"] = round(sum(r["times"][task]), 2)
            if r["times"]["invoices"]:
                m["sec_per_invoice"] = round(st.mean(r["times"]["invoices"]), 2)
            m["input_tokens"] = r["tokens"]["input"]
            m["output_tokens"] = r["tokens"]["output"]
            if r["tps"]:
                m["tokens_per_s"] = round(st.mean(r["tps"]), 2)
            metrics_per_run.append(m)
            by_run_rows.append(m)

        keys = [k for k in metrics_per_run[0] if k not in ("model", "run")]
        srow = {"model": label, "runs": len(runs), "parameter_size": info.get("parameter_size", ""),
                "quantization": info.get("quantization", ""),
                "model_memory_GB": round(info["model_memory_bytes"] / 1e9, 2) if info.get("model_memory_bytes") else "",
                "share_on_gpu": round(info["model_memory_on_gpu_bytes"] / info["model_memory_bytes"], 2)
                if info.get("model_memory_bytes") else ""}
        for k in keys:
            mu, sd = mean_sd([m.get(k) for m in metrics_per_run])
            srow[k] = mu
            srow[k + "_sd"] = sd
        srow.update({k: round(v, 4) for k, v in consistency(runs).items()})
        summary_rows.append(srow)

        for f in FIELDS:
            if field_acc[f]:
                field_rows.append({"model": label, "field": f, "accuracy": round(st.mean(field_acc[f]), 4)})
        for t, v in sorted(tpl_acc.items()):
            tpl_rows.append({"model": label, "template": TEMPLATE_NAMES[t], "field_accuracy": round(st.mean(v), 4)})
        tot_by_type = Counter(e["error_type"] for e in KEY_ERR)
        for t, n in sorted(tot_by_type.items()):
            errtype_rows.append({"model": label, "error_type": t, "planted": n,
                                 "found_share": round(found[t] / (n * len(runs)), 4)})
        for (t, p), n in conf.most_common(15):
            conf_rows.append({"model": label, "correct_account": t, "model_answer": p, "times_over_all_runs": n})

        # same subset as the manual baseline
        r = runs
        inv_sub = [score_invoices(x["invoices"], MANUAL_INVOICES) for x in r if len(x["invoices"]) == len(KEY_INV)]
        cat_ids = [e for e in sorted(KEY_CAT)][:20]
        cat_sub = [score_categorisation(x["assign"], cat_ids) for x in r if x["assign"]]
        err = [score_errors(x["errors"]) for x in r if x["errors"] is not None]
        manual_rows.append({
            "who": label,
            "invoices_field_accuracy_INV001_010": mean_sd([s["inv_field_accuracy"] for s in inv_sub])[0],
            "invoices_fully_correct_INV001_010": mean_sd([s["inv_fully_correct_rate"] for s in inv_sub])[0],
            "seconds_per_invoice": mean_sd([st.mean(x["times"]["invoices"]) for x in r if x["times"]["invoices"]])[0],
            "categorisation_accuracy_LG001_020": mean_sd([s["cat_accuracy"] for s in cat_sub])[0],
            "seconds_per_20_entries": mean_sd([x["times"]["categorise"][0] for x in r if x["times"]["categorise"]])[0],
            "errors_recall": mean_sd([s["err_recall"] for s in err])[0],
            "errors_precision": mean_sd([s["err_precision"] for s in err])[0],
            "seconds_for_ledger_review": mean_sd([x["times"]["errors"][0] for x in r if x["times"]["errors"]])[0],
        })

    man = load_manual()
    if man:
        row = {"who": "manual (you)"}
        if man["invoices"]:
            ids = [i for i in MANUAL_INVOICES if i in man["invoices"]]
            s = score_invoices(man["invoices"], ids)
            row["invoices_field_accuracy_INV001_010"] = round(s["inv_field_accuracy"], 4)
            row["invoices_fully_correct_INV001_010"] = round(s["inv_fully_correct_rate"], 4)
            if "invoices" in man["minutes"]:
                row["seconds_per_invoice"] = round(man["minutes"]["invoices"][0] * 60 / len(ids), 1)
        if man["assign"]:
            ids = [e for e in sorted(KEY_CAT)[:20] if e in man["assign"]]
            row["categorisation_accuracy_LG001_020"] = round(score_categorisation(man["assign"], ids)["cat_accuracy"], 4)
            if "categorise" in man["minutes"]:
                row["seconds_per_20_entries"] = round(man["minutes"]["categorise"][0] * 60 * 20 / len(ids), 1)
        if man["errors"] is not None:
            s = score_errors(man["errors"])
            row["errors_recall"] = round(s["err_recall"], 4)
            row["errors_precision"] = round(s["err_precision"], 4)
            if "errors" in man["minutes"]:
                row["seconds_for_ledger_review"] = round(man["minutes"]["errors"][0] * 60, 1)
        manual_rows.append(row)

    def write(name, rows):
        if not rows:
            return
        cols = []
        for r in rows:
            for k in r:
                if k not in cols:
                    cols.append(k)
        with open(os.path.join(RES, name), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)

    write("summary.csv", summary_rows)
    write("summary_by_run.csv", by_run_rows)
    write("invoice_field_accuracy.csv", field_rows)
    write("invoice_template_accuracy.csv", tpl_rows)
    write("error_detection_by_type.csv", errtype_rows)
    write("categorisation_confusions.csv", conf_rows)
    write("manual_comparison.csv", manual_rows)

    # readable printout
    print(f"\n{'model':28} {'runs':>4} {'inv.fields':>10} {'inv.100%':>9} {'categ.':>7} "
          f"{'err.P':>6} {'err.R':>6} {'s/invoice':>9}")
    for s in summary_rows:
        def g(k):
            v = s.get(k, "")
            return f"{v:.1%}" if isinstance(v, float) and k != "sec_per_invoice" else (str(v) if v != "" else "-")
        print(f"{s['model'][:28]:28} {s['runs']:>4} {g('inv_field_accuracy'):>10} {g('inv_fully_correct_rate'):>9} "
              f"{g('cat_accuracy'):>7} {g('err_precision'):>6} {g('err_recall'):>6} {s.get('sec_per_invoice', '-'):>9}")
    if man:
        print("\nManual baseline found and included in results/manual_comparison.csv")
    print("\nAll tables saved in the results/ folder.")


if __name__ == "__main__":
    main()
