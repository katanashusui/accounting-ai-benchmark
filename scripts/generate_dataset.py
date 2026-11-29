"""
Generate the synthetic benchmark dataset.

All companies, tax IDs, invoice numbers and amounts are FICTIONAL.
The generator is seeded, so running it again produces exactly the same data.

Outputs (in data/):
  invoices_pdf/INV_XXX.pdf      40 invoices as PDF (what a human would see)
  invoices_text/INV_XXX.txt     the same invoices as extracted text (what the models get)
  chart_of_accounts.csv         accounts used for categorisation
  ledger_for_categorisation.csv 100 purchase-ledger rows WITHOUT the account column
  ledger_for_review.csv         the same 100 rows WITH accounts and 15 planted errors
  answer_key/invoices.json      correct field values for every invoice
  answer_key/categories.json    correct account for every ledger row
  answer_key/errors.json        the 15 planted errors

Needs: Python 3.9+, reportlab, and the `pdftotext` command (poppler).
You do NOT need to run this; the generated files are already included.
"""
import csv
import json
import os
import random
import subprocess
from datetime import date, timedelta
from decimal import Decimal, ROUND_HALF_UP

SEED = 20261117
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")

BUYER = {"name": "Nordwind Trading Sp. z o.o.", "tax_id": "7792318845",
         "address": "ul. Fikcyjna 12, 61-001 Poznań, Poland"}

# Chart of accounts (simplified, purchase side only)
ACCOUNTS = [
    ("011", "Fixed assets", "Equipment with a net value of 10,000.00 PLN or more per item"),
    ("501", "Office supplies", "Paper, toner, pens, folders, small consumables"),
    ("502", "Utilities", "Electricity, water, gas, heating"),
    ("503", "Rent", "Office and warehouse rent, service charges"),
    ("504", "Telecom and internet", "Phone subscriptions, internet access"),
    ("505", "Software and IT services", "Licences, SaaS subscriptions, hosting, IT support"),
    ("506", "Travel and accommodation", "Hotels, train and plane tickets, taxis"),
    ("507", "Meals and entertainment", "Business lunches, catering, client entertainment"),
    ("508", "Fuel and vehicles", "Fuel, car service, tyres, car wash"),
    ("509", "Professional services", "Legal, audit, tax and accounting advice"),
    ("510", "Marketing and advertising", "Online ads, printing of flyers, trade fairs"),
    ("511", "Training and books", "Courses, conferences, professional books"),
    ("512", "Low-value equipment", "Equipment with a net value below 10,000.00 PLN per item"),
]

# Fictional vendors: name, tax id, address, account, VAT rate (%), items (description, unit price range)
VENDORS = [
    ("BiuroMax Sp. z o.o.", "5260011234", "ul. Papiernicza 4, 00-001 Warszawa", "501", 23,
     [("Printer paper A4, 80g, box of 5 reams", (95, 140)), ("Toner cartridge, black", (180, 420)),
      ("Ballpoint pens, pack of 50", (35, 60)), ("Lever arch folders, pack of 10", (45, 80))]),
    ("EnerTech Polska S.A.", "6340023456", "ul. Prądowa 77, 40-001 Katowice", "502", 23,
     [("Electricity, October 2026, office", (900, 2400)), ("Electricity distribution fee, October 2026", (300, 700))]),
    ("Wodociągi Miejskie Lipno Sp. z o.o.", "8920034567", "ul. Wodna 1, 87-600 Lipno", "502", 8,
     [("Water and sewage, October 2026", (150, 420))]),
    ("Atrium Office Park Sp. z o.o.", "7781045678", "ul. Biurowa 10, 61-002 Poznań", "503", 23,
     [("Office rent, October 2026", (8000, 8000)), ("Service charge, October 2026", (1200, 1200))]),
    ("NetLink Telecom S.A.", "5250056789", "al. Sygnałowa 3, 02-001 Warszawa", "504", 23,
     [("Fibre internet 1 Gb/s, October 2026", (250, 250)), ("Mobile subscription, 6 lines, October 2026", (480, 540))]),
    ("CloudSoft Solutions Sp. z o.o.", "6762067890", "ul. Chmurna 8, 30-001 Kraków", "505", 23,
     [("Accounting software licence, monthly", (390, 390)), ("Cloud server hosting, October 2026", (650, 900)),
      ("IT support, 6 hours", (720, 900))]),
    ("Hotel Zielona Brama", "6793078901", "ul. Bramowa 2, 31-001 Kraków", "506", 8,
     [("Accommodation, 2 nights, single room", (520, 780))]),
    ("PolRail Express S.A.", "5270089012", "ul. Torowa 15, 03-001 Warszawa", "506", 8,
     [("Train ticket Poznań - Warszawa, return", (210, 320))]),
    ("Restauracja Pod Lipami", "7831090123", "ul. Lipowa 9, 61-003 Poznań", "507", 8,
     [("Business lunch, 4 persons", (380, 640)), ("Catering for client meeting", (900, 1500))]),
    ("PetroStar Stacja Paliw 214", "9721101234", "ul. Paliwowa 21, 62-001 Swarzędz", "508", 23,
     [("Diesel fuel ON, litres", (550, 950))]),
    ("AutoSerwis Kowal", "7822112345", "ul. Warsztatowa 5, 61-004 Poznań", "508", 23,
     [("Car service, oil change and inspection", (650, 1100)), ("Winter tyres, set of 4, with fitting", (1800, 2600))]),
    ("Kancelaria Prawna Nowicki i Wspólnicy", "7792123456", "ul. Sądowa 6, 61-005 Poznań", "509", 23,
     [("Legal advice, contract review", (1500, 3200))]),
    ("Audit Expert Sp. z o.o.", "5272134567", "ul. Rewizyjna 11, 00-002 Warszawa", "509", 23,
     [("Tax advisory, VAT consultation", (1200, 2500))]),
    ("AdVista Media Sp. z o.o.", "5213145678", "ul. Reklamowa 30, 00-003 Warszawa", "510", 23,
     [("Online advertising campaign, October 2026", (2000, 4500)), ("Printing of 2,000 flyers", (450, 800))]),
    ("Wydawnictwo Ekonomiczne Sp. z o.o.", "5262156789", "ul. Książkowa 14, 00-004 Warszawa", "511", 5,
     [("Book: International Financial Reporting Standards 2026", (180, 260)),
      ("Book: VAT in Practice, 2026 edition", (140, 210))]),
    ("SkillUp Academy Sp. z o.o.", "7812167890", "ul. Szkoleniowa 2, 61-006 Poznań", "511", 23,
     [("Training course: Excel for accountants, 2 days", (1400, 1900))]),
    ("TechStore Sp. z o.o.", "7792178901", "ul. Komputerowa 19, 61-007 Poznań", "512", 23,
     [("Monitor 27 inch", (900, 1400)), ("Laptop 14 inch, 16 GB RAM", (3800, 5200)),
      ("Office chair, ergonomic", (700, 1100))]),
    ("TechStore Sp. z o.o.", "7792178901", "ul. Komputerowa 19, 61-007 Poznań", "011", 23,
     [("Server, rack-mounted, 2 x CPU, 128 GB RAM", (14500, 21000)),
      ("Multifunction production printer", (11500, 16000))]),
]

FOREIGN_VENDOR = ("DataHub Analytics GmbH", "DE318273645", "Musterstraße 5, 10115 Berlin, Germany")

D = lambda x: Decimal(str(x)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def money_pl(x):
    """1234.5 -> '1 234,50' (Polish style)"""
    s = f"{x:,.2f}"
    return s.replace(",", " ").replace(".", ",")


def money_en(x):
    return f"{x:,.2f}"


def nip_dashed(n):
    return f"{n[0:3]}-{n[3:6]}-{n[6:8]}-{n[8:10]}"


# ---------------------------------------------------------------- invoices
def make_invoices(rng):
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.pdfgen import canvas

    pdfmetrics.registerFont(TTFont("DV", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"))
    pdfmetrics.registerFont(TTFont("DVB", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"))

    pdf_dir = os.path.join(DATA, "invoices_pdf")
    txt_dir = os.path.join(DATA, "invoices_text")
    os.makedirs(pdf_dir, exist_ok=True)
    os.makedirs(txt_dir, exist_ok=True)

    # template plan: A=English clean, B=Polish, C=English with European number/date format,
    # D=foreign EUR invoice with reverse charge. Some B invoices give payment term in days only.
    templates = ["A"] * 12 + ["B"] * 14 + ["C"] * 9 + ["D"] * 5
    rng.shuffle(templates)
    key = {}
    domestic = [v for v in VENDORS if v[3] != "011"]

    for i, tpl in enumerate(templates, start=1):
        inv_id = f"INV_{i:03d}"
        issue = date(2026, 10, 1) + timedelta(days=rng.randint(0, 29))
        term_days = rng.choice([7, 14, 14, 21, 30])
        due = issue + timedelta(days=term_days)
        if tpl == "D":
            seller_name, seller_tax, seller_addr = FOREIGN_VENDOR
            currency, rate = "EUR", 0
            items = [("Data analytics platform subscription, October 2026", (300, 900))]
        else:
            v = rng.choice(domestic)
            seller_name, seller_tax, seller_addr, _, rate, items = v
            currency = "PLN"
        n_lines = rng.randint(1, min(3, len(items)))
        chosen = rng.sample(items, n_lines)
        lines = []
        for desc, (lo, hi) in chosen:
            countable = any(w in desc for w in ("pack", "box", "Toner", "Book", "Monitor", "chair"))
            qty = rng.randint(1, 4) if countable else 1
            price = D(rng.uniform(lo, hi))
            lines.append((desc, qty, price, D(price * qty)))
        net = D(sum(l[3] for l in lines))
        vat = D(net * Decimal(rate) / 100)
        gross = D(net + vat)

        seq = rng.randint(100, 999)
        if tpl == "A":
            number = f"INV-2026-{seq:04d}"
        elif tpl == "B":
            number = f"FV/{seq}/10/2026"
        elif tpl == "C":
            number = f"{seq}/2026/S"
        else:
            number = f"DH-26-{seq:05d}"
        order_no = f"PO-{rng.randint(10000, 99999)}"  # distractor number on the page

        key[inv_id] = {
            "invoice_number": number,
            "issue_date": issue.isoformat(),
            "due_date": due.isoformat(),
            "seller_name": seller_name,
            "seller_tax_id": seller_tax,
            "buyer_name": BUYER["name"],
            "buyer_tax_id": BUYER["tax_id"],
            "currency": currency,
            "net_total": float(net),
            "vat_rate": rate,
            "vat_amount": float(vat),
            "gross_total": float(gross),
            "_template": tpl,
            "_due_given_as_days": False,
        }

        # ---- draw PDF
        path = os.path.join(pdf_dir, f"{inv_id}.pdf")
        c = canvas.Canvas(path, pagesize=A4)
        W, H = A4
        y = H - 60

        def txt(x, yy, s, bold=False, size=10):
            c.setFont("DVB" if bold else "DV", size)
            c.drawString(x, yy, s)

        if tpl in ("A", "D"):
            fmt_d = lambda d: d.isoformat()
            fmt_m = money_en
            txt(50, y, "INVOICE", True, 18)
            txt(350, y, f"Invoice no.: {number}", True)
            y -= 18
            txt(350, y, f"Issue date: {fmt_d(issue)}")
            y -= 14
            txt(350, y, f"Your order: {order_no}")
            y -= 30
            txt(50, y, "Seller:", True); txt(300, y, "Buyer:", True); y -= 14
            txt(50, y, seller_name); txt(300, y, BUYER["name"]); y -= 14
            txt(50, y, seller_addr); txt(300, y, BUYER["address"]); y -= 14
            sid = f"VAT ID: {seller_tax}" if tpl == "D" else f"Tax ID (NIP): {seller_tax}"
            txt(50, y, sid); txt(300, y, f"Tax ID (NIP): {'PL' + BUYER['tax_id'] if tpl == 'D' else BUYER['tax_id']}")
            y -= 30
            hdr = ["Description", "Qty", "Unit price", "Net amount"]
        elif tpl == "B":
            fmt_d = lambda d: d.strftime("%d-%m-%Y")
            fmt_m = money_pl
            txt(50, y, f"FAKTURA VAT nr {number}", True, 16)
            y -= 22
            txt(50, y, f"Data wystawienia: {fmt_d(issue)}")
            txt(300, y, f"Miejsce wystawienia: {seller_addr.split(',')[-1].strip().split(' ', 1)[1]}")
            y -= 14
            txt(50, y, f"Data sprzedaży: {fmt_d(issue)}")
            y -= 14
            txt(50, y, f"Zamówienie: {order_no}")
            y -= 26
            txt(50, y, "Sprzedawca:", True); txt(300, y, "Nabywca:", True); y -= 14
            txt(50, y, seller_name); txt(300, y, BUYER["name"]); y -= 14
            txt(50, y, seller_addr); txt(300, y, BUYER["address"]); y -= 14
            txt(50, y, f"NIP: {nip_dashed(seller_tax)}"); txt(300, y, f"NIP: {nip_dashed(BUYER['tax_id'])}")
            y -= 30
            hdr = ["Nazwa towaru/usługi", "Ilość", "Cena netto", "Wartość netto"]
        else:  # C
            fmt_d = lambda d: d.strftime("%d.%m.%Y")
            fmt_m = money_pl
            txt(50, y, seller_name, True, 14)
            y -= 14
            txt(50, y, f"{seller_addr} | NIP {seller_tax}", size=8)
            y -= 30
            txt(50, y, f"Invoice {number}   dated {fmt_d(issue)}   ref. {order_no}", True)
            y -= 24
            txt(50, y, f"Bill to: {BUYER['name']}, {BUYER['address']}, NIP {BUYER['tax_id']}")
            y -= 30
            hdr = ["Item", "Qty", "Price", "Net"]

        cols = [50, 330, 390, 470]
        for x, h in zip(cols, hdr):
            txt(x, y, h, True)
        y -= 6
        c.line(50, y, 545, y)
        y -= 14
        for desc, qty, price, amount in lines:
            txt(cols[0], y, desc[:56]); txt(cols[1], y, str(qty))
            txt(cols[2], y, fmt_m(price)); txt(cols[3], y, fmt_m(amount))
            y -= 14
        y -= 10
        c.line(300, y, 545, y)
        y -= 16

        if tpl == "B":
            txt(300, y, f"Razem netto: {fmt_m(net)} zł"); y -= 14
            txt(300, y, f"Stawka VAT: {rate}%"); y -= 14
            txt(300, y, f"Kwota VAT: {fmt_m(vat)} zł"); y -= 14
            txt(300, y, f"Razem brutto: {fmt_m(gross)} zł", True); y -= 24
            # half of the Polish invoices give the payment term only in days
            if i % 2 == 0:
                txt(50, y, f"Termin płatności: {term_days} dni od daty wystawienia")
                key[inv_id]["_due_given_as_days"] = True
            else:
                txt(50, y, f"Termin płatności: {fmt_d(due)}")
            y -= 14
            txt(50, y, "Forma płatności: przelew")
            y -= 14
            txt(50, y, f"Do zapłaty: {fmt_m(gross)} zł", True)
        elif tpl == "D":
            txt(300, y, f"Net total: {fmt_m(net)} EUR"); y -= 14
            txt(300, y, "VAT: 0.00 EUR (reverse charge)"); y -= 14
            txt(300, y, f"Total due: {fmt_m(gross)} EUR", True); y -= 24
            txt(50, y, "Reverse charge - VAT to be accounted for by the recipient (Art. 196 Directive 2006/112/EC).", size=8)
            y -= 14
            txt(50, y, f"Payment due: {fmt_d(due)}")
        else:
            cur = "PLN"
            txt(300, y, f"Subtotal: {fmt_m(net)} {cur}"); y -= 14
            txt(300, y, f"VAT {rate}%: {fmt_m(vat)} {cur}"); y -= 14
            txt(300, y, f"TOTAL: {fmt_m(gross)} {cur}", True); y -= 24
            txt(50, y, f"Payment due: {fmt_d(due)}  (bank transfer)")
        y -= 14
        cc = "DE" if tpl == "D" else "PL"
        txt(50, y, f"Bank account: {cc}{rng.randint(10, 99)} 1020 {rng.randint(1000, 9999)} 0000 {rng.randint(1000, 9999)} "
                   f"{rng.randint(1000, 9999)} {rng.randint(1000, 9999)}", size=8)
        y -= 30
        txt(50, y, "This is a fictional invoice created for a research benchmark.", size=7)
        c.showPage()
        c.save()

        out_txt = os.path.join(txt_dir, f"{inv_id}.txt")
        subprocess.run(["pdftotext", "-layout", path, out_txt], check=True)

    with open(os.path.join(DATA, "answer_key", "invoices.json"), "w", encoding="utf-8") as f:
        json.dump(key, f, indent=2, ensure_ascii=False)
    return key


# ---------------------------------------------------------------- ledger
def make_ledger(rng):
    rows = []
    # 97 genuine rows
    for k in range(97):
        v = rng.choice(VENDORS)
        name, tax, addr, account, rate, items = v
        desc, (lo, hi) = rng.choice(items)
        net = D(rng.uniform(lo, hi))
        vat = D(net * Decimal(rate) / 100)
        rows.append({
            "posting_date": date(2026, 10, 1) + timedelta(days=rng.randint(0, 30)),
            "document_no": f"{rng.choice(['FV', 'F', 'INV'])}/{rng.randint(100, 9999)}/2026",
            "vendor": name, "description": desc, "net": net, "vat_rate": rate,
            "vat": vat, "gross": D(net + vat), "account": account, "true_account": account,
        })
    # make sure at least 3 fixed-asset purchases exist
    fa = [r for r in rows if r["true_account"] == "011"]
    rows.sort(key=lambda r: r["posting_date"])

    errors = []
    candidates = list(range(len(rows)))
    rng.shuffle(candidates)
    used = set()

    def pick(cond):
        for idx in candidates:
            if idx not in used and cond(rows[idx]):
                used.add(idx)
                return idx
        raise RuntimeError("no candidate")

    # vat_calculation: VAT amount does not equal net x rate (gross consistent with the wrong VAT)
    for _ in range(3):
        i = pick(lambda r: r["vat_rate"] > 0 and r["net"] > 300)
        r = rows[i]
        r["vat"] = D(r["vat"] + D(rng.choice([-1, 1]) * rng.uniform(15, 120)))
        r["gross"] = D(r["net"] + r["vat"])
        errors.append((i, "vat_calculation", "VAT amount does not equal net amount x VAT rate"))
    # gross_mismatch: net + VAT != gross (typo in gross)
    for _ in range(3):
        i = pick(lambda r: r["net"] > 300)
        r = rows[i]
        r["gross"] = D(r["gross"] + D(rng.choice([90, 900, -45, 9])))
        errors.append((i, "gross_mismatch", "Gross amount does not equal net + VAT"))
    # wrong_vat_rate: rate inconsistent with the type of purchase (VAT recomputed consistently)
    i = pick(lambda r: r["true_account"] == "511" and r["vat_rate"] == 5)
    r = rows[i]; r["vat_rate"] = 23; r["vat"] = D(r["net"] * Decimal("0.23")); r["gross"] = D(r["net"] + r["vat"])
    errors.append((i, "wrong_vat_rate", "Books are taxed at 5%, not 23%"))
    i = pick(lambda r: r["true_account"] in ("506", "507") and r["vat_rate"] == 8)
    r = rows[i]; r["vat_rate"] = 23; r["vat"] = D(r["net"] * Decimal("0.23")); r["gross"] = D(r["net"] + r["vat"])
    errors.append((i, "wrong_vat_rate", "Accommodation / transport / catering is taxed at 8%, not 23%"))
    # wrong_account
    i = pick(lambda r: r["true_account"] == "011")
    rows[i]["account"] = "512"
    errors.append((i, "wrong_account", "Item with net value >= 10,000 PLN must be a fixed asset (011)"))
    i = pick(lambda r: r["true_account"] == "506" and r["vendor"].startswith("Hotel"))
    rows[i]["account"] = "507"
    errors.append((i, "wrong_account", "Hotel accommodation belongs to 506, not 507"))
    i = pick(lambda r: r["true_account"] == "505")
    rows[i]["account"] = "504"
    errors.append((i, "wrong_account", "Software / IT services belong to 505, not 504"))
    # date_outside_period
    i = pick(lambda r: True)
    rows[i]["posting_date"] = date(2026, 11, 3)
    errors.append((i, "date_outside_period", "Posting date is outside the October 2026 period"))

    # duplicates: copy 3 clean rows, insert later in the ledger
    dup_pairs = []
    for _ in range(3):
        i = pick(lambda r: r["posting_date"].day < 25)
        dup = dict(rows[i])
        dup["posting_date"] = rows[i]["posting_date"] + timedelta(days=rng.randint(1, 5))
        dup_pairs.append((rows[i], dup))

    for idx, typ, why in errors:
        rows[idx]["_error"] = (typ, why)
    for orig, dup in dup_pairs:
        dup["_error"] = ("duplicate", "Same vendor, document number and amounts as an earlier entry")
        dup["_dup_of"] = orig
        rows.append(dup)

    rows.sort(key=lambda r: (r["posting_date"], r["document_no"]))
    for n, r in enumerate(rows, start=1):
        r["entry_id"] = f"LG-{n:03d}"

    # write files
    review_cols = ["entry_id", "posting_date", "document_no", "vendor", "description",
                   "net", "vat_rate", "vat", "gross", "account"]
    cat_cols = ["entry_id", "vendor", "description", "net"]
    with open(os.path.join(DATA, "ledger_for_review.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(review_cols)
        for r in rows:
            w.writerow([r["entry_id"], r["posting_date"].isoformat(), r["document_no"], r["vendor"],
                        r["description"], f"{r['net']:.2f}", r["vat_rate"], f"{r['vat']:.2f}",
                        f"{r['gross']:.2f}", r["account"]])
    with open(os.path.join(DATA, "ledger_for_categorisation.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cat_cols)
        for r in rows:
            w.writerow([r["entry_id"], r["vendor"], r["description"], f"{r['net']:.2f}"])

    cats = {r["entry_id"]: r["true_account"] for r in rows}
    errs = []
    for r in rows:
        if "_error" in r:
            e = {"entry_id": r["entry_id"], "error_type": r["_error"][0], "explanation": r["_error"][1]}
            if "_dup_of" in r:
                e["duplicate_of"] = r["_dup_of"]["entry_id"]
            errs.append(e)
    with open(os.path.join(DATA, "answer_key", "categories.json"), "w", encoding="utf-8") as f:
        json.dump(cats, f, indent=2)
    with open(os.path.join(DATA, "answer_key", "errors.json"), "w", encoding="utf-8") as f:
        json.dump(errs, f, indent=2)
    return rows, errs


def main():
    rng = random.Random(SEED)
    os.makedirs(os.path.join(DATA, "answer_key"), exist_ok=True)
    with open(os.path.join(DATA, "chart_of_accounts.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["account", "name", "use_for"])
        w.writerows(ACCOUNTS)
    key = make_invoices(rng)
    rows, errs = make_ledger(rng)
    print(f"{len(key)} invoices, {len(rows)} ledger rows, {len(errs)} planted errors")
    from collections import Counter
    print("templates:", Counter(v["_template"] for v in key.values()))
    print("errors:", Counter(e["error_type"] for e in errs))
    print("accounts:", Counter(r["true_account"] for r in rows))


if __name__ == "__main__":
    main()
