import io
import os
import json
import re
from datetime import date
from xml.sax.saxutils import escape
import numpy as np
import pandas as pd
import requests

from msedcl_parser import parse_msedcl_pdf, to_app_row
from recommendations import add_recommendations
from msme_suite import render_suite, pack_entries, unpack_entries, SAVE_EDITOR_KEYS
from access import UsageStore, parse_codes, check_login, ADMIN_LABEL
import markets as MK
import energy_core as EC
from us_tools import render_us_tools

NUM_COLS = ["kwh", "kvah", "units", "amount", "gross_amount", "max_demand_kva", "contracted_kva",
            "power_factor", "total_current_charges", "fixed_charge", "demand_charge", "wheeling_charge",
            "energy_charge", "tod_charge", "fuel_adjustment", "duty_tax", "tax_on_sale", "excess_demand",
            "tcs", "pf_adjustment", "subsidy_rebate", "prompt_payment_discount", "billed_demand",
            "demand_rate", "energy_rate", "min_billing_pct", "pct75_highest_md", "ed_pct",
            "tod_a_units", "tod_b_units", "tod_c_units", "tod_d_units", "tod_c_rate", "tod_d_rate",
            "grid_support_charge", "incremental_rebate", "bulk_rebate", "lf_incentive", "rebate_rate",
            "solar_capacity_kw", "solar_gen_kwh", "export_kwh", "import_kwh",
            "on_peak_kwh", "mid_peak_kwh", "off_peak_kwh", "on_peak_rate", "mid_peak_rate", "off_peak_rate",
            "on_peak_kw"]
ITEMS = ["fixed_charge", "demand_charge", "wheeling_charge", "energy_charge", "tod_charge",
         "fuel_adjustment", "duty_tax", "tax_on_sale", "grid_support_charge", "excess_demand", "tcs",
         "pf_adjustment", "incremental_rebate", "bulk_rebate", "lf_incentive"]   # credits are negative amounts
LABEL = {"fixed_charge": "Fixed charge", "demand_charge": "Demand charge",
         "wheeling_charge": "Wheeling charge", "energy_charge": "Energy charge",
         "tod_charge": "Time-of-day (TOD) adjustment", "fuel_adjustment": "Fuel adjustment (FAC)",
         "duty_tax": "Electricity duty", "tax_on_sale": "Tax on sale",
         "excess_demand": "Excess demand charge", "tcs": "Tax collected at source",
         "pf_adjustment": "Power factor adjustment", "grid_support_charge": "Grid support charge",
         "incremental_rebate": "Incremental consumption rebate", "bulk_rebate": "Bulk consumption rebate",
         "lf_incentive": "Load factor incentive"}
OK = "Confirmed from bill"
CHECK = "Needs verification"
def _lc(label):
    """Lower-case a charge label for a sentence but keep the acronyms upper-case."""
    return label.lower().replace("(fac)", "(FAC)").replace("(tod)", "(TOD)")


HIST_PCT = 0.75   # India (MSEDCL): 75% of the highest demand in the preceding 11 months. US ratchets are
                  # utility-specific and are entered by the preparer in the demand tool.
MKT = MK.get_market(None)   # replaced from the sidebar selection when the app runs

READER_COLS = ["month", "kwh", "kvah", "total_current_charges", "amount_payable", "demand_charge",
               "wheeling_charge", "energy_charge", "tod_charge", "fuel_adjustment", "duty_tax",
               "tax_on_sale", "excess_demand", "tcs", "fixed_charge", "pf_adjustment", "subsidy_rebate",
               "prompt_payment_discount", "max_demand", "contract_demand", "billed_demand", "demand_rate",
               "energy_rate", "min_billing_pct", "pct75_highest_md", "ed_pct", "demand_unit",
               "power_factor", "tariff_category", "tod_a_units", "tod_b_units", "tod_c_units",
               "tod_d_units", "tod_c_rate", "tod_d_rate", "grid_support_charge", "incremental_rebate", "bulk_rebate",
               "lf_incentive", "rebate_rate", "pct75_highest_md_month", "source",
               "solar_capacity_kw", "solar_gen_kwh", "export_kwh", "import_kwh",
               "on_peak_kwh", "mid_peak_kwh", "off_peak_kwh", "on_peak_rate", "mid_peak_rate", "off_peak_rate",
               "on_peak_kw"]

READER_PROMPT = """You are reading an electricity bill. Return ONLY JSON in this shape:
{
 "current": {
  "month": "YYYY-MM of the consumption period, not the bill date",
  "kwh": number, "kvah": number,
  "total_current_charges": number, "amount_payable": number,
  "fixed_charge": number, "demand_charge": number, "wheeling_charge": number,
  "energy_charge": number, "tod_charge": number, "fuel_adjustment": number,
  "duty_tax": number, "tax_on_sale": number, "excess_demand": number, "tcs": number,
  "pf_adjustment": number, "subsidy_rebate": number, "prompt_payment_discount": number,
  "max_demand": number, "contract_demand": number, "billed_demand": number,
  "demand_rate": number, "energy_rate": number, "min_billing_pct": number,
  "demand_unit": "kW or kVA", "power_factor": number, "tariff_category": "text",
  "tod_a_units": number, "tod_b_units": number, "tod_c_units": number, "tod_d_units": number,
  "tod_c_rate": number, "tod_d_rate": number,
  "grid_support_charge": number, "incremental_rebate": number, "bulk_rebate": number,
  "lf_incentive": number, "rebate_rate": number,
  "pct75_highest_md": number, "pct75_highest_md_month": "JUN", "ed_pct": number,
  "solar_capacity_kw": number, "solar_gen_kwh": number, "export_kwh": number, "import_kwh": number
 },
 "history": [{"month": "YYYY-MM", "kvah": number, "power_factor": number, "max_demand": number}]
}
Rules: use null for anything not printed on the bill. Plain numbers only, no commas or
currency symbols. Each charge goes in its OWN field: duty_tax is electricity duty only; tax on
sale, wheeling and the time-of-day (TOD) adjustment are separate fields. Prompt payment discount
is its own field and is NOT a subsidy. pf_adjustment is positive for a penalty and negative for
an incentive. subsidy_rebate is positive when it reduces the bill. Grid support charge is its own debit field. Consumption rebates and the load factor
incentive are credits: give incremental_rebate, bulk_rebate and lf_incentive as NEGATIVE numbers.
solar_capacity_kw is the "Solar Capacity" on the first page, solar_gen_kwh the "Total Solar Generation Units",
export_kwh and import_kwh the TOTAL row of the Rooftop RE Energy Settlement table; use null if the bill has no solar.
Note that "kwh" must be the printed Total Consumption (net of any solar adjustment), not the gross meter difference.
pct75_highest_md is the number printed beside "75% of highest demand in the preceding 11 months"
and pct75_highest_md_month its month. ed_pct is the electricity duty rate in %. Copy printed values only;
never calculate or guess. If the bill bills energy on kVAh, put the kVAh in "kvah".
"history" is the past-consumption table if the bill has one, else []. If the history is a bar
chart, use the kVAh printed above the blue current-year bars and never mix kWh and kVAh.
Do NOT include names, addresses, phone numbers, or consumer or account numbers."""

HISTORY_PROMPT = """This is an MSEDCL electricity bill. Read ONLY its charts and return ONLY JSON:
{"history": [{"month": "YYYY-MM", "kvah": number, "power_factor": number, "max_demand": number}]}
kvah = the number printed above each blue CURRENT YEAR bar in the CONSUMPTION TREND chart (ignore
the orange previous-year bars). power_factor = the number printed above each bar in the Power
Factor Trend chart. max_demand = the orange Recorded Demand line in the KVAMD chart, estimated
from the axis to the nearest 5 (it is not printed, so it is approximate). Months run left to right
and end with the bill month. Use null where unreadable. Do NOT include names, addresses or numbers."""


# ---------------------------- data preparation ----------------------------
def norm_month(m):
    try:
        return str(pd.Period(str(m).strip(), freq="M"))
    except Exception:
        raise ValueError("Month '" + str(m) + "' is not in YYYY-MM format (example: 2025-03)")


def prepare(df):
    df = df.copy()
    for c in NUM_COLS:
        if c not in df.columns:
            df[c] = np.nan
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["month"] = df["month"].astype(str).str.strip()
    df = df[~df["month"].isin(["", "nan", "None", "NaT"])]
    if df.empty:
        raise ValueError("No rows have a month.")
    df["month"] = df["month"].apply(norm_month)
    df = df.groupby("month", as_index=False).first()
    if df["amount"].isna().all() and df["gross_amount"].isna().all():
        raise ValueError("No bill amounts found. Fill in amount_payable or total_current_charges.")
    return df.sort_values("month").reset_index(drop=True)


def to_audit(raw):
    d = raw.copy()
    d.columns = [str(c).strip().lower() for c in d.columns]
    if "month" not in d.columns or not ({"kwh", "kvah"} & set(d.columns)):
        raise ValueError("The table needs a month column and a kwh or kvah column.")

    def col(n):
        return pd.to_numeric(d[n], errors="coerce") if n in d.columns else pd.Series(np.nan, index=d.index)

    d["amount"] = col("amount").fillna(col("amount_payable"))
    d["gross_amount"] = col("gross_amount").fillna(col("total_current_charges"))
    d["max_demand_kva"] = col("max_demand_kva").fillna(col("max_demand"))
    d["contracted_kva"] = col("contracted_kva").fillna(col("contract_demand"))
    kw, kv = col("kwh"), col("kvah")
    calc_pf = (kw / kv).where((kw / kv > 0) & (kw / kv <= 1))
    d["power_factor"] = col("power_factor").fillna(calc_pf)
    # usage basis: use kVAh when it covers at least as many months as kWh, so units are never mixed
    use_kvah = kv.notna().any() and kv.notna().sum() >= kw.notna().sum()
    d["units"] = kv if use_kvah else kw
    d["unit"] = "kVAh" if use_kvah else "kWh"
    return prepare(d)


def rows_from_responses(responses, include_history=True, demand_unit="kVA", market="India"):
    cur_rows, hist_rows = [], []
    for fname, data in responses:
        cur = dict(data.get("current") or {})
        cur["source"] = fname
        cur_rows.append(cur)
        row_demand_unit = cur.get("demand_unit") or demand_unit
        for h in data.get("history") or []:
            hist_rows.append({"month": h.get("month"), "kvah": h.get("kvah"),
                              "power_factor": h.get("power_factor"), "max_demand": h.get("max_demand"),
                              "kwh": h.get("kwh"), "amount_payable": h.get("amount_payable"),
                              "demand_unit": row_demand_unit if h.get("max_demand") is not None else None,
                              "source": fname + (" (history; chart demand may be approximate)" if market == "India" else " (history)")})
    rows = list(cur_rows)
    if include_history:
        seen = {r.get("month") for r in cur_rows}
        for h in hist_rows:
            if h["month"] and h["month"] not in seen:
                seen.add(h["month"])
                rows.append(h)
    return rows


# ------------------------------- analysis --------------------------------
def annual_basis(u):
    """Units for a full year. Uses the latest 12 consecutive months when they are available; otherwise scales the
    months available and says so, because a single month can sit well above or below the yearly average."""
    if u is None or len(u) == 0:
        return 0.0, 0, ""
    uu = u.sort_values("month")
    last12 = uu.tail(12)
    span = (pd.Period(last12["month"].iloc[-1]) - pd.Period(last12["month"].iloc[0])).n + 1
    if len(last12) == 12 and span == 12:
        return float(last12["units"].sum()), 12, "the latest 12 months"
    n = len(uu)
    return float(uu["units"].mean()) * 12, n, (f"scaled up from {n} month(s); a single month can be well above or "
                                               "below the yearly average, so read the 12-month charts for a firm figure")


def mod_z(s):
    med = s.median()
    mad = (s - med).abs().median()
    if mad == 0:
        return pd.Series(0.0, index=s.index)
    return 0.6745 * (s - med) / mad


def fetch_temps(lat, lon, months):
    start = pd.Period(months[0]).start_time.date()
    end = pd.Period(months[-1]).end_time.date()
    limit = (pd.Timestamp.today() - pd.Timedelta(days=7)).date()
    end = min(end, limit)
    r = requests.get("https://archive-api.open-meteo.com/v1/archive", params={
        "latitude": lat, "longitude": lon, "start_date": str(start), "end_date": str(end),
        "daily": "temperature_2m_mean", "timezone": "auto"}, timeout=30)
    r.raise_for_status()
    d = r.json()["daily"]
    t = pd.DataFrame({"date": pd.to_datetime(d["time"]), "t": d["temperature_2m_mean"]}).dropna()
    t["month"] = t["date"].dt.strftime("%Y-%m")
    g = t.groupby("month")["t"].agg(["mean", "count"])
    return g[g["count"] >= 20]["mean"].to_dict()


def analyze(df, p, temp_fn=None):
    F, W, A, K = [], [], [], {}
    p = dict(p)
    auto = []
    df = df.copy()
    unit = str(df["unit"].dropna().iloc[0]) if "unit" in df.columns and df["unit"].notna().any() else "kWh"
    bill_demand_units = (df["demand_unit"].dropna().astype(str).str.strip().str.lower().unique().tolist()
                         if "demand_unit" in df.columns else [])
    if len(bill_demand_units) == 1:
        demand_unit = "kVA" if bill_demand_units[0] == "kva" else "kW" if bill_demand_units[0] == "kw" else str(p.get("demand_unit") or MK.get_market(p.get("market"))["demand_unit"])
    else:
        demand_unit = str(p.get("demand_unit") or MK.get_market(p.get("market"))["demand_unit"])
        if len(bill_demand_units) > 1:
            W.append("Demand readings use mixed units. Confirm and standardise kW versus kVA before comparing demand or load factor.")
    p["demand_unit"] = demand_unit

    def fill(key, colname, label):
        if not p.get(key) and colname in df.columns and df[colname].notna().any():
            p[key] = float(df[colname].dropna().iloc[-1])
            auto.append(f"{label}: {p[key]:g} (read from the bill)")

    fill("energy_rate", "energy_rate", "Energy charge per unit")
    fill("demand_rate", "demand_rate", f"Demand charge per {p.get('demand_unit') or MK.get_market(p.get('market'))['demand_unit']} per month")
    fill("min_pct", "min_billing_pct", "Minimum billing demand (% of contract)")
    fill("rebate_rate", "rebate_rate", "Consumption rebate per unit")
    p.setdefault("rebate_rate", 0)
    p.setdefault("energy_rate", 0)
    p.setdefault("demand_rate", 0)
    p.setdefault("min_pct", 0)

    def act(title, why, tag, effort, kind="none", lo=None, hi=None, note=""):
        A.append(dict(title=title, why=why, tag=tag, effort=effort, kind=kind,
                      lo=lo, hi=hi, note=note,
                      basis="assumed" if "assum" in (note or "").lower() else None))

    K["unit"] = unit
    K["demand_unit"] = demand_unit
    df["cost"] = df["gross_amount"].fillna(df["amount"])
    K["cost_basis"] = "gross" if df["gross_amount"].notna().any() else "net"
    u = df[df["units"] > 0].copy()
    skipped = len(df) - len(u)
    if skipped:
        W.append(f"{skipped} row(s) have no {unit} and were left out of the usage and price analysis.")
    u["rate"] = u["cost"] / u["units"]
    u["days"] = u["month"].apply(lambda m: pd.Period(m).days_in_month)
    u["load_factor"] = [
        (EC.load_factors(row["units"], row["max_demand_kva"], row["days"] * 24)["elf"] or np.nan) * 100
        if pd.notna(row["max_demand_kva"]) and row["max_demand_kva"] > 0 else np.nan
        for _, row in u.iterrows()
    ]
    contract_all = df["contracted_kva"].dropna()
    cd_last = float(contract_all.iloc[-1]) if len(contract_all) else np.nan
    # Contract-demand load factor must use the same billed energy basis as the facility tariff.
    # For US bills this is normally kWh / kW; for some Indian tariffs it is kVAh / kVA.
    bill_basis = u["units"]
    u["lf_bill"] = np.where((bill_basis > 0) & (cd_last > 0),
                             bill_basis / (cd_last * u["days"] * 24) * 100, np.nan)
    u["temp"] = np.nan
    u["expected_kwh"] = np.nan

    # totals use only months that have BOTH a bill amount and usage, so the rate is never diluted
    priced = u[u["cost"].notna()]
    spend, punits = priced["cost"].sum(), priced["units"].sum()
    totals = {"spend": spend, "units": punits, "rate": spend / punits if punits else np.nan,
              "all_units": u["units"].sum(), "n_priced": len(priced)}
    if len(priced) < len(u):
        W.append(f"{len(u) - len(priced)} month(s) have usage but no bill amount (for example months taken "
                 "from a bill's history chart). Spend and cost per unit use only the "
                 f"{len(priced)} month(s) with an amount.")

    ann_units, ann_n, ann_note = annual_basis(u)
    ann_spend = ann_units * totals["rate"] if pd.notna(totals["rate"]) else 0.0
    price_ok = False
    subsidised = df["subsidy_rebate"].abs().sum() > 0 or (len(priced) and priced["rate"].median() < 1)
    if subsidised:
        W.append("A subsidy is present or cost per unit looks too low, so price findings were "
                 "skipped. Use a gross_amount column with the full charge before subsidy.")
    elif len(priced) >= 4:
        price_ok = True
        up = priced.copy()
        if len(up) >= 6:
            first, last = up["rate"].iloc[:3].mean(), up["rate"].iloc[-3:].mean()
            F.append((OK, f"Cost per {unit} moved from {first:.2f} (first 3 priced months) to "
                          f"{last:.2f} (last 3 priced months), a change of {(last / first - 1) * 100:.0f}%."))
        up["prev"] = up["rate"].shift(1)
        jumped = set()
        for _, r in up[up["rate"] > 1.08 * up["prev"]].iterrows():
            extra = (r["rate"] - r["prev"]) * r["units"]
            jumped.add(r["month"])
            F.append((CHECK, f"Cost per {unit} rose {(r['rate'] / r['prev'] - 1) * 100:.0f}% in "
                             f"{r['month']} ({r['prev']:.2f} to {r['rate']:.2f}), about {extra:,.0f} "
                             "more than at the previous month's rate. This may be a fuel adjustment "
                             "or tariff change, not necessarily an error. Check what changed on that bill."))
        big = up[up["rate"] > 1.08 * up["prev"]]
        if len(big):
            extra_all = ((big["rate"] - big["prev"]) * big["units"])
            i = extra_all.idxmax()
            act(f"Check the {big.loc[i, 'month']} bill for the rise in cost per {unit}",
                f"Cost per {unit} went from {big.loc[i, 'prev']:.2f} to {big.loc[i, 'rate']:.2f}.",
                CHECK, "Low", kind="oneoff", lo=0, hi=float(extra_all.loc[i]),
                note="one-off, and only if the rise proves to be a billing error")
        if len(up) >= 8:
            z = mod_z(up["rate"])
            med = up["rate"].median()
            for i in up.index[z.abs() > 3.5]:
                if up.loc[i, "month"] not in jumped:
                    F.append((CHECK, f"Cost per {unit} in {up.loc[i, 'month']} ({up.loc[i, 'rate']:.2f}) "
                                     f"is unusual compared with this client's other months (median {med:.2f})."))

    items = df[df[ITEMS].notna().any(axis=1)]
    breakdown = None
    if len(items):
        tot = items[ITEMS].fillna(0).sum()
        breakdown = pd.DataFrame({"item": ITEMS, "amount": tot.values})
        breakdown = breakdown[breakdown["amount"] != 0]
        net = tot.sum()
        grand = tot[tot > 0].sum()              # shares are of the gross charges; rebates are shown separately
        credits = -tot[tot < 0].sum()
        K["rebates"] = float(credits)
        if grand > 0:
            parts = [f"{_lc(LABEL[r['item']])} {r['amount'] / grand * 100:.0f}%"
                     for _, r in breakdown[breakdown["amount"] > 0].sort_values("amount", ascending=False).iterrows()
                     if r["amount"] >= 0.005 * grand]
            tail = (f" Rebates and incentives of {credits:,.0f} are deducted, leaving a net bill amount of {net:,.0f}." if credits > 0 else "")
            F.append((OK, f"Where the money goes ({len(items)} bill(s) with line items, "
                          f"{grand:,.0f} gross itemised charges): " + ", ".join(parts) + "." + tail))
        pen = items["pf_adjustment"].clip(lower=0).sum()
        inc = -items["pf_adjustment"].clip(upper=0).sum()
        if pen > 0:
            F.append((OK, f"Power factor penalty charged: {pen:,.0f}. Raising the power factor "
                          "(for example with a capacitor bank) can reduce or remove it."))
        K["pf_pen"] = float(pen)
        if pen > 0:
            per_year = pen / len(items) * 12
            act("Raise the power factor (capacitor bank / APFC panel)",
                f"A power factor penalty of {pen:,.0f} was charged on {len(items)} itemised bill(s).",
                OK, "Medium", kind="annual", lo=per_year, hi=per_year,
                note="if the same penalty continues")
        if inc > 0:
            F.append((OK, f"Power factor incentive earned: {inc:,.0f}. Keep the power factor where it is."))
        ex = items["excess_demand"].fillna(0).sum()
        if ex > 0:
            F.append((OK, f"Excess demand charges of {ex:,.0f} were billed. Recorded demand went above the "
                          "contract demand, so review the contract demand."))
        chk = items[items["total_current_charges"].notna() & (items[ITEMS].notna().sum(axis=1) >= 3)]
        for _, r in chk.iterrows():
            s = r[ITEMS].fillna(0).sum()
            if abs(s - r["total_current_charges"]) > max(2.0, 0.002 * r["total_current_charges"]):
                F.append((CHECK, f"In {r['month']} the line items add up to {s:,.0f} but the bill total "
                                 f"is {r['total_current_charges']:,.0f} (difference "
                                 f"{r['total_current_charges'] - s:,.0f}). A charge may be missing "
                                 "from the list or misread, so check the bill."))
        ppd = items["prompt_payment_discount"].dropna()
        if len(ppd) and ppd.sum() > 0:
            F.append((OK, f"A prompt payment discount of about {ppd.mean():,.0f} a month "
                          f"({ppd.mean() * 12:,.0f} a year) is available when the bill is paid by the early "
                          "date. Missing it also adds delay charges, so keep paying before that date."))

    f_min = p["min_pct"] / 100
    if p["energy_rate"] > 0:
        for _, r in df[df["energy_charge"].notna()].iterrows():
            bu = r["kvah"] if unit == "kVAh" and pd.notna(r["kvah"]) else r["units"]
            if pd.isna(bu):
                continue
            exp = bu * p["energy_rate"]
            if exp > 0 and abs(r["energy_charge"] - exp) > 0.03 * exp:
                F.append((CHECK, f"Energy charge in {r['month']} was {r['energy_charge']:,.0f}, but "
                                 f"{bu:,.0f} {unit} at the rate {p['energy_rate']:g} would be {exp:,.0f}. "
                                 "Slab rates or tiers may explain this; compare with the " + MK.get_market(p.get("market"))["tariff_doc"] + "."))
    if p["demand_rate"] > 0:
        # Reconstruct billing demand only from rules explicitly entered or printed on the bill.
        # A printed billed-demand determinant always takes precedence over a modelled value.
        ordered = df.sort_values("month")
        prior_adjusted = []
        ratchet_pct = HIST_PCT * 100 if p.get("market") == "India" else float(p.get("ratchet_pct") or 0.0)
        ratchet_months = int(p.get("ratchet_months") or 11)
        absolute_min = max(float(p.get("min_bill_kw") or 0.0), 0.0)
        pf_required = float(p.get("pf_required") or 0.0)
        for _, r in ordered.iterrows():
            has_recorded = pd.notna(r.get("max_demand_kva"))
            has_charge = pd.notna(r.get("demand_charge"))
            if not has_recorded:
                if has_charge and pd.notna(r.get("billed_demand")) and float(r["billed_demand"]) > 0:
                    billing = float(r["billed_demand"])
                    exp = billing * p["demand_rate"]
                    if exp > 0 and abs(float(r["demand_charge"]) - exp) > 0.03 * exp:
                        F.append((CHECK, f"Demand charge in {r['month']} was {float(r['demand_charge']):,.0f}, but "
                                         f"{billing:.1f} {demand_unit} billed demand at {p['demand_rate']:g} gives {exp:,.0f}. "
                                         "Check for additional demand components, seasonal rates or riders."))
                continue
            recorded = float(r["max_demand_kva"])
            pf = r.get("power_factor")
            pf = float(pf) / 100.0 if pd.notna(pf) and float(pf) > 1.5 else (float(pf) if pd.notna(pf) else None)
            adjusted = (EC.pf_adjusted_demand(recorded, pf, pf_required)
                        if demand_unit.lower() == "kw" and pf_required > 0 and pf is not None else recorded)
            if has_charge:
                if pd.notna(r.get("billed_demand")) and float(r["billed_demand"]) > 0:
                    billing = float(r["billed_demand"])
                else:
                    contract_for_month = float(r["contracted_kva"]) if pd.notna(r.get("contracted_kva")) else 0.0
                    min_contract = f_min * contract_for_month
                    if p.get("market") == "India" and pd.notna(r.get("pct75_highest_md")):
                        ratchet_floor = float(r["pct75_highest_md"])
                    else:
                        ratchet_floor = EC.ratchet_floor(prior_adjusted, ratchet_pct, ratchet_months)
                    billing = max(adjusted, min_contract, absolute_min, ratchet_floor)
                exp = billing * p["demand_rate"]
                if exp > 0 and abs(float(r["demand_charge"]) - exp) > 0.03 * exp:
                    F.append((CHECK, f"Demand charge in {r['month']} was {float(r['demand_charge']):,.0f}, but "
                                     f"{billing:.1f} {demand_unit} billing demand at {p['demand_rate']:g} would be {exp:,.0f}. "
                                     "Check for multiple demand components, seasonal rates, PF clauses, ratchets or other riders."))
            prior_adjusted.append(adjusted)

    # ----- existing on-site solar (net metering): billed units are net of exports -----
    if "solar_gen_kwh" in df.columns and df["solar_gen_kwh"].fillna(0).gt(0).any():
        sr = df[df["solar_gen_kwh"].fillna(0) > 0].iloc[-1]
        gen = float(sr["solar_gen_kwh"])
        exp_ = float(sr["export_kwh"]) if pd.notna(sr.get("export_kwh")) else 0.0
        capk = float(sr["solar_capacity_kw"]) if pd.notna(sr.get("solar_capacity_kw")) else 0.0
        billed_kwh = float(sr["kwh"]) if pd.notna(sr.get("kwh")) and sr["kwh"] > 0 else 0.0
        if billed_kwh > 0:
            plant = billed_kwh + gen
            K["solar"] = dict(cap=capk, gen=gen, export=exp_, self_used=gen - exp_, billed_kwh=billed_kwh,
                              plant_kwh=plant, month=str(sr["month"]))
            F.append((OK, f"Existing solar: {capk:.0f} kW installed. In {sr['month']} it generated {gen:,.0f} kWh, "
                          f"exported {exp_:,.0f} kWh and used {gen - exp_:,.0f} kWh on site. The billed {unit} are net "
                          f"of that, so the plant actually used about {plant:,.0f} kWh ({gen / billed_kwh * 100:.0f}% "
                          f"more than the {billed_kwh:,.0f} kWh billed). Load shares for efficiency measures are "
                          "applied to this larger figure."))

    # ----- contract demand -----
    obs = df[df["max_demand_kva"].notna()].sort_values("month").copy()
    n_dem = len(obs)
    src = obs["source"].astype(str) if "source" in obs.columns else pd.Series("", index=obs.index)
    n_dem_exact = (int((~src.str.contains("history", na=False)).sum())
                   if p.get("market") == "India" else n_dem)
    peak = None
    if n_dem and len(contract_all):
        contract = cd_last
        peak_obs = float(obs["max_demand_kva"].max())
        # MSEDCL prints a 75%-of-prior-11-months marker. Do not apply that India-specific
        # convention to US bills; US ratchets are utility/tariff-specific and separately entered.
        h = df["pct75_highest_md"].dropna() if p.get("market") == "India" else pd.Series(dtype=float)
        peak = max(peak_obs, float(h.iloc[-1]) / HIST_PCT) if len(h) else peak_obs
        util = peak / contract * 100
        inferred = bool(len(h)) and peak > peak_obs + 0.5
        K.update(peak=float(peak), contract=float(contract), util=float(util), n_dem=n_dem,
                 peak_obs=float(peak_obs), peak_inferred=inferred)
        approx = f"; {n_dem - n_dem_exact} of them were read from bill charts and are approximate" if n_dem > n_dem_exact else ""
        if inferred:
            hm = df["pct75_highest_md_month"].dropna() if "pct75_highest_md_month" in df.columns else pd.Series(dtype=object)
            when = f" (set in {str(hm.iloc[-1]).title()})" if len(hm) else ""
            F.append((OK, f"Peak demand in the last 12 months was about {peak:.0f} {demand_unit} against a contract demand of "
                          f"{contract:.0f} {demand_unit} ({util:.0f}% used). The latest reading itself was {peak_obs:.0f} {demand_unit}; the higher "
                          f"figure is worked out from the {float(h.iloc[-1]):.0f} {demand_unit} the bill prints as 75% of the highest "
                          f"demand in the previous 11 months{when}. It is an inference from the bill, not a meter reading."))
        else:
            F.append((OK, f"Highest recorded demand was {peak:.1f} {demand_unit} against a contract demand of "
                          f"{contract:.1f} {demand_unit} ({util:.0f}% used, from {n_dem} month(s) of readings{approx})."))
        for _, r in obs.iterrows():
            if pd.notna(r.get("pct75_highest_md")):
                prior = r["pct75_highest_md"] / HIST_PCT
                if prior > 0 and r["max_demand_kva"] > 1.2 * prior:
                    F.append((CHECK, f"Recorded demand in {r['month']} was {r['max_demand_kva']:.0f} {demand_unit}, "
                                     f"{(r['max_demand_kva'] / prior - 1) * 100:.0f}% above the highest of the "
                                     f"previous 11 months (about {prior:.0f} {demand_unit}). Find out what changed (a new "
                                     "machine, simultaneous starts, a fault) before deciding on the contract demand."))
        d_lo = d_hi = None
        if util > 100:
            F.append((CHECK, f"Recorded demand is above the contract demand ({demand_unit}). Check the bill for "
                             "penalties, or whether the contract demand should be raised."))
        elif util < 75:
            lo_c, hi_c = peak * 1.05, peak * 1.20
            txt = (f"Contract demand may be higher than needed. A level between {lo_c:.1f} and "
                   f"{hi_c:.1f} would still cover the highest recorded demand with a margin.")
            if n_dem_exact < 6:
                txt += (f" Only {n_dem_exact} month(s) of exact demand readings are available. Collect a "
                        "full year before changing anything.")
            ratchet_pct = HIST_PCT * 100 if p.get("market") == "India" else float(p.get("ratchet_pct") or 0.0)
            absolute_min = max(float(p.get("min_bill_kw") or 0.0), 0.0)
            if p["demand_rate"] > 0 and (f_min > 0 or ratchet_pct > 0 or absolute_min > 0):
                recorded_adjusted = []
                billed_observed = []
                ratchet_window = int(p.get("ratchet_months") or 11)
                pf_req = float(p.get("pf_required") or 0.0)
                for i, (_, r) in enumerate(obs.iterrows()):
                    rec = float(r["max_demand_kva"])
                    pfv = r.get("power_factor")
                    pfv = float(pfv) / 100.0 if pd.notna(pfv) and float(pfv) > 1.5 else (float(pfv) if pd.notna(pfv) else None)
                    adjusted_rec = (EC.pf_adjusted_demand(rec, pfv, pf_req)
                                    if demand_unit.lower() == "kw" and pf_req > 0 and pfv is not None else rec)
                    if pd.notna(r.get("billed_demand")) and float(r["billed_demand"]) > 0:
                        bn = float(r["billed_demand"])
                    else:
                        hist_floor = EC.ratchet_floor(recorded_adjusted, ratchet_pct, ratchet_window)
                        bn = max(adjusted_rec, f_min * contract, absolute_min, hist_floor)
                    billed_observed.append((adjusted_rec, bn, recorded_adjusted.copy()))
                    recorded_adjusted.append(adjusted_rec)

                def save(new_contract, prs):
                    vals = []
                    for rec, old_billed, prior in prs:
                        new_floor = max(f_min * new_contract, absolute_min,
                                        EC.ratchet_floor(prior, ratchet_pct, ratchet_window))
                        new_billed = max(rec, new_floor)
                        vals.append(max(0.0, old_billed - new_billed))
                    return float(np.mean(vals)) * p["demand_rate"] * 12 if vals else 0.0

                pairs = billed_observed
                d_lo = save(hi_c, [pairs[-1]])
                d_hi = max(d_lo, save(lo_c, pairs))
                amt = f"{d_lo:,.0f} to {d_hi:,.0f}" if abs(d_hi - d_lo) >= 1 else f"about {d_hi:,.0f}"
                txt += (f" Estimated saving: {amt} per year using the entered minimum-demand and ratchet assumptions. "
                        "This is a screening estimate; confirm the full rate schedule, seasonal demand rates, "
                        "billing determinants and ratchet history before changing contracted demand.")
            else:
                txt += " Enter the demand charge rate and minimum billing percentage to estimate the saving."
            txt += " Check the utility's rules before applying for a change."
            F.append((CHECK, txt))
            act("Review the contract demand with the utility",
                f"Highest recorded demand was {peak:.1f} against a contract demand of {contract:.1f} ({util:.0f}% used).",
                CHECK, "Low", kind="annual" if d_hi else "none", lo=d_lo, hi=d_hi,
                note="" if d_hi else "enter the demand charge rate and minimum billing % to estimate")

    lf = u["load_factor"].dropna()
    if len(lf):
        avg = lf.mean()
        K["lf"] = float(avg)
        K["lf_peak"] = float(avg)
        F.append((OK, f"Load factor on recorded peak demand was {avg:.0f}% over {len(lf)} month(s) with demand "
                      f"readings ({unit} divided by peak demand in {demand_unit} x hours in the month)."))
        if avg < 40:
            act("Find out what causes the demand peak",
                f"Load factor is only {avg:.0f}%, so the peak is high compared with average use.",
                CHECK, "Low", note="needs demand readings by time of day")
            F.append((CHECK, "A load factor below 40% means the peak is high compared with average use. "
                             "Check what causes the peak, such as machines starting at the same time."))
    lfb = u["lf_bill"].dropna()
    if len(lfb):
        K["lf_bill"] = float(lfb.mean())
        F.append((OK, f"Load factor on contract demand was {lfb.mean():.0f}% over {len(lfb)} month(s) "
                      f"({unit} divided by contract demand x hours). "
                      + ("This is the basis the bill's incentive uses; compare it with the load factor printed on "
                         "the bill's own trend chart, which can differ where solar units are netted off. The bill "
                         "states that a load factor above 75% earns an incentive."
                         if p.get("market", "India") == "India" else
                         "Some tariffs use this contract-demand basis for load-factor terms; check the rate schedule.")))

    # ----- time-of-day zones -----
    z = df.dropna(subset=["tod_c_units", "tod_d_units", "tod_c_rate", "tod_d_rate"]).copy()
    if len(z):
        zt = z[["tod_a_units", "tod_b_units", "tod_c_units", "tod_d_units"]].sum(axis=1)
        d_share = float((z["tod_d_units"] / zt).mean() * 100)
        c_share = float((z["tod_c_units"] / zt).mean() * 100)
        K["tod_d_share"] = d_share
        F.append((OK, f"Evening hours (17:00 to 24:00, zone D) took {d_share:.0f}% of units and daytime hours "
                      f"(09:00 to 17:00, zone C) took {c_share:.0f}% across {len(z)} bill(s). Zone D units are "
                      f"charged extra and zone C units earn a rebate."))
        cr = z["tod_c_rate"].round(3).unique()
        if len(cr) > 1:
            F.append((CHECK, "The daytime (zone C) rebate rate changed between bills: " +
                             ", ".join(f"{m} {r:g}" for m, r in zip(z["month"], z["tod_c_rate"])) +
                             " per unit. Confirm the seasonal or tariff rule with the utility."))
        shift = (p.get("tod_shift_pct") or 0) / 100
        ed = float(z["ed_pct"].dropna().iloc[-1]) if z["ed_pct"].notna().any() else 0.0
        if shift > 0:
            gap = (z["tod_d_rate"] - z["tod_c_rate"]) * (1 + ed / 100)
            dmean = float(z["tod_d_units"].mean())
            lo_s, hi_s = dmean * shift * float(gap.min()) * 12, dmean * shift * float(gap.max()) * 12
            act("Move part of the evening load into daytime hours (zone D to zone C)",
                (f"Zone D units cost {float(gap.min()):.2f} more per unit than zone C units "
                 if abs(float(gap.max()) - float(gap.min())) < 0.005 else
                 f"Zone D units cost {float(gap.min()):.2f} to {float(gap.max()):.2f} more per unit than zone C units ") +
                f"(including electricity duty), and evening hours carry {d_share:.0f}% of consumption.",
                CHECK, "Medium", kind="annual", lo=lo_s, hi=hi_s,
                note=f"assumes {p['tod_shift_pct']:.0f}% of evening units can move to 09:00 to 17:00")

    if p["use_weather"]:
        try:
            fn = temp_fn or (lambda months: fetch_temps(p["lat"], p["lon"], months))
            temps = fn(list(u["month"]))
            u["temp"] = u["month"].map(temps)
            w = u.dropna(subset=["temp"])
            if len(w) < 8:
                W.append("Not enough months with weather data (need at least 8).")
            else:
                x, y = w["temp"].values, (w["units"] / w["days"]).values
                slope, icpt = np.polyfit(x, y, 1)
                fit = slope * x + icpt
                ss_tot = ((y - y.mean()) ** 2).sum()
                r2 = 1 - ((y - fit) ** 2).sum() / ss_tot if ss_tot > 0 else 0.0
                u.loc[w.index, "expected_kwh"] = fit * w["days"].values
                if r2 >= 0.3:
                    way = "more" if slope > 0 else "less"
                    F.append((CHECK, f"Temperature explains about {r2 * 100:.0f}% of the month-to-month "
                                     f"change in daily usage ({len(w)} months). Each 1 C warmer goes with "
                                     f"about {abs(slope):.1f} {unit}/day {way}."))
                    resid = y - fit
                    sd = resid.std(ddof=1)
                    if sd > 0:
                        for m, rs, ft in zip(w["month"], resid, fit):
                            if abs(rs) > 2 * sd:
                                dirn = "above" if rs > 0 else "below"
                                F.append((CHECK, f"Usage in {m} was {abs(rs) / ft * 100:.0f}% {dirn} what "
                                                 "the temperature would explain. Check what happened that month."))
                else:
                    F.append((CHECK, f"Temperature explains only about {r2 * 100:.0f}% of the monthly "
                                     "changes, so usage is driven mostly by operations (shifts, production, "
                                     "equipment) rather than weather. Look at operating patterns first."))
        except Exception as e:
            W.append(f"Weather data could not be loaded: {e}")

    order = {"annual": 0, "oneoff": 1, "none": 2}
    A.sort(key=lambda a: (order[a["kind"]], -(a["hi"] or 0)))
    cov = {"first": u["month"].iloc[0] if len(u) else "", "last": u["month"].iloc[-1] if len(u) else "",
           "n_months": len(u), "n_priced": len(priced), "n_items": len(items), "n_dem": n_dem,
           "n_dem_exact": n_dem_exact}
    return {"findings": F, "warnings": W, "totals": totals, "usage": u, "unit": unit,
            "breakdown": breakdown, "price_ok": price_ok, "autofill": auto,
            "actions": A, "kpi": K, "coverage": cov, "params": p,
            "annual_units": ann_units, "annual_months": ann_n, "annual_note": ann_note, "annual_spend": ann_spend}


# ------------------------------ extensions -------------------------------
MEASURE_COLS = ["measure", "qty", "existing_watts", "new_watts", "hours_per_day", "days_per_year",
                "cost_per_unit"]


def parse_logger(raw):
    d = raw.copy()
    d.columns = [str(c).strip() for c in d.columns]
    tcol = next((c for c in d.columns if re.search(r"time|date", c, re.I)), d.columns[0])
    cand = [c for c in d.columns if c != tcol]
    kcol = next((c for c in cand if re.search(r"kw(?!h)|power", c, re.I)), cand[0] if cand else None)
    if kcol is None:
        raise ValueError("The logger file needs a timestamp column and a kW column.")
    x = pd.DataFrame({"t": pd.to_datetime(d[tcol], errors="coerce", dayfirst=True),
                      "kw": pd.to_numeric(d[kcol], errors="coerce")}).dropna().sort_values("t")
    if len(x) < 24:
        raise ValueError("Fewer than 24 valid readings in the logger file.")
    avg, mx = x["kw"].mean(), x["kw"].max()
    night = x[x["t"].dt.hour < 6]["kw"]
    return {"n": len(x), "days": (x["t"].iloc[-1] - x["t"].iloc[0]).total_seconds() / 86400,
            "interval_min": x["t"].diff().median().total_seconds() / 60,
            "max": mx, "avg": avg, "p95": x["kw"].quantile(0.95),
            "peak_time": x.loc[x["kw"].idxmax(), "t"], "lf": avg / mx * 100 if mx > 0 else np.nan,
            "night": night.mean() if len(night) else np.nan,
            "hourly": x.groupby(x["t"].dt.hour)["kw"].mean()}


def confidence(cov):
    pts = (2 if cov["n_priced"] >= 12 else 1 if cov["n_priced"] >= 6 else 0)
    pts += (2 if cov["n_dem_exact"] >= 12 else 1 if cov["n_dem_exact"] >= 6 else 0)
    pts += (2 if cov["n_items"] >= 0.8 * max(cov["n_priced"], 1) else 1 if cov["n_items"] >= 1 else 0)
    label = "High" if pts >= 5 else "Medium" if pts >= 3 else "Low"
    why = (f"{cov['n_months']} month(s) of usage, {cov['n_priced']} with a bill amount, "
           f"{cov['n_dem_exact']} month(s) of exact demand readings, {cov['n_items']} bill(s) with line items")
    return label, why


def confidence_reason(res):
    """One sentence on what limits the confidence, so the reader sees it before the savings figures."""
    cov, A, K = res["coverage"], res["actions"], res["kpi"]
    bits = []
    if cov["n_months"] < 12:
        bits.append("one billing month only" if cov["n_months"] == 1 else f"only {cov['n_months']} billing months")
    if cov["n_dem_exact"] < 12:
        bits.append("no interval load profile" if not K.get("logger") else "logger data covers a short period")
    n_ass = len([a for a in A if a.get("basis") == "assumed"])
    if n_ass:
        bits.append(f"{n_ass} action(s) rest on assumed inputs, not measurements")
    if K.get("peak_inferred"):
        bits.append("peak demand is inferred from a figure printed on the bill")
    return "; ".join(bits).capitalize() + "." if bits else "Twelve months of bills with demand readings and line items."


def evidence_label(a):
    """Bill-confirmed / Indicative estimate / Requires validation."""
    if a.get("basis") == "assumed":
        return "Indicative estimate"
    if a["kind"] == "none":
        return "Requires validation"
    if a["tag"] == OK:
        return "Bill-confirmed"
    return "Requires validation"


def extend(res, df, p):
    """Adds optional analyses to the result: capacitor sizing, baseload, carbon, measures, solar, logger."""
    F, A, K, t, u, cov = res["findings"], res["actions"], res["kpi"], res["totals"], res["usage"], res["coverage"]
    p = {**res["params"], **{k: v for k, v in p.items() if k not in ("energy_rate", "demand_rate", "min_pct", "rebate_rate")}}
    rate_val = p.get("energy_rate") or t["rate"]
    unit = res["unit"]
    annual_units = float(res.get("annual_units") or (float(u["units"].mean()) * 12 if len(u) else 0.0))

    def act(title, why, tag, effort, kind="none", lo=None, hi=None, note="", cost=None):
        A.append(dict(title=title, why=why, tag=tag, effort=effort, kind=kind, lo=lo, hi=hi,
                      note=note, cost=cost,
                      basis="assumed" if "assum" in (note or "").lower() else None))

    # capacitor bank sizing
    d = df[df["power_factor"].notna() & df["max_demand_kva"].notna()].tail(6)   # recent months only
    if len(d):
        r = d.loc[d["power_factor"].idxmin()]
        pf = r["power_factor"] / 100 if r["power_factor"] > 1.5 else r["power_factor"]
        target = p.get("pf_target") or 0.95
        if 0 < pf < target:
            kw = r["max_demand_kva"] if str(r.get("demand_unit", "")).lower() == "kw" else r["max_demand_kva"] * pf
            kvar = kw * (np.tan(np.arccos(pf)) - np.tan(np.arccos(target)))
            F.append((CHECK, f"Power factor was {pf:.2f} in {r['month']}. Raising it to {target:.2f} at about "
                             f"{kw:.0f} kW would need roughly {kvar:.0f} kVAR of capacitor correction. This is "
                             "indicative; size it from a power analyzer reading."))
            K["kvar"] = float(kvar)
            pfa = [a for a in A if "power factor" in a["title"].lower()]
            if pfa:
                pfa[0]["why"] += f" Indicative capacitor size: about {kvar:.0f} kVAR to reach {target:.2f}."
            elif pf < 0.9:
                act("Raise the power factor (capacitor bank / APFC panel)",
                    f"Power factor was {pf:.2f} in {r['month']}; about {kvar:.0f} kVAR is indicated.",
                    CHECK, "Medium", note="no penalty seen in the bills supplied")

    # baseload and seasonality
    if len(u) >= 6:
        daily = u["units"] / u["days"]
        lo_i, hi_i, avg = daily.idxmin(), daily.idxmax(), daily.mean()
        F.append((OK, f"Daily use ranged from {daily.min():.0f} {unit}/day ({u.loc[lo_i, 'month']}) to "
                      f"{daily.max():.0f} {unit}/day ({u.loc[hi_i, 'month']}). The lowest month is "
                      f"{daily.min() / avg * 100:.0f}% of the average daily use."))
        if daily.min() / avg > 0.85:
            F.append((CHECK, "Usage barely changes through the year, so most consumption looks always-on. "
                             "Check equipment that runs 24 hours (cooling, pumps, standby loads)."))
            act("Review always-on loads", "Daily use stays close to the average in every month.", CHECK,
                "Low", note="needs an equipment list")

    # carbon (uses kWh only, never kVAh)
    ef = p.get("emission") or 0
    kw_rows = df[df["kwh"] > 0]
    if ef > 0 and len(kw_rows):
        co2 = kw_rows["kwh"].sum() / 1000 * ef
        K["co2"] = float(co2)
        F.append((CHECK, f"Estimated emissions for the {len(kw_rows)} month(s) with kWh readings: {co2:,.1f} "
                         f"tonnes CO2, using the factor you entered ({ef} tCO2 per MWh). Confirm the factor "
                         "against the latest published value."))

    # user-entered measures
    m = p.get("measures")
    if m is not None and len(m):
        m = m.copy()
        for c in MEASURE_COLS[1:]:
            m[c] = pd.to_numeric(m.get(c), errors="coerce")
        m["days_per_year"] = m["days_per_year"].fillna(365)
        m["new_watts"] = m["new_watts"].fillna(0)
        m = m[m["measure"].astype(str).str.strip().ne("") & m["measure"].notna() & (m["qty"] > 0)
              & (m["existing_watts"] > 0) & (m["hours_per_day"] > 0)]
        tot_kwh = 0.0
        for _, r in m.iterrows():
            kwh_s = r["qty"] * (r["existing_watts"] - r["new_watts"]) / 1000 * r["hours_per_day"] * r["days_per_year"]
            if kwh_s <= 0:
                continue
            tot_kwh += kwh_s
            cost = r["qty"] * r["cost_per_unit"] if pd.notna(r["cost_per_unit"]) and r["cost_per_unit"] > 0 else None
            sav = kwh_s * rate_val
            act(str(r["measure"]).strip(),
                f"{r['qty']:.0f} unit(s): {kwh_s:,.0f} kWh/year saved, valued at {rate_val:.2f} per unit.",
                CHECK, "Medium", kind="annual", lo=sav, hi=sav, note="based on the equipment data entered",
                cost=cost)
        if tot_kwh > annual_units > 0:
            F.append((CHECK, f"The measures entered save {tot_kwh:,.0f} kWh a year, more than the "
                             f"{annual_units:,.0f} {unit} a year in the bills. Re-check wattage and operating hours."))

    # rooftop solar scenario
    kwp, yld = p.get("solar_kwp") or 0, p.get("solar_yield") or 0
    if kwp > 0 and yld > 0:
        gen = kwp * yld
        used = min(gen, annual_units)
        sav = used * rate_val
        cost = kwp * p["solar_cost"] if p.get("solar_cost") else None
        F.append((CHECK, f"A {kwp:g} kWp rooftop system at {yld:g} kWh per kWp per year would generate about "
                         f"{gen:,.0f} kWh a year, against {annual_units:,.0f} {unit} a year of use in the bills."))
        act(f"Evaluate a {kwp:g} kWp rooftop solar system",
            f"About {used:,.0f} kWh a year could be used on site, valued at {rate_val:.2f} per unit.",
            CHECK, "High", kind="annual", lo=sav, hi=sav,
            note="assumes all generation is used on site at the yield you entered; values energy charge only", cost=cost)

    # on-site logger
    lg = p.get("logger")
    if lg:
        K["logger"] = lg
        F.append((OK, f"On-site logger: {lg['n']:,} readings over {lg['days']:.1f} days. Maximum {lg['max']:.1f} kW "
                      f"at {lg['peak_time']:%d %b %H:%M}, average {lg['avg']:.1f} kW, load factor {lg['lf']:.0f}%."))
        if pd.notna(lg["night"]) and lg["avg"] > 0 and lg["night"] > 0.5 * lg["avg"]:
            F.append((CHECK, f"Night-time load (00:00 to 05:59) averaged {lg['night']:.1f} kW, "
                             f"{lg['night'] / lg['avg'] * 100:.0f}% of the average. Check what runs overnight."))
        spike = (lg["max"] - lg["p95"]) / lg["max"] if lg["max"] > 0 else 0
        if spike > 0.10:
            F.append((CHECK, f"The highest reading ({lg['max']:.1f} kW) is {spike * 100:.0f}% above the 95th "
                             f"percentile ({lg['p95']:.1f} kW), so a short spike sets the peak. Staggering "
                             "motor starts could lower the billed demand."))
            dr = p.get("demand_rate") or 0
            if dr > 0:
                full = (lg["max"] - lg["p95"]) * dr * 12
                act("Reduce short demand spikes (stagger motor starts)",
                    f"The peak is {spike * 100:.0f}% above the 95th percentile in {lg['days']:.0f} days of logging.",
                    CHECK, "Low", kind="annual", lo=full * 0.5, hi=full,
                    note="only if this spike sets the billed demand; kW and kVA treated as equal")
            else:
                act("Reduce short demand spikes (stagger motor starts)",
                    f"The peak is {spike * 100:.0f}% above the 95th percentile in {lg['days']:.0f} days of logging.",
                    CHECK, "Low", note="enter the demand charge rate to estimate the saving")
        if lg["days"] < 28:
            F.append((CHECK, f"Logging covered only {lg['days']:.0f} days. Extend it to a full billing cycle "
                             "before relying on the peak and load profile."))

    order = {"annual": 0, "oneoff": 1, "none": 2}
    A.sort(key=lambda a: (order[a["kind"]], -(a["hi"] or 0)))
    return res



def forecast_usage(u, horizon=3):
    """Conservative short-horizon forecast from monthly history; never forecast from one month."""
    if u is None or len(u) < 3 or not {"month", "units"}.issubset(u.columns):
        return {"status": "insufficient", "message": "At least 3 months of usage data are required for a short-term forecast.",
                "rows": [], "method": "Not available"}
    d = u.copy()
    d["period"] = pd.PeriodIndex(d["month"].astype(str), freq="M")
    d["units"] = pd.to_numeric(d["units"], errors="coerce")
    d = d.dropna(subset=["period", "units"]).sort_values("period")
    d = d.drop_duplicates("period", keep="last").tail(12)
    if len(d) < 3:
        return {"status": "insufficient", "message": "At least 3 valid monthly observations are required.",
                "rows": [], "method": "Not available"}

    # Fit a simple linear trend to recent monthly usage. Forecast is a planning estimate,
    # not a weather-, occupancy-, production-, or tariff-adjusted prediction.
    x = np.arange(len(d), dtype=float)
    y = d["units"].to_numpy(dtype=float)
    slope, intercept = np.polyfit(x, y, 1)
    residual = y - (slope * x + intercept)
    rmse = float(np.sqrt(np.mean(residual ** 2)))
    cv = float(np.std(y, ddof=1) / np.mean(y)) if np.mean(y) > 0 and len(y) > 1 else 0.0

    # Derive a stable recent unit cost from actual billed months, when available.
    cost_per_unit = None
    if "cost" in d.columns:
        costs = pd.to_numeric(d["cost"], errors="coerce")
        rates = (costs / d["units"]).replace([np.inf, -np.inf], np.nan)
        rates = rates[(rates > 0) & rates.notna()]
        if len(rates):
            cost_per_unit = float(rates.tail(6).median())

    rows = []
    last_period = d["period"].iloc[-1]
    for step in range(1, horizon + 1):
        pred_units = max(0.0, float(intercept + slope * (len(d) - 1 + step)))
        pred_cost = pred_units * cost_per_unit if cost_per_unit is not None else None
        rows.append({
            "month": str(last_period + step),
            "units": pred_units,
            "cost": pred_cost,
            "low_units": max(0.0, pred_units - 1.96 * rmse),
            "high_units": max(0.0, pred_units + 1.96 * rmse),
        })

    return {
        "status": "available",
        "message": "Short-term trend projection based on recent monthly history. Actual results may differ with weather, occupancy, production, operating hours and tariff changes.",
        "rows": rows,
        "method": f"Linear trend using {len(d)} recent months; typical in-sample error (RMSE) {rmse:,.0f} units/month.",
        "cost_basis": f"Median recent billed cost per unit ({cost_per_unit:.4f})" if cost_per_unit is not None else "Cost forecast unavailable: no valid monthly bill costs.",
        "volatility": cv,
    }


def build_xlsx(res, ctx):
    u = res["usage"]
    cols = [c for c in ("month", "units", "kwh", "kvah", "cost", "rate", "max_demand_kva", "contracted_kva",
                        "demand_unit", "billed_demand", "power_factor", "load_factor", "lf_bill", "days") if c in u.columns]
    out = io.BytesIO()
    with pd.ExcelWriter(out, engine="openpyxl") as xw:
        export = u[cols].copy()
        export = export.rename(columns={"max_demand_kva": f"recorded_demand_{res.get('kpi', {}).get('demand_unit', 'kW')}",
                                        "contracted_kva": f"contract_demand_{res.get('kpi', {}).get('demand_unit', 'kW')}"})
        export.to_excel(xw, sheet_name="Monthly data", index=False)
        pd.DataFrame(res["findings"], columns=["Status", "Finding"]).to_excel(xw, sheet_name="Findings", index=False)
        pd.DataFrame([{"Action": a["title"], "Why": a["why"], "Saving": fmt_saving(a, ctx["currency"]),
                       "Effort": a["effort"], "Status": a["tag"], "Evidence": evidence_label(a), "Cost": a.get("cost"),
                       "How calculated": a.get("detail")}
                      for a in res["actions"]]).to_excel(xw, sheet_name="Actions", index=False)
        if res["breakdown"] is not None:
            b = res["breakdown"].copy()
            b["item"] = b["item"].map(LABEL)
            b.to_excel(xw, sheet_name="Cost breakdown", index=False)
        fc = res.get("forecast", {})
        if fc.get("rows"):
            pd.DataFrame(fc["rows"]).to_excel(xw, sheet_name="Forecast", index=False)
    return out.getvalue()


# ------------------------------- report ----------------------------------
def fmt_saving(a, cur):
    if a["kind"] == "none" or a["hi"] is None:
        return "Not quantified yet" + (f" ({a['note']})" if a["note"] else "")
    lo, hi = a["lo"] or 0, a["hi"]
    note = f" ({a['note']})" if a["note"] else ""
    if a["kind"] == "annual":
        amt = f"{cur} {hi:,.0f}" if abs(hi - lo) < 1 else f"{cur} {lo:,.0f} to {hi:,.0f}"
        return f"{amt} per year" + note
    return f"Up to {cur} {hi:,.0f}" + note


def payback_text(a, cost):
    if not cost or cost <= 0:
        return "-"
    if a["kind"] != "annual" or not a["hi"]:
        return "n/a"
    hi, lo = a["hi"], a["lo"] or 0
    fast = cost / hi * 12
    if lo >= 1 and abs(hi - lo) >= 1:
        return f"{fast:.0f} to {cost / lo * 12:.0f} months"
    return f"{fast:.0f} months"


def build_summary(res, ctx):
    t, cov, A, cur, unit = res["totals"], res["coverage"], res["actions"], ctx["currency"], res["unit"]
    cb = res["kpi"].get("cost_basis")
    net_note = (" (total current charges, before rebates)" if cb == "gross" else
                " (net of rebates and incentives)" if res["kpi"].get("rebates", 0) > 0 else "")
    if cov["n_months"] == 1:
        s = (f"In {cov['first']} (one billing month reviewed), {ctx['client']} was billed {cur} {t['spend']:,.0f}"
             f"{net_note} for {t['units']:,.0f} {unit}, an average of {cur} {t['rate']:.2f} per {unit}.")
    else:
        s = (f"Between {cov['first']} and {cov['last']} ({cov['n_months']} month(s) of usage data, "
             f"{cov['n_priced']} of them with a bill amount), {ctx['client']} spent {cur} {t['spend']:,.0f}"
             f"{net_note} on {t['units']:,.0f} {unit} in the {cov['n_priced']} month(s) with a bill amount, "
             f"an average of {cur} {t['rate']:.2f} per {unit}.")
    bd = res["breakdown"]
    if bd is not None and len(bd) and bd["amount"].sum() > 0:
        top = bd.sort_values("amount", ascending=False).iloc[0]
        s += (f" The largest cost component is {_lc(LABEL[top['item']])}, "
              f"{top['amount'] / bd[bd['amount'] > 0]['amount'].sum() * 100:.0f}% of the itemised charges "
              f"(based on {cov['n_items']} itemised bill(s)).")
    ann = [a for a in A if a["kind"] == "annual" and a["hi"]]
    if ann:
        lo, hi = sum(a["lo"] or 0 for a in ann), sum(a["hi"] for a in ann)
        rng = f"{cur} {hi:,.0f}" if abs(hi - lo) < 1 else f"{cur} {lo:,.0f} to {hi:,.0f}"
        s += (f" {len(A)} action(s) are recommended. Indicative annual savings scenario, not verified savings: "
              f"{rng} per year. The actions can overlap, so do not rely on the total, and each must be validated "
              "before acting.")
        asm = [a for a in ann if a.get("basis") == "assumed"]
        if asm:
            alo, ahi = sum(a["lo"] or 0 for a in asm), sum(a["hi"] for a in asm)
            rest = [a for a in ann if a.get("basis") != "assumed"]
            if rest:
                blo, bhi = sum(a["lo"] or 0 for a in rest), sum(a["hi"] for a in rest)
                s += (f" About {cur} {blo:,.0f} to {bhi:,.0f} of it is worked out mainly from the bills, and "
                      f"{cur} {alo:,.0f} to {ahi:,.0f} rests on assumed inputs and needs measurement to confirm.")
            else:
                s += (f" All of it ({cur} {alo:,.0f} to {ahi:,.0f}) rests on assumed inputs rather than "
                      "measured data and needs measurement to confirm.")
    elif A:
        s += (f" {len(A)} action(s) are recommended, but a saving could not be quantified with the "
              "data supplied.")
    else:
        s += " No significant issues were found in the data supplied."
    s += f" Data confidence for this review is {confidence(cov)[0].lower()}."
    return s


def numbers_in(text):
    return {x.replace(",", "").rstrip(".") for x in re.findall(r"\d[\d,]*\.?\d*", text)}


def polish_summary(client, base, actions_text):
    prompt = ("Rewrite this energy audit executive summary for a business owner in 3 to 4 clear, "
              "plain sentences. Use ONLY facts and numbers present in the text below. Do not add "
              "new numbers, do not promise savings, keep the word 'estimates' where it appears.\n\n"
              + base + "\n\nActions:\n" + actions_text)
    r = client.messages.create(
        model=ANTHROPIC_MODEL, max_tokens=700,
        messages=[{"role": "user", "content": prompt}],
    )
    out = "\n".join(block.text for block in r.content if getattr(block, "type", None) == "text").strip()
    if out and numbers_in(out) <= numbers_in(base + " " + actions_text):
        return out
    return base


def make_charts(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    u, imgs, unit = res["usage"], {}, res["unit"]

    def finish(fig, ax, key, ylabel=None, rotate=True):
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        if ylabel:
            ax.set_ylabel(ylabel, fontsize=9)
        if rotate:
            plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=8)
        ax.grid(axis="y", alpha=0.25)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=160, bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        imgs[key] = buf

    if len(u) >= 3:
        fig, ax = plt.subplots(figsize=(7.2, 2.9))
        ax.bar(u["month"], u["units"], color="#1f4e79")
        finish(fig, ax, "usage", unit)
    elif len(u) >= 1 and u[["tod_a_units", "tod_b_units", "tod_c_units", "tod_d_units"]].notna().all(axis=1).any():
        z = u[["tod_a_units", "tod_b_units", "tod_c_units", "tod_d_units"]].dropna().iloc[-1]
        names = ["A  00:00-06:00", "B  06:00-09:00", "C  09:00-17:00", "D  17:00-24:00"]
        fig, ax = plt.subplots(figsize=(7.2, 2.4))
        bars = ax.barh(names[::-1], list(z.values)[::-1], color=["#c0504d", "#4f8f3f", "#9bbb59", "#1f4e79"])
        tot = float(z.sum())
        for b, v in zip(bars, list(z.values)[::-1]):
            ax.text(v, b.get_y() + b.get_height() / 2, f"  {v:,.0f} ({v / tot * 100:.0f}%)", va="center", fontsize=8)
        ax.set_xlim(0, float(z.max()) * 1.3)
        finish(fig, ax, "snapshot", unit, rotate=False)
    if res["price_ok"] and u["rate"].notna().sum() >= 3:
        pr = u.dropna(subset=["rate"])
        fig, ax = plt.subplots(figsize=(7.2, 2.9))
        ax.plot(pr["month"], pr["rate"], marker="o", color="#c0504d")
        finish(fig, ax, "rate", f"Cost per {unit}")
    bd = res["breakdown"]
    if bd is not None and len(bd):
        b = bd[bd["amount"] > 0].sort_values("amount")
        fig, ax = plt.subplots(figsize=(7.2, 2.6))
        ax.barh([LABEL[i] for i in b["item"]], b["amount"], color="#1f4e79")
        finish(fig, ax, "breakdown", None, rotate=False)
    if u["lf_bill"].notna().sum() >= 3:
        fig, ax = plt.subplots(figsize=(7.2, 2.6))
        pr = u.dropna(subset=["lf_bill"])
        ax.plot(pr["month"], pr["lf_bill"], marker="o", color="#4f8f3f")
        finish(fig, ax, "lf", "Load factor, bill definition (%)")
    lg = res["kpi"].get("logger")
    if lg:
        fig, ax = plt.subplots(figsize=(7.2, 2.6))
        h = lg["hourly"]
        ax.bar([f"{i:02d}" for i in h.index], h.values, color="#4f8f3f")
        finish(fig, ax, "profile", "Average kW", rotate=False)
    return imgs


def build_pdf(res, ctx, summary, params):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.lib.utils import ImageReader
    from reportlab.platypus import (Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer,
                                    Table, TableStyle)

    cur, t, cov, K, A, unit = ctx["currency"], res["totals"], res["coverage"], res["kpi"], res["actions"], res["unit"]
    NAVY = colors.HexColor("#1f4e79")
    ss = getSampleStyleSheet()
    body = ParagraphStyle("b", parent=ss["BodyText"], fontSize=9.5, leading=13.5)
    small = ParagraphStyle("s", parent=body, fontSize=8, leading=10.5, textColor=colors.HexColor("#555555"))
    cell = ParagraphStyle("c", parent=body, fontSize=8.5, leading=11)
    cellb = ParagraphStyle("cb", parent=cell, fontName="Helvetica-Bold", textColor=colors.white)
    h1 = ParagraphStyle("h1", parent=ss["Title"], fontSize=22, leading=26, textColor=NAVY, alignment=0)
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontSize=13, textColor=NAVY, spaceBefore=12, spaceAfter=5)
    P = lambda x, st=body: Paragraph(escape(str(x)), st)

    def footer(c, d):
        c.saveState()
        c.setFont("Helvetica", 8)
        c.setFillColor(colors.HexColor("#777777"))
        c.drawString(2 * cm, 1.2 * cm, f"Bill-Based Energy Review | {ctx['client']}"
                     + (f" | {ctx['company']}" if ctx.get("company") else ""))
        c.drawString(2 * cm, 0.8 * cm, "Indicative desk review - not a certified energy audit")
        c.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {d.page}")
        c.restoreState()

    def table(rows, widths, header=True):
        tb = Table(rows, colWidths=widths, repeatRows=1 if header else 0)
        st = [("VALIGN", (0, 0), (-1, -1), "TOP"),
              ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cccccc")),
              ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]
        if header:
            st += [("BACKGROUND", (0, 0), (-1, 0), NAVY)]
        tb.setStyle(TableStyle(st))
        return tb

    def pic(buf, width=16.5 * cm):
        iw, ih = ImageReader(buf).getSize()
        buf.seek(0)
        return Image(buf, width=width, height=width * ih / iw)

    S = []
    conf_label, conf_why = confidence(cov)
    logo = None
    if ctx.get("logo"):
        try:
            lb = io.BytesIO(ctx["logo"])
            iw, ih = ImageReader(lb).getSize()
            lb.seek(0)
            logo = Image(lb, width=min(4 * cm, 1.6 * cm * iw / ih), height=1.6 * cm)
        except Exception:
            logo = None
    head = Table([[Paragraph("Bill-Based Energy Review", h1), logo or ""]], colWidths=[13 * cm, 4 * cm])
    head.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("ALIGN", (1, 0), (1, 0), "RIGHT")]))
    S += [head, Spacer(1, 4)]
    meta = [["Client", ctx["client"]], ["Site", ctx["site"] or "-"],
            ["Period", f"{cov['first']} to {cov['last']} - {cov['n_months']} billing month(s) reviewed, "
                       f"{cov['n_priced']} with a bill amount"],
            ["Prepared by", ctx["prepared_by"] + (f", {ctx['company']}" if ctx.get("company") else "")]]
    if ctx.get("contact"):
        meta.append(["Contact", ctx["contact"]])
    meta += [["Date", date.today().strftime("%d %b %Y")], ["Data confidence", f"{conf_label}. {confidence_reason(res)}"]]
    mt = Table([[P(a, cell), P(b, cell)] for a, b in meta], colWidths=[3 * cm, 14 * cm])
    mt.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor("#dddddd")),
                            ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#eef3f8"))]))
    S += [mt]

    S += [Paragraph("Executive summary", h2), P(summary)]
    if cov["n_months"] < 12 or conf_label != "High":
        cav = Table([[Paragraph(escape(
            f"Read this first: this review rests on {cov['n_months']} billing month(s). Savings shown are an "
            "indicative scenario, not verified savings, and the actions can overlap. "
            f"Confidence: {conf_label}. {confidence_reason(res)}"), small)]], colWidths=[17 * cm])
        cav.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#d9a400")),
                                 ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fff8e5")),
                                 ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
        S += [Spacer(1, 5), cav]

    demand_unit = K.get("demand_unit") or params.get("demand_unit") or "kW"
    kp = [(f"{'Total current charges' if K.get('cost_basis') == 'gross' else 'Net bill amount'} ({cov['n_priced']} bill(s))", f"{cur} {t['spend']:,.0f}"),
          (f"Energy in those bills", f"{t['units']:,.0f} {unit}"),
          (f"Average cost per {unit} (bill amount / units)", f"{cur} {t['rate']:.2f}"),
          ("Power factor penalty", f"{cur} {K['pf_pen']:,.0f}" if "pf_pen" in K else "No line-item data"),
          ("Demand used vs contract", f"{K['util']:.0f}% ({K['peak']:.1f} of {K['contract']:.1f})" if "util" in K else "No demand data"),
          ("Load factor on contract demand (bill basis)", f"{K['lf_bill']:.0f}%" if "lf_bill" in K else "No demand data")]
    if "tod_d_share" in K:
        kp.append(("Share used 17:00 to 24:00", f"{K['tod_d_share']:.0f}%"))
    if "co2" in K:
        kp.append(("Estimated CO2 (months with kWh)", f"{K['co2']:,.1f} t"))
    if "kvar" in K:
        kp.append(("Indicative capacitor size", f"{K['kvar']:.0f} kVAR"))
    if "lf_peak" in K:
        kp.append(("Load factor on recorded peak demand", f"{K['lf_peak']:.0f}%"))
    kp = [x for x in kp if x[1] not in ("No demand data", "No line-item data")]
    _ud = res["usage"]["max_demand_kva"].dropna() if "max_demand_kva" in res["usage"].columns else []
    if "util" not in K and len(_ud):
        kp.append(("Highest recorded demand", f"{_ud.max():,.1f} {demand_unit}"))
    kp.insert(0, ("Data confidence", conf_label))
    kp.insert(1, ("Billing months reviewed", f"{cov['n_months']}"))
    n_pad = (-len(kp)) % 3
    kp += [("", "")] * n_pad
    big = ParagraphStyle("big", parent=body, fontSize=13, leading=16, fontName="Helvetica-Bold", textColor=NAVY)
    grid = [[[Paragraph(escape(kp[i + j][1]), big), Paragraph(escape(kp[i + j][0]), small)] for j in range(3)]
            for i in range(0, len(kp), 3)]
    g = Table(grid, colWidths=[5.67 * cm] * 3)
    g.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.4, colors.HexColor("#cccccc")),
                           ("INNERGRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cccccc")),
                           ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f6f9fc")),
                           ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    if n_pad:
        last_row = len(grid) - 1
        g.setStyle(TableStyle([("SPAN", (3 - n_pad - 1, last_row), (2, last_row))]))
    S += [Paragraph("Key numbers", h2), g]

    costs = ctx.get("costs", {})
    imgs = make_charts(res)

    S += [Paragraph("Scope and method", h2),
          P("This is a desk-based review of the electricity bills supplied, not a certified energy audit. "
            "It follows the usual audit sequence: (1) data collection from the bills, (2) analysis of usage, "
            "cost, demand and power factor, (3) recommendations with estimated savings and payback. "
            "No on-site measurements were taken."
            + ((" " + MK.get_market(params.get("market"))["scope_note"])
               if MK.get_market(params.get("market"))["scope_note"] else ""))]
    dc = [[Paragraph(h, cellb) for h in ("Data collected", "Coverage")],
          [P("Months with usage data", cell), P(cov["n_months"], cell)],
          [P("Months with a bill amount", cell), P(cov["n_priced"], cell)],
          [P("Months with maximum-demand readings (exact)", cell), P(cov["n_dem_exact"], cell)],
          [P("Bills with line-item charges", cell), P(cov["n_items"], cell)]]
    if K.get("logger"):
        lg = K["logger"]
        dc.append([P("On-site logger readings", cell), P(f"{lg['n']:,} over {lg['days']:.1f} days", cell)])
    S += [Spacer(1, 4), table(dc, [10 * cm, 7 * cm])]

    if "usage" in imgs:
        S += [KeepTogether([Paragraph("Analysis: usage and cost trends", h2), P(f"Monthly usage ({unit})", small),
                            pic(imgs["usage"])])]
    elif "snapshot" in imgs:
        S += [KeepTogether([Paragraph("Analysis: usage snapshot (single billing month)", h2),
                            P(f"Units by time-of-day zone ({unit}), {cov['last']}. A trend chart needs at least "
                              "three months of bills.", small),
                            pic(imgs["snapshot"])])]
    if "rate" in imgs:
        S += [KeepTogether([Spacer(1, 6), P(f"Cost per {unit}", small), pic(imgs["rate"])])]
    if "lf" in imgs:
        S += [KeepTogether([Spacer(1, 6), P("Load factor (%), bill definition", small), pic(imgs["lf"])])]
    if "profile" in imgs:
        S += [KeepTogether([Spacer(1, 6), P("On-site logger: average kW by hour of day", small),
                            pic(imgs["profile"])])]

    fc = res.get("forecast", {})
    S += [Paragraph("Forward outlook: next three months", h2)]
    if fc.get("rows"):
        frows = [[Paragraph(h, cellb) for h in ("Month", f"Forecast {unit}", "Indicative bill cost", "Usage range")]]
        for fr in fc["rows"]:
            cost_text = f"{cur} {fr['cost']:,.0f}" if fr.get("cost") is not None else "Not available"
            range_text = f"{fr['low_units']:,.0f}–{fr['high_units']:,.0f}"
            frows.append([P(fr["month"], cell), P(f"{fr['units']:,.0f}", cell),
                          P(cost_text, cell), P(range_text, cell)])
        S += [table(frows, [3.0*cm, 4.0*cm, 4.2*cm, 5.0*cm]),
              P(fc.get("message", "") + " " + fc.get("method", "") + " " + fc.get("cost_basis", ""), small)]
    else:
        S += [P(fc.get("message", "At least 3 months of usage data are required. No forecast has been generated."), small)]

    bd = res["breakdown"]
    if bd is not None and len(bd) and bd["amount"].sum() > 0:
        grand = bd[bd["amount"] > 0]["amount"].sum()
        net = bd["amount"].sum()
        rows = [[Paragraph(h, cellb) for h in ("Charge", "Amount", "Share of gross charges")]]
        for _, r in bd.sort_values("amount", ascending=False).iterrows():
            rows.append([P(LABEL[r["item"]], cell), P(f"{cur} {r['amount']:,.0f}", cell),
                         P(f"{r['amount'] / grand * 100:.0f}%", cell)])
        S += [KeepTogether([Paragraph("Analysis: where the money goes", h2),
                            P(f"Based on {cov['n_items']} bill(s) with line items. Gross itemised charges "
                              f"{cur} {grand:,.0f}; rebates and incentives {cur} {grand - net:,.0f}; net bill amount "
                              f"{cur} {net:,.0f}. {'Cost per unit uses the total current charges.' if K.get('cost_basis') == 'gross' else 'Cost per unit is worked out on the net bill amount.'} Shares are of "
                              "gross charges and may differ in other months.", small),
                            Spacer(1, 4), table(rows, [8 * cm, 4.5 * cm, 3 * cm]), Spacer(1, 6),
                            pic(imgs["breakdown"], 13 * cm)])]

    S += [Paragraph("Analysis: detailed findings", h2)]
    for tag, title in ((OK, "Confirmed from the bills"), (CHECK, "Needs verification before acting")):
        items = [x for tg, x in res["findings"] if tg == tag]
        if items:
            S += [Paragraph(title, ParagraphStyle("h3", parent=body, fontName="Helvetica-Bold", spaceBefore=4))]
            S += [Paragraph("&bull; " + escape(x), body) for x in items]

    rec_head = Paragraph("Recommendations and action plan", h2)
    if A:
        S += [rec_head, P("Actions are separated into quantified opportunities and screening actions. No saving is claimed where the bill data do not support a defensible calculation.", small)]
        for i, a in enumerate(A, 1):
            saving = fmt_saving(a, cur)
            if a.get("kind") == "none" or (a.get("lo") is None and a.get("hi") is None):
                impact = "Not quantified — additional tariff, interval or site information is required."
            else:
                impact = "Indicative annual saving: " + saving
            cost_value = costs.get(a["title"]) or a.get("cost") or 0
            block = [
                Paragraph(f"{i}. {escape(a['title'])}  <font color='#24577A'>[{escape(a.get('priority', 'Assess'))}]</font>",
                          ParagraphStyle("rec_title", parent=body, fontName="Helvetica-Bold", spaceBefore=7, spaceAfter=3)),
                P("<b>Why it matters:</b> " + escape(a.get("why", ""))),
                P("<b>Recommended action:</b> " + escape(a.get("action", a.get("detail", "")))),
                P("<b>Expected impact:</b> " + escape(impact)),
                P("<b>Evidence:</b> " + escape(a.get("tag", "Requires validation")) +
                  " · <b>Effort:</b> " + escape(str(a.get("effort", "To assess")))),
                P("<b>Information needed:</b> " + escape(a.get("data_needed", a.get("note", "Further records required.")))),
            ]
            if cost_value > 0:
                block.append(P(f"<b>Implementation cost entered:</b> {cur} {cost_value:,.0f} · <b>Payback:</b> " +
                               escape(payback_text(a, cost_value) if a.get("kind") == "annual" else "Not calculated")))
            S.append(KeepTogether(block))
        S += [Spacer(1, 4), P("Savings are not additive unless independently checked for overlap. Screening actions are not savings forecasts.", small)]
    else:
        S += [rec_head, P("No actions were generated. Treat this as a review limitation and investigate the data and tariff before concluding that no opportunities exist.")]

    gaps = []
    if cov["n_dem_exact"] < 12:
        gaps.append("12 months of exact maximum-demand readings")
    if cov["n_items"] < cov["n_priced"]:
        gaps.append("line-item charges for every bill")
    steps = []
    if not K.get("logger") and any(w in a["title"].lower() for a in A
                                   for w in ("power factor", "contract demand", "demand peak", "spikes")):
        steps.append("Log the main incomer with a power analyzer for 1 to 2 weeks to confirm maximum "
                     "demand, power factor and the time of day of the peak.")
    if gaps:
        steps.append("Collect: " + "; ".join(gaps) + ".")
    if any(not costs.get(a["title"]) for a in A):
        steps.append("Obtain quotes for the recommended actions so payback can be calculated.")
    steps.append("Check every item marked 'Needs verification' against the original bill and the "
                 f"current {MK.get_market(params.get('market'))['tariff_doc']} before acting.")
    for sec_ in res.get("extra_sections") or []:
        blk = [Paragraph(escape(sec_["title"]), h2)] + [P(x) for x in sec_["paras"]]
        tb = sec_.get("table")
        if tb is not None and len(tb):
            t2 = tb.head(10)
            ncol = len(t2.columns)
            rows_ = [[Paragraph(escape(str(c)), cellb) for c in t2.columns]]
            for r_ in t2.itertuples(index=False):
                rows_.append([P(f"{v:,.2f}" if isinstance(v, float) else str(v), cell) for v in r_])
            blk += [Spacer(1, 3), table(rows_, [17 * cm / ncol] * ncol)]
        S += blk
    S += [Paragraph("Next steps", h2)] + [Paragraph("&bull; " + escape(x), body) for x in steps]

    S += [Paragraph("Assumptions", h2)]
    notes = [f"Amounts are in {cur}, as printed on the bills.",
             f"Usage is measured in {unit}, the unit the bills charge energy on. Cost per {unit} = {'total current charges' if K.get('cost_basis') == 'gross' else 'net bill'} "
             "amount divided by units, using only months that have both. Load factor = monthly units divided by "
             f"(peak demand in {demand_unit} x hours in the month); the bill-definition load "
             "factor uses contract demand instead of peak demand.",
             ("Cost per unit uses total current charges as billed, before rebates and incentives; the net amount "
              "after them is shown in the cost table." if K.get("cost_basis") == "gross" else
              "Net bill amount is after rebates and incentives; gross itemised charges are before them."),
             "Savings are indicative estimates based only on the bills supplied, not guarantees. Actions can "
             "overlap, so the total is not additive."]
    if res.get("annual_months", 12) < 12:
        notes.append(f"Yearly figures are {res.get('annual_note')}.")
    for lab in res.get("autofill", []):
        notes.append("Tariff input: " + lab + ".")
    for k, lab in (("energy_rate", "Energy charge per unit"), ("demand_rate", f"Demand charge per {demand_unit} per month"),
                   ("min_pct", "Minimum billing demand (% of contract)")):
        if params.get(k) and not any(lab in x for x in res.get("autofill", [])):
            notes.append(f"Tariff input used: {lab} = {params[k]}.")
    if cov["n_dem"] > cov["n_dem_exact"]:
        notes.append(f"Some demand values were read from historical charts and may be approximate (in {demand_unit}).")
    if params.get("pf_target") and not K.get("kvar_to_099"):
        notes.append(f"Capacitor sizing uses a power factor target of {params['pf_target']}. The recorded demand "
                     f"unit is {demand_unit}; confirm the measurement basis and operating load with a power analyser.")
    if params.get("emission"):
        notes.append(f"Emissions use {params['emission']} tCO2 per MWh, as entered by the preparer.")
    if params.get("solar_kwp") and params.get("solar_yield"):
        notes.append("Solar scenario: the yield and cost per kWp were entered by the preparer and "
                     "should come from a vendor proposal. Export to the grid is ignored.")
    if params.get("measures") is not None and len(params["measures"]):
        notes.append("Savings for the equipment measures entered by the preparer are valued at the energy charge "
                     "per unit, so they exclude wheeling, duty and other per-unit charges.")
    if params.get("tod_shift_pct"):
        notes.append(f"Time-of-day scenario: {params['tod_shift_pct']:.0f}% of evening units are assumed movable "
                     "to daytime hours; check this against the plant's shifts.")
    notes += res.get("assumptions", [])
    if ctx.get("tariff_notes"):
        notes.append("Tariff notes: " + ctx["tariff_notes"])
    S += [Paragraph("&bull; " + escape(n), body) for n in notes]

    det = [a for a in A if a.get("detail")]
    if det:
        S += [Paragraph("Appendix: how each estimate was calculated", h2)]
        S += [Paragraph("<b>" + escape(a["title"]) + ".</b> " + escape(a["detail"]), body) for a in det]

    S += [Spacer(1, 10), P("Disclaimer: " + MK.disclaimer(params.get("market")), small)]

    buf = io.BytesIO()
    SimpleDocTemplate(buf, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm,
                      bottomMargin=1.8 * cm, title="Bill-Based Energy Review",
                      author=ctx["prepared_by"]).build(S, onFirstPage=footer, onLaterPages=footer)
    return buf.getvalue()


DISCLAIMER = MK.disclaimer(MK.INDIA)   # India wording; reports use the selected market


# ------------------------------- the app ---------------------------------
# Anthropic / Claude configuration. Override the model via ANTHROPIC_MODEL in hosting secrets.
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-5")

import os
import base64
import inspect
import typing
import streamlit as st
import anthropic

st.set_page_config(page_title="Energy Audit Dashboard", layout="wide")
st.title("Energy Audit Dashboard")
st.caption("Indicative bill-based review, not a certified energy audit. Check figures against the original bills.")
st.session_state.setdefault("gen", 0)


def _secret(name, default=None):
    try:
        return st.secrets.get(name, os.getenv(name, default))
    except Exception:
        return os.getenv(name, default)


@st.cache_resource
def usage_store():
    return UsageStore()


def check_login_screen():
    """Per-customer access codes (ACCESS_CODES) and an optional admin APP_PASSWORD. Open if neither is set."""
    admin_pw = _secret("APP_PASSWORD")
    try:
        codes = parse_codes(dict(st.secrets["ACCESS_CODES"]))
    except Exception:
        codes = {}
    if not admin_pw and not codes:
        st.session_state.setdefault("user", ADMIN_LABEL)
        return True
    # a code removed from the secrets stops working at once, even for a session that is already open
    if st.session_state.get("authed"):
        user = st.session_state.get("user")
        if user == ADMIN_LABEL or user in {lab for lab, _ in codes.values()}:
            return True
        st.session_state.clear()
        st.error("Your access has ended. Please contact your auditor.")
        return False
    entered = st.text_input("Access code or password", type="password")
    if entered:
        ok, label, msg = check_login(entered, admin_pw, codes)
        if ok:
            st.session_state["authed"], st.session_state["user"] = True, label
            st.rerun()
        else:
            st.error(msg)
    return False


if not check_login_screen():
    st.stop()

USER = st.session_state.get("user", ADMIN_LABEL)
try:
    AI_LIMIT = int(_secret("DAILY_AI_LIMIT", 30))
except (TypeError, ValueError):
    AI_LIMIT = 30


class AICapReached(Exception):
    pass


def ai_left():
    """AI calls left today for this user, or None when unlimited."""
    return usage_store().remaining(USER, AI_LIMIT)


def ai_spend():
    """Call right before each real Claude request. Raises AICapReached when today's allowance is used up."""
    left = ai_left()
    if left is not None and left <= 0:
        raise AICapReached(f"Today's AI limit ({AI_LIMIT} requests) is used up. It resets tomorrow; "
                           "the rest of the app still works without AI.")
    usage_store().add(USER)


MKT = MK.get_market(st.session_state.get("market_name"))
MK.apply_labels(LABEL, MKT["name"])

with st.sidebar:
    st.caption(f"Signed in: {USER}" if USER != ADMIN_LABEL else "Signed in: admin")
    st.selectbox("Market (bill format and rules)", MK.MARKET_NAMES, key="market_name",
                 help="Sets the currency, bill-reading rules, wording, reference standards and tools. "
                      "Pick the market the bills come from.")
    left = ai_left()
    st.caption("AI requests today: unlimited" if left is None else f"AI requests left today: {left} of {AI_LIMIT}")
    st.markdown("**Save or reopen your work**")
    st.caption("Download your bill table and everything you typed into the tools, then upload the file on "
               "another day to continue.")
    save_slot = st.empty()
    up = st.file_uploader("Reopen saved entries", type="json", key="entries_upload")
    if up is not None:
        sig = (up.name, up.size)
        if st.session_state.get("entries_sig") != sig:
            try:
                tabs_, scal_ = unpack_entries(up.getvalue().decode("utf-8", errors="replace"))
                for k in SAVE_EDITOR_KEYS:          # drop old editor edits so the loaded tables show cleanly
                    st.session_state.pop(k, None)
                for k, v in tabs_.items():
                    st.session_state[k] = v
                for k, v in scal_.items():
                    st.session_state[k] = v
                st.session_state["edited_bills"] = None
                if "base" in tabs_:
                    st.session_state["gen"] += 1
                st.session_state["entries_sig"] = sig
                st.success(f"Reopened {len(tabs_)} table(s). Open the Audit tab.")
            except ValueError as e:
                st.session_state["entries_sig"] = sig
                st.error(str(e))


def claude_client():
    left = ai_left()
    if left is not None and left <= 0:
        st.error(f"Today's AI limit ({AI_LIMIT} requests) is used up. It resets tomorrow; "
                 "the rest of the app still works without AI.")
        return None
    try:
        key = st.secrets.get("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_API_KEY")
        if not key:
            raise KeyError("ANTHROPIC_API_KEY")
        return anthropic.Anthropic(api_key=key)
    except Exception:
        st.error("Anthropic API key missing. Add ANTHROPIC_API_KEY to your hosting secrets.")
        return None


def is_quota_error(e):
    s = str(e).lower()
    return any(x in s for x in ("429", "rate_limit", "overloaded", "insufficient_quota"))


def _claude_text(response):
    return "\n".join(block.text for block in response.content if getattr(block, "type", None) == "text")


def _claude_json(client, name, data, prompt):
    ai_spend()
    n = name.lower()
    if n.endswith(".pdf"):
        source = {"type": "document", "source": {"type": "base64", "media_type": "application/pdf",
                                                    "data": base64.b64encode(data).decode("ascii")}}
    else:
        mime = "image/png" if n.endswith(".png") else "image/jpeg"
        source = {"type": "image", "source": {"type": "base64", "media_type": mime,
                                                 "data": base64.b64encode(data).decode("ascii")}}
    response = client.messages.create(
        model=ANTHROPIC_MODEL, max_tokens=4000,
        system="Extract electricity-bill data carefully. Return only valid JSON, with no markdown fences. Use null for unknown fields; never infer missing values.",
        messages=[{"role": "user", "content": [source, {"type": "text", "text": prompt}]}],
    )
    raw = _claude_text(response).strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.I)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, flags=re.S)
        if not match:
            raise ValueError("Claude did not return valid JSON for this bill. Try a clearer PDF or image.")
        return json.loads(match.group(0))


# cached on the file contents, so the same bill never costs a second API call (_client is not hashed)
@st.cache_data(show_spinner=False)
def read_bill(_client, name, data, market="India"):
    return _claude_json(_client, name, data, MK.reader_prompt(market, READER_PROMPT))


@st.cache_data(show_spinner=False)
def read_history(_client, name, data, market="India"):
    return _claude_json(_client, name, data, MK.history_prompt(market, HISTORY_PROMPT))


def show_audit(df):
    with st.expander("Tariff details (filled automatically from the bill when it prints them)"):
        energy_rate = st.number_input("Energy charge per unit (0 = use the bill)", min_value=0.0, value=0.0)
        demand_rate = st.number_input(f"Demand charge per {MKT['demand_unit']} per month (0 = use the bill)", min_value=0.0, value=0.0)
        min_pct = st.number_input("Minimum billing demand, % of contract demand (0 = use the bill)",
                                  min_value=0.0, max_value=100.0, value=0.0,
                                  help="If the bill does not print it: 0 if demand is billed on actual readings only, "
                                       "or the % from your tariff, or 100 if billed on contract demand.")
        ratchet_pct = st.number_input("Demand ratchet: % of a prior peak (0 = none / not confirmed)",
                                      min_value=0.0, max_value=100.0, value=0.0, disabled=MKT["india_features"],
                                      help="Enter only the percentage confirmed in this utility's current rate schedule.")
        ratchet_months = st.number_input("Ratchet look-back window (months)", min_value=1, max_value=36, value=11,
                                         disabled=MKT["india_features"],
                                         help="Use the exact period in the tariff. Ignored unless a ratchet percentage is entered.")
        pf_required = st.number_input("Minimum power factor for kW demand billing (0 = not specified)",
                                      min_value=0.0, max_value=1.0, value=0.0, step=0.01,
                                      disabled=MKT["india_features"],
                                      help="Enter only if the utility tariff explicitly adjusts kW billing demand below a PF threshold.")
        min_bill_kw = st.number_input(f"Minimum billing demand ({MKT['demand_unit']}), if the rate has one (0 = none)",
                                      min_value=0.0, value=0.0, disabled=MKT["india_features"])
        rebate_rate = st.number_input("Consumption rebate per unit (0 = use the bill)", min_value=0.0, value=0.0,
                                      disabled=not MKT["india_features"],
                                      help="If the bill pays a rebate on units above a reference level, a unit you save "
                                           "may lose that rebate, so saved units are valued lower by this amount.")
        tariff_notes = st.text_area("Tariff notes (optional): paste rules or penalties from the bill")
    with st.expander("Site location and roof (needed for the solar recommendation)", expanded=True):
        site_type = st.selectbox("Type of site", MKT["site_types"],
                                 help="Compressed-air and motor/VFD recommendations are made for industrial sites only.")
        lat = st.number_input("Latitude of the site (0 = not set)", min_value=-90.0, max_value=90.0,
                              value=0.0, format="%.4f",
                              help="Right-click the site on Google Maps and copy the first number.")
        lon = st.number_input("Longitude of the site (0 = not set)", min_value=-180.0, max_value=180.0,
                              value=0.0, format="%.4f")
        roof_sqm = st.number_input(f"Shadow-free roof area in {MKT['area_unit']} (0 = unknown)", min_value=0.0, value=0.0,
                                   help="Caps the solar size at about 10 sq m (108 sq ft) per kW.")
        if MKT["area_unit"] == "sq ft":
            roof_sqm = roof_sqm / 10.7639
        use_weather = st.checkbox("Also compare usage with local temperature (uses the same location)")
        if use_weather and not (lat and lon):
            st.warning("Enter the latitude and longitude to use the temperature comparison.")
            use_weather = False

    with st.expander("Advanced analysis (optional)"):
        pf_target = st.number_input("Target power factor", min_value=0.80, max_value=1.0, value=0.95, step=0.01)
        tod_shift_pct = st.number_input("Share of evening (zone D) units that could move to daytime (%), India bills with time-of-day zones",
                                        disabled=not MKT["india_features"],
                                        min_value=0.0, max_value=100.0, value=20.0, step=5.0,
                                        help="Only used when the bills show time-of-day zones. Check it against "
                                             "the plant's shifts; set 0 to skip.")
        if not MKT["india_features"]:
            tod_shift_pct = 0.0
        emission = st.number_input("Grid emission factor (tCO2 per MWh, 0 to skip)", min_value=0.0, value=0.0,
                                   help=MKT["emission_hint"])
        st.markdown("**Rooftop solar: manual override** (leave all three at 0 and the app sizes the system "
                    "from the site location and the daytime load)")
        solar_kwp = st.number_input("System size (kWp)", min_value=0.0, value=0.0)
        solar_yield = st.number_input("Yearly yield (kWh per kWp)", min_value=0.0, value=0.0,
                                      help="Take this from the solar vendor's proposal. 0 = use the site's solar data.")
        solar_cost = st.number_input("Cost per kWp", min_value=0.0, value=0.0,
                                     help=f"0 = {MKT['solar_cost_note']}. Replace it with a vendor quote.")
        st.markdown("**Equipment saving calculator** (LED, motors, VFDs, etc.)")
        measures = st.data_editor(pd.DataFrame({c: pd.Series(dtype="object" if c == "measure" else "float")
                                                for c in MEASURE_COLS}),
                                  num_rows="dynamic", key="measures_editor")
        st.markdown("**On-site logger data** (CSV with a timestamp column and a kW column)")
        logger_file = st.file_uploader("Power logger CSV", type="csv", key="logger_csv")

    logger = None
    if logger_file is not None:
        try:
            logger = parse_logger(pd.read_csv(logger_file))
        except Exception as e:
            st.error(f"Could not read the logger file: {e}")

    with st.expander("Final report details", expanded=True):
        client_name = st.text_input("Client name")
        site = st.text_input("Site / location")
        prepared_by = st.text_input("Prepared by (your name or company)")
        currency = st.text_input("Currency label", value=MKT["currency"], key="cur_" + MKT["code"])
        company = st.text_input("Company name (optional)")
        contact = st.text_input("Contact details (optional)")
        logo_file = st.file_uploader("Logo (optional)", type=["png", "jpg", "jpeg"], key="logo")
        polish = st.checkbox("Polish the executive summary with AI (numbers are checked)", value=False)

    params = {"energy_rate": energy_rate, "demand_rate": demand_rate, "min_pct": min_pct, "rebate_rate": rebate_rate,
              "use_weather": use_weather, "lat": lat, "lon": lon, "pf_target": pf_target,
              "emission": emission, "solar_kwp": solar_kwp, "solar_yield": solar_yield,
              "solar_cost": solar_cost, "measures": measures, "logger": logger,
              "tod_shift_pct": tod_shift_pct, "roof_sqm": roof_sqm, "site_type": site_type,
              "market": MKT["name"], "demand_unit": MKT["demand_unit"], "area_unit": MKT["area_unit"],
              "ratchet_pct": 0.0 if MKT["india_features"] else ratchet_pct,
              "ratchet_months": 11 if MKT["india_features"] else ratchet_months,
              "pf_required": 0.0 if MKT["india_features"] else pf_required,
              "min_bill_kw": 0.0 if MKT["india_features"] else min_bill_kw}
    res = analyze(df, params)
    u = res["usage"]
    if u.empty:
        st.error("No rows have usage. Add kWh or kVAh to at least one month in the first tab.")
        return
    res = extend(res, df, params)
    res = add_recommendations(res, df, params)
    res["forecast"] = forecast_usage(res["usage"], horizon=3)
    res["_df"] = df
    params = {**params, **{k: res["params"][k] for k in ("energy_rate", "demand_rate", "min_pct", "rebate_rate")}}
    for w in res["warnings"]:
        st.warning(w)
    for a_ in res["autofill"]:
        st.caption("Filled from the bill: " + a_)
    for h_ in res.get("hints", []):
        st.info(h_)

    t, unit = res["totals"], res["unit"]
    c1, c2, c3 = st.columns(3)
    c1.metric(f"Spend ({res['coverage']['n_priced']} bills)", f"{t['spend']:,.0f}")
    c2.metric(f"Total {unit} (those bills)", f"{t['units']:,.0f}")
    c3.metric(f"Avg cost per {unit}", f"{t['rate']:.2f}")

    st.subheader(f"Monthly usage ({unit})")
    st.bar_chart(u.set_index("month")["units"])
    fc = res.get("forecast", {})
    st.subheader("Predictions: next 3 months")
    st.caption("Planning estimates from historical usage, not guaranteed outcomes. They do not automatically account for weather, occupancy, production changes or tariff revisions.")
    if fc.get("rows"):
        fdf = pd.DataFrame(fc["rows"]).rename(columns={
            "month": "Month", "units": f"Forecast {unit}", "cost": f"Indicative bill ({MKT['currency']})",
            "low_units": "Lower usage range", "high_units": "Upper usage range"
        })
        st.dataframe(fdf, use_container_width=True, hide_index=True)
        st.caption(fc.get("method", "") + " " + fc.get("cost_basis", ""))
    else:
        st.info(fc.get("message", "At least 3 months of usage data are required for predictions."))
    if res["price_ok"]:
        st.subheader(f"Cost per {unit}")
        st.line_chart(u.set_index("month")["rate"])
    if res["breakdown"] is not None and len(res["breakdown"]):
        st.subheader("Where the money goes")
        bchart = res["breakdown"].copy()
        bchart["item"] = bchart["item"].map(LABEL)
        st.bar_chart(bchart.set_index("item")["amount"])
    if u["lf_bill"].notna().any():
        st.subheader("Load factor (%), bill definition")
        st.line_chart(u.set_index("month")["lf_bill"])
    if u["expected_kwh"].notna().any():
        st.subheader(f"Actual vs weather-expected {unit}")
        st.line_chart(u.set_index("month")[["units", "expected_kwh"]])

    st.subheader("Findings")
    for tag, text in res["findings"]:
        mark = "✅ Confirmed" if tag == OK else "⚠️ Verify"
        st.write(f"**{mark}:** {text}")

    st.divider()
    st.subheader("Recommendations and action plan")
    st.caption("Savings are shown only where the bill data and stated assumptions support a calculation. Screening actions are deliberately not assigned invented savings.")
    if res["actions"]:
        for idx, action in enumerate(res["actions"], 1):
            with st.container(border=True):
                st.markdown(f"**{idx}. {action['title']}** · *{action.get('priority', 'Assess')}*")
                st.write(action.get("why", ""))
                st.markdown("**What to do:** " + action.get("action", action.get("detail", "")))
                st.caption("Evidence: " + action.get("tag", "Requires validation") +
                           " · Expected impact: " + action.get("expected_impact", "Not quantified"))
                st.caption("Information needed: " + action.get("data_needed", action.get("note", "Further records required.")))
                if action.get("kind") == "annual" and (action.get("lo") is not None or action.get("hi") is not None):
                    st.write("**Indicative annual saving:** " + fmt_saving(action, MKT["currency"]))
    else:
        st.warning("No recommendations were generated. Treat this as a review limitation, not proof that no opportunities exist.")

    st.divider()
    cur_label = re.sub(r"\d", "", currency).strip() or MKT["currency"]
    res["extra_sections"] = []
    if not MKT["india_features"]:
        st.subheader("Utility-rate and building tools")
        render_us_tools(res, cur_label, ITEMS, MKT["name"], MKT["area_unit"])
        st.divider()
    st.subheader(MKT["suite_title"])
    render_suite(res)
    st.session_state["audit_res"] = res          # the assistant tab reads this

    st.divider()
    st.subheader("Final report")
    st.caption("Disclaimer: " + MK.disclaimer(MKT["name"]))
    costs = {}
    if res["actions"]:
        with st.expander("Estimated cost of each action (optional, gives payback in the report)"):
            for a in res["actions"]:
                costs[a["title"]] = st.number_input(a["title"], min_value=0.0, value=float(a.get("cost") or 0),
                                                    key="cost_" + a["title"])
    if st.button("Generate final report (PDF)", type="primary"):
        if not client_name.strip() or not prepared_by.strip():
            st.error("Fill in Client name and Prepared by under 'Final report details'.")
        else:
            ctx = {"client": client_name.strip(), "site": site.strip(),
                   "prepared_by": prepared_by.strip(),
                   "currency": re.sub(r"\d", "", currency).strip() or MKT["currency"],
                   "tariff_notes": tariff_notes.strip(), "costs": costs,
                   "company": company.strip(), "contact": contact.strip(),
                   "logo": logo_file.getvalue() if logo_file is not None else None}
            summary = build_summary(res, ctx)
            if polish:
                client = claude_client()
                if client:
                    try:
                        ai_spend()
                        acts = "\n".join(f"- {a['title']}: {a['why']} Saving: {fmt_saving(a, ctx['currency'])}"
                                         for a in res["actions"][:3])
                        summary = polish_summary(client, summary, acts)
                    except Exception as e:
                        st.warning(f"AI polish failed, using the standard summary: {e}")
            try:
                with st.spinner("Building report..."):
                    st.session_state["report_pdf"] = build_pdf(
                        res, ctx, summary, params)
                    st.session_state["report_xlsx"] = build_xlsx(res, ctx)
                    st.session_state["report_name"] = (
                        "Energy_Review_" + re.sub(r"[^A-Za-z0-9]+", "_", ctx["client"]).strip("_")
                        + "_" + date.today().strftime("%Y%m%d") + ".pdf")
            except Exception as e:
                st.error(f"Could not build the report: {e}")
    if st.session_state.get("report_pdf"):
        st.download_button("Download report (PDF)", st.session_state["report_pdf"],
                           st.session_state["report_name"], "application/pdf")
        if st.session_state.get("report_xlsx"):
            st.download_button("Download data and findings (Excel)", st.session_state["report_xlsx"],
                               st.session_state["report_name"].replace(".pdf", ".xlsx"),
                               "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        st.caption("Regenerate after changing any numbers or settings above.")

    if st.button("Quick AI notes (on screen only)"):
        client = claude_client()
        if client:
            lines = [f"[{tag}] {text}" for tag, text in res["findings"]]
            prompt = ("You are an energy auditor for a small business. Using only the findings below, "
                      "write a short plain-language audit report with the top 3 actions to cut the bill. "
                      "Rules: every action must quote a number from the findings and say whether it is "
                      "'Confirmed from bill' or 'Needs verification' as tagged. Give savings only as the "
                      "ranges stated in the findings, never as a single guaranteed number. Do not suggest "
                      "switching supplier or tariff, and do not call a price change an error unless a "
                      "finding says the bill does not add up. If the data is too thin for an action, say "
                      "what extra data is needed (full-year demand readings, line items, hourly meter data). "
                      "Do not invent numbers.\n\n" + "\n".join(lines) +
                      "\n\nTariff notes: " + (tariff_notes or "none"))
            try:
                ai_spend()
                with st.spinner("Writing report..."):
                    r = client.messages.create(model=ANTHROPIC_MODEL, max_tokens=1200,
                                               messages=[{"role": "user", "content": prompt}])
                st.write(_claude_text(r))
            except Exception as e:
                st.error("Claude API limit used up. Try again later." if is_quota_error(e) else f"AI notes failed: {e}")


def _anthropic_tool_schema(fn):
    """Build Anthropic's JSON schema from the typed Python tool signature."""
    props, required = {}, []
    sig = inspect.signature(fn)
    for name, param in sig.parameters.items():
        ann = param.annotation
        if ann in (int,): typ = "integer"
        elif ann in (float,): typ = "number"
        elif ann in (bool,): typ = "boolean"
        else: typ = "string"
        props[name] = {"type": typ}
        if param.default is inspect.Parameter.empty:
            required.append(name)
    schema = {"type": "object", "properties": props}
    if required: schema["required"] = required
    return {"name": fn.__name__, "description": (inspect.getdoc(fn) or fn.__name__)[:1000],
            "input_schema": schema}


def render_chat():
    """Claude chooses read-only audit tools; Python performs all numerical calculations."""
    try:
        from chat_assistant import make_tools, get_system_prompt
    except Exception as e:
        st.error(f"The assistant could not load: {e}")
        return
    st.caption("Ask about your bills, savings, alerts, carbon figures or the rules that apply in your market. Every number comes from the audit; open the Audit tab once so it has your bills.")
    log = st.session_state.setdefault("chat_log", [])
    for role, message in log:
        st.chat_message("user" if role == "user" else "assistant").write(message)
    q = st.chat_input("Ask a question")
    if not q: return
    st.chat_message("user").write(q)
    client = claude_client()
    if client is None: return
    tools = make_tools(lambda: st.session_state.get("audit_res"), MKT["name"])
    tool_map = {fn.__name__: fn for fn in tools}
    api_tools = [_anthropic_tool_schema(fn) for fn in tools]
    messages = []
    for role, message in log[-12:]:
        messages.append({"role": "assistant" if role == "assistant" else "user", "content": message})
    messages.append({"role": "user", "content": q})
    try:
        ai_spend()
        with st.spinner("Claude is checking your audit..."):
            for _ in range(6):
                response = client.messages.create(
                    model=ANTHROPIC_MODEL, max_tokens=1800,
                    system=get_system_prompt(MKT["name"]), tools=api_tools, messages=messages)
                messages.append({"role": "assistant", "content": response.content})
                calls = [b for b in response.content if getattr(b, "type", None) == "tool_use"]
                if not calls: break
                results = []
                for call in calls:
                    fn = tool_map.get(call.name)
                    if fn is None:
                        result = {"error": "Tool is not available."}
                    else:
                        try: result = fn(**(call.input or {}))
                        except Exception as tool_error: result = {"error": str(tool_error)}
                    results.append({"type": "tool_result", "tool_use_id": call.id,
                                    "content": json.dumps(result, ensure_ascii=False, default=str)})
                messages.append({"role": "user", "content": results})
            answer = _claude_text(response).strip() or "I could not produce an answer. Please rephrase the question."
    except AICapReached as e:
        st.error(str(e)); return
    except Exception as e:
        st.error("Claude API rate limit reached. Try again shortly." if is_quota_error(e) else f"The assistant failed: {e}")
        return
    log += [("user", q), ("assistant", answer)]
    st.chat_message("assistant").write(answer)


tab1, tab2, tab3 = st.tabs(["1. Read bills", "2. Audit", "3. Ask the assistant"])

with tab1:
    st.caption(("Upload bill PDFs or photos. MSEDCL PDFs are read directly with no AI call; anything else "
                "falls back to Claude. " if MKT["has_msedcl"] else
                "Upload bill PDFs or photos; they are read with Claude AI using the rules for the selected market "
                "(change the market in the sidebar). ")
               + "You can also upload a CSV you already have. If a month appears twice, the rows are merged.")
    files = st.file_uploader("Bill photos or PDFs", type=["jpg", "jpeg", "png", "pdf"],
                             accept_multiple_files=True)
    add_history = st.checkbox(("Also add the 12-month charts from the latest bill. MSEDCL PDFs are read from the PDF "
                               "text with no AI call (kVAh only; check each value against the chart, the text layer "
                               "can misread a digit). Other bills use 1 AI call; demand is approximate."
                               if MKT["has_msedcl"] else
                               "Also add the usage history printed on the latest bill (1 AI call). Check each value "
                               "against the bill; demand is only filled where the bill prints it."), value=False)

    if files and st.button("Read bills"):
        responses, blobs, notes_all, client, quota_hit = [], {}, [], None, False
        with st.spinner("Reading bills..."):
            for f in files:
                data = f.getvalue()
                blobs[f.name] = data
                row = None
                if f.name.lower().endswith(".pdf") and MKT["has_msedcl"]:
                    r = parse_msedcl_pdf(data)
                    if r["ok"]:
                        row = to_app_row(r)
                        notes_all += [(f.name, n) for n in r["notes"]]
                    elif r["problems"] and not r["problems"][0].startswith("Not an MSEDCL"):
                        notes_all.append((f.name, "Parser could not reconcile this bill (" +
                                          "; ".join(r["problems"]) + "), so it goes to the AI reader."))
                if row is not None:
                    responses.append((f.name, {"current": row, "history": r.get("history") or [],
                                               "history_from_parser": True}))
                    continue
                if quota_hit:
                    st.error(f"Skipped {f.name}: the Claude API limit is used up.")
                    continue
                client = client or claude_client()
                if client is None:
                    continue
                try:
                    responses.append((f.name, read_bill(client, f.name, data, MKT["name"])))
                except Exception as e:
                    if is_quota_error(e):
                        quota_hit = True
                        st.error(f"Claude API limit used up while reading {f.name}. Bills already read are kept; "
                                 "try again after the delay shown in the error, or switch the model/enable billing.")
                    else:
                        st.error(f"Could not read {f.name}: {e}")
            if add_history and responses and not quota_hit:
                def mkey(item):
                    return str(item[1].get("current", {}).get("month") or "")
                latest = max(responses, key=mkey)
                if latest[1].get("history"):
                    pass            # already read from the PDF text; no AI call needed
                else:
                    client = client or claude_client()
                if latest[1].get("history"):
                    pass
                elif client and latest[0] in blobs:
                    try:
                        hist = read_history(client, latest[0], blobs[latest[0]], MKT["name"]).get("history") or []
                        latest[1]["history"] = hist
                    except Exception as e:
                        st.error("History charts skipped: Claude API limit used up." if is_quota_error(e)
                                 else f"History charts could not be read: {e}")
        rows = rows_from_responses(responses, add_history, MKT["demand_unit"], MKT["name"])
        if rows:
            st.session_state["base"] = pd.DataFrame(rows).reindex(columns=READER_COLS)
            st.session_state["notes"] = notes_all
            st.session_state["gen"] += 1

    if st.session_state.get("notes"):
        with st.expander("Checks and repairs made while reading the bills"):
            for fname, n in st.session_state["notes"]:
                st.write(f"**{fname}:** {n}")

    _tc, _te = MK.csv_template(MKT["name"])
    st.download_button("Download a blank CSV template for this market", pd.DataFrame([_te], columns=_tc).to_csv(index=False),
                       "bills_template.csv", "text/csv")
    csv_file = st.file_uploader("...or upload a CSV you already have", type="csv")
    if csv_file is None:
        st.session_state["csv_name"] = None
    elif st.session_state.get("csv_name") != csv_file.name:
        st.session_state["csv_name"] = csv_file.name
        st.session_state["base"] = pd.read_csv(csv_file)
        st.session_state["gen"] += 1

    st.session_state["audit_df"] = None
    base = st.session_state.get("base")
    if base is not None:
        st.subheader("Check these numbers against the bills")
        st.caption("Double-click a cell to fix it. You can add or delete rows.")
        edited = st.data_editor(base, num_rows="dynamic", key=f"editor{st.session_state['gen']}")
        st.session_state["edited_bills"] = edited
        try:
            audit_df = to_audit(edited)
            st.session_state["audit_df"] = audit_df
            if "demand_unit" in audit_df.columns:
                units = audit_df["demand_unit"].dropna().unique().tolist()
                if units:
                    st.info("Demand unit on the bills: " + ", ".join(map(str, units)))
            st.success(f"{len(audit_df)} month(s) ready. Open the Audit tab.")
            if audit_df["units"].notna().sum() < 12:
                st.info(f"Only {int(audit_df['units'].notna().sum())} month(s) of usage were read, so yearly savings are "
                        "scaled up from them and can be off by 10% or more. Tick the 12-month charts option above and "
                        "read the bills again for a full year.")
            st.download_button("Download clean CSV",
                               audit_df.drop(columns=["source"], errors="ignore").to_csv(index=False),
                               "bills_clean.csv", "text/csv")
        except Exception as e:
            st.error(f"Fix the table first: {e}")

with tab2:
    audit_df = st.session_state.get("audit_df")
    if audit_df is None:
        st.info("Read some bills or upload a CSV in the first tab to start.")
    else:
        show_audit(audit_df)

with tab3:
    render_chat()

with save_slot:
    st.download_button("Download my entries", pack_entries(st.session_state),
                       f"my_entries_{date.today():%Y%m%d}.json", "application/json")
