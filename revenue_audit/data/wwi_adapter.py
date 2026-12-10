"""Chuyển Wide World Importers (WWI, Microsoft) sang schema revenue_audit.

Nguồn: 10 bảng xuất từ WideWorldImporters-Standard.bak (data/raw/wwi/csv/, gitignore).
Đây là dữ liệu mẫu công khai của Microsoft, không phải dữ liệu khách hàng.

Ánh xạ:
- customers       <- Sales.Customers (+ vùng bán hàng qua Cities/StateProvinces)
- sales_orders    <- Sales.Orders
- invoices        <- Sales.Invoices + tổng dòng (Sales.InvoiceLines)
- delivery_notes  <- xác nhận giao hàng: Invoices.ConfirmedDeliveryTime (null = chưa xác nhận)
- ledger_entries  <- bút toán 511 tổng hợp, mỗi hóa đơn một dòng (WWI không có sổ cái,
                     nên bút toán này suy ra từ hóa đơn, KHÔNG phải sổ thật)
- payments        <- Sales.CustomerTransactions loại 3 (thanh toán). WWI không gắn thanh toán
                     với hóa đơn nên invoice_no = null.

Đơn vị: WWI tính bằng USD. Quy đổi sang VND theo USD_TO_VND (giả định, ghi trong manifest).
Doanh thu thuần = ExtendedPrice - TaxAmount (ExtendedPrice đã gồm thuế).

Đối chiếu đã kiểm tra: tổng từng hóa đơn = Sales.CustomerTransactions loại 1 (70.510/70.510).

Cách dùng:
    python -m revenue_audit.data.wwi_adapter --csv data/raw/wwi/csv --out data/wwi
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from revenue_audit.data.schema import SOURCE_COLUMNS, check_source_tables

USD_TO_VND = 25_000  # giả định quy đổi, không phải tỷ giá thực tế


def _iso(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s).dt.strftime("%Y-%m-%d")


def _pad(s: pd.Series, width: int) -> pd.Series:
    return s.astype("int64").astype(str).str.zfill(width)


def build_tables(csv: Path, usd_to_vnd: int = USD_TO_VND) -> dict[str, pd.DataFrame]:
    def rd(name: str) -> pd.DataFrame:
        return pd.read_csv(csv / f"{name}.csv")

    cust = rd("Sales.Customers")
    orders = rd("Sales.Orders")
    inv = rd("Sales.Invoices")
    lines = rd("Sales.InvoiceLines")
    ct = rd("Sales.CustomerTransactions")
    cities = rd("Application.Cities")
    states = rd("Application.StateProvinces")

    # Vùng bán hàng: thành phố giao hàng -> tỉnh -> SalesTerritory
    region_map = (cities[["CityID", "StateProvinceID"]]
                  .merge(states[["StateProvinceID", "SalesTerritory"]], on="StateProvinceID")
                  .set_index("CityID")["SalesTerritory"])
    customers = pd.DataFrame({
        "customer_id": cust["CustomerID"].astype(str),
        "name": cust["CustomerName"],
        "region": cust["DeliveryCityID"].map(region_map),
    })[SOURCE_COLUMNS["customers"]]

    sales_orders = pd.DataFrame({
        "order_id": "SO" + _pad(orders["OrderID"], 6),
        "customer_id": orders["CustomerID"].astype(str),
        "order_date": _iso(orders["OrderDate"]),
        "contract_id": None,
    })[SOURCE_COLUMNS["sales_orders"]]

    tot = lines.groupby("InvoiceID").agg(gross=("ExtendedPrice", "sum"),
                                         tax=("TaxAmount", "sum")).reset_index()
    inv = inv.merge(tot, on="InvoiceID", how="left", validate="one_to_one")
    net_usd = (inv["gross"] - inv["tax"]).round(2)
    invoices = pd.DataFrame({
        "invoice_no": "INV" + _pad(inv["InvoiceID"], 6),
        "customer_id": inv["CustomerID"].astype(str),
        "order_id": "SO" + _pad(inv["OrderID"], 6),
        "invoice_date": _iso(inv["InvoiceDate"]),
        "amount_vnd": (net_usd * usd_to_vnd).round().astype("int64"),
        "tax_vnd": (inv["tax"] * usd_to_vnd).round().astype("int64"),
        "status": "issued",
    })[SOURCE_COLUMNS["invoices"]]

    confirmed = inv["ConfirmedDeliveryTime"].notna()
    confirm_day = _iso(inv["ConfirmedDeliveryTime"].where(confirmed)).where(confirmed)
    delivery_notes = pd.DataFrame({
        "delivery_id": "DN" + _pad(inv["InvoiceID"], 6),
        "order_id": "SO" + _pad(inv["OrderID"], 6),
        "invoice_no": invoices["invoice_no"],
        "delivery_date": confirm_day,
        "confirmed": confirmed,
        "confirm_date": confirm_day,
    })[SOURCE_COLUMNS["delivery_notes"]]

    ledger_entries = pd.DataFrame({
        "entry_id": "WL" + _pad(inv["InvoiceID"], 6),
        "account": "511",
        "invoice_no": invoices["invoice_no"],
        "customer_id": invoices["customer_id"],
        "posting_date": invoices["invoice_date"],
        "amount_vnd": invoices["amount_vnd"],
        "description": "Bán hàng theo hóa đơn " + invoices["invoice_no"],
    })[SOURCE_COLUMNS["ledger_entries"]]

    pay = ct[ct["TransactionTypeID"] == 3]
    payments = pd.DataFrame({
        "payment_id": "WP" + _pad(pay["CustomerTransactionID"], 7),
        "customer_id": pay["CustomerID"].astype(str),
        "invoice_no": None,
        "pay_date": _iso(pay["TransactionDate"]),
        "amount_vnd": (-pay["TransactionAmount"] * usd_to_vnd).round().astype("int64"),
    })[SOURCE_COLUMNS["payments"]]

    return {
        "customers": customers,
        "sales_orders": sales_orders,
        "invoices": invoices,
        "delivery_notes": delivery_notes,
        "ledger_entries": ledger_entries,
        "payments": payments,
    }


def write_wwi(csv: Path, out: Path) -> dict:
    tables = build_tables(csv)
    errors = check_source_tables(tables)
    if errors:
        raise ValueError("Schema không hợp lệ: " + "; ".join(errors))
    out.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(out / f"{name}.csv", index=False)
    inv = tables["invoices"]
    manifest = {
        "source": "Wide World Importers Standard (Microsoft, mẫu công khai)",
        "adapter": "wwi_adapter v1",
        "usd_to_vnd_assumption": USD_TO_VND,
        "rows": {k: len(v) for k, v in tables.items()},
        "invoice_net_total_vnd": int(inv["amount_vnd"].sum()),
        "invoice_tax_total_vnd": int(inv["tax_vnd"].sum()),
        "delivery_missing": int((~tables["delivery_notes"]["confirmed"].astype(bool)).sum()),
        "not_real": ["bút toán 511 suy ra từ hóa đơn (WWI không có sổ cái)",
                     "thanh toán không gắn hóa đơn",
                     "độ trễ giao hàng luôn 1 ngày (dữ liệu mẫu)"],
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Chuyển WWI sang schema.")
    parser.add_argument("--csv", default="data/raw/wwi/csv")
    parser.add_argument("--out", default="data/wwi")
    args = parser.parse_args(argv)
    m = write_wwi(Path(args.csv), Path(args.out))
    print(json.dumps(m, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
