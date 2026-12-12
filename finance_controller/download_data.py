"""
download_data.py
----------------
Downloads the two public Olist tables the benchmark needs:

    olist_order_payments_dataset.csv   (~104k real payments: type, installments, value)
    olist_orders_dataset.csv           (~99k real orders: approval timestamps)

Source: "Brazilian E-Commerce Public Dataset by Olist" (Kaggle,
https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce), published
under CC BY-NC-SA 4.0. The files are fetched from a public GitHub mirror so
no Kaggle account or API key is needed. They are NOT committed to this repo
(size + licence); this script re-creates them in data/raw/.

If the mirror ever disappears, download the same two files from the Kaggle
page above and drop them into data/raw/.

Run:
    python download_data.py
"""

import os
import sys
import urllib.request

import config

FILES = {
    "olist_order_payments_dataset.csv": 103_886,
    "olist_orders_dataset.csv": 99_441,
}


def count_rows(path):
    with open(path, "rb") as f:
        return sum(1 for _ in f) - 1  # minus header


def main():
    os.makedirs(config.RAW_DIR, exist_ok=True)
    ok = True
    for name, expected_rows in FILES.items():
        dest = os.path.join(config.RAW_DIR, name)
        if not os.path.exists(dest):
            url = f"{config.OLIST_BASE_URL}/{name}"
            print(f"Downloading {url}")
            urllib.request.urlretrieve(url, dest)
        rows = count_rows(dest)
        # Orders contain a few quoted multi-line fields, so allow some slack.
        status = "ok" if abs(rows - expected_rows) <= 5 else "UNEXPECTED ROW COUNT"
        ok &= status == "ok"
        print(f"  {name}: {rows:,} rows ({status}, expected ~{expected_rows:,})")
    if not ok:
        sys.exit("Row counts do not match the published dataset - check the download.")
    print(f"Data ready in {config.RAW_DIR}")


if __name__ == "__main__":
    main()
