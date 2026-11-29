import io
import time
import json
from datetime import datetime, timezone, timedelta
import requests
import pandas as pd
import ipywidgets as widgets
from IPython.display import display, HTML, clear_output
from google import genai
from google.genai import types

try:
    from google.colab import files as colab_files
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

GITHUB_BASE = "https://raw.githubusercontent.com/sudhir-voleti/course-related/main/nabfid_exec"
DEFAULT_PRODUCTS_URL = f"{GITHUB_BASE}/nabfid_products.csv"
DEFAULT_BORROWERS_URL = f"{GITHUB_BASE}/borrowers_input.csv"

IST = timezone(timedelta(hours=5, minutes=30))

STATE = {
    "products_df": None,
    "probed_df": None,
    "scraped_df": None,
    "agentic_df": None,
}


def _read_uploaded_csv(uploader):
    val = uploader.value
    if isinstance(val, dict) and len(val) > 0:
        first = next(iter(val.values()))
        return pd.read_csv(io.BytesIO(first["content"]))
    elif isinstance(val, (list, tuple)) and len(val) > 0:
        return pd.read_csv(io.BytesIO(val[0]["content"]))
    return None


# ==============================================================================
# STEP 1: UPLOAD DFI PRODUCT CATALOG CSV FROM LOCAL PC (WITH GITHUB BACKUP)
# ==============================================================================
def step1_load_catalog():
    out = widgets.Output()
    up_cat = widgets.FileUpload(
        accept=".csv",
        multiple=False,
        description="Choose CSV",
        layout=widgets.Layout(width="200px"),
    )
    btn_up = widgets.Button(
        description="Load Uploaded CSV",
        button_style="primary",
        layout=widgets.Layout(width="190px"),
    )
    btn_bk = widgets.Button(
        description="Quick-Load Sample CSV (Backup)",
        button_style="info",
        layout=widgets.Layout(width="250px"),
    )

    def _render(df, src):
        STATE["products_df"] = df
        with out:
            clear_output()
            print(f"Step 1 Complete ({src}): Loaded {len(df)} DFI Financing Products.")
            display(df[["Product_ID", "Product_Name", "Matrix_Cell", "Disqualifiers"]])

    def on_upload(_):
        df = _read_uploaded_csv(up_cat)
        if df is None:
            with out:
                clear_output()
                print("Click 'Choose CSV' first to select nabfid_products.csv from your computer.")
            return
        _render(df, "Local PC Upload")

    btn_up.on_click(on_upload)
    btn_bk.on_click(lambda _: _render(pd.read_csv(DEFAULT_PRODUCTS_URL), "GitHub Backup"))

    display(widgets.VBox([
        widgets.HTML("<h3>Step 1: Upload DFI Product Catalog (<code>nabfid_products.csv</code>)</h3>"),
        widgets.HBox([up_cat, btn_up, btn_bk]),
        out,
    ]))


step1_load_catalog_and_policy = step1_load_catalog


# ==============================================================================
# STEP 2: UPLOAD BORROWERS CSV FROM LOCAL PC & RUN TOOL 1 (SITE PROBE)
# ==============================================================================
def step2_probe_borrowers():
    out = widgets.Output()
    up_borr = widgets.FileUpload(
        accept=".csv",
        multiple=False,
        description="Choose CSV",
        layout=widgets.Layout(width="200px"),
    )
    btn_up = widgets.Button(
        description="Probe Uploaded CSV",
        button_style="primary",
        layout=widgets.Layout(width="190px"),
    )
    btn_bk = widgets.Button(
        description="Quick-Load Sample CSV (Backup)",
        button_style="info",
        layout=widgets.Layout(width="250px"),
    )

    def _run_probe(df, src):
        with out:
            clear_output()
            print(f"Loaded {len(df)} borrowers ({src}). Running Tool 1: Deterministic Site Probe (Zero AI tokens)...")
            rows = []
            for _, r in df.iterrows():
                url = str(r["Website_URL"]).strip()
                try:
                    resp = requests.get(url, timeout=10, headers={"User-Agent": "NaBFID-Probe/1.0"})
                    code = resp.status_code
                    status = "ACCESSIBLE" if (code == 200 and len(resp.text.strip()) >= 120) else "BLOCKED_OR_SPARSE"
                except Exception as exc:
                    code = 0
                    status = f"ERROR_{type(exc).__name__}"
                rows.append({
                    "Borrower_Name": r["Borrower_Name"],
                    "Sector": r["Sector"],
                    "State": r["State"],
                    "Website_URL": url,
                    "Access_Status": status,
                    "HTTP_Code": code,
                })
            probed = pd.DataFrame(rows)
            STATE["probed_df"] = probed
            display(HTML("<h4>Tool 1 Output: Reachability Audit (No Text Scraped Yet)</h4>"))
            display(probed[["Borrower_Name", "Sector", "Access_Status", "HTTP_Code"]])

    def on_up(_):
        df = _read_uploaded_csv(up_borr)
        if df is None:
            with out:
                clear_output()
                print("Click 'Choose CSV' first to select borrowers_input.csv from your computer.")
            return
        _run_probe(df, "Local PC Upload")

    btn_up.on_click(on_up)
    btn_bk.on_click(lambda _: _run_probe(pd.read_csv(DEFAULT_BORROWERS_URL), "GitHub Backup"))

    display(widgets.VBox([
        widgets.HTML("<h3>Step 2: Upload Borrowers CSV &amp; Run Tool 1 (Deterministic Site Probe)</h3>"),
        widgets.HBox([up_borr, btn_up, btn_bk]),
        out,
    ]))


# ==============================================================================
# STEP 3: RUN TOOL 2 (DOSSIER SCRAPER) & DIRECT LOCAL DOWNLOAD FOR COPILOT
# ==============================================================================
def step3_scrape_dossiers():
    out = widgets.Output()
    btn_scrape = widgets.Button(description="Run Tool 2: Scrape Accessible Sites", button_style="primary")
    btn_download = widgets.Button(description="Download CSVs to Local PC (for Copilot)", button_style="success", disabled=True)

    def on_scrape(_):
        with out:
            clear_output()
            if STATE["probed_df"] is None:
                print("Run Step 2 first so borrower reachability is checked.")
                return
            rows = []
            for _, r in STATE["probed_df"].iterrows():
                if r["Access_Status"] == "ACCESSIBLE":
                    text = requests.get(r["Website_URL"], timeout=10).text.strip()[:2500]
                else:
                    text = "SOURCE_UNAVAILABLE_HOLD"
                row_dict = r.to_dict()
                row_dict["Scraped_Dossier"] = text
                row_dict["Extracted_Chars"] = 0 if text == "SOURCE_UNAVAILABLE_HOLD" else len(text)
                rows.append(row_dict)

            scraped = pd.DataFrame(rows)
            STATE["scraped_df"] = scraped
            btn_download.disabled = False
            display(HTML("<h4>Tool 2 Output: Extracted Borrower Dossiers</h4>"))
            display(scraped[["Borrower_Name", "Access_Status", "Extracted_Chars"]])
            print("\nStage 2B Ready: Click 'Download CSVs to Local PC' and upload into Microsoft Copilot Chat.")

    def on_download(_):
        if STATE["scraped_df"] is not None:
            STATE["scraped_df"].to_csv("scraped_borrowers.csv", index=False)
            if STATE["products_df"] is not None:
                STATE["products_df"].to_csv("nabfid_products_export.csv", index=False)
            with out:
                print("Triggering direct download of 'scraped_borrowers.csv' & 'nabfid_products_export.csv'...")
            if IN_COLAB:
                colab_files.download("scraped_borrowers.csv")
                if STATE["products_df"] is not None:
                    colab_files.download("nab
