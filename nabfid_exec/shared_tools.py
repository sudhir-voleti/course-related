import io
import re
from datetime import timezone, timedelta
import requests
import pandas as pd
import ipywidgets as widgets
from IPython.display import display, HTML, clear_output

try:
    from google.colab import files as colab_files
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

try:
    from pypdf import PdfReader
    HAS_PYPDF = True
except ImportError:
    HAS_PYPDF = False

GITHUB_BASE = "https://raw.githubusercontent.com/sudhir-voleti/course-related/main/nabfid_exec"
DEFAULT_PRODUCTS_URL = f"{GITHUB_BASE}/nabfid_products.csv"
DEFAULT_BORROWERS_URL = f"{GITHUB_BASE}/borrowers_input.csv"
DEFAULT_POLICY_HTML_URL = f"{GITHUB_BASE}/NaBFID_Credit_Policy_v2026.html"

IST = timezone(timedelta(hours=5, minutes=30))

STATE = {
    "products_df": None,
    "probed_df": None,
    "scraped_df": None,
    "agentic_df": None,
    "matcher_raw_json": [],
    "policy_text": "",
    "multi_agent_df": None,
    "multi_agent_raw_json": [],
}


def read_uploaded_bytes(uploader):
    val = uploader.value
    if isinstance(val, dict) and len(val) > 0:
        first = next(iter(val.values()))
        return first["content"], first.get("metadata", {}).get("name", "uploaded_file")
    elif isinstance(val, (list, tuple)) and len(val) > 0:
        return val[0]["content"], val[0].get("name", "uploaded_file")
    return None, None


def read_uploaded_csv(uploader):
    raw_bytes, _ = read_uploaded_bytes(uploader)
    if raw_bytes is not None:
        return pd.read_csv(io.BytesIO(raw_bytes))
    return None


def download_csv_to_pc(df: pd.DataFrame, filename: str, out_widget=None):
    df.to_csv(filename, index=False)
    if out_widget is not None:
        with out_widget:
            print(f"Downloading '{filename}' to your local PC...")
    if IN_COLAB:
        colab_files.download(filename)


# ==============================================================================
# STEP 1: UPLOAD DFI PRODUCT CATALOG CSV (WITH GITHUB BACKUP)
# ==============================================================================
def step1_load_catalog():
    out = widgets.Output()
    up_cat = widgets.FileUpload(accept=".csv", multiple=False, description="Choose CSV", layout=widgets.Layout(width="200px"))
    btn_up = widgets.Button(description="Load Uploaded CSV", button_style="primary", layout=widgets.Layout(width="190px"))
    btn_bk = widgets.Button(description="Quick-Load Sample CSV (Backup)", button_style="info", layout=widgets.Layout(width="250px"))

    def _render(df, src):
        STATE["products_df"] = df
        with out:
            clear_output()
            print(f"Step 1 Complete ({src}): Loaded {len(df)} DFI Financing Products.")
            display(df[["Product_ID", "Product_Name", "Matrix_Cell", "Disqualifiers"]])

    def on_upload(_):
        df = read_uploaded_csv(up_cat)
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


# ==============================================================================
# STEP 2: TOOL 1 — DETERMINISTIC SITE PROBE (ZERO AI TOKENS)
# ==============================================================================
def step2_probe_borrowers():
    out = widgets.Output()
    up_borr = widgets.FileUpload(accept=".csv", multiple=False, description="Choose CSV", layout=widgets.Layout(width="200px"))
    btn_up = widgets.Button(description="Probe Uploaded CSV", button_style="primary", layout=widgets.Layout(width="190px"))
    btn_bk = widgets.Button(description="Quick-Load Sample CSV (Backup)", button_style="info", layout=widgets.Layout(width="250px"))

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
        df = read_uploaded_csv(up_borr)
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
# STEP 3: TOOL 2 — DOSSIER SCRAPER & DIRECT DOWNLOAD FOR COPILOT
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
            download_csv_to_pc(STATE["scraped_df"], "scraped_borrowers.csv", out)
            if STATE["products_df"] is not None:
                download_csv_to_pc(STATE["products_df"], "nabfid_products_export.csv", out)

    btn_scrape.on_click(on_scrape)
    btn_download.on_click(on_download)

    display(widgets.VBox([
        widgets.HTML("<h3>Step 3: Run Tool 2 (Dossier Scraper) &amp; Direct Download for Copilot</h3>"),
        widgets.HBox([btn_scrape, btn_download]),
        out,
    ]))


# ==============================================================================
# STEP 6 (AFTERNOON): TOOL 3 — POLICY PDF READER (WITH GITHUB BACKUP)
# ==============================================================================
def pdf_to_markdown(raw_bytes: bytes) -> str:
    """Deterministic PDF-to-Markdown preprocessor: extracts pages & normalizes headings/clauses."""
    reader = PdfReader(io.BytesIO(raw_bytes))
    md_pages = []
    for idx, page in enumerate(reader.pages, start=1):
        txt = page.extract_text() or ""
        lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
        formatted = []
        for ln in lines:
            if re.match(r"^[1-5]\.\s+[A-Z]", ln):
                formatted.append(f"\n## {ln}")
            elif re.match(r"^[1-5]\.[1-9]\s+", ln):
                formatted.append(f"- **{ln}**")
            else:
                formatted.append(ln)
        md_pages.append(f"<!-- Page {idx} -->\n" + "\n".join(formatted))
    return "\n\n".join(md_pages).strip()


# ==============================================================================
# STEP 6 (AFTERNOON): TOOL 3 — POLICY PDF-TO-MARKDOWN READER (WITH GITHUB BACKUP)
# ==============================================================================
def step6_load_policy_pdf():
    out = widgets.Output()
    up_pdf = widgets.FileUpload(accept=".pdf,.md,.txt", multiple=False, description="Choose Policy PDF", layout=widgets.Layout(width="220px"))
    btn_up = widgets.Button(description="Convert & Load PDF", button_style="primary", layout=widgets.Layout(width="195px"))
    btn_bk = widgets.Button(description="Quick-Load Policy MD (Backup)", button_style="info", layout=widgets.Layout(width="260px"))

    def _render_policy(md_text, src, raw_kb=None):
        STATE["policy_text"] = md_text
        with out:
            clear_output()
            size_note = f" (compressed {raw_kb:.0f} KB PDF -> {len(md_text)/1024:.1f} KB clean Markdown)" if raw_kb else ""
            print(f"Step 6 Complete ({src}){size_note}: {len(md_text)} chars ready for Agent 2 (Auditor).")
            display(HTML("<h4>Converted Policy Markdown (Fed to Agent 2: <code>Auditor</code>)</h4>"))
            print(md_text[:3500])

    def on_up(_):
        raw_bytes, fname = read_uploaded_bytes(up_pdf)
        if raw_bytes is None:
            with out:
                clear_output()
                print("Click 'Choose Policy PDF' first to select NaBFID_Credit_Policy_v2026.pdf from your computer.")
            return
        if fname.lower().endswith(".pdf"):
            if not HAS_PYPDF:
                with out:
                    clear_output()
                    print("ERROR: pypdf not installed. Run !pip install pypdf in Step 0.")
                return
            md_text = pdf_to_markdown(raw_bytes)
            _render_policy(md_text, f"Local PDF Upload ({fname})", raw_kb=len(raw_bytes) / 1024)
        else:
            md_text = raw_bytes.decode("utf-8", errors="replace").strip()
            _render_policy(md_text, f"Local Upload ({fname})")

    def on_bk(_):
        api_url = "https://api.github.com/repos/sudhir-voleti/course-related/contents/nabfid_exec/NaBFID_Credit_Policy_v2026.md"
        headers = {"Accept": "application/vnd.github.raw+json", "Cache-Control": "no-cache"}
        resp = requests.get(api_url, headers=headers)
        if resp.status_code != 200:
            with out:
                clear_output()
                print(f"GitHub backup fetch returned HTTP {resp.status_code}. Ensure NaBFID_Credit_Policy_v2026.md is committed.")
            return
        _render_policy(resp.text.strip(), "GitHub Markdown Backup")

    btn_up.on_click(on_up)
    btn_bk.on_click(on_bk)

    display(widgets.VBox([
        widgets.HTML("<h3>Step 6: Ingest &amp; Convert Official Credit Policy PDF to Markdown</h3>"),
        widgets.HBox([up_pdf, btn_up, btn_bk]),
        out,
    ]))

# === END OF FILE ===
