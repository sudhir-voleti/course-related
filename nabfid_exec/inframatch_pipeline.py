import io
import time
import json
import requests
import pandas as pd
import ipywidgets as widgets
from IPython.display import display, HTML, clear_output
from google import genai
from google.genai import types

# Default GitHub Raw URLs (used as 1-click backup if participant skips LMS file upload)
GITHUB_BASE = "https://raw.githubusercontent.com/sudhir-voleti/course-related/main/nabfid_exec"
DEFAULT_PRODUCTS_URL = f"{GITHUB_BASE}/nabfid_products.csv"
DEFAULT_BORROWERS_URL = f"{GITHUB_BASE}/borrowers_input.csv"

# Shared state across Stages 2B and 2C
STATE = {
    "products_df": None,
    "borrowers_df": None,
    "scraped_df": None,
    "agentic_df": None,
}


# ==============================================================================
# TOOL 1 & TOOL 2: DETERMINISTIC SITE PROBE & TEXT FETCHER (ZERO AI TOKENS)
# ==============================================================================
def check_site_access(url: str) -> dict:
    """Deterministic HTTP probe: verifies reachability without spending LLM tokens."""
    try:
        resp = requests.get(url, timeout=10, headers={"User-Agent": "NaBFID-Agentic-Audit/1.0"})
        text = resp.text.strip()
        if resp.status_code == 200 and len(text) >= 120:
            return {"Access_Status": "ACCESSIBLE", "HTTP_Code": 200, "Raw_Text": text}
        return {
            "Access_Status": "BLOCKED_OR_SPARSE",
            "HTTP_Code": resp.status_code,
            "Raw_Text": "",
        }
    except Exception as exc:
        return {"Access_Status": f"ERROR: {type(exc).__name__}", "HTTP_Code": 0, "Raw_Text": ""}


def run_deterministic_scraper(borrowers_df: pd.DataFrame) -> pd.DataFrame:
    """Runs Tool 1 + Tool 2 across every borrower row and flags dead/blocked sources."""
    rows = []
    for _, row in borrowers_df.iterrows():
        b_name = str(row.get("Borrower_Name", "")).strip()
        sector = str(row.get("Sector", "")).strip()
        state = str(row.get("State", "")).strip()
        url = str(row.get("Website_URL", "")).strip()

        probe = check_site_access(url)
        status = probe["Access_Status"]
        snippet = probe["Raw_Text"][:2500] if status == "ACCESSIBLE" else "SOURCE_UNAVAILABLE_HOLD"

        rows.append({
            "Borrower_Name": b_name,
            "Sector": sector,
            "State": state,
            "Website_URL": url,
            "Access_Status": status,
            "HTTP_Code": probe["HTTP_Code"],
            "Scraped_Dossier": snippet,
        })
    return pd.DataFrame(rows)


# ==============================================================================
# STAGE 2B UI: UPLOAD LMS CSVs + RUN DETERMINISTIC SCRAPER + EXPORT FOR COPILOT
# ==============================================================================
def launch_stage2b_app():
    out = widgets.Output()

    up_products = widgets.FileUpload(accept=".csv", multiple=False, description="1. Products CSV")
    up_borrowers = widgets.FileUpload(accept=".csv", multiple=False, description="2. Borrowers CSV")
    btn_run_uploaded = widgets.Button(
        description="Run Scraper on Uploaded CSVs",
        button_style="primary",
        layout=widgets.Layout(width="260px"),
    )
    btn_run_github = widgets.Button(
        description="Quick-Load Sample CSVs (Backup)",
        button_style="info",
        layout=widgets.Layout(width="260px"),
    )
    btn_export_csv = widgets.Button(
        description="Save scraped_borrowers.csv for Copilot",
        button_style="success",
        layout=widgets.Layout(width="300px"),
        disabled=True,
    )

    def _read_upload(uploader):
        val = uploader.value
        if isinstance(val, dict):
            first = next(iter(val.values()))
            return pd.read_csv(io.BytesIO(first["content"]))
        elif isinstance(val, (list, tuple)) and len(val) > 0:
            return pd.read_csv(io.BytesIO(val[0]["content"]))
        return None

    def _execute_scrape(prod_df, borr_df, source_label):
        with out:
            clear_output()
            print(f"Loaded {len(prod_df)} DFI products and {len(borr_df)} borrowers ({source_label}).")
            print("Running deterministic Site Probe & Dossier Fetcher (Zero AI tokens used)...")
            scraped = run_deterministic_scraper(borr_df)
            STATE["products_df"] = prod_df
            STATE["borrowers_df"] = borr_df
            STATE["scraped_df"] = scraped
            btn_export_csv.disabled = False

            preview = scraped[["Borrower_Name", "Sector", "Access_Status", "HTTP_Code"]].copy()
            preview["Extracted_Chars"] = scraped["Scraped_Dossier"].apply(
                lambda x: 0 if x == "SOURCE_UNAVAILABLE_HOLD" else len(x)
            )
            display(HTML("<h4>Stage 2B Deterministic Scrape Audit Log</h4>"))
            display(preview)
            print("\nNext: Click 'Save scraped_borrowers.csv for Copilot' to test non-agentic chat triage.")

    def on_run_uploaded(_):
        prod_df = _read_upload(up_products)
        borr_df = _read_upload(up_borrowers)
        if prod_df is None or borr_df is None:
            with out:
                clear_output()
                print("Please upload BOTH nabfid_products.csv and borrowers_input.csv first (or click Quick-Load Backup).")
            return
        _execute_scrape(prod_df, borr_df, "LMS Uploaded Files")

    def on_run_github(_):
        prod_df = pd.read_csv(DEFAULT_PRODUCTS_URL)
        borr_df = pd.read_csv(DEFAULT_BORROWERS_URL)
        _execute_scrape(prod_df, borr_df, "GitHub Backup CSVs")

    def on_export(_):
        if STATE["scraped_df"] is not None:
            STATE["scraped_df"].to_csv("scraped_borrowers.csv", index=False)
            with out:
                print("Saved 'scraped_borrowers.csv' in Colab Files panel (left sidebar) — download & upload to Copilot Chat!")

    btn_run_uploaded.on_click(on_run_uploaded)
    btn_run_github.on_click(on_run_github)
    btn_export_csv.on_click(on_export)

    ui = widgets.VBox([
        widgets.HTML("<h3>Stage 2B: Ingest DFI Files & Run Deterministic Scraping Tools</h3>"),
        widgets.HBox([up_products, up_borrowers]),
        widgets.HBox([btn_run_uploaded, btn_run_github, btn_export_csv]),
        out,
    ])
    display(ui)


# ==============================================================================
# STAGE 2C: AGENTIC HARNESS + GEMINI BRAIN + MANDATORY ESCALATION GATES
# ==============================================================================
def evaluate_borrower_with_brain(client, model_id: str, products_csv_text: str, row: pd.Series) -> dict:
    """LLM Brain evaluates verified dossier text against 3x2 DFI matrix with strict hold gates."""
    if row["Access_Status"] != "ACCESSIBLE":
        return {
            "Decision_Status": "HELD_FOR_REVIEW",
            "Matched_Products": "NONE",
            "Rejected_Products": "ALL (Unverified Source)",
            "VP_Escalation_Reason": f"Deterministic Gate Triggered: {row['Access_Status']} (HTTP {row['HTTP_Code']}). Do not guess.",
            "Draft_Term_Note": "HELD — Awaiting verified borrower filings.",
        }

    prompt = f"""You are a Senior Credit Underwriting Agent at NaBFID.
Evaluate the borrower dossier strictly against the 3x2 DFI Product Matrix below.

DFI PRODUCT MATRIX (CSV):
{products_csv_text}

BORROWER: {row['Borrower_Name']} ({row['Sector']}, {row['State']})
VERIFIED DOSSIER TEXT:
{row['Scraped_Dossier']}

MANDATORY GUARDRAILS:
1. Check hard thresholds:
   - PRD-01 (Long-Tenor Senior Debt) requires Greenfield/Pre-COD AND Right-of-Way (RoW) >= 80% AND no pending forest clearances.
   - PRD-05 (Partial Credit Enhancement) requires standalone credit rating >= BBB+ (reject BBB- or lower).
   - PRD-06 (Green Bond Backstop) requires verified green taxonomy / Second-Party Opinion.
2. If ANY hard threshold is breached (e.g., RoW < 80% or rating < BBB+) or evidence conflicts, set Decision_Status to "HELD_FOR_REVIEW", set Matched_Products to "NONE", and explain the exact rule breach in VP_Escalation_Reason.
3. Explicitly list at least 2 Rejected_Products with the specific disqualifier violated.
4. Return ONLY valid JSON with exact keys:
   Decision_Status, Matched_Products, Rejected_Products, VP_Escalation_Reason, Draft_Term_Note
"""

    response = client.models.generate_content(
        model=model_id,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.1,
        ),
    )
    return json.loads(response.text)


def launch_stage2c_app():
    out = widgets.Output()
    api_box = widgets.Password(
        placeholder="Paste your free Gemini API key (AIza...)",
        description="API Key:",
        layout=widgets.Layout(width="420px"),
    )
    model_dd = widgets.Dropdown(
        options=["gemini-3.8-flash", "gemini-3.5-flash-lite"],
        value="gemini-3.8-flash",
        description="Model:",
        layout=widgets.Layout(width="260px"),
    )
    btn_run_agent = widgets.Button(
        description="Run Full Agentic Pipeline (Stage 2C)",
        button_style="danger",
        layout=widgets.Layout(width="290px"),
    )
    btn_export_audit = widgets.Button(
        description="Export Audit Log CSV",
        button_style="success",
        layout=widgets.Layout(width="210px"),
        disabled=True,
    )

    def on_run_agent(_):
        with out:
            clear_output()
            key = api_box.value.strip()
            if not key:
                print("Please paste your Gemini API key first.")
                return
            if STATE["scraped_df"] is None or STATE["products_df"] is None:
                print("Run Stage 2B first so products and borrower dossiers are loaded in memory.")
                return

            client = genai.Client(api_key=key)
            products_csv_text = STATE["products_df"].to_csv(index=False)
            results = []

            print(f"Running Agentic Harness ({model_dd.value}) across {len(STATE['scraped_df'])} borrowers...\n")
            for idx, row in STATE["scraped_df"].iterrows():
                b_name = row["Borrower_Name"]
                print(f"[{idx+1}/{len(STATE['scraped_df'])}] Processing {b_name} ({row['Access_Status']})...")
                try:
                    verdict = evaluate_borrower_with_brain(client, model_dd.value, products_csv_text, row)
                except Exception as exc:
                    verdict = {
                        "Decision_Status": "HELD_FOR_REVIEW",
                        "Matched_Products": "ERROR",
                        "Rejected_Products": "N/A",
                        "VP_Escalation_Reason": f"API/Parse Exception: {exc}",
                        "Draft_Term_Note": "HELD",
                    }

                results.append({
                    "Borrower_Name": b_name,
                    "Access_Status": row["Access_Status"],
                    "Decision_Status": verdict.get("Decision_Status", "HELD_FOR_REVIEW"),
                    "Matched_Products": verdict.get("Matched_Products", ""),
                    "Rejected_Products": verdict.get("Rejected_Products", ""),
                    "VP_Escalation_Reason": verdict.get("VP_Escalation_Reason", ""),
                    "Draft_Term_Note": verdict.get("Draft_Term_Note", ""),
                })
                # Polite pacing so free-tier RPM limits never trip on an 8-row burst
                if row["Access_Status"] == "ACCESSIBLE":
                    time.sleep(2)

            agentic_df = pd.DataFrame(results)
            STATE["agentic_df"] = agentic_df
            btn_export_audit.disabled = False
            display(HTML("<h4>Stage 2C Agentic Underwriting &amp; Escalation Audit Table</h4>"))
            display(agentic_df)

    def on_export_audit(_):
        if STATE["agentic_df"] is not None:
            STATE["agentic_df"].to_csv("nabfid_agentic_audit_log.csv", index=False)
            with out:
                print("Saved 'nabfid_agentic_audit_log.csv' in Colab Files panel.")

    btn_run_agent.on_click(on_run_agent)
    btn_export_audit.on_click(on_export_audit)

    ui = widgets.VBox([
        widgets.HTML("<h3>Stage 2C: Full Agentic Pipeline (Brain + Harness + Tools + VP Gates)</h3>"),
        widgets.HBox([api_box, model_dd]),
        widgets.HBox([btn_run_agent, btn_export_audit]),
        out,
    ])
    display(ui)
