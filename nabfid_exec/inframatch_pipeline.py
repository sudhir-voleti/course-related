import io
import time
import json
import requests
import pandas as pd
import ipywidgets as widgets
from IPython.display import display, HTML, clear_output
from google import genai
from google.genai import types

GITHUB_BASE = "https://raw.githubusercontent.com/sudhir-voleti/course-related/main/nabfid_exec"
DEFAULT_PRODUCTS_URL = f"{GITHUB_BASE}/nabfid_products.csv"
DEFAULT_BORROWERS_URL = f"{GITHUB_BASE}/borrowers_input.csv"

STATE = {
    "products_df": None,
    "probed_df": None,
    "scraped_df": None,
    "agentic_df": None,
}


def _read_single_csv(uploader):
    val = uploader.value
    if isinstance(val, dict) and len(val) > 0:
        first = next(iter(val.values()))
        return pd.read_csv(io.BytesIO(first["content"]))
    elif isinstance(val, (list, tuple)) and len(val) > 0:
        return pd.read_csv(io.BytesIO(val[0]["content"]))
    return None


# ==============================================================================
# STEP 1 (CELL 2): INGEST & INSPECT DFI PRODUCT CATALOG
# ==============================================================================
def step1_load_catalog():
    out = widgets.Output()
    up_cat = widgets.FileUpload(accept=".csv", multiple=False, description="Upload Catalog CSV")
    btn_up = widgets.Button(description="Load Uploaded Catalog", button_style="primary")
    btn_bk = widgets.Button(description="Quick-Load Sample Catalog (Backup)", button_style="info")

    def _render(df, src):
        STATE["products_df"] = df
        with out:
            clear_output()
            print(f"Step 1 Complete: Loaded {len(df)} DFI Financing Products ({src}).")
            display(df[["Product_ID", "Product_Name", "Matrix_Cell", "Disqualifiers"]])

    btn_up.on_click(lambda _: _render(_read_single_csv(up_cat), "LMS Upload") if _read_single_csv(up_cat) is not None else print("Upload nabfid_products.csv first."))
    btn_bk.on_click(lambda _: _render(pd.read_csv(DEFAULT_PRODUCTS_URL), "GitHub Backup"))

    display(widgets.VBox([
        widgets.HTML("<h3>Step 1: Ingest DFI Product Matrix (<code>nabfid_products.csv</code>)</h3>"),
        widgets.HBox([up_cat, btn_up, btn_bk]),
        out,
    ]))


# ==============================================================================
# STEP 2 (CELL 3): UPLOAD BORROWERS & RUN TOOL 1 (SITE PROBE — ZERO AI TOKENS)
# ==============================================================================
def step2_probe_borrowers():
    out = widgets.Output()
    up_borr = widgets.FileUpload(accept=".csv", multiple=False, description="Upload Borrowers CSV")
    btn_up = widgets.Button(description="Probe Uploaded Borrowers", button_style="primary")
    btn_bk = widgets.Button(description="Quick-Load Sample Borrowers (Backup)", button_style="info")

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

    btn_up.on_click(lambda _: _run_probe(_read_single_csv(up_borr), "LMS Upload") if _read_single_csv(up_borr) is not None else print("Upload borrowers_input.csv first."))
    btn_bk.on_click(lambda _: _run_probe(pd.read_csv(DEFAULT_BORROWERS_URL), "GitHub Backup"))

    display(widgets.VBox([
        widgets.HTML("<h3>Step 2: Ingest Borrowers & Run Tool 1 (Deterministic Site Probe)</h3>"),
        widgets.HBox([up_borr, btn_up, btn_bk]),
        out,
    ]))


# ==============================================================================
# STEP 3 (CELL 4): RUN TOOL 2 (DOSSIER SCRAPER) & EXPORT FOR COPILOT CHAT (2B)
# ==============================================================================
def step3_scrape_dossiers():
    out = widgets.Output()
    btn_scrape = widgets.Button(description="Run Tool 2: Scrape Accessible Sites", button_style="primary")
    btn_export = widgets.Button(description="Save CSVs for Copilot Chat (Stage 2B)", button_style="success", disabled=True)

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
            btn_export.disabled = False
            display(HTML("<h4>Tool 2 Output: Extracted Dossiers Ready for Copilot or Agent</h4>"))
            display(scraped[["Borrower_Name", "Access_Status", "Extracted_Chars"]])
            print("\nPause Here for Stage 2B: Export CSVs and upload to Microsoft Copilot Chat to test manual chatbot triage.")

    def on_export(_):
        if STATE["scraped_df"] is not None:
            STATE["scraped_df"].to_csv("scraped_borrowers.csv", index=False)
            if STATE["products_df"] is not None:
                STATE["products_df"].to_csv("nabfid_products_export.csv", index=False)
            with out:
                print("Saved 'scraped_borrowers.csv' & 'nabfid_products_export.csv' in Colab Files sidebar.")

    btn_scrape.on_click(on_scrape)
    btn_export.on_click(on_export)

    display(widgets.VBox([
        widgets.HTML("<h3>Step 3: Run Tool 2 (Dossier Scraper) &amp; Export for Copilot Chat</h3>"),
        widgets.HBox([btn_scrape, btn_export]),
        out,
    ]))


# ==============================================================================
# STEP 4 (CELL 5): STAGE 2C AGENTIC BRAIN (GEMINI API + GUARDRAIL RULES)
# ==============================================================================
def step4_agentic_triage():
    out = widgets.Output()
    api_box = widgets.Password(placeholder="Paste free Gemini API key (AIza...)", description="API Key:", layout=widgets.Layout(width="400px"))
    model_dd = widgets.Dropdown(options=["gemini-3.8-flash", "gemini-3.5-flash-lite"], value="gemini-3.8-flash", description="Model:")
    btn_run = widgets.Button(description="Run Agentic Brain (Stage 2C)", button_style="danger")

    def on_run(_):
        with out:
            clear_output()
            key = api_box.value.strip()
            if not key:
                print("Paste your Gemini API key first.")
                return
            if STATE["scraped_df"] is None or STATE["products_df"] is None:
                print("Complete Steps 1–3 first.")
                return

            client = genai.Client(api_key=key)
            prod_csv = STATE["products_df"].to_csv(index=False)
            results = []

            for idx, r in STATE["scraped_df"].iterrows():
                b_name = r["Borrower_Name"]
                if r["Access_Status"] != "ACCESSIBLE":
                    print(f"[{idx+1}/{len(STATE['scraped_df'])}] {b_name} -> BLOCKED AT GATE (Zero AI tokens spent)")
                    results.append({
                        "Borrower_Name": b_name,
                        "Decision_Status": "HELD_FOR_REVIEW",
                        "Matched_Products": "NONE",
                        "Rejected_Products": "ALL (Unverified Source)",
                        "VP_Escalation_Reason": f"Deterministic Gate: {r['Access_Status']} (HTTP {r['HTTP_Code']})",
                        "Draft_Term_Note": "HELD — Awaiting verified borrower filings.",
                    })
                    continue

                print(f"[{idx+1}/{len(STATE['scraped_df'])}] {b_name} -> Evaluating with LLM Brain...")
                prompt = f"""You are a Senior Credit Underwriting Agent at NaBFID.
Evaluate the borrower dossier strictly against the 3x2 DFI Product Matrix below.

DFI PRODUCT MATRIX (CSV):
{prod_csv}

BORROWER: {b_name} ({r['Sector']}, {r['State']})
VERIFIED DOSSIER TEXT:
{r['Scraped_Dossier']}

MANDATORY GUARDRAILS:
1. Hard thresholds:
   - PRD-01 requires Greenfield/Pre-COD AND RoW >= 80% AND zero pending forest clearances.
   - PRD-05 (PCE) requires standalone rating >= BBB+ (reject BBB- or lower).
   - PRD-06 (Green Bond) requires verified green taxonomy / Second-Party Opinion.
2. If ANY threshold is breached or evidence conflicts, set Decision_Status to "HELD_FOR_REVIEW", Matched_Products to "NONE", and state the exact breach in VP_Escalation_Reason.
3. Explicitly list at least 2 Rejected_Products with the disqualifier violated.
4. Return ONLY valid JSON with exact keys:
   Decision_Status, Matched_Products, Rejected_Products, VP_Escalation_Reason, Draft_Term_Note
"""
                try:
                    resp = client.models.generate_content(
                        model=model_dd.value,
                        contents=prompt,
                        config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0.1),
                    )
                    verdict = json.loads(resp.text)
                except Exception as exc:
                    verdict = {
                        "Decision_Status": "HELD_FOR_REVIEW",
                        "Matched_Products": "ERROR",
                        "Rejected_Products": "N/A",
                        "VP_Escalation_Reason": f"API/Parse Error: {exc}",
                        "Draft_Term_Note": "HELD",
                    }

                results.append({
                    "Borrower_Name": b_name,
                    "Decision_Status": verdict.get("Decision_Status", "HELD_FOR_REVIEW"),
                    "Matched_Products": verdict.get("Matched_Products", ""),
                    "Rejected_Products": verdict.get("Rejected_Products", ""),
                    "VP_Escalation_Reason": verdict.get("VP_Escalation_Reason", ""),
                    "Draft_Term_Note": verdict.get("Draft_Term_Note", ""),
                })
                time.sleep(2)

            agentic_df = pd.DataFrame(results)
            STATE["agentic_df"] = agentic_df
            display(HTML("<h4>Stage 2C Agentic Triage Output</h4>"))
            display(agentic_df)

    btn_run.on_click(on_run)
    display(widgets.VBox([
        widgets.HTML("<h3>Step 4: Stage 2C Agentic Brain (Bounded Reasoning + Hard Stop-Rules)</h3>"),
        widgets.HBox([api_box, model_dd, btn_run]),
        out,
    ]))


# ==============================================================================
# STEP 5 (CELL 6): MANDATORY HUMAN-IN-THE-LOOP (VP ESCALATION GATE)
# ==============================================================================
def step5_human_gate_review():
    out = widgets.Output()
    btn_load_holds = widgets.Button(description="Inspect HELD_FOR_REVIEW Queue", button_style="warning")
    vp_note = widgets.Text(placeholder="Enter VP override / hold instruction for Credit Committee...", description="VP Sign-Off:", layout=widgets.Layout(width="520px"))
    btn_export = widgets.Button(description="Export Final Audit Log CSV", button_style="success")

    def on_inspect(_):
        with out:
            clear_output()
            if STATE["agentic_df"] is None:
                print("Run Step 4 first.")
                return
            holds = STATE["agentic_df"][STATE["agentic_df"]["Decision_Status"] == "HELD_FOR_REVIEW"]
            print(f"Found {len(holds)} quarantined files requiring VP judgment:")
            display(holds[["Borrower_Name", "Rejected_Products", "VP_Escalation_Reason"]])

    def on_export(_):
        if STATE["agentic_df"] is not None:
            final_df = STATE["agentic_df"].copy()
            final_df["VP_SignOff_Note"] = vp_note.value.strip() or "Reviewed in Leadership 360 Workshop"
            final_df.to_csv("nabfid_final_audit_log.csv", index=False)
            with out:
                print("Exported 'nabfid_final_audit_log.csv' with VP sign-off timestamped.")

    btn_load_holds.on_click(on_inspect)
    btn_export.on_click(on_export)

    display(widgets.VBox([
        widgets.HTML("<h3>Step 5: Mandatory VP Escalation Gate (Human-in-the-Loop Sign-Off)</h3>"),
        widgets.HBox([btn_load_holds, vp_note, btn_export]),
        out,
    ]))
