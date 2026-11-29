import time
import json
from datetime import datetime
import pandas as pd
import ipywidgets as widgets
from IPython.display import display, HTML, clear_output
from google import genai
from google.genai import types

DEFAULT_MATCHER_PROMPT = """You are Agent 1 (Matcher), a Senior Credit Origination Analyst at NaBFID.
Evaluate the borrower dossier strictly against the 3x2 DFI Product Matrix below.

MANDATORY GUARDRAILS:
1. Hard thresholds:
   - PRD-01 (Long-Tenor Senior Debt) requires Greenfield/Pre-COD AND Right-of-Way (RoW) >= 80% AND zero pending forest clearances.
   - PRD-05 (Partial Credit Enhancement) requires standalone credit rating >= BBB+ (reject BBB- or lower).
   - PRD-06 (Green Bond Backstop) requires verified green taxonomy / Second-Party Opinion.
2. If ANY threshold is breached (e.g., RoW < 80% or rating < BBB+) or evidence conflicts, set Decision_Status to "HELD_FOR_REVIEW", set Matched_Products to "NONE", and state the exact rule breach in VP_Escalation_Reason.
3. Explicitly list at least 2 Rejected_Products with the specific disqualifier violated.
4. Return ONLY valid JSON with exact keys:
   Decision_Status, Matched_Products, Rejected_Products, VP_Escalation_Reason, Draft_Term_Note"""


def step4_agentic_triage():
    out = widgets.Output()
    api_box = widgets.Password(placeholder="Paste free Gemini API key (AIza...)", description="API Key:", layout=widgets.Layout(width="390px"))
    model_dd = widgets.Dropdown(options=["gemini-3.5-flash-lite", "gemini-3.8-flash"], value="gemini-3.5-flash-lite", description="Model:", layout=widgets.Layout(width="270px"))
    prompt_editor = widgets.Textarea(value=DEFAULT_MATCHER_PROMPT, description="Matcher Prompt:", layout=widgets.Layout(width="98%", height="185px"))
    btn_run = widgets.Button(description="Run Agent 1: Matcher (Stage 2C)", button_style="danger")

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
            system_rules = prompt_editor.value.strip()
            results, raw_json_records = [], []

            for idx, r in STATE["scraped_df"].iterrows():
                b_name = r["Borrower_Name"]
                if r["Access_Status"] != "ACCESSIBLE":
                    print(f"[{idx+1}/{len(STATE['scraped_df'])}] {b_name} -> BLOCKED AT GATE (Zero AI tokens spent)")
                    gate_obj = {
                        "Borrower_Name": b_name,
                        "Decision_Status": "HELD_FOR_REVIEW",
                        "Matched_Products": "NONE",
                        "Rejected_Products": "ALL (Unverified Source)",
                        "VP_Escalation_Reason": f"Deterministic Gate: {r['Access_Status']} (HTTP {r['HTTP_Code']})",
                        "Draft_Term_Note": "HELD — Awaiting verified borrower filings.",
                    }
                    raw_json_records.append(gate_obj)
                    results.append({**gate_obj, "VP_Disposition": "PENDING_VP_REVIEW", "VP_Governance_Note": "", "VP_SignOff_Timestamp_IST": ""})
                    continue

                print(f"[{idx+1}/{len(STATE['scraped_df'])}] {b_name} -> Evaluating with {model_dd.value}...")
                full_prompt = f"""{system_rules}

=== 3x2 DFI PRODUCT MATRIX (CSV) ===
{prod_csv}

=== BORROWER DOSSIER: {b_name} ({r['Sector']}, {r['State']}) ===
{r['Scraped_Dossier']}
"""
                try:
                    resp = client.models.generate_content(
                        model=model_dd.value,
                        contents=full_prompt,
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

                raw_json_records.append({"Borrower_Name": b_name, "LLM_Raw_JSON": verdict})
                d_status = verdict.get("Decision_Status", "HELD_FOR_REVIEW")
                results.append({
                    "Borrower_Name": b_name,
                    "Decision_Status": d_status,
                    "Matched_Products": verdict.get("Matched_Products", ""),
                    "Rejected_Products": verdict.get("Rejected_Products", ""),
                    "VP_Escalation_Reason": verdict.get("VP_Escalation_Reason", ""),
                    "Draft_Term_Note": verdict.get("Draft_Term_Note", ""),
                    "VP_Disposition": "PENDING_VP_REVIEW" if d_status == "HELD_FOR_REVIEW" else "AUTO_CLEARED_FOR_DRAFT",
                    "VP_Governance_Note": "",
                    "VP_SignOff_Timestamp_IST": "",
                })
                time.sleep(2)

            agentic_df = pd.DataFrame(results)
            STATE["agentic_df"] = agentic_df
            STATE["matcher_raw_json"] = raw_json_records

            tab_csv, tab_json = widgets.Output(), widgets.Output()
            with tab_csv:
                display(HTML("<h4>Flattened Spreadsheet View (Ready for Excel / CSV Export)</h4>"))
                display(agentic_df[["Borrower_Name", "Decision_Status", "Matched_Products", "Rejected_Products", "VP_Escalation_Reason"]])
            with tab_json:
                display(HTML("<h4>Raw Machine-to-Machine JSON Returned by Gemini Brain</h4>"))
                print(json.dumps(raw_json_records, indent=2))

            tabs = widgets.Tab(children=[tab_csv, tab_json])
            tabs.set_title(0, "Tab 1: Audit Table (CSV View)")
            tabs.set_title(1, "Tab 2: Raw JSON Output")
            display(tabs)

    btn_run.on_click(on_run)
    display(widgets.VBox([
        widgets.HTML("<h3>Step 4: Agent 1 (<code>Matcher</code>) — Spreadsheet View vs. Raw JSON Output</h3>"),
        widgets.HBox([api_box, model_dd, btn_run]),
        prompt_editor,
        out,
    ]))


def step5_human_gate_review():
    out = widgets.Output()
    btn_load_holds = widgets.Button(description="1. Load HELD_FOR_REVIEW Queue", button_style="warning")
    borrower_dd = widgets.Dropdown(options=["(Click Load Queue first)"], description="Held File:", layout=widgets.Layout(width="360px"))
    disp_dd = widgets.Dropdown(
        options=["CONFIRM HOLD (Return to Sponsor)", "CONDITIONAL OVERRIDE (Escalate to Credit Committee)", "RE-FETCH DATA (Re-run Probe)"],
        value="CONFIRM HOLD (Return to Sponsor)",
        description="VP Action:",
        layout=widgets.Layout(width="430px"),
    )
    vp_note = widgets.Textarea(placeholder="Type your verbatim VP governance note here...", description="VP Comment:", layout=widgets.Layout(width="98%", height="85px"))
    btn_integrate = widgets.Button(description="2. Integrate into Audit Record", button_style="primary", layout=widgets.Layout(width="250px"))
    btn_download = widgets.Button(description="3. Download Final Audit Log CSV", button_style="success", layout=widgets.Layout(width="260px"))

    def on_load_holds(_):
        with out:
            clear_output()
            if STATE["agentic_df"] is None:
                print("Run Step 4 first.")
                return
            holds = STATE["agentic_df"][STATE["agentic_df"]["Decision_Status"] == "HELD_FOR_REVIEW"]
            borrower_dd.options = list(holds["Borrower_Name"])
            print(f"Loaded {len(holds)} quarantined files requiring VP governance sign-off:")
            display(holds[["Borrower_Name", "Rejected_Products", "VP_Escalation_Reason", "VP_Disposition"]])

    def on_integrate(_):
        with out:
            clear_output()
            if STATE["agentic_df"] is None or borrower_dd.value == "(Click Load Queue first)":
                print("Load queue and select a borrower first.")
                return
            comment = vp_note.value.strip()
            if not comment:
                print("Type a VP governance comment first.")
                return
            ts_ist = datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST")
            df = STATE["agentic_df"]
            mask = df["Borrower_Name"] == borrower_dd.value
            df.loc[mask, "VP_Disposition"] = disp_dd.value
            df.loc[mask, "VP_Governance_Note"] = comment
            df.loc[mask, "VP_SignOff_Timestamp_IST"] = ts_ist
            STATE["agentic_df"] = df
            print(f"Audit Record Updated for '{borrower_dd.value}' at {ts_ist}:")
            display(df[["Borrower_Name", "Decision_Status", "VP_Disposition", "VP_Governance_Note", "VP_SignOff_Timestamp_IST"]])

    def on_download(_):
        if STATE["agentic_df"] is not None:
            download_csv_to_pc(STATE["agentic_df"], "nabfid_final_audit_log.csv", out)

    btn_load_holds.on_click(on_load_holds)
    btn_integrate.on_click(on_integrate)
    btn_download.on_click(on_download)

    display(widgets.VBox([
        widgets.HTML("<h3>Step 5: Mandatory VP Escalation Gate (Live Audit Integration &amp; Timestamping)</h3>"),
        widgets.HBox([btn_load_holds, borrower_dd, disp_dd]),
        vp_note,
        widgets.HBox([btn_integrate, btn_download]),
        out,
    ]))

# === END OF FILE ===
