import time
import json
import pandas as pd
import ipywidgets as widgets
from IPython.display import display, HTML, clear_output
from google import genai
from google.genai import types

DEFAULT_AUDITOR_PROMPT = """You are Agent 2 (Auditor), an independent Credit Risk & Policy Compliance Officer at NaBFID.
Your SOLE mandate is to audit the borrower dossier against the official NaBFID Credit Policy Circular below and catch prudential breaches or silent assumptions.

AUDIT CHECKLIST:
1. Single-Borrower Fast-Track Exposure Cap (Section 3.2): Maximum permissible fresh request is Rs. 900 Crore. Any request > Rs. 900 Crore MUST be flagged as "EXPOSURE_CAP_BREACH" even if AAA-rated.
2. Effective RoW Basis (Section 4.1): 80% RoW requires >=70% physical possession + <=10% Section 3G award notifications. If a dossier states a raw RoW % without splitting physical possession vs. award notifications, flag "AMBIGUOUS_ROW_BASIS".
3. Rating Floor (Section 2): PRD-05 PCE requires standalone rating >= BBB+ (BBB- fails).
4. Return ONLY valid JSON with exact keys:
   Audit_Status ("PASS", "BREACH", or "AMBIGUOUS"), Policy_Clause_Cited, Risk_Findings"""


def step7a_run_auditor():
    out = widgets.Output()
    api_box = widgets.Password(placeholder="Paste free Gemini API key (AIza...)", description="API Key:", layout=widgets.Layout(width="390px"))
    model_dd = widgets.Dropdown(options=["gemini-3.5-flash-lite", "gemini-3.8-flash"], value="gemini-3.5-flash-lite", description="Model:", layout=widgets.Layout(width="270px"))
    auditor_editor = widgets.Textarea(value=DEFAULT_AUDITOR_PROMPT, description="Auditor Prompt:", layout=widgets.Layout(width="98%", height="175px"))
    btn_run = widgets.Button(description="Run Agent 2: Policy Auditor (Checker)", button_style="warning", layout=widgets.Layout(width="310px"))

    def on_run(_):
        with out:
            clear_output()
            key = api_box.value.strip()
            if not key:
                print("Paste your Gemini API key first.")
                return
            if STATE["scraped_df"] is None or not STATE["policy_text"]:
                print("Complete Steps 1–3 and Step 6 (Policy PDF) first.")
                return

            client = genai.Client(api_key=key)
            auditor_rules = auditor_editor.value.strip()
            policy_doc = STATE["policy_text"]
            audit_rows, raw_audit_json = [], []

            for idx, r in STATE["scraped_df"].iterrows():
                b_name = r["Borrower_Name"]
                if r["Access_Status"] != "ACCESSIBLE":
                    audit_obj = {"Audit_Status": "BLOCKED_SOURCE", "Policy_Clause_Cited": "Section 5", "Risk_Findings": "Unreachable source portal."}
                else:
                    print(f"[{idx+1}/{len(STATE['scraped_df'])}] Agent 2 Auditing {b_name} against Policy PDF...")
                    prompt = f"""{auditor_rules}

=== OFFICIAL NABFID CREDIT POLICY CIRCULAR ===
{policy_doc}

=== BORROWER DOSSIER: {b_name} ({r['Sector']}, {r['State']}) ===
{r['Scraped_Dossier']}
"""
                    try:
                        resp = client.models.generate_content(
                            model=model_dd.value,
                            contents=prompt,
                            config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0.1),
                        )
                        audit_obj = json.loads(resp.text)
                    except Exception as exc:
                        audit_obj = {"Audit_Status": "ERROR", "Policy_Clause_Cited": "N/A", "Risk_Findings": str(exc)}
                    time.sleep(2)

                raw_audit_json.append({"Borrower_Name": b_name, "Agent2_Auditor_JSON": audit_obj})
                audit_rows.append({
                    "Borrower_Name": b_name,
                    "Audit_Status": audit_obj.get("Audit_Status", "BREACH"),
                    "Policy_Clause_Cited": audit_obj.get("Policy_Clause_Cited", ""),
                    "Risk_Findings": audit_obj.get("Risk_Findings", ""),
                })

            STATE["auditor_df"] = pd.DataFrame(audit_rows)
            STATE["auditor_raw_json"] = raw_audit_json

            t_csv, t_json = widgets.Output(), widgets.Output()
            with t_csv:
                display(HTML("<h4>Agent 2 (<code>Auditor</code>) Independent Risk Findings</h4>"))
                display(STATE["auditor_df"])
            with t_json:
                display(HTML("<h4>Agent 2 Raw JSON Output</h4>"))
                print(json.dumps(raw_audit_json, indent=2))

            tabs = widgets.Tab(children=[t_csv, t_json])
            tabs.set_title(0, "Tab 1: Risk Audit Table")
            tabs.set_title(1, "Tab 2: Raw JSON Output")
            display(tabs)

    btn_run.on_click(on_run)
    display(widgets.VBox([
        widgets.HTML("<h3>Step 7A: Agent 2 (<code>Auditor</code>) — Adversarial Credit Policy Check</h3>"),
        widgets.HBox([api_box, model_dd, btn_run]),
        auditor_editor,
        out,
    ]))

# === END OF FILE ===
