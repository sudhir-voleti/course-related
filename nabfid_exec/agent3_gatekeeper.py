import json
from datetime import datetime
import pandas as pd
import ipywidgets as widgets
from IPython.display import display, HTML, clear_output


def step7b_run_gatekeeper():
    out = widgets.Output()
    btn_recon = widgets.Button(description="Run Agent 3: Gatekeeper Reconciliation", button_style="danger", layout=widgets.Layout(width="320px"))

    def on_recon(_):
        with out:
            clear_output()
            if STATE.get("agentic_df") is None or STATE.get("auditor_df") is None:
                print("Run both Agent 1 (Step 4) and Agent 2 (Step 7A) first.")
                return

            merged = pd.merge(
                STATE["agentic_df"][["Borrower_Name", "Decision_Status", "Matched_Products"]],
                STATE["auditor_df"][["Borrower_Name", "Audit_Status", "Policy_Clause_Cited", "Risk_Findings"]],
                on="Borrower_Name",
            )

            recon_rows, trace_json = [], []
            for _, r in merged.iterrows():
                b_name = r["Borrower_Name"]
                m_stat = r["Decision_Status"]
                m_prod = r["Matched_Products"]
                a_stat = str(r["Audit_Status"]).upper()

                if m_stat == "APPROVED" and a_stat == "PASS":
                    verdict = "CONSENSUS_APPROVE"
                    note = "Both Matcher (Originator) and Auditor (Risk) cleared file."
                elif m_stat == "APPROVED" and a_stat != "PASS":
                    verdict = "CONFLICT_HOLD_FOR_VP"
                    note = f"Maker–Checker Clash: Matcher proposed {m_prod}, but Auditor flagged {a_stat} ({r['Policy_Clause_Cited']})."
                else:
                    verdict = "CONFIRMED_HOLD_FOR_VP"
                    note = f"Both agents flagged holds ({r['Risk_Findings']})."

                trace_json.append({
                    "Borrower_Name": b_name,
                    "Agent1_Matcher": {"Status": m_stat, "Products": m_prod},
                    "Agent2_Auditor": {"Status": a_stat, "Clause": r["Policy_Clause_Cited"], "Finding": r["Risk_Findings"]},
                    "Agent3_Gatekeeper": {"Final_Verdict": verdict, "Reconciliation_Note": note},
                })
                recon_rows.append({
                    "Borrower_Name": b_name,
                    "Agent1_Matcher_Call": f"{m_stat} ({m_prod})",
                    "Agent2_Auditor_Call": a_stat,
                    "Policy_Clause": r["Policy_Clause_Cited"],
                    "Agent3_Gatekeeper_Verdict": verdict,
                    "Reconciliation_Note": note,
                    "VP_Final_SignOff": "",
                    "VP_Timestamp_IST": "",
                })

            multi_df = pd.DataFrame(recon_rows)
            STATE["multi_agent_df"] = multi_df
            STATE["multi_agent_raw_json"] = trace_json

            t_csv, t_json = widgets.Output(), widgets.Output()
            with t_csv:
                display(HTML("<h4>Agent 3 (<code>Gatekeeper</code>) Maker–Checker Reconciliation Table</h4>"))
                display(multi_df[["Borrower_Name", "Agent1_Matcher_Call", "Agent2_Auditor_Call", "Policy_Clause", "Agent3_Gatekeeper_Verdict", "Reconciliation_Note"]])
            with t_json:
                display(HTML("<h4>Inter-Agent Reconciliation JSON Trace</h4>"))
                print(json.dumps(trace_json, indent=2))

            tabs = widgets.Tab(children=[t_csv, t_json])
            tabs.set_title(0, "Tab 1: Reconciliation Table")
            tabs.set_title(1, "Tab 2: Inter-Agent JSON Trace")
            display(tabs)

    btn_recon.on_click(on_recon)
    display(widgets.VBox([
        widgets.HTML("<h3>Step 7B: Agent 3 (<code>Gatekeeper</code>) — Reconciling <code>Matcher</code> vs. <code>Auditor</code></h3>"),
        btn_recon,
        out,
    ]))


def step8_vp_multi_agent_gate():
    out = widgets.Output()
    btn_load = widgets.Button(description="1. Load Multi-Agent Holds", button_style="warning")
    b_dd = widgets.Dropdown(options=["(Click Load Holds first)"], description="Held File:", layout=widgets.Layout(width="360px"))
    vp_txt = widgets.Textarea(placeholder="Enter VP resolution for Maker–Checker conflict...", description="VP Ruling:", layout=widgets.Layout(width="98%", height="80px"))
    btn_stamp = widgets.Button(description="2. Stamp VP Ruling into Record", button_style="primary")
    btn_dl = widgets.Button(description="3. Download Multi-Agent Audit CSV", button_style="success")

    def on_load(_):
        with out:
            clear_output()
            if STATE["multi_agent_df"] is None:
                print("Run Step 7B first.")
                return
            holds = STATE["multi_agent_df"][STATE["multi_agent_df"]["Agent3_Gatekeeper_Verdict"] != "CONSENSUS_APPROVE"]
            b_dd.options = list(holds["Borrower_Name"])
            display(holds[["Borrower_Name", "Agent1_Matcher_Call", "Agent2_Auditor_Call", "Agent3_Gatekeeper_Verdict", "Reconciliation_Note"]])

    def on_stamp(_):
        with out:
            clear_output()
            if STATE["multi_agent_df"] is None or b_dd.value == "(Click Load Holds first)":
                print("Load holds and select a borrower first.")
                return
            ts = datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST")
            df = STATE["multi_agent_df"]
            mask = df["Borrower_Name"] == b_dd.value
            df.loc[mask, "VP_Final_SignOff"] = vp_txt.value.strip() or "Upheld Auditor Hold"
            df.loc[mask, "VP_Timestamp_IST"] = ts
            STATE["multi_agent_df"] = df
            print(f"VP Ruling stamped for '{b_dd.value}' at {ts}:")
            display(df[["Borrower_Name", "Agent3_Gatekeeper_Verdict", "VP_Final_SignOff", "VP_Timestamp_IST"]])

    def on_dl(_):
        if STATE["multi_agent_df"] is not None:
            download_csv_to_pc(STATE["multi_agent_df"], "nabfid_multi_agent_audit_log.csv", out)

    btn_load.on_click(on_load)
    btn_stamp.on_click(on_stamp)
    btn_dl.on_click(on_dl)

    display(widgets.VBox([
        widgets.HTML("<h3>Step 8: VP Conflict Resolution Gate &amp; Multi-Agent Audit Export</h3>"),
        widgets.HBox([btn_load, b_dd]),
        vp_txt,
        widgets.HBox([btn_stamp, btn_dl]),
        out,
    ]))

# === END OF FILE ===
