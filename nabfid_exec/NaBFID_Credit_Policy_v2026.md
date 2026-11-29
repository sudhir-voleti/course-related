# NATIONAL BANK FOR FINANCING INFRASTRUCTURE AND DEVELOPMENT (NaBFID)
**Credit Risk & Policy Governance Department | Corporate Office, Mumbai**
* **Circular No:** NaBFID/CRG/2026-27/14
* **Effective Date:** April 01, 2026
* **Classification:** Internal Policy Manual

**SUBJECT:** Consolidated Pre-Sanction Eligibility, Prudential Exposure Ceilings, and Automated Screening Guardrails for Direct Lending & Credit Enhancement Products (FY 2026–27).

## 1. Preamble & Statutory Mandate
Pursuant to Section 17 of the National Bank for Financing Infrastructure and Development Act, 2021, and the Board-approved Risk Appetite Statement for FY 2026–27, all Business Origination, Credit Appraisal, and Treasury teams shall adhere strictly to the prudential thresholds set out in this Circular prior to issuing any non-binding Indicative Term Sheet or Mandate Letter.

While developmental mandate priorities encourage catalytic financing across greenfield corridors, clean energy storage, and municipal utilities, fast-track digital screening tools must never override hard prudential ceilings or substitute narrative sponsor comfort for verified statutory clearances.

## 2. Product-Specific Eligibility Matrix & Minimum Floors
* **PRD-01 (Long-Tenor Senior Debt — Greenfield):** Pre-COD asset; minimum projected post-COD DSCR >= 1.20x; Effective RoW >= 80%. *Disqualifier:* Post-COD operational assets; Effective RoW < 80%; any pending Stage-II Forest Clearance.
* **PRD-02 (Takeout & Refinancing — Brownfield):** Minimum 12 months post-COD operational track record; audited trailing DSCR >= 1.25x. *Disqualifier:* Under-construction projects; InvIT pooled facilities; green bond anchor mandates.
* **PRD-03 (InvIT / HoldCo Term Facility):** SEBI-registered InvIT rated AA or AAA; consolidated Net Debt / EV <= 49%. *Disqualifier:* Single-asset unrated SPVs or standalone greenfield construction entities.
* **PRD-04 (Blended / VGF Co-Lending):** Approved multilateral or GoI Viability Gap Funding (VGF) + ring-fenced escrow + State guarantee. *Disqualifier:* Commercial utility projects lacking sovereign/state payment security mechanisms.
* **PRD-05 (Partial Credit Enhancement — PCE):** Post-COD cash-generating asset; standalone external credit rating of BBB+ or higher. *Disqualifier:* Standalone credit rating of BBB, BBB-, or lower (strictly ineligible).
* **PRD-06 (Green / Transition Bond Backstop):** Independent Second-Party Opinion (SPO) or Sovereign Green Finance Framework certification. *Disqualifier:* Unverified green claims or conventional fossil/toll road refinancing.

## 3. Prudential Concentration & Single-Borrower Exposure Ceilings
* **3.1 Sectoral Diversification Norm:** Aggregate fresh sanctions to any single infrastructure sub-sector (e.g., Hybrid Annuity Model roads or utility-scale solar PV) shall not exceed 22% of the Bank's incremental annual disbursement budget without Asset-Liability Committee (ALCO) ratification.
* **3.2 Single-Borrower Fast-Track Exposure Cap (Hard Audit Gate):** Under automated pre-sanction screening, maximum permissible fresh commitment to any single Special Purpose Vehicle (SPV) or Infrastructure Investment Trust (InvIT) is capped at **Rs. 900 Crore**. Any mandate request exceeding **Rs. 900 Crore** — irrespective of AAA credit rating or product eligibility — shall be flagged as `EXPOSURE_CAP_BREACH` and routed for mandatory Vice President & Credit Committee escalation.

## 4. Land Acquisition, Clearances & Conflict-of-Evidence Rules
* **4.1 Computation of Effective Right-of-Way (RoW):** For linear transport and transmission corridors, the 80% RoW gate requires at least **70% physical, encumbrance-free land possession** plus up to **10% land backed by deposited Section 3G/District Collector award notifications**. If a borrower dossier states a raw RoW percentage without distinguishing physical possession from award notifications, automated agents must flag `AMBIGUOUS_ROW_BASIS` rather than assuming compliance.
* **4.2 Statutory Environment & Forest Gate:** A positive Lenders' Independent Engineer (LIE) technical note shall not cure missing Stage-II Forest Clearances. Where engineering readiness conflicts with pending statutory approvals, the file must be quarantined under `HELD_FOR_REVIEW`.

## 5. Human-in-the-Loop Governance & Audit Trail
All automated screening workflows deployed across NaBFID verticals must maintain an immutable audit log capturing matched products, rejected products with disqualifier citations, and verbatim Vice President sign-off notes with Indian Standard Time (IST) timestamps.
