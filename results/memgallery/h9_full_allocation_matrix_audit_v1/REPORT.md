# H9d.2 Full Allocation Matrix Audit

- Status: `audit_passed`
- Context certified: `false`
- Full grid: **153/153**
- Calibration: **39/39**
- New matrix: **114/114**
- Probes: **13**

## Reward intervals

- Combined mean lower: 0.486928
- Combined mean midpoint: 0.488562
- Combined mean upper: 0.490196
- Exact cells: 152; partial cells: 1

## Calibration paired contrasts

- L_minus_D: mean interval [0.692308, 0.730769], robust positive 10/13
- M_minus_L: mean interval [0.153846, 0.192308], robust positive 2/13
- M_minus_D: mean interval [0.884615, 0.884615], robust positive 12/13

## Cost

- Prompt tokens: 200222
- Generated tokens: 5770
- Inference seconds: 2819.225013

## Scope limits

- Offline analysis only; no model calls.
- No target QA or validation/test dialogue access.
- Single model-assisted semantic reviewer.
- `context_certified=false`; no target-transfer claim.
