# Quantiva RAG Evaluation Report v2 (RAGAS Framework)

**Generated:** `2026-12-08T08:31:50.681305+00:00`  
**Evaluation Framework:** `RAGAS v0.4.4`  
**Dataset:** `Quantiva Multi-Format Enterprise Benchmark v2` (`6` samples)  
**Judge LLM:** `gemini / gemini-3.5-flash-lite`  
**Embedding Model:** `sentence_transformers / intfloat/multilingual-e5-small`  
**Runner:** `scripts/run_ragas_evaluation.py`  

---

## 1. Executive Scorecard

| RAGAS Metric | Mean Score | Std Dev | Target | Gate |
|---|---|---|---|---|
| **Faithfulness** (LLM NLI claim grounding) | `1.0000` (`100.0%`) | `0.0000` | `>= 0.85` | PASS |
| **Answer Relevancy** (reverse-question semantic match) | `0.8850` (`88.5%`) | `0.0742` | `>= 0.70` | PASS |
| **Context Precision** (ground-truth rank precision) | `0.9167` (`91.7%`) | `0.1863` | `>= 0.80` | PASS |
| **Composite RAGAS Score** (equal-weighted mean) | `0.9339` (`93.4%`) | — | `>= 0.75` | **PASS** |

- **Sample Pass Rate (`composite >= 0.75`):** `100.0%` (`6/6`)
- **Mean Retrieval Latency:** `469.92 ms`
- **Mean Generation Latency:** `909.71 ms`
- **Mean Judge Evaluation Latency:** `22824.53 ms`

---

## 2. Migration from Legacy v1 Groundedness Heuristic

| Dimension | Legacy v1 (`QUANTIVA_EVALUATION_REPORT.md`) | Standardized v2 (`RAGAS`) |
|---|---|---|
| **Metric Methodology** | Regex word-overlap threshold (`>= 0.2`) on `[n]` citation markers | Standardized LLM-as-a-judge decomposition (`Faithfulness`, `AnswerRelevancy`, `ContextPrecision`) |
| **Chunking Pipeline** | Fixed character splitter (split markdown tables mid-row) | Structure-preserving header/table-aware chunker (`backend/app/ingestion/chunker.py`) |
| **Measured Grounding Score** | `50.00%` (Citation Groundedness bug) | `100.00%` RAGAS Faithfulness (`+50.0 pp`) |

---

## 3. Per-Sample RAGAS Breakdown

| ID | Question | Source Document(s) | Faithfulness | Answer Relevancy | Context Precision | Composite |
|---|---|---|---|---|---|---|
| `Q1-PDF-Table` | What were ACME Corp revenue, gross profit, and operating margin i... | `acme_q3_report.pdf` | `1.0000` | `0.9046` | `0.5000` | `0.8015` |
| `Q2-PDF-Note` | What foreign currency impact affected EMEA in the ACME Corp report? | `acme_q3_report.pdf` | `1.0000` | `0.8825` | `1.0000` | `0.9608` |
| `Q3-DOCX-Table` | Who serves as Chairperson and Independent Auditor on the Audit Co... | `corporate_charter.docx` | `1.0000` | `0.7265` | `1.0000` | `0.9088` |
| `Q4-XLSX-Income` | What is the 2023 Actual and 2024 Budget for Subscription Revenue ... | `financial_workbook.xlsx` | `1.0000` | `0.9437` | `1.0000` | `0.9812` |
| `Q5-XLSX-Balance` | What were the Q1 and Q2 figures for Cash & Equivalents on the Bal... | `financial_workbook.xlsx` | `1.0000` | `0.9452` | `1.0000` | `0.9817` |
| `Q6-CSV-Ledger` | What were the date, department, and AmountUSD for transaction TX-... | `transactions.csv` | `1.0000` | `0.9074` | `1.0000` | `0.9691` |

---

## 4. Detailed Sample Audit

### `Q1-PDF-Table` — What were ACME Corp revenue, gross profit, and operating margin in Q3 2024?
- **Source Document(s):** acme_q3_report.pdf
- **Retrieved Contexts:** `3` chunks (`2392.17 ms` retrieval)
- **Scores:** Faithfulness=`1.0000`, Answer Relevancy=`0.9046`, Context Precision=`0.5000`
- **Generated Answer:** In Q3 2024, ACME Corp's revenue was 54.2M, gross profit was 33.6M, and operating margin was 62.0% [2].
- **Ground-Truth Reference:** In Q3 2024, ACME Corp recorded $54.2M in revenue, $33.6M in gross profit, and a 62.0% operating margin.

### `Q2-PDF-Note` — What foreign currency impact affected EMEA in the ACME Corp report?
- **Source Document(s):** acme_q3_report.pdf
- **Retrieved Contexts:** `3` chunks (`87.00 ms` retrieval)
- **Scores:** Faithfulness=`1.0000`, Answer Relevancy=`0.8825`, Context Precision=`1.0000`
- **Generated Answer:** Foreign currency fluctuations created a $2.1M headwind in EMEA [1].
- **Ground-Truth Reference:** Note 7 states that foreign currency fluctuations created a $2.1M headwind in EMEA.

### `Q3-DOCX-Table` — Who serves as Chairperson and Independent Auditor on the Audit Committee?
- **Source Document(s):** corporate_charter.docx
- **Retrieved Contexts:** `3` chunks (`86.02 ms` retrieval)
- **Scores:** Faithfulness=`1.0000`, Answer Relevancy=`0.7265`, Context Precision=`1.0000`
- **Generated Answer:** Based on the provided context, Jane Doe serves as Chairperson and John Smith serves as Independent Auditor [1].
- **Ground-Truth Reference:** Jane Doe serves as Chairperson and John Smith serves as Independent Auditor on the Audit Committee.

### `Q4-XLSX-Income` — What is the 2023 Actual and 2024 Budget for Subscription Revenue in the Income Statement?
- **Source Document(s):** financial_workbook.xlsx
- **Retrieved Contexts:** `3` chunks (`79.85 ms` retrieval)
- **Scores:** Faithfulness=`1.0000`, Answer Relevancy=`0.9437`, Context Precision=`1.0000`
- **Generated Answer:** The 2023 Actual for Subscription Revenue is 1,200,000 and the 2024 Budget is 1,500,000 [1].
- **Ground-Truth Reference:** Subscription Revenue increased from 1200000 (2023 Actual) to 1500000 (2024 Budget) on the Income Statement.

### `Q5-XLSX-Balance` — What were the Q1 and Q2 figures for Cash & Equivalents on the Balance Sheet?
- **Source Document(s):** financial_workbook.xlsx
- **Retrieved Contexts:** `3` chunks (`87.60 ms` retrieval)
- **Scores:** Faithfulness=`1.0000`, Answer Relevancy=`0.9452`, Context Precision=`1.0000`
- **Generated Answer:** The Q1 and Q2 figures for Cash & Equivalents were 450,000 and 620,000, respectively [1].
- **Ground-Truth Reference:** Cash & Equivalents grew from 450000 in Q1 to 620000 in Q2 on the Balance Sheet.

### `Q6-CSV-Ledger` — What were the date, department, and AmountUSD for transaction TX-901?
- **Source Document(s):** transactions.csv
- **Retrieved Contexts:** `3` chunks (`86.86 ms` retrieval)
- **Scores:** Faithfulness=`1.0000`, Answer Relevancy=`0.9074`, Context Precision=`1.0000`
- **Generated Answer:** For transaction TX-901, the date was 2024-09-01, the department was Engineering, and the AmountUSD was 12500 [1].
- **Ground-Truth Reference:** Transaction TX-901 occurred on 2024-09-01 in Engineering for 12500.00 USD.
