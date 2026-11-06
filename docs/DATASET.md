# ScamLens: Dataset Documentation

This document records the provenance, schemas, class distributions, and known biases of all datasets used to train and evaluate ScamLens.

---

## 1. Raw Datasets

### 1.1 Public Benchmark: UCI SMS Spam Collection
- **Source:** [UCI Machine Learning Repository: SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)
- **File location:** `data/raw/uci_sms_spam.csv`
- **Total records:** 5,571
- **Columns:**
  - `text` (string): The verbatim SMS message content.
  - `label` (string): Target classification label (`safe` or `scam`).
  - `source` (string): Source identifier (`uci_sms_spam`).

#### Class Distribution:
| Label | Count | Percentage |
|-------|-------|------------|
| `safe` (formerly `ham`) | 4,824 | 86.59% |
| `scam` (formerly `spam`) | 747 | 13.41% |
| **Total** | **5,571** | **100.00%** |

#### Characteristics & Imbalance:
- Highly imbalanced (ratio ~6.5:1 safe to scam).
- Average safe message length: ~71 characters.
- Average scam message length: ~139 characters (scams frequently include call-to-action details, URLs, or prize claims).

#### Known Biases & Gaps of the UCI Dataset:
1. **Geographic & Cultural Bias:** Collected predominantly in the UK and Singapore between 2011–2012.
2. **Missing Indian Payment Systems:** Contains no mentions of Unified Payments Interface (UPI), Google Pay, PhonePe, Paytm, or BHIM.
3. **Missing Indian Threat Scenarios:** Does not contain PAN-Aadhaar linking threats, bank KYC suspension alerts, or state electricity disconnection scams.
4. **No Code-Mixed Text (Hinglish):** Entirely composed of English text, missing Romanized Hindi phrasing (e.g., *"Aapka electricity connection kat diya jayega"*).

---

## 2. Indian Scam & Genuine Messages (Planned for M1.2)
- **Target File:** `data/raw/indian_scam_messages.csv`
- **Target Size:** $\ge 200$ rows ($\ge 150$ Indian scams, $\ge 50$ genuine Indian transactional alerts/OTPs).
- **Target Languages:** English & Hinglish.
