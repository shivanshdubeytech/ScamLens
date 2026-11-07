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

## 2. Indian Scam & Genuine Messages (Curated)
- **File location:** `data/raw/indian_scam_messages.csv`
- **Total records:** 215
- **Columns:**
  - `text` (string): Verbatim message text.
  - `label` (string): `scam` or `safe`.
  - `category` (string): Fraud or transactional theme.
  - `language` (string): `en` (English) or `hinglish` (Romanized Hindi).
  - `source` (string): `curated_indian`.

### 2.1 Category Breakdown:
| Label | Category | Count | Primary Themes / Patterns |
|-------|----------|-------|---------------------------|
| `scam` | `kyc_bank` | 41 | Fake SBI YONO, HDFC, ICICI PAN/Aadhaar freeze threats, reward point expiry |
| `scam` | `electricity` | 26 | Tonight 9:30 PM power cutoff threats, fake junior engineer phone numbers |
| `scam` | `job_offer` | 24 | Part-time YouTube video liking, daily Rs 3000-5000, Telegram task fraud |
| `scam` | `parcel_customs` | 22 | India Post/FedEx fake detention fees, customs drug seizure coercion |
| `scam` | `lottery_kbc` | 21 | KBC WhatsApp lucky draw, Jio car prize, Rs 25 Lakh fake claims |
| `scam` | `upi_cashback` | 21 | PhonePe/GPay scratch card scams, fake QR collect requests |
| **Total Scam** | | **155** | |
| `safe` | `bank_otp` | 15 | Real HDFC, SBI, ICICI transaction OTPs with "Do not share" warnings |
| `safe` | `bank_alert` | 15 | Real Swiggy/Zomato debit alerts, salary credits, ATM withdrawals |
| `safe` | `delivery_tracking` | 15 | Real Amazon, Flipkart, Blinkit, Delhivery out-for-delivery notifications |
| `safe` | `utility_receipt` | 8 | Genuine BSES, Tata Power, Airtel postpaid bill payment receipts |
| `safe` | `gov_service` | 7 | Real CoWIN certificates, EPFO deposits, official Parivahan challans |
| **Total Safe** | | **60** | |
| **Total Dataset** | | **215** | |

### 2.2 Language Distribution:
| Language | Scam | Safe | Total |
|----------|------|------|-------|
| English (`en`) | 83 | 40 | 123 |
| Hinglish (`hinglish`) | 72 | 20 | 92 |
| **Total** | **155** | **60** | **215** |

### 2.3 Annotation & Quality Guidelines:
1. **Verbatim Authenticity:** Messages mirror real fraudulent SMS and WhatsApp campaigns documented by RBI, CERT-In, and state police cyber cells.
2. **Hard Negatives:** Every high-risk scam category is counterbalanced with genuine institutional alerts to prevent keyword-overfitting (e.g. real OTPs alongside fake OTP traps).
3. **Deduplication:** Text strings are strictly unique, stripped of trailing whitespaces.

---

## 3. Processed Splits (M1.3)

All raw data from UCI and the curated Indian corpus are merged, deduplicated, and partitioned into three clean CSV files in `data/processed/`:

### 3.1 Split Overview:
| Split File | Records | Role | Safe Count (%) | Scam Count (%) |
|------------|---------|------|----------------|----------------|
| `data/processed/train.csv` | 4,297 | Model training & cross-validation | 3,659 (85.15%) | 638 (14.85%) |
| `data/processed/test.csv` | 1,075 | Benchmark evaluation & threshold tuning | 916 (85.21%) | 159 (14.79%) |
| `data/processed/holdout_challenge.csv` | 35 | Locked final evaluation (untouched during training) | 17 (48.57%) | 18 (51.43%) |

### 3.2 Splitting Methodology:
- **Challenge Set Extraction:** 35 representative high-difficulty messages (tricky Hinglish threats, realistic bank debit OTPs, out-for-delivery codes) were carved out first to eliminate any possibility of training exposure.
- **Deduplication:** Merged corpus was deduplicated on exact text matches, reducing 5,786 combined rows down to 5,372 unique texts.
- **Stratified Partition:** An 80/20 train/test split was executed using `sklearn.model_selection.train_test_split` with `stratify=label` and `random_state=42`.
- **Stratification Consistency:** Train scam proportion (14.85%) and test scam proportion (14.79%) differ by less than 0.06%, preserving identical class dynamics.
- **Zero Data Leakage:** Formally verified via automated test `tests/test_data_split.py::test_zero_data_leakage` — intersection of text sets across `train`, `test`, and `holdout_challenge` is strictly empty ($\emptyset$).

