# ScamLens Data Sources & Licences

| Source | Rows in Master CSV | Source Tag | Licence / Origin | Notes |
| --- | --- | --- | --- | --- |
| UCI SMS Spam Collection (`data/raw/uci_sms_spam.csv`) | Real English SMS corpus | `real` | CC BY 4.0 / Public UCI ML Repository | Phone numbers sanitized to placeholders; duplicates removed |
| Curated Indian Scam & Genuine Alerts (`data/raw/indian_scam_messages.csv`) | Indian English & Hinglish SMS/WhatsApp | `real` | Original project dataset (MIT) | Deduplicated and assigned category/language metadata |
| Synthetic Indian Scam & Hard-Negative Templates (`src/data/build_v2_dataset.py`) | Slotted EN / Hinglish / Devanagari Hindi templates | `synthetic` | Original project generator (MIT) | Covers 15 Indian scam categories and 9 safe hard-negative categories with spelling, leetspeak, emoji, casing, and typo variations |
| Golden Evaluation Set (`data/frozen/golden.csv`) | 150 handwritten messages (75 scam, 75 safe) | `handwritten` | Original project benchmark (MIT) | Frozen mixed-language benchmark across EN, Hinglish, and Hindi |

All data is strictly public or synthetic/handwritten; zero private chats were scraped or included.
