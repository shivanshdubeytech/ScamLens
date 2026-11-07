"""Module to merge raw datasets, create holdout challenge set, and perform stratified train/test split."""

from pathlib import Path
from typing import Tuple
import pandas as pd
from sklearn.model_selection import train_test_split

PROCESSED_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "processed"
RAW_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "raw"

# 35 Challenge / Hold-Out messages kept strictly untouched during training and threshold tuning
CHALLENGE_HOLDOUT_MESSAGES = [
    # Tricky Indian Scams (English & Hinglish)
    ("Dear HDFC customer, your reward points of Rs 7,850 are expiring in 2 hours. Redeem cash into account immediately at http://hdfc-cashback-points.com", "scam", "challenge_scam"),
    ("Aapka Bijli bill pichle mahine ka update nahi hua hai. Aaj raat 9 baje power cut kar diya jayega. Officer Sharma se turant baat karein 9822001199.", "scam", "challenge_scam"),
    ("Urgent: SBI account 8921 blocked due to suspicious activity. Verify your identity now http://sbi-secure-portal.info or visit nearest branch.", "scam", "challenge_scam"),
    ("Congratulations! Selected for Telegram online job. Like 3 Instagram reels and get Rs 1,500 daily. WhatsApp HR Pooja: 9811227700.", "scam", "challenge_scam"),
    ("India Post: Consignment IND98234 held due to incorrect apartment number. Pay Rs 35 update charge to reschedule delivery http://indiapost-parcel.top", "scam", "challenge_scam"),
    ("PhonePe Reward: You won Rs 3,000 festive scratch card. Enter your secret UPI PIN to credit reward directly to your bank account.", "scam", "challenge_scam"),
    ("KBC Lucky Winner: Aapka WhatsApp number Rs 25 Lakh jeeta hai. Rana Pratap Singh se baat karke apna prize cheque claim karein 9876501122.", "scam", "challenge_scam"),
    ("Police Cyber Crime Branch: Summons issued for illegal online transaction under PMLA act. Contact Inspector Vijay on 9811004488 within 1 hour.", "scam", "challenge_scam"),
    ("Aapka YONO SBI netbanking freeze ho gaya hai. Dobara chalu karne ke liye Aadhaar PAN turant update karein http://sbi-yono-kyc.site", "scam", "challenge_scam"),
    ("Your electricity connection will be disconnected within 3 hours. Call electricity office assistant at 9711223388 immediately.", "scam", "challenge_scam"),
    ("Pre-approved instant personal loan of Rs 5,00,000 at 0% processing fee. Disburse now by sending PAN photo on WhatsApp 9988772211.", "scam", "challenge_scam"),
    ("Ghar baithe pen packing karke kamayein Rs 1,000 rozana. Free delivery ke liye apna pata WhatsApp karein 8899002233.", "scam", "challenge_scam"),
    ("Customs Alert: Your courier package containing gold and documents is seized at Mumbai airport. Call customs superintendent 9823450987.", "scam", "challenge_scam"),
    ("Google Pay cashback of Rs 1,999 is waiting for you. Scan QR code sent to your WhatsApp to claim instant refund.", "scam", "challenge_scam"),
    ("Airtel Alert: Your SIM card will be deactivated by tonight due to KYC non-compliance. Call verification desk 9123456789.", "scam", "challenge_scam"),
    ("Priye upbhokta, aapko mila hai Rs 4000 ka bijli rebate. Paane ke liye link kholein aur bank chunein http://bijli-rebate.fun", "scam", "challenge_scam"),
    ("Delhivery: Delivery failed for parcel 8910283. Update your delivery address with Rs 15 charge at http://delhivery-box.cc", "scam", "challenge_scam"),
    ("ICICI Bank: Unauthorized debit of Rs 49,000 reported from your account. To stop transaction immediately click http://icici-block-txn.org", "scam", "challenge_scam"),

    # Tricky Genuine Alerts (Hard Negatives - Bank OTPs, Debits, Delivery & Utilities)
    ("491028 is your secret OTP for transaction of Rs 2,450.00 at Flipkart using SBI Credit Card ending 9102. Valid for 5 mins. Do not share OTP with anyone.", "safe", "challenge_genuine"),
    ("Dear SBI Customer, your A/C 9012 has been debited with Rs 1,200.00 on 06-Nov-26 via UPI Ref 430192837192. Avail Bal: Rs 14,890.00.", "safe", "challenge_genuine"),
    ("HDFC Bank Alert: 829104 is your OTP for NetBanking login. Bank never calls to verify OTP or password. Do not disclose to anyone.", "safe", "challenge_genuine"),
    ("Your Axis Bank Credit Card ending 4019 was used for Rs 420.00 at Starbucks CP Delhi on 05-Nov-26. Call 18605005555 if not done by you.", "safe", "challenge_genuine"),
    ("Amazon: Your package with order 402-1928374 containing 'Wireless Mouse' is out for delivery with delivery associate Amit. OTP: 4910.", "safe", "challenge_genuine"),
    ("Zomato: Order confirmed! Pizza Hut is preparing your meal. Delivery partner Rahul will deliver within 25 mins. Live track in app.", "safe", "challenge_genuine"),
    ("Dear Consumer, payment of Rs 2,340 for CA 500192837 is successfully received on 05-Nov-2026. Thank you, Tata Power DDL.", "safe", "challenge_genuine"),
    ("ICICI Bank: Rs 55,000.00 credited to your account 1029 on 31-Oct-26 by NEFT from INFOSYS LIMITED. Avail Bal: Rs 68,900.00.", "safe", "challenge_genuine"),
    ("India Post: Speed Post article ED901283745IN was successfully delivered to Addressee at South Delhi HO on 05/11/2026.", "safe", "challenge_genuine"),
    ("Aadhaar OTP is 392018 for updating mobile number at UIDAI enrollment center. Valid for 10 minutes. Do not share.", "safe", "challenge_genuine"),
    ("Swiggy Instamart: Delivery partner is arriving in 4 minutes with your order. Please keep payment QR ready if paying cash.", "safe", "challenge_genuine"),
    ("Airtel Thanks: Thank you for payment of Rs 706.82 for broadband account 0114092837. Next bill generation date: 05-Dec-2026.", "safe", "challenge_genuine"),
    ("Kotak Bank: OTP for adding beneficiary Sharma R is 582910. Valid for 3 mins. Never share your OTP with anyone.", "safe", "challenge_genuine"),
    ("IRCTC: PNR 2819203847 Train 12004 Shatabdi Express. Coach C2, Seat 45 Confirmed. Chart Prepared. Happy Journey!", "safe", "challenge_genuine"),
    ("EPFO: Monthly PF contribution of Rs 3,250 has been credited for member ID DLCPM1029384 for month of Sep 2026.", "safe", "challenge_genuine"),
    ("Blinkit: Order delivered in 11 minutes! Thank you for ordering with Blinkit. Rate delivery partner Suresh on app.", "safe", "challenge_genuine"),
    ("Delhi Traffic Police: E-Challan DL91028374 has been closed after successful payment of Rs 1,000 on 04-Nov-2026.", "safe", "challenge_genuine"),
]


def prepare_and_export_splits(
    raw_dir: Path = RAW_DIR,
    processed_dir: Path = PROCESSED_DIR,
    test_size: float = 0.20,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Merge raw datasets, extract holdout challenge set, and perform stratified train/test split.

    Returns:
        Tuple of (train_df, test_df, challenge_df).
    """
    processed_dir.mkdir(parents=True, exist_ok=True)

    # 1. Create and save Holdout Challenge Set
    challenge_records = [
        {"text": text.strip(), "label": label, "source": source}
        for text, label, source in CHALLENGE_HOLDOUT_MESSAGES
    ]
    df_challenge = pd.DataFrame(challenge_records).drop_duplicates(subset=["text"]).reset_index(drop=True)
    df_challenge.to_csv(processed_dir / "holdout_challenge.csv", index=False, encoding="utf-8")

    challenge_texts = set(df_challenge["text"])

    # 2. Load raw datasets
    df_uci = pd.read_csv(raw_dir / "uci_sms_spam.csv", dtype=str, keep_default_na=False)
    df_indian = pd.read_csv(raw_dir / "indian_scam_messages.csv", dtype=str, keep_default_na=False)

    # Standardize columns
    uci_subset = df_uci[["text", "label", "source"]].copy()
    indian_subset = df_indian[["text", "label", "source"]].copy()

    df_combined = pd.concat([uci_subset, indian_subset], ignore_index=True)
    df_combined["text"] = df_combined["text"].str.strip()

    # Deduplicate within combined data
    df_combined = df_combined.drop_duplicates(subset=["text"]).reset_index(drop=True)

    # Ensure strictly zero overlap with challenge set
    df_train_test_pool = df_combined[~df_combined["text"].isin(challenge_texts)].reset_index(drop=True)

    # 3. Stratified 80/20 Train/Test split
    train_df, test_df = train_test_split(
        df_train_test_pool,
        test_size=test_size,
        random_state=random_state,
        stratify=df_train_test_pool["label"],
    )

    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    # 4. Save splits to disk
    train_df.to_csv(processed_dir / "train.csv", index=False, encoding="utf-8")
    test_df.to_csv(processed_dir / "test.csv", index=False, encoding="utf-8")

    return train_df, test_df, df_challenge


if __name__ == "__main__":
    train_df, test_df, challenge_df = prepare_and_export_splits()
    print(f"Splits exported successfully to {PROCESSED_DIR}:")
    print(f"- Train set:     {len(train_df)} rows ({len(train_df)/(len(train_df)+len(test_df)):.1%})")
    print(f"  Distribution:  {dict(train_df['label'].value_counts())}")
    print(f"- Test set:      {len(test_df)} rows ({len(test_df)/(len(train_df)+len(test_df)):.1%})")
    print(f"  Distribution:  {dict(test_df['label'].value_counts())}")
    print(f"- Challenge set: {len(challenge_df)} rows")
    print(f"  Distribution:  {dict(challenge_df['label'].value_counts())}")

