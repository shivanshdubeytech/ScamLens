"""Curation and export of Indian scam and genuine transactional messages."""

from pathlib import Path
import pandas as pd

INDIAN_DATASET_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "raw" / "indian_scam_messages.csv"

# 155 Indian Scam Messages across 6 high-prevalence categories
SCAM_MESSAGES = [
    # 1. Bank KYC & Account Suspension Scams (English & Hinglish)
    ("Dear customer your SBI YONO account will be blocked today. Please update your PAN card immediately at http://bit.ly/sbi-pan-update", "kyc_bank", "en"),
    ("HDFC Bank Alert: Your netbanking has been suspended due to unverified KYC. Click http://hdfc-verify-kyc.com to avoid account termination.", "kyc_bank", "en"),
    ("ICICI ALERT: Dear customer your debit card is blocked. Click here to reactivate your card within 24 hours http://icici-card-update.in", "kyc_bank", "en"),
    ("PNB Alert: Your bank account will be closed today. Update your Aadhaar card immediately http://pnb-aadhaar-kyc.online", "kyc_bank", "en"),
    ("Dear SBI user, your reward points worth Rs 9850 are expiring today. Redeem to your bank account immediately http://sbi-rewards-cash.com", "kyc_bank", "en"),
    ("Kotak Alert: Unusual login detected from unknown device. If this was not you verify your credentials immediately http://kotak-security-verify.com", "kyc_bank", "en"),
    ("Dear customer your Axis bank KYC is pending. Submit PAN details to officer 9811223344 or your account will be suspended.", "kyc_bank", "en"),
    ("Bank of Baroda Notice: Your account has been temporarily disabled. Download the update APK here to restore access http://bob-update-app.cc", "kyc_bank", "en"),
    ("Dear User, your Bank account has been credited with Rs 45,000 erroneously. Contact recovery officer at 9876501234 to return immediately.", "kyc_bank", "en"),
    ("Canara Bank: Dear customer your internet banking service will be blocked. Update your mobile number at http://canara-kyc-desk.info", "kyc_bank", "en"),
    ("Union Bank Alert: Your KYC documents have expired. Click http://union-kyc-verify.net or visit nearest kiosk to avoid Rs 500 penalty.", "kyc_bank", "en"),
    ("Dear customer, your credit card limit has been increased to Rs 5,00,000. Claim your upgraded card by submitting OTP at http://card-upgrade.link", "kyc_bank", "en"),
    ("ALERT: SBI customer your YONO account is locked. Please click http://sbi-unblock.xyz and submit OTP to resume services.", "kyc_bank", "en"),
    ("Dear customer, your Bank account KYC is incomplete. Click link to update Aadhaar or your balance will be frozen http://bank-freeze-kyc.in", "kyc_bank", "en"),
    ("HDFC Bank: Rs 25,000 loan approved at 1% interest. Click http://hdfc-instant-loan.net to disburse immediately to account.", "kyc_bank", "en"),
    ("Dear SBI user, update your mobile number immediately to prevent unauthorized fund transfers http://sbi-otp-portal.net", "kyc_bank", "en"),
    ("Axis Alert: Your credit card payment of Rs 12,450 is overdue. Pay immediately via http://axis-bill-pay.pw to avoid legal summons.", "kyc_bank", "en"),
    ("Dear customer, your Paytm Payments Bank wallet will be blocked due to minimum KYC expiry. Update here http://paytm-kyc-desk.me", "kyc_bank", "en"),
    ("IndusInd Bank Notice: Suspicious transaction of Rs 89,000 initiated. Cancel now at http://indusind-fraud-desk.co", "kyc_bank", "en"),
    ("Dear customer your RBL card is suspended due to non-KYC. Call customer care manager at 8765432109.", "kyc_bank", "en"),
    # Hinglish Bank Scams
    ("Priye grahak, aapka SBI khata aaj raat 8 baje band ho jayega. Turant apna PAN card link karein http://sbi-pan-link.info", "kyc_bank", "hinglish"),
    ("Aapka bank account freeze kar diya gaya hai. KYC complete karne ke liye is link par click karein http://pnb-kyc-hindi.cc", "kyc_bank", "hinglish"),
    ("Dear customer, aapka YONO account block hone wala hai. Turant diye gaye number par sampark karein 9823456781.", "kyc_bank", "hinglish"),
    ("Aapke bank khate me Rs 55000 credit hone the jo KYC na hone ke karan ruk gaye hain. Turant update karein http://bank-credit-kyc.org", "kyc_bank", "hinglish"),
    ("Bank alert: Aapka ATM card block ho gaya hai. Dobara chalu karne ke liye customer care officer ko call karein 9988776655.", "kyc_bank", "hinglish"),
    ("Priye upbhokta, aapka HDFC netbanking password expire ho gaya hai. Yahan click karke turant naya banayein http://hdfc-password.xyz", "kyc_bank", "hinglish"),
    ("Aapke bank se Rs 34,000 debit ho gaya hai. Agar aapne nahi kiya to turant is number par call karein 8877665544.", "kyc_bank", "hinglish"),
    ("SBI Alert: Aapka account KYC expire ho gaya hai. Turant apna Aadhaar verify karein warna account band ho jayega http://sbi-aadhaar.top", "kyc_bank", "hinglish"),
    ("Bank notice: Aapka khata aavashyak dastavez na hone ke karan band kiya ja raha hai. Call karein manager 9123456780.", "kyc_bank", "hinglish"),
    ("Dear customer, aapko Axis bank ki taraf se Rs 5000 cashback mila hai. Claim karne ke liye link kholein http://axis-claim-cb.in", "kyc_bank", "hinglish"),

    # 2. Electricity & Utility Disconnection Scams
    ("Dear customer, your electricity power will be disconnected tonight at 9:30 PM from electricity office because your previous month bill was not updated. Please immediately contact electricity officer 9876543210.", "electricity", "en"),
    ("Electricity Bill Notice: Your home power supply is disconnected due to unpaid bill of Rs 3,420. Call officer Sharma at 9812345678 immediately.", "electricity", "en"),
    ("Dear Consumer, your electricity connection will be cut off by 10 PM. Pay your pending bill immediately at http://bijli-bill-pay.info to avoid disconnection.", "electricity", "en"),
    ("Tata Power Alert: Bill update pending for CA 400192837. Contact sub-division officer on 8765412309 to prevent meter removal.", "electricity", "en"),
    ("BSES Notice: Power disconnection order issued for consumer no 10029384. Pay fine of Rs 1500 immediately at http://bses-bill-clear.org", "electricity", "en"),
    ("MSEDCL Alert: Light bill unpaid. Officer will disconnect line today at 8 PM. Call junior engineer at 9922334455.", "electricity", "en"),
    ("DHBVN Electricity: Your meter connection is marked for disconnection tonight. Call 9711223344 to verify receipt.", "electricity", "en"),
    ("UPPCL Urgent: Bijli bill not updated in server. Disconnection team arriving at 9 PM. Call desk officer 9811002233.", "electricity", "en"),
    ("Dear customer your water supply connection will be disconnected tomorrow morning. Clear dues at http://jal-board-bill.top", "electricity", "en"),
    ("Gas connection alert: Your IGL PNG gas pipeline will be disconnected within 2 hours. Call technician 9877665511.", "electricity", "en"),
    # Hinglish Electricity Scams
    ("Priye grahak aapka bijli connection aaj raat 9:30 baje cut kar diya jayega kyonki aapka pichla bill update nahi hua hai. Turant call karein 9876541234.", "electricity", "hinglish"),
    ("Electricity notice: Aaj raat 10 baje aapki bijli kaat di jayegi. Meter disconnect hone se bachane ke liye officer Verma ko call karein 9988112233.", "electricity", "hinglish"),
    ("Dear consumer, aapka light bill pay nahi hua hai. Bijli office se line cut karne ka order hai. Turant call karein 9712345670.", "electricity", "hinglish"),
    ("Bijli Vibhag Alert: Aapka pichla mahine ka bill update nahi dikh raha hai. Meter cut hone se pehle is number par phone karein 8899001122.", "electricity", "hinglish"),
    ("Aapki bijli ka connection aaj 8:30 baje disconnect ho jayega. Turant is link par bill update karein http://bijli-seva.org", "electricity", "hinglish"),
    ("UP Bijli Board: Aapka bill jama nahi hua hai. Helpline officer se turant baat karein 9822113344 warna line kaat di jayegi.", "electricity", "hinglish"),
    ("Bijli alert: Aapka connection temporarily hold par hai. Restore karne ke liye diye gaye number par sampark karein 9123987654.", "electricity", "hinglish"),
    ("Tata power notice: Aapka bill bounce ho gaya hai. Raat 9 baje line cut jayegi, turant phone lagayein 9654321098.", "electricity", "hinglish"),
    ("Aapke meter ki light aaj sham 7 baje band kar di jayegi kyonki verification pending hai. Sampark karein 8800112233.", "electricity", "hinglish"),
    ("BSES Alert: Meter seal todne ka fine lagaya gaya hai. FIR se bachne ke liye inspector ko call karein 9711002288.", "electricity", "hinglish"),

    # 3. UPI, Paytm, PhonePe, Google Pay Cashback Scams
    ("Congratulations! You have won Rs 4,999 cashback in PhonePe Scratch Card. Click http://phonepe-cashback-reward.in to transfer to your bank.", "upi_cashback", "en"),
    ("Google Pay Reward: You received Rs 2,500 UPI cashback. Scan the QR code to receive the payment directly into your account.", "upi_cashback", "en"),
    ("Dear customer, your Paytm wallet cashback of Rs 3,850 is ready. Enter your UPI PIN at http://paytm-reward-claim.online to receive money.", "upi_cashback", "en"),
    ("BHIM UPI Notice: Rs 10,000 has been sent to your mobile number. Accept payment by approving request in your UPI app immediately.", "upi_cashback", "en"),
    ("Cred Reward: Your credit score bonus of Rs 1,999 is unlocked. Click http://cred-reward-redeem.site to deposit into your bank account.", "upi_cashback", "en"),
    ("Amazon Pay: Rs 5,000 festival gift voucher received! Claim your cash refund by tapping http://amazon-pay-cash.top", "upi_cashback", "en"),
    ("PhonePe Alert: Refund of Rs 1,499 for failed transaction is ready. Click to receive refund http://phonepe-refund-desk.me", "upi_cashback", "en"),
    ("Google Pay: You have 1 unread reward of Rs 7,200. Claim before it expires at 12 midnight http://gpay-win-cash.cc", "upi_cashback", "en"),
    ("Dear user, receive Rs 3,500 Diwali gift directly into your bank. Accept the UPI collect request received on your mobile.", "upi_cashback", "en"),
    ("Paytm Cashback: You have won gold coupon worth Rs 8,888. Enter UPI PIN to claim reward money in account.", "upi_cashback", "en"),
    # Hinglish UPI Scams
    ("Badhai ho! Aapko mila hai PhonePe ki taraf se Rs 3999 ka scratch card. Turant apne bank khate me lene ke liye click karein http://phonepe-inam.link", "upi_cashback", "hinglish"),
    ("Google Pay cashback: Aapke number par Rs 2400 ka reward nikla hai. Paane ke liye apna UPI PIN enter karein aur paise payein.", "upi_cashback", "hinglish"),
    ("Paytm reward: Aapko Rs 4500 ka cash prize mila hai. Paise lene ke liye is QR code ko scan karein.", "upi_cashback", "hinglish"),
    ("Aapke account me Rs 1800 refund aane wala hai. Turant collect request accept karein aur apna PIN dalein.", "upi_cashback", "hinglish"),
    ("PhonePe alert: Aapka pichla payment fail ho gaya tha. Rs 2150 refund lene ke liye diye gaye link ko kholein http://phonepe-wapas.in", "upi_cashback", "hinglish"),
    ("Aapko Google Pay se Rs 5000 ka cashback mila hai. 10 minute me claim karein warna expire ho jayega http://gpay-reward-hindi.xyz", "upi_cashback", "hinglish"),
    ("BHIM UPI: Aapke account me Rs 9999 bhej diye gaye hain. Prapt karne ke liye request approve karein.", "upi_cashback", "hinglish"),
    ("Badhai! Aapka number lucky draw me chuna gaya hai. Rs 3000 ka UPI cashback lene ke liye QR scan karein.", "upi_cashback", "hinglish"),
    ("Paytm cash: Rs 1500 turant apne account me transfer karein bina kisi shart ke http://paytm-claim.fun", "upi_cashback", "hinglish"),
    ("Dear user, aapka PhonePe wallet balance Rs 6000 expire hone wala hai. Turant bank me le lein http://phonepe-wallet-bank.site", "upi_cashback", "hinglish"),

    # 4. Part-Time Job, Telegram, & Work-From-Home Scams
    ("Dear candidate, your resume has been shortlisted for part-time job. Earn Rs 3,000 to Rs 8,000 daily by liking YouTube videos. Contact HR on WhatsApp: 9811229988.", "job_offer", "en"),
    ("Amazon hiring work from home staff! Daily salary Rs 2,500 - 5,000. No experience needed. Join our official Telegram channel https://t.me/amazon_part_time_jobs", "job_offer", "en"),
    ("Global Media Agency: Earn Rs 500 per hotel review. Flexible 2 hours work on mobile. Send 'HI' to WhatsApp manager at 8765412900.", "job_offer", "en"),
    ("Earn daily income Rs 4000 just by rating Google Maps places. Instant daily payment via UPI. Join telegram: @maps_rating_earn", "job_offer", "en"),
    ("Flipkart recruitment: Selected for product review assistant. Daily payout Rs 2,000 - 6,000. Click to join training http://flipkart-job-desk.info", "job_offer", "en"),
    ("Part-time online job opportunity: Earn Rs 50,000 per month typing Captchas from home. Register with Rs 499 registration fee at http://captcha-jobs-india.org", "job_offer", "en"),
    ("YouTube Marketing: Earn Rs 250 for every video liked and subscribed. Contact coordinator Priya on WhatsApp 9988001122.", "job_offer", "en"),
    ("Data entry project from home: Earn Rs 1,500 daily. Genuine Govt approved company. Contact HR Pooja on Telegram @pooja_data_entry", "job_offer", "en"),
    ("Telegram crypto investment job: Double your money in 30 minutes! Invest Rs 1,000 and get Rs 2,500 guaranteed. Join https://t.me/crypto_profit_india", "job_offer", "en"),
    ("Netflix subtitle typing job: Work 1 hour per day and earn Rs 35,000 monthly. Limited vacancies. Apply now http://netflix-careers-india.top", "job_offer", "en"),
    # Hinglish Job Scams
    ("Ghar baithe kamayein Rs 2000 se Rs 5000 rozana. Bas YouTube video like karein aur paise payein. WhatsApp karein 9876501239.", "job_offer", "hinglish"),
    ("Part time naukri: Apne mobile se 1 ghanta kaam karke mahine ka Rs 40,000 kamayein. Telegram channel join karein @earn_daily_hindi", "job_offer", "hinglish"),
    ("Namaskar! Aapka profile part time work ke liye select hua hai. Daily payment UPI se turant milega. HR se baat karein 9811004455.", "job_offer", "hinglish"),
    ("Amazon product review job: Ek review likhne ka Rs 400 milega. Koi qualification ki zarurat nahi. Sampark karein WhatsApp 8765490123.", "job_offer", "hinglish"),
    ("Ghar baithe packing ka kaam karein. Pen aur pencil packing karke kamayein Rs 30,000 mahina. Advance delivery ke liye call karein 9123456701.", "job_offer", "hinglish"),
    ("Hotel rating karke rozana Rs 3000 kamayein. Har task ke baad turant bank account me paise transfer. Telegram join karein https://t.me/hotel_tasks", "job_offer", "hinglish"),
    ("Aapko part time job offer mila hai. Google Maps par 5 star rating dekar daily Rs 2500 kamayein. WhatsApp message karein 9988771100.", "job_offer", "hinglish"),
    ("Student aur house wife ke liye behtareen mauka: Typing karke kamayein Rs 1500 daily. Training ke liye link kholein http://part-time-hindi.fun", "job_offer", "hinglish"),
    ("Instagram reels like karne ka kaam: Daily payout Rs 2000. Turant join karne ke liye WhatsApp karein 8899776655.", "job_offer", "hinglish"),
    ("Cryptocurrency daily earning plan: Rs 500 lagayein aur 2 ghante me Rs 2000 payein. Guaranteed profit. Telegram join karein @crypto_daily_loot", "job_offer", "hinglish"),

    # 5. Parcel, Courier & Customs Scams
    ("India Post: Your parcel IND902834 is held at customs warehouse due to unpaid address fees of Rs 48. Update details immediately at http://indiapost-parcel-delivery.top", "parcel_customs", "en"),
    ("FedEx Courier Alert: We were unable to deliver your package because of incorrect house address. Pay Rs 25 redelivery fee at http://fedex-parcel-track.in", "parcel_customs", "en"),
    ("BlueDart Express: Your shipment from international origin is detained at Delhi customs. Pay clearance tax of Rs 2,850 at http://bluedart-customs-pay.info", "parcel_customs", "en"),
    ("DHL Express Notice: Urgent, parcel AW891024 contains precious jewellery. Pay customs duties to release parcel within 24 hours http://dhl-customs-desk.online", "parcel_customs", "en"),
    ("Delhivery Alert: Delivery boy attempted delivery but phone was switched off. Reschedule delivery by clicking http://delhivery-reschedule.link", "parcel_customs", "en"),
    ("India Post Notice: Your package could not be delivered due to incomplete pin code. Click http://indiapost-update-address.cc to prevent return to sender.", "parcel_customs", "en"),
    ("Customs Department Notice: A parcel in your name containing prohibited medicines and fake passports has been seized. Call customs officer 9811223388 immediately.", "parcel_customs", "en"),
    ("DTDC Courier: Your consignment is kept on hold at regional hub. Pay gate pass fee of Rs 35 at http://dtdc-clearance.me", "parcel_customs", "en"),
    ("Speed Post: Parcel tracking no SP102938475IN requires KYC document verification. Upload ID at http://speedpost-kyc-desk.site", "parcel_customs", "en"),
    ("Courier Alert: Your Amazon parcel delivery failed. Update delivery address and pay Rs 10 charges at http://amazon-delivery-update.cc", "parcel_customs", "en"),
    # Hinglish Parcel Scams
    ("India Post: Aapka parcel delivery address galat hone ki wajah se ruk gaya hai. Turant Rs 42 fee pay karke pata update karein http://indiapost-hindi.top", "parcel_customs", "hinglish"),
    ("Delhivery Alert: Aapka parcel delivery hub par pahunch chuka hai lekin pin code incomplete hai. Sahi karne ke liye click karein http://delhivery-pata.in", "parcel_customs", "hinglish"),
    ("Customs Vibhag: Aapke naam se aane wala parcel Mumbai airport par hold kar liya gaya hai. Jail se bachne ke liye officer se baat karein 9876509876.", "parcel_customs", "hinglish"),
    ("Speed Post notice: Aapka parcel kal subah wapas bhej diya jayega agar aapne address confirm nahi kiya http://speedpost-pata.link", "parcel_customs", "hinglish"),
    ("FedEx: Aapka parcel deliver nahi ho paya. Redelivery ke liye Rs 20 pay karein http://fedex-reschedule-hindi.cc", "parcel_customs", "hinglish"),
    ("Aapka parcel customs me fas gaya hai. Chhudane ke liye customs duty jama karein warna police case darj hoga. Call karein 8877001122.", "parcel_customs", "hinglish"),
    ("India Post alert: Aapka packet delivery boy ke paas hai. Delivery confirm karne ke liye link par click karein http://post-delivery.me", "parcel_customs", "hinglish"),
    ("BlueDart: Aapka courier hold par hai kyonki phone number galat hai. Is number par call karke theek karwayein 9123450987.", "parcel_customs", "hinglish"),
    ("Courier notice: Aapke parcel me illegal saaman paya gaya hai. Turant CBI officer se baat karein 9811998877.", "parcel_customs", "hinglish"),
    ("DHL Express: Parcel deliver karne ke liye gate pass charges Rs 50 jama karein http://dhl-gatepass.fun", "parcel_customs", "hinglish"),

    # 6. Lottery, KBC & Fake Prize Scams
    ("Dear customer, your mobile number has won Rs 25,00,000 in Kaun Banega Crorepati (KBC) WhatsApp Lucky Draw 2026. Contact KBC manager Rana Pratap on WhatsApp 9876543210 to claim prize.", "lottery_kbc", "en"),
    ("Jio Mega Lucky Draw: Your Jio SIM has won a Tata Harrier car + Rs 15 Lakh cash! Contact lottery officer on 8765432109 with lottery code KBC-501.", "lottery_kbc", "en"),
    ("Airtel 5G Celebration: You are selected for Rs 10 Lakh cash prize. Send your bank account details and ID proof to WhatsApp manager 9988112233.", "lottery_kbc", "en"),
    ("WhatsApp Lottery Head Office: Congratulations, your mobile number won 1st prize in London lottery. Call claiming manager at 9811220033.", "lottery_kbc", "en"),
    ("Dear Winner, claim your free iPhone 15 Pro Max won in festive lucky draw. Pay only courier charge of Rs 999 at http://iphone-lucky-draw.site", "lottery_kbc", "en"),
    ("Congratulations! You have won Rs 50 Lakhs in Indian Oil mega fuel contest. Call head office manager on 9877112233 to process cheque.", "lottery_kbc", "en"),
    ("Tata Motors Scheme: Your mobile number won 1st prize Safari car. Pay registration tax of Rs 15,000 to delivery manager at 8765409876.", "lottery_kbc", "en"),
    ("Dear customer, your bank credit card number has won Rs 5,00,000 cash reward. Enter card details at http://reward-cash-winner.top", "lottery_kbc", "en"),
    ("Govt PM Free Smartphone Scheme: Your free 5G smartphone is approved. Register with Rs 199 courier charges at http://pm-yojana-phone.in", "lottery_kbc", "en"),
    ("KBC Lucky Winner: Congratulations, your cash prize file is signed by Amitabh Bachchan. Call SBI manager 9823456712 to receive RTGS payment.", "lottery_kbc", "en"),
    # Hinglish Lottery Scams
    ("Badhai ho! Aapka mobile number Kaun Banega Crorepati (KBC) me Rs 25 Lakh jeet chuka hai. Lottery manager Rana Ji se WhatsApp par baat karein 9876543210.", "lottery_kbc", "hinglish"),
    ("Jio Lucky Draw: Aapke SIM par nikli hai nayi Scorpio gaadi aur Rs 10 Lakh nagad. Claim karne ke liye call karein 8899112233.", "lottery_kbc", "hinglish"),
    ("Badhai! Aapne jeeta hai free iPhone 15 Pro. Sirf Rs 499 parcel delivery charge dekar ghar mangwayein http://free-iphone-hindi.fun", "lottery_kbc", "hinglish"),
    ("KBC WhatsApp Lottery: Aapka file number KBC-2026 pass ho gaya hai. Check lene ke liye lottery officer ko call karein 9811224455.", "lottery_kbc", "hinglish"),
    ("PM Kisan Yojana: Aapke khate me Rs 6000 ki kist approve ho gayi hai. Prapt karne ke liye diye gaye link par click karein http://pm-kisan-kist.cc", "lottery_kbc", "hinglish"),
    ("Badhai ho! Aapka number All India Sim Card Lucky Draw me 1st prize jeeta hai. File unlock karne ke liye call karein 9123456789.", "lottery_kbc", "hinglish"),
    ("Airtel reward: Aapko 1 saal ka 5G recharge bilkul muft mila hai. Activate karne ke liye is link par jayein http://airtel-free-5g.top", "lottery_kbc", "hinglish"),
    ("Maruti Suzuki Contest: Aapne jeeti hai nayi Swift car! Gaadi dispatch karne ke liye RTO charge jama karein. Call 9711009988.", "lottery_kbc", "hinglish"),
    ("Shri Ram Mandir Ayodhya: Muft prasad aur silver coin ghar par mangwane ke liye Rs 99 booking fee jama karein http://ram-mandir-prasad.site", "lottery_kbc", "hinglish"),
    ("Diwali Bumper Lottery: Aapke WhatsApp number par Rs 1 Crore ka bumper prize nikla hai. Sampark karein manager 8800223344.", "lottery_kbc", "hinglish"),

    # Additional high-variety Indian scams (urgency + coercion + threats)
    ("TRAI Alert: Your mobile number will be disconnected within 2 hours due to illegal advertising. Press 9 to connect with TRAI executive immediately.", "kyc_bank", "en"),
    ("Cyber Crime Police Delhi: An arrest warrant has been issued against you for money laundering. Contact Inspector Rathore on 9811009922 to settle.", "kyc_bank", "en"),
    ("Dear taxpayer, your Income Tax refund of Rs 18,450 has been approved. Submit your bank account number at http://incometax-refund-gov.in", "kyc_bank", "en"),
    ("Loan Approval Notice: Pre-approved business loan of Rs 10 Lakh with zero collateral. WhatsApp Aadhaar card to agent 9876512345.", "job_offer", "en"),
    ("Challan Alert: Traffic violation detected on vehicle DL01AB1234. Pay fine of Rs 2,000 within 24 hours at http://echallan-parivahan.top to avoid court.", "electricity", "en"),
    ("Priye grahak, aapke gaadi ka e-challan pending hai. Court notice se bachne ke liye turant jama karein http://e-challan-pay.link", "electricity", "hinglish"),
    ("Police notice: Aapke khilaf online FIR darj hui hai. Arrest se bachne ke liye SHO Sahab ko call karein 9988002211.", "kyc_bank", "hinglish"),
    ("Income tax notice: Aapka Rs 24,000 ka refund ready hai. Bank details verify karein http://it-refund-portal.net", "kyc_bank", "hinglish"),
    ("SBI Loan offer: 0% byaaj par Rs 2,00,000 tak ka instant loan bina kisi document ke. Call karein 9822334455.", "job_offer", "hinglish"),
    ("TRAI Notice: Aapka sim card 24 ghante me band kar diya jayega kyonki verification nahi hua hai. Sampark karein 9123004455.", "kyc_bank", "hinglish"),
    ("LPG Gas Subsidy: Aapki Rs 300 ki gas subsidy rok di gayi hai. Update karein Aadhaar http://lpg-subsidy-kyc.org", "electricity", "hinglish"),
    ("Dear consumer, your Indane gas cylinder booking requires biometric verification. Call agency manager 9876540912.", "electricity", "en"),
    ("Aadhaar Card Alert: Your Aadhaar has been deactivated by UIDAI. Re-verify fingerprints at http://uidai-aadhaar-portal.cc", "kyc_bank", "en"),
    ("Aadhaar notice: Aapka Aadhaar card suspend ho gaya hai. Dobara chalu karne ke liye diye gaye number par sampark karein 9811223300.", "kyc_bank", "hinglish"),
    ("Credit Card Protection: Rs 1,999 debited for card insurance. To cancel charges call card care executive immediately on 8765430011.", "kyc_bank", "en"),
    ("Dear SBI customer, your debit card reward points of Rs 4,500 expire today. Redeem immediately by providing card CVV at http://sbi-reward-points.info", "kyc_bank", "en"),
    ("Urgent notice: Your electricity power supply will be cut off tonight at 9:00 PM due to unpaid electricity surcharge. Contact junior engineer on 9811224400.", "electricity", "en"),
    ("Amazon India: Selected for high-paying product reviewer job. Earn Rs 4,500 daily. WhatsApp resume to recruiter 9876510982.", "job_offer", "en"),
    ("WhatsApp Lucky Contest: Your registered mobile number has won Rs 12.5 Lakh. Call verification desk 9823450912 to claim.", "lottery_kbc", "en"),
    ("Delhi Customs: International gift parcel AW9012 is detained. Pay import duty of Rs 1,450 to avoid legal action http://delhi-customs-clear.site", "parcel_customs", "en"),
    ("Priye upbhokta, aapka bijli connection aaj shaam 8 baje kaat diya jayega. Line restore karne ke liye turant call karein 9811003322.", "electricity", "hinglish"),
    ("Aapka YONO account band hone wala hai. Chalu rakhne ke liye turant PAN update karein http://yono-sbi-portal.top", "kyc_bank", "hinglish"),
    ("Ghar baithe typing karke kamayein Rs 3500 rozana. Free training ke liye WhatsApp karein 9988110022.", "job_offer", "hinglish"),
    ("PhonePe: Badhai ho! Rs 2500 ka cashback prapt karne ke liye collect request accept karein aur PIN enter karein.", "upi_cashback", "hinglish"),
    ("India Post: Aapka consignment address incomplete hone ki wajah se hold par hai. Turant Rs 30 fee bharein http://post-address-fix.top", "parcel_customs", "hinglish"),
]

# 60 Genuine Indian Messages (Hard Negatives across Bank OTPs, Debits, Delivery & Utilities)
GENUINE_MESSAGES = [
    # 1. Bank OTPs & Security (English & Hinglish)
    ("184920 is your OTP for transaction of Rs 1,450.00 on your HDFC Bank Card ending 8219 at Amazon. OTP is valid for 10 mins. Do NOT share OTP with anyone.", "bank_otp", "en"),
    ("Dear SBI Customer, OTP for login to Internet Banking is 938210. Valid for 5 minutes. Never share your OTP, password or CVV with anyone including bank staff.", "bank_otp", "en"),
    ("847291 is your one time password (OTP) for adding beneficiary in ICICI Bank Netbanking. If not requested by you, call 18002003344 immediately.", "bank_otp", "en"),
    ("Your Axis Bank OTP for transaction of INR 320.00 at Swiggy is 294810. Do not disclose OTP to anyone for security reasons.", "bank_otp", "en"),
    ("492018 is your secret OTP for Kotak Bank mobile banking registration. Bank never asks for OTP or PIN over call or SMS.", "bank_otp", "en"),
    ("PNB Alert: OTP for debit card transaction of Rs 599.00 at BookMyShow is 103948. Do not share with anyone.", "bank_otp", "en"),
    ("Bank of Baroda: 582910 is your OTP for UPI registration on GPay. Never share your OTP or UPI PIN to receive money.", "bank_otp", "en"),
    ("Canara Bank: OTP for funds transfer of Rs 5,000.00 via IMPS is 491029. Valid for 3 mins. Do not share.", "bank_otp", "en"),
    ("IndusInd Bank: Your OTP for netbanking password reset is 394820. Bank employees will never ask for this code.", "bank_otp", "en"),
    ("Aadhaar Authentication OTP is 729104 for verification at EPFO portal. Do not share with anyone.", "bank_otp", "en"),
    # Hinglish OTP & Security
    ("Aapka SBI internet banking OTP 839201 hai. Yeh OTP kisi ke saath share na karein, bank karmchari kabhi bhi OTP nahi mangte.", "bank_otp", "hinglish"),
    ("HDFC Bank: Rs 250 ke transaction ke liye aapka OTP hai 492018. Kripya dhyan dein apna OTP kisi anjaan vyakti ko na batayein.", "bank_otp", "hinglish"),
    ("ICICI Bank: GPay registration ke liye secret code 392019 hai. Kisi ko bhi apna PIN ya OTP na dein.", "bank_otp", "hinglish"),
    ("Axis Bank suraksha alert: 749201 aapka login OTP hai. Agar aapne login nahi kiya hai to turant 1800 par call karein.", "bank_otp", "hinglish"),
    ("Kotak Mahindra: Transaction OTP 192834 kisi ke sath sajha na karein. Satark rahein surakshit rahein.", "bank_otp", "hinglish"),

    # 2. Genuine Transaction & Debit/Credit Alerts
    ("Dear Customer, your A/C ending 4912 has been debited with INR 450.00 on 05-Nov-26 by UPI/Swiggy. Available balance: INR 18,420.50. - HDFC Bank", "bank_alert", "en"),
    ("SBI Alert: Rs 2,500.00 withdrawn from ATM at CP Delhi from A/C 9012 on 04-Nov-26. Call 1800112211 if not done by you.", "bank_alert", "en"),
    ("Your salary of INR 75,000.00 has been credited to ICICI Bank A/C 1029 on 31-Oct-26 by NEFT. Avail Bal: INR 92,300.00.", "bank_alert", "en"),
    ("Axis Bank: Transaction alert of Rs 1,290.00 spent on your Credit Card ending 3912 at Reliance Fresh. Avail limit: Rs 1,48,710.00.", "bank_alert", "en"),
    ("Dear Customer, your auto-debit for SIP of Rs 5,000 in HDFC Top 100 Mutual Fund is successful for month of Nov 2026.", "bank_alert", "en"),
    ("Kotak Alert: Received Rs 1,000.00 in your A/C 8192 from Rahul Sharma via UPI Ref 430192837482. Balance: Rs 5,230.00.", "bank_alert", "en"),
    ("PNB: Dear customer, monthly interest of Rs 145.00 has been credited to your Savings A/C 4821 on 31-Oct-2026.", "bank_alert", "en"),
    ("ICICI Bank: Payment of Rs 2,450.00 towards your credit card bill ending 4019 has been received with thanks.", "bank_alert", "en"),
    ("Dear customer, your request for cheque book for A/C 8291 has been dispatched via Speed Post tracking no EK901293847IN.", "bank_alert", "en"),
    ("Standard Chartered: Rs 12,500 debited towards EMI for Loan A/C 4910284 on 05-Nov-2026. Next due date: 05-Dec-2026.", "bank_alert", "en"),
    # Hinglish Transaction Alerts
    ("SBI Alert: Aapke khate 3412 se Rs 500 UPI ke madhyam se debit huye hain. Vartaman balance: Rs 4,500.", "bank_alert", "hinglish"),
    ("HDFC Bank: Aapke account me Rs 25,000 salary jama ho gayi hai. Balance check karne ke liye mobile app kholein.", "bank_alert", "hinglish"),
    ("Paytm: Swiggy order ke liye Rs 280 safaltapoorvak bhugtan kiya gaya. Dhanyawad.", "bank_alert", "hinglish"),
    ("Axis Bank: Aapke debit card se Rs 2,000 ATM se nikale gaye hain. Agar aapne nahi nikale to card block karein.", "bank_alert", "hinglish"),
    ("ICICI Alert: Aapke account me Rs 1,200 UPI dwara receive huye hain Ramesh Kumar se.", "bank_alert", "hinglish"),

    # 3. Genuine Delivery & Courier Tracking
    ("Your Amazon order 402-9182374-1029384 containing 'Puma Running Shoes' is out for delivery today. Delivery agent will call before arrival.", "delivery_tracking", "en"),
    ("Flipkart: Your package with tracking FMPC10293847 has been delivered. Thank you for shopping with us! Rate your delivery experience.", "delivery_tracking", "en"),
    ("Delhivery: Shipment 102938475918 is arriving today. Share delivery code 4910 with courier partner at the time of delivery only.", "delivery_tracking", "en"),
    ("Blue Dart: Consignment 491029384 from HDFC Bank is successfully delivered to recipient. Signed by: Self.", "delivery_tracking", "en"),
    ("Zomato: Your order from Biryani Blues is on the way! Rider Rahul is arriving in 12 mins. Track live in Zomato app.", "delivery_tracking", "en"),
    ("Blinkit: Order delivered in 9 minutes! Fresh veggies and milk handed over. Hope you enjoyed our lightning fast delivery.", "delivery_tracking", "en"),
    ("Myntra: Shipment dispatched! Track your fashion order MYN9283746 at https://myntra.com/track with your registered number.", "delivery_tracking", "en"),
    ("India Post: Speed Post article ED901283746IN booked at GPO New Delhi on 04/11/2026 destined for Mumbai GPO.", "delivery_tracking", "en"),
    ("DTDC Courier: Your package from Mumbai has reached Delhi hub. Expected delivery date: 07-Nov-2026.", "delivery_tracking", "en"),
    ("Swiggy Instamart: Delivery partner is at your doorstep with your groceries order. Please collect your items.", "delivery_tracking", "en"),
    # Hinglish Delivery
    ("Amazon: Aapka parcel aaj deliver hone ke liye nikal chuka hai. Delivery boy aane par OTP batayein.", "delivery_tracking", "hinglish"),
    ("Flipkart: Aapka order safaltapoorvak deliver kar diya gaya hai. Kharidari ke liye dhanyawad.", "delivery_tracking", "hinglish"),
    ("Zomato: Aapka khana tayar hai aur delivery partner aapki taraf nikal chuka hai. 15 minute me pahuchega.", "delivery_tracking", "hinglish"),
    ("Blinkit: Delivery partner aapke ghar ke bahar khada hai. Kripya apna samaan le lein.", "delivery_tracking", "hinglish"),
    ("Delhivery: Aapka courier aaj shaam 6 baje tak deliver ho jayega. Live location app me dekhein.", "delivery_tracking", "hinglish"),

    # 4. Genuine Utility Bills, Receipts & Government Alerts
    ("Dear Consumer, payment of Rs 1,420 for CA 10293847 is successfully received on 04-Nov-2026. Thank you, BSES Rajdhani Power Limited.", "utility_receipt", "en"),
    ("Tata Power DDL: Thank you for payment of Rs 2,850 against bill CA 500192837. Transaction ID: TPDDL91028374.", "utility_receipt", "en"),
    ("Airtel Postpaid: Payment of INR 824.82 received with thanks for mobile 9810012345 on 03-Nov-2026.", "utility_receipt", "en"),
    ("Jio Fiber: Your recharge of Rs 1,178 for plan 100 Mbps (30 Days) is successful. Validity till 06-Dec-2026.", "utility_receipt", "en"),
    ("Indraprastha Gas Limited (IGL): Bill for BP 40019283 of Rs 890.00 is generated. Due date 18-Nov-2026. Pay via official IGL app.", "utility_receipt", "en"),
    ("CoWIN: Dear citizen, you have successfully received Precaution Dose of Covaxin on 15-Oct-2026. Download certificate from cowin.gov.in.", "gov_service", "en"),
    ("EPFO: Dear member, contribution of Rs 3,600 has been credited to your PF A/C for Sep 2026. Total balance: Rs 1,84,200.", "gov_service", "en"),
    ("Income Tax Dept: Your ITR-1 for AY 2026-27 has been processed successfully. Refund of Rs 2,400 determined. - CPC Bengaluru", "gov_service", "en"),
    ("Delhi Traffic Police: Notice for Challan DL91028374 for Over-speeding at Ring Road. Pay online at official portal echallan.parivahan.gov.in", "gov_service", "en"),
    ("Indian Railways (IRCTC): PNR 2401928374, Train 12952 NDLS-MMCT Rajdhani. Class 3A, Confirmed Coach B4 Berth 21. Happy Journey!", "gov_service", "en"),
    # Hinglish Utility Receipts
    ("Bijli Bill Receipt: BSES Rajdhani ko Rs 1850 ka bhugtan safal raha. Dhanyawad.", "utility_receipt", "hinglish"),
    ("Airtel: Aapka Rs 299 ka prepaid recharge safaltapoorvak ho gaya hai. 28 din ki validity ke sath 1.5GB daily data mila hai.", "utility_receipt", "hinglish"),
    ("Jio: Aapka data plan 100% khatam ho chuka hai. Extra data add-on ke liye MyJio app par jayein.", "utility_receipt", "hinglish"),
    ("IRCTC: Aapka ticket confirm ho chuka hai. PNR number 2819203948. Shubh yatra!", "gov_service", "hinglish"),
    ("EPFO Alert: Aapke PF account me is mahine ka anshdaan Rs 2400 jama ho gaya hai.", "gov_service", "hinglish"),
]


def curate_and_export_indian_dataset(output_path: Path = INDIAN_DATASET_PATH) -> pd.DataFrame:
    """Build and save the curated Indian dataset.

    Returns:
        pd.DataFrame with columns ['text', 'label', 'category', 'language', 'source'].
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    records = []

    for text, category, lang in SCAM_MESSAGES:
        records.append({
            "text": text.strip(),
            "label": "scam",
            "category": category,
            "language": lang,
            "source": "curated_indian",
        })

    for text, category, lang in GENUINE_MESSAGES:
        records.append({
            "text": text.strip(),
            "label": "safe",
            "category": category,
            "language": lang,
            "source": "curated_indian",
        })

    df = pd.DataFrame(records)

    # Deduplicate by text
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)

    # Save to CSV
    df.to_csv(output_path, index=False, encoding="utf-8")
    return df


if __name__ == "__main__":
    df = curate_and_export_indian_dataset()
    print(f"Generated {len(df)} curated messages to {INDIAN_DATASET_PATH}")
    print("\nBreakdown by Label:")
    print(df["label"].value_counts())
    print("\nBreakdown by Category:")
    print(df.groupby(["label", "category"]).size())
    print("\nBreakdown by Language:")
    print(df.groupby(["label", "language"]).size())
