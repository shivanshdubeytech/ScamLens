# Learning Notes

- **Workspace Separation:** Keeping `data/raw/` read-only ensures that ground-truth data is never accidentally mutated, allowing reproducible data pipelines.
- **Git Hygiene:** Using `.gitignore` prevents virtual environment files and heavy model binaries (`.pkl`) from permanently bloating Git history.
- **Scaffolding Verification:** Automated tests on directory existence (`tests/test_workspace.py`) ensure environment consistency across different developer machines from day one.
- **Dependency Pinning:** Semantic version bounds (`numpy>=1.26.0,<3.0.0`) prevent unexpected breaking changes and serialized model deserialization failures across environments.
- **Pytest Configuration:** Setting `pythonpath = .` in `pytest.ini` standardizes project-root relative imports without requiring `sys.path` workarounds in test files.
- **Automated Dependency Testing:** Smoke tests that assert package availability and version strings catch missing library errors before pipeline execution begins.
- **API-First Decoupling:** Designing clear JSON contracts between React and FastAPI isolates UI development from ML inference and prevents contract mismatch bugs.
- **Explicit Schema Bounds:** Enforcing request limits (e.g., max 1000 characters) at the Pydantic API layer stops memory-exhaustion denial-of-service before text hits ML vectorizers.
- **Privacy by Architecture:** Zero-persistence and sanitized server logs guarantee user privacy at the architectural layer rather than as an afterthought.
- **Class Imbalance in Fraud Detection:** In datasets with an 86.6% safe majority, standard accuracy is misleading because a dummy model guessing "safe" every time misses 100% of scams.
- **Data Standardization at Ingestion:** Normalizing third-party labels (`ham`/`spam` -> `safe`/`scam`) early creates a consistent schema across disparate data sources.
- **Benchmark Limitations:** Standard public datasets (like UCI) lack modern geographic domain features (e.g., UPI, KYC, Hinglish), directly proving the need for domain-specific dataset curation.
- **Threat Diversity in NLP:** Fraud detection systems require representative samples across distinct fraud vectors (utility disconnection, fake KYC, cashback lures) rather than homogenous spam phrases.
- **Code-Mixed Phrasing (Hinglish):** Explicitly annotating Romanized Hindi tokens ensures vectorizers capture regional urgency words (`turant`, `kat`, `khatre`) rather than discarding them as out-of-vocabulary noise.
- **Counterbalancing with Hard Negatives:** Pairing high-risk scam categories with legitimate institutional alerts (e.g. real transaction OTPs alongside fake OTP traps) prevents classifiers from falsely flagging every banking alert.
- **Data Leakage Prevention:** Deduplicating and isolating holdout test samples before executing any training split eliminates false confidence driven by simple message memorization.
- **Stratified Partitioning:** Preserving the exact 14.8% fraud ratio across both train (4,297 rows) and test (1,075 rows) splits guarantees representative evaluation in severely imbalanced domains.
- **Golden Holdout Discipline:** Sealing away an independent 35-message challenge set until the end provides an uncompromised audit of true out-of-distribution model capability.
- **Semantic Token Normalization:** Collapsing infinite variations of URLs, phone numbers, and rupee amounts into unified tokens (`<URL>`, `<PHONE>`, `<AMOUNT>`) consolidates sparse features into powerful fraud predictors.
- **Preserving Code-Mixed Lexicons:** Avoiding generic English stopword removal prevents accidentally dropping essential Hinglish urgency words (`turant`, `kat`, `karein`).
- **Scikit-Learn Pipeline Integration:** Wrapping custom text cleaning into a `BaseEstimator` and `TransformerMixin` allows preprocessing to be serialized directly inside the trained model artifact.
- **Inverse Document Frequency as a Fraud Filter:** High-frequency common words receive low IDF weights, while low-frequency domain threats (`kyc`, `disconnection`, `lottery`) receive heavy mathematical importance.
- **Bigram Context Capture:** Including n-gram range `(1, 2)` enables the model to distinguish semantic phrasing like `"update kyc"` or `"power cut"` from ambiguous standalone words.
- **Sublinear Term Frequency Scaling:** Applying $1 + \log(TF)$ scaling prevents repetitive spammers from disproportionately skewing linear weights through keyword repetition.
- **Class-Weighted Linear Loss:** Setting `class_weight='balanced'` penalizes fraud classification errors inversely proportional to class frequencies, lifting scam recall to 95.6% without custom loss functions.
- **End-to-End Pipeline Packaging:** Bundling preprocessing, vectorization, and logistic regression inside an `sklearn.pipeline.Pipeline` guarantees that raw inference inputs receive identical transformations as training samples.
- **Interpretable Linear Coefficients:** Positive coefficients directly correlate with fraud indicators (`<url>`, `blocked`, `immediately`), providing native explainability without requiring opaque black-box surrogates.

