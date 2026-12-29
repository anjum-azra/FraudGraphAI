# Chronological Dataset Splitting Specification

**Implementation:** [splitting.py](file:///C:/Users/DELL/Desktop/FraudGraphAI/ml/data/splitting.py)  
**Configuration:** [data.yaml](file:///C:/Users/DELL/Desktop/FraudGraphAI/configs/data.yaml)  
**Last Updated:** 2026-12-28

---

## 1. Splitting Methodology

1. **Group by Complete `step`:** Transactions sharing the same simulated hour `step` are **never divided** across Train, Validation, and Test splits.
2. **Strict Chronological Order:**
   - $\max(\text{train.step}) < \min(\text{val.step})$
   - $\max(\text{val.step}) < \min(\text{test.step})$
   - Zero overlapping transaction records or shared `step` values.
3. **Configurable Target Proportions:**
   - Default targets: **70% Training / 15% Validation / 15% Testing**.
   - Boundaries are chosen at the complete `step` cutoffs whose cumulative row share is closest to `0.70` and `0.85`, leaving at least one full step for Validation and one for Test.
4. **Natural Class Imbalance Preserved:** Fraud cases are never randomly redistributed or oversampled across partitions.
5. **Insufficient Fraud Guardrail:** If any partition has fewer than `min_fraud_per_split` positives, `split_manifest.json` records an explicit warning so the sample window or cutoff can be adjusted before freezing.

---

## 2. Partition Usage Policy

- **Train (`data/processed/train.parquet`):** Used for detailed development EDA, feature-engineering design, scaler/encoder fitting, and model training.
- **Validation (`data/processed/val.parquet`):** Used only for integrity checks, HPO, probability calibration, and threshold optimization.
- **Hold-Out Test (`data/processed/test.parquet`):** Receives basic integrity and class-distribution checks only; reserved strictly for final evaluation.

---

## 3. Actual Split Statistics (Executed on PaySim Lightweight Profile)

- **Source SHA-256:** `16910f90577b0d981bf8ff289714510bb89bc71bff7d3f220f024e287e4eea6b` ([split_manifest.json](file:///C:/Users/DELL/Desktop/FraudGraphAI/data/metadata/split_manifest.json))
- **Train (`steps 1..12`):** `182,111` rows (`69.74%`), `141` fraud (`0.000774`), `181,970` genuine
- **Validation (`step 13`):** `37,515` rows (`14.37%`), `14` fraud (`0.000373`), `37,501` genuine
- **Test (`step 14`):** `41,485` rows (`15.89%`), `12` fraud (`0.000289`), `41,473` genuine
