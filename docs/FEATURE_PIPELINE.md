# Feature Pipeline & Reproducible Execution Guide

1. **Inputs:** Consumes `data/metadata/split_manifest.json` -> `data/processed/{train,val,test}.parquet`.
2. **Causal Extraction:** Processes `train -> validation -> test` step-by-step via `FeatureEngineeringPipeline`.
3. **Training-Only Preprocessing:** Fits `FeaturePreprocessor` (`OneHotEncoder` + median `SimpleImputer` + `StandardScaler`) strictly on `train` and saves `encoder.joblib`, `scaler.joblib`, and `preprocessing_pipeline.joblib` to `artifacts/preprocessing/`.
4. **Outputs:**
   - Pure feature matrices (`float32`, zero targets/IDs): `data/processed/features/v1/{train,validation,test}.parquet`
   - Joinable metadata & labels: `data/processed/features/v1/{train,validation,test}_metadata.parquet`
   - Versioned manifest & registry: `feature_manifest.json`, `feature_registry.json`
   - Quality, benchmark, and figure reports: `reports/features/`

## Windows PowerShell Execution
```powershell
.\.venv\Scripts\python.exe scripts/generate_features.py --profile lightweight
.\.venv\Scripts\python.exe scripts/validate_features.py
.\.venv\Scripts\python.exe scripts/benchmark_features.py --sample-rows 5000
```
