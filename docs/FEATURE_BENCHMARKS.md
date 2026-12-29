# Feature Engineering Benchmarks (Measured on Local Windows Laptop)

**Source:** [feature_benchmarks.json](file:///C:/Users/DELL/Desktop/FraudGraphAI/reports/features/feature_benchmarks.json)

## 1. End-to-End Offline Chronological Pipeline (`lightweight` Profile)
- **Transactions Processed:** `261,111` (`train=182,111`, `validation=37,515`, `test=41,485`)
- **Generated Features:** `113` (`float32` Parquet output)
- **Execution Duration:** `410.312 s`
- **Throughput:** `636.37 tx/s`
- **Peak Traced Memory (`tracemalloc`):** `1,911.67 MB`
- **State Footprint:** `381,249` tracked accounts, `261,111` tracked pairs (`last_committed_step=14`)
- **Parquet Sizes:** `train.parquet` (`12.243 MB`), `validation.parquet` (`2.964 MB`), `test.parquet` (`3.284 MB`)

## 2. Sequential Online Simulation Benchmark (`scripts/benchmark_features.py`)
- **Transactions Scored:** `5,000` (from `val.parquet`)
- **Duration:** `1.1393 s`
- **Throughput:** `4,388.81 tx/s`
- **Mean Single-Transaction Latency:** `0.2279 ms`

## 3. Memory & Full-Dataset Limitation Note
- Pure-Python per-row feature extraction + DataFrame assembly (`261k × 113`) traced `~1.91 GB` peak memory on Windows. Full 6.36M-row feature generation should stream in step-chunked Parquet writes rather than materializing a single 6.36M × 113 Pandas DataFrame in RAM.
