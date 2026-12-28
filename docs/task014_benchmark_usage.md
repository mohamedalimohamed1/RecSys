# Task 014 benchmark usage

Prepare once into a new directory (the command refuses to overwrite an existing path):

```powershell
python scripts/prepare_oag_interest_benchmark.py --source-dir data/collected/raw_data --output-dir data/benchmarks/oag_interest_v1 --seed 14014
python scripts/validate_oag_interest_benchmark.py --benchmark-dir data/benchmarks/oag_interest_v1
```

To reproduce, run the prepare command with the same arguments and a second unused output directory, then run `python scripts/report_oag_interest_benchmark.py --comparison-dir <second-directory>` into a new default or explicit report directory. Both outputs are Git-ignored and may contain name keys and source titles; check rights before sharing.

For later models, `load_interest_model_views(benchmark_dir, representation='masked', split='train')` returns model-schema profile and candidate dataframes without reading source annotations. The `background` column carries publication title text only; it does not assert education or biography. For sensitivity use `representation='original_titles'`. Profile IDs are local name-key hashes and candidate `direction_id` fields are `interest:` IDs, not the existing 11 direction IDs. `source_label_positives.csv` is separate and is only observed source positives; every unmentioned label is unjudged. A future evaluation must fit only on training profiles, tune on validation, and reserve heldout profiles for final assessment. Nothing here establishes person disambiguation, comprehensive relevance, or thesis suitability.
