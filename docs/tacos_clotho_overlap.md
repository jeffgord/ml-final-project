# TACOS and Clotho v2 source overlap

The audit covers all 12,358 TACOS recordings and 5,929 Clotho clips across the development, validation and evaluation splits. The [row-level inventory](tacos_clotho_overlap.csv) identifies both filenames, both splits, the Freesound ID and the matching method. Development means training in both releases. Clotho evaluation means test.

| Clotho split | TACOS development matches | TACOS test matches | Clotho rows missing an ID |
| --- | ---: | ---: | ---: |
| Development | 254 | 60 | 8 |
| Validation | 67 | 19 | 6 |
| Evaluation | 61 | 15 | 5 |

The counts in the table are exact Freesound-ID match rows. The 476 rows cover **475 distinct Freesound IDs**. They identify shared source recordings even when the two datasets took different excerpts.

For the 19 Clotho files without an ID, the audit also compares normalized filename stems against TACOS titles (lowercase letters and digits). Ten TACOS titles match the generic Clotho filename `creek.wav`. These are labeled `title_candidate` and excluded conservatively; the title alone cannot establish that the recordings are identical. The remaining 18 files have no match by this check. Reuploads under a different ID or title may also escape metadata matching. No acoustic fingerprint comparison was performed.

The resulting exclusion list contains **485 distinct IDs** (389 TACOS development recordings and 96 TACOS test recordings). Both extra-data generators draw only from TACOS development and discard listed IDs before event sampling.

## Reproduction

Use the five TACOS metadata and annotation CSVs distributed with [TACOS](https://zenodo.org/records/15379789) and the three `clotho_metadata_{development,validation,evaluation}.csv` files from [Clotho v2](https://zenodo.org/records/4783391). Place them under `data/tacos/` as done by `data/download_tacos.sh`. From the repo root run `python -m data.tacos_overlap` and review the regenerated CSV. The checked-in inventory lets teammates use the same exclusions with a read-only HPC cache.
