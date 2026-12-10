# C-MAPSS data files

The six files here are NASA's C-MAPSS turbofan degradation data (FD001 and
FD002), public NASA data. They are committed because the PHM Society S3
mirror that `scripts/fetch_data.py` downloads from started returning
HTTP 403 in December 2026, which broke clean builds. `fetch_data.py` skips
the download when these files are present.

Copied from the GitHub mirror
https://github.com/hankroark/Turbofan-Engine-Degradation (CMAPSSData/).
Verified by retraining: `scripts/train.py` reproduces every numeric field
of the committed `results/metrics.json` exactly (FD001 test RMSE 19.61).

| File | Rows | SHA-256 |
|---|---|---|
| train_FD001.txt | 20631 | `963b5e22825b34d8b21c69e1aeb4af3e647050eb672ee8834ba4b5d91d2de0f8` |
| test_FD001.txt | 13096 | `3cda7109ce17bafb5443f2ac926cfcf88154b941b8c4cf95eb55d1ddd6f52851` |
| RUL_FD001.txt | 100 | `a19c8ec94931949d0485bdc35118206e9c81c4547b422efb9cf86f4ceddbceca` |
| train_FD002.txt | 53759 | `dac6c4dbc4e7c1bdeb5747da3d313d05c395bb99801b44a002b26a2ba13d788f` |
| test_FD002.txt | 33991 | `de7b5bf7e998a985c378488480528b7c02cff1406a46740def362dda8d9b4e02` |
| RUL_FD002.txt | 259 | `c851dd96a6ea6998d3c4a8f834d3c8013aa90e93a6ed950dc826ad0655b2906b` |
