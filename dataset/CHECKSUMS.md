# Checksums of the source data

The source data are not redistributed. The table lists the files that the scripts in this directory read, with the SHA-256 of the copies used for the experiments.

| Dataset | File | Size (bytes) | SHA-256 | Source |
|---|---|---:|---|---|
| MovieLens ml-latest-small (generated 2018-09-26) | `ml-latest-small.zip` | 978,202 | `696d65a3dfceac7c45750ad32df2c259311949efec81f0f144fdfb91ebc9e436` | https://grouplens.org/datasets/movielens/latest/ |
| MovieLens ml-latest-small | `ml-latest-small/ratings.csv` (inside the archive) | 2,483,723 | `aa289ca83157595d0df6aea1be6a4ded676ddc4385472e8313a8ed9805352646` | same archive |
| MovieLens 32M | `ml-32m.zip` | 238,950,008 | `e4a68655d7386b8f95f2f2424b2ff975dfdd15ffd59e0d864a14dca43e99d6ee` | https://grouplens.org/datasets/movielens/32m/ |
| MovieLens 32M | `ml-32m/ratings.csv` (inside the archive) | 877,076,222 | `91159850e41ee59c86231165a688709647e2726cab2e7ba9faf04001bd5261ee` (MD5 `cf12b74f9ad4b94a011f079e26d4270a`, equal to the value in the archive's `checksums.txt`) | same archive |
| Book-Crossing (processed by the caserec repository, commit 82b08c7) | `book_crossing.zip` | 2,156,533 | `a796eb89e3200a91eb48161079a9abbba0a8e89e1df27bfbd63d8f6b2f7927d8` | https://github.com/caserec/Datasets-for-Recommender-Systems/raw/master/Processed%20Datasets/BookCrossing/book_crossing.zip |
| Book-Crossing | `book_crossing/book_ratings.dat` (inside the archive) | 1,185,151 | `703c6efadfee9bd790354b230fe948c61f246ba5e3642c67ace96501de6667b3` | same archive |
| Amazon Reviews 2023, Musical_Instruments (Hugging Face revision 2b6d039ed471f2ba5fd2acb718bf33b0a7e5598e) | `Musical_Instruments.jsonl` | 1,557,845,107 | `63aee24d5b9eaf0069cf638703e2d62eb80fde5d2c00ca3d29881d645f6214b3` | Hugging Face dataset `McAuley-Lab/Amazon-Reviews-2023` |

Verification:

```
sha256sum ml-latest-small.zip ml-32m.zip book_crossing.zip Musical_Instruments.jsonl
```

`prepare_ml32m_users2000.py` also checks the MD5 of `ml-32m/ratings.csv` against `ml-32m/checksums.txt`.

## Resulting files

With Python 3.12, NumPy 1.26.4, and pandas 2.2.2, the scripts reproduce these files byte for byte.

| Dataset | SHA-256 of `train_data*.csv` / `test_data.csv` |
|---|---|
| MovieLens (`ml_latest_small`) | `03256372737c2bd9b1f07b4943834236754cf5bad262054712d29c8d725a01c5` / `4f7cc9565e3902c695a6bff622d3f0aeb45ed8eb51fa32c7cb0124b3eba3c41e` |
| Book-Crossing (`bookcrossing`) | `9cd561bf727fdec7b8d417207aeb64c00933c85d30db9ec3c11e28e9f93279bd` / `4342602c0b7bc7e932904aaec2e7ae09dc3a96eaf3dce88bb728ff598573176a` |
| Amazon (`amazon_reviews/Musical_Instruments`) | `46579e5a429c844a5b109ef5926880f2ecf4baea891ca395e3ac4e9e9abcd310` / `f3d1e68ff375c3107bf88ca42ff921af3fe11d4ec77183a08ae446417e11cb99` |
| 2,000 users (`ml32m_users2000`) | `7006497f85c10e9f5d55cda23c607d815f52e735cae5b950461a0c4e18ec986e` / `3a2dd0d74c866e3e3319f85cfc91950f87c32152c49009b64360346b50dfb194` |
| Dense block, N = 568,670 (`ml32m_dense`) | `86cb6246ed6a4b6d109265b3084f04f56cf501905c4e27d5a80ccb3b2959485c` / `f4c126fe846797caadf178dea5b8de68483a9b0e44bb525c718c80cff6a504ae` |
| Dense block, N = 300,000 | `841120da3cec0e6bc8732632d71d6a2869d29d1d56fcc5e16a5a0b784990a483` / same test file |
