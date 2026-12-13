#!/usr/bin/env bash
# Downloads the ULB "Credit Card Fraud Detection" dataset (Dal Pozzolo et al., ODbL).
# Option 1 (official): Kaggle CLI with ~/.kaggle/kaggle.json configured.
# Option 2: the zipped copy kept in the public stat432/credit-analysis repo.
set -euo pipefail
mkdir -p data
if [ -f data/creditcard.csv ]; then echo "data/creditcard.csv already present"; exit 0; fi
if command -v kaggle >/dev/null 2>&1; then
  kaggle datasets download -d mlg-ulb/creditcardfraud -p data --unzip
else
  curl -L -o data/creditcard.csv.zip \
    https://raw.githubusercontent.com/stat432/credit-analysis/master/data-raw/creditcard.csv.zip
  unzip -o data/creditcard.csv.zip -d data && rm data/creditcard.csv.zip
fi
python - <<'PY'
import pandas as pd
d = pd.read_csv("data/creditcard.csv")
assert d.shape == (284807, 31) and d["Class"].sum() == 492, d.shape
print("ok:", d.shape, "frauds:", d["Class"].sum())
PY
