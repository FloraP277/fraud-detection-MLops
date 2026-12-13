export PYTHONPATH := src
export MLFLOW_DISABLE_TELEMETRY := true

.PHONY: data train serve load drift retrain test lint all

data:      ; ./scripts/get_data.sh
train:     ; python -m fraud.train
serve:     ; uvicorn fraud.serve:app --host 0.0.0.0 --port 8000
load:      ; ./bench/run_load.sh
drift:     ; python -m fraud.drift --source requests && \
             python -m fraud.drift --source future && \
             python -m fraud.drift --source future --shift amount && \
             python -m fraud.drift --source future --shift behaviour
retrain:   ; python -m fraud.retrain --drift-report reports/drift_future_behaviour.json
test:      ; pytest -q
lint:      ; ruff check src tests bench
all: data train drift retrain
