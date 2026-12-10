#!/bin/bash
# Jenkins "Execute shell" build step for pdc-a2-fa23-bcs-113.
# Secrets come from Jenkins Credentials (Credentials Binding):
#   KAGGLE_API_TOKEN        - secret text "kaggle-token"
#   DOCKER_USER/DOCKER_TOKEN - username+password "dockerhub"
set -euo pipefail

ROLL=fa23-bcs-113
KAGGLE_USER=muhammadhuzaifa0
BATCH_DS="$KAGGLE_USER/$ROLL-batches"          # private dataset: config, split.py, batch CSVs
CKPT_DS="$KAGGLE_USER/$ROLL-checkpoint"        # private dataset: model.pt + metrics.json
KERNEL="$KAGGLE_USER/pdc-a2-$ROLL-train"
IMAGE="$DOCKER_USER/$ROLL-food101"
APP_URL="${APP_URL:-http://localhost:8000}"
APP_PORT=8000
CONTAINER=food101
export PATH="/opt/kaggle-venv/bin:$PATH"

wait_dataset_ready() {               # $1 = owner/slug
  sleep 20
  for i in $(seq 1 60); do
    s=$(kaggle datasets status "$1" 2>&1 | tail -1 || true)
    echo "  dataset $1 status: $s"
    if echo "$s" | grep -qi ready; then return 0; fi
    sleep 10
  done
  echo "dataset $1 did not become ready"; return 1
}

echo "=== (1) Looking for a new data batch in the latest commit ==="
git log -1 --oneline
BATCH_FILE=$(git diff --name-only --diff-filter=AM HEAD~1 HEAD -- data/ | grep -E '\.csv$' | tail -1 || true)
if [ -z "$BATCH_FILE" ]; then
  echo "No batch file was added or changed under data/ - nothing to retrain."
  exit 0
fi
BATCH=$(basename "$BATCH_FILE" .csv)
echo "New batch: $BATCH_FILE ($(( $(wc -l < "$BATCH_FILE") - 1 )) rows)"

STAGE=$(mktemp -d)
cp config/*.json split.py data/*.csv "$STAGE/"
echo "$BATCH" > "$STAGE/current_batch.txt"
cat > "$STAGE/dataset-metadata.json" <<EOF
{"id": "$BATCH_DS", "title": "$ROLL-batches", "licenses": [{"name": "CC0-1.0"}]}
EOF
kaggle datasets version -p "$STAGE" -m "Jenkins build $BUILD_NUMBER: $BATCH" -q
wait_dataset_ready "$BATCH_DS"

echo "=== (2) Starting the retraining on Kaggle (GPU T4 x2) ==="
kaggle kernels push -p kaggle/ --accelerator NvidiaTeslaT4

echo "=== (3) Waiting for the Kaggle run (keeps waiting while queued/running, up to 12 hours) ==="
START=$(date +%s)
SEEN_RUNNING=0
while true; do
  sleep 60
  ST=$(kaggle kernels status "$KERNEL" 2>&1 | head -2 | tr '\n' ' ' || true)
  MIN=$(( ($(date +%s) - START) / 60 ))
  echo "  [$MIN min] $ST"
  case "$ST" in
    *[Ee][Rr][Rr][Oo][Rr]*|*[Cc][Aa][Nn][Cc][Ee][Ll]*|*[Ff]ailure*) echo "Kaggle reported an error - failing the build"; exit 1 ;;
    *[Qq][Uu][Ee][Uu][Ee][Dd]*|*[Rr][Uu][Nn][Nn][Ii][Nn][Gg]*) SEEN_RUNNING=1 ;;
    *[Cc][Oo][Mm][Pp][Ll][Ee][Tt][Ee]*) if [ $SEEN_RUNNING = 1 ] || [ $MIN -ge 5 ]; then break; fi ;;
    *) echo "  (could not read the status this time - will try again)" ;;
  esac
  if [ $(( $(date +%s) - START )) -gt 43200 ]; then echo "Kaggle run did not finish within 12 hours"; exit 1; fi
done

echo "=== (4) Downloading model.pt and metrics.json ==="
rm -rf kout && mkdir kout
kaggle kernels output "$KERNEL" -p kout -o -q
ls -la kout
grep -h "GPUs available" kout/*.log 2>/dev/null | head -1 || true
cat kout/metrics.json

echo "=== (5) Gate: is the new model better than the running one? ==="
NEW=$(python3 -c 'import json; print(json.load(open("kout/metrics.json"))["accuracy"])')
OLD=$(curl -s --max-time 10 "$APP_URL/accuracy" | python3 -c 'import sys, json; print(json.load(sys.stdin)["accuracy"])' 2>/dev/null || echo 0)
echo "new accuracy = $NEW   running app accuracy = $OLD"

if ! python3 -c "import sys; sys.exit(0 if float('$NEW') > float('$OLD') else 1)"; then
  echo "model rejected"
  exit 0
fi

python3 - "$BUILD_NUMBER" "$BATCH" <<'PY'
import json, sys
m = json.load(open("kout/metrics.json"))
m["model_version"] = f"build-{sys.argv[1]}"
m["trained_on_batch"] = sys.argv[2]
json.dump(m, open("kout/metrics.json", "w"), indent=2)
PY

echo "--- uploading the new checkpoint to Kaggle"
CK=$(mktemp -d)
cp kout/model.pt kout/metrics.json "$CK/"
cat > "$CK/dataset-metadata.json" <<EOF
{"id": "$CKPT_DS", "title": "$ROLL-checkpoint", "licenses": [{"name": "CC0-1.0"}]}
EOF
kaggle datasets version -p "$CK" -m "Jenkins build $BUILD_NUMBER: accuracy $NEW" -q

echo "--- building and pushing the Docker image"
mkdir -p model
cp kout/model.pt kout/metrics.json kout/classes.txt model/
echo "$DOCKER_TOKEN" | docker login -u "$DOCKER_USER" --password-stdin
docker build -t "$IMAGE:latest" -t "$IMAGE:build-$BUILD_NUMBER" .
docker push "$IMAGE:latest"
docker push "$IMAGE:build-$BUILD_NUMBER"

echo "--- replacing the running container"
docker rm -f "$CONTAINER" 2>/dev/null || true
docker run -d --name "$CONTAINER" --restart always -p "$APP_PORT:8000" "$IMAGE:latest"
for i in $(seq 1 30); do
  if curl -s --max-time 5 "$APP_URL/accuracy"; then echo; break; fi
  sleep 5
done
echo "model deployed"
