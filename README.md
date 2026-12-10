# pdc-a2-fa23-bcs-113 — Food-101 on multi-GPU + Jenkins retraining

**Student:** Muhammad Huzaifa (FA23-BCS-113) · CSC334 Parallel and Distributed Computing, Assignment 2

A ResNet-50 (ImageNet-pretrained) is fine-tuned on Food-101 on a Kaggle **GPU T4 x2** notebook
(data parallelism over both GPUs with `torch.nn.DataParallel` and fp16 mixed precision), served as a
FastAPI app in Docker on AWS EC2, and retrained/redeployed by Jenkins on every pushed data batch.

## Layout
| Path | What it is |
|---|---|
| `config/<roll>.json` | my personal split config (seed, fractions) |
| `split.py` | the instructor's split script (unchanged) |
| `data/` | data batches pushed by the grader (`batch_XX.csv`: `image_id,label`) |
| `kaggle/train.py` | training script: first run (15–20 epochs) or retrain (5 epochs on batch + 30,000 train images) |
| `kaggle/kernel-metadata.json` | Kaggle kernel settings: GPU, internet, Food-101 + batch + checkpoint datasets |
| `app/main.py` | FastAPI app: `GET /accuracy`, `POST /predict` (field `image`) |
| `Dockerfile` | CPU image with the app, `model.pt`, `classes.txt`, `metrics.json` |
| `jenkins/build.sh` | the Jenkins *Execute shell* step (batch → Kaggle → wait → gate → deploy) |
| `jenkins/config.xml` | the Jenkins Freestyle job definition |

## Endpoints
```
GET  /accuracy -> {"accuracy": 0.81, "model_version": "build-0", "trained_on_batch": "none",
                   "gpus": 2, "train_minutes": 45.0, "student_id": "FA23-BCS-113"}
POST /predict  -> multipart field "image" -> {"label": "apple_pie", "confidence": 0.93}
```

## Pipeline (one push of `data/batch_01.csv`)
1. GitHub webhook → Jenkins job (GitHub hook trigger for GITScm polling).
2. `git diff --name-only HEAD~1 HEAD -- data/` finds the batch → new version of the private Kaggle dataset `fa23-bcs-113-batches`.
3. `kaggle kernels push -p kaggle/ --accelerator NvidiaTeslaT4` (T4 x2) → `train.py` retrains from the checkpoint dataset.
4. Jenkins polls `kaggle kernels status` (waits while queued/running, up to 12 h; fails only on a Kaggle error), then `kaggle kernels output`.
5. Gate: new accuracy vs `curl $APP_URL/accuracy`. Better → new checkpoint version, `docker build`, push `:latest` and `:build-N`, replace the container, **"model deployed"**. Otherwise **"model rejected"**.

The Food-101 images never leave Kaggle; this repo and the batches only contain image IDs.
