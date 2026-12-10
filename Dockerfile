FROM python:3.11-slim

WORKDIR /app

# CPU-only PyTorch keeps the image small enough for a 4 GB VM
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY app/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY app/main.py /app/main.py
# model.pt, classes.txt and metrics.json come from the Kaggle training run
COPY model/ /app/model/

EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
