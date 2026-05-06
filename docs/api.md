# Peren 2.0 — API Reference

## Base URL

```
http://localhost:8000
```

## Endpoints

### `GET /health`

Health check.

**Response:**
```json
{"status": "ok", "models_loaded": true}
```

### `POST /predict`

Full pipeline prediction (segmentation + depth + cutting points).

**Request:** `multipart/form-data` with `file` field (image).

**Response:**
```json
{
  "inference_time_s": 1.234,
  "segmentation": [[0, 0, 1, ...], ...],
  "depth": [[1.23, 1.45, ...], ...],
  "cutting_points": [[x, y, angle, confidence], ...]
}
```

### `POST /predict/segmentation`

Segmentation only.

**Request:** `multipart/form-data` with `file` field.

**Response:**
```json
{
  "segmentation": [[0, 0, 1, ...], ...]
}
```

## Running

```bash
uvicorn src.deployment.app:app --host 0.0.0.0 --port 8000 --reload
```
