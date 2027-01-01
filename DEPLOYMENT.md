# Deployment runbook

The app is a single Streamlit process with no API keys, no database server and no
GPU requirement. Everything it needs is in the repository:

| item | size | note |
|---|---|---|
| `models/efficientnet_b0_best.pth` | 16 MB | committed; the app refuses to classify without it |
| Python deps | ~1.2 GB installed | dominated by CPU-only PyTorch |
| CPU at inference | ~1 core | one image ≈ 0.1–0.5 s including Grad-CAM |
| RAM at runtime | ~600 MB–1 GB | EfficientNet-B0 + Streamlit + matplotlib |

Pick one of the four options below.

---

## Option A — Streamlit Community Cloud (free, least work)

1. Push this branch to GitHub (already done for
   `arena/ccb64d65-chest-x-ray-abnormalities-dete`), then merge it if you want
   `main` to be the deploy source.
2. Go to <https://share.streamlit.io> → **New app** → authorise GitHub.
3. Repository `SohanKumarB/Chest-X-ray-Abnormalities-Detection`, branch `main`,
   main file `app.py`.
4. **Deploy.** The first build takes 5–10 minutes because it installs PyTorch.

What makes this work out of the box:

* `requirements.txt` starts with `--extra-index-url https://download.pytorch.org/whl/cpu`,
  so the build takes the CPU wheel instead of ~2 GB of CUDA libraries.
* `runtime.txt` pins `python-3.11`.
* `.streamlit/config.toml` sets the 15 MB upload limit and disables usage stats.
* No secrets are needed.

Watch out for: free apps sleep after periods of inactivity (first request after
that takes ~30 s), and the filesystem is ephemeral — the SQLite scan history
resets on every redeploy or restart (see *Persistence* below).

---

## Option B — Hugging Face Spaces (Docker SDK, free)

1. Create a Space at <https://huggingface.co/new-space> and choose **Docker** →
   *Blank*.
2. Push this repository to the Space (or export it):

   ```bash
   git remote add space https://huggingface.co/spaces/<user>/<space-name>
   git push space HEAD:main
   ```

3. Hugging Face expects the container on port **7860**, which is the Dockerfile
   default. It also embeds the app in an iframe, so relax the two browser
   protections **in the Space settings only**, never in `app.py`:

   | variable | value |
   |---|---|
   | `STREAMLIT_SERVER_ENABLE_CORS` | `false` |
   | `STREAMLIT_SERVER_ENABLE_XSRF_PROTECTION` | `false` |

4. The Space builds the image and serves it at
   `https://huggingface.co/spaces/<user>/<space-name>`.

Outbound calls to `huggingface.co` work from Spaces, so the Stage 1 gate will
use the published DenseNet121 pipeline and download its ~40 MB of files on the
first upload (cached afterwards).

---

## Option C — Render (blueprint included)

`render.yaml` is committed and configures a Docker web service with
`healthCheckPath: /_stcore/health`.

1. <https://dashboard.render.com> → **New** → **Blueprint** → pick this repo.
2. Render reads `render.yaml`, builds the Dockerfile and asks for nothing else.
3. Health checks and `PORT` injection are handled by the blueprint.

The free instance type sleeps; the `starter` plan in `render.yaml` stays warm.
Railway and Fly.io work the same way (Dockerfile + `PORT`).

---

## Option D — Any VM with Docker

```bash
git clone https://github.com/SohanKumarB/Chest-X-ray-Abnormalities-Detection.git
cd Chest-x-ray-Abnormalities-Detection
docker build -t cxr-app .
docker run -d --name cxr --restart unless-stopped -p 8501:8501 -e PORT=8501 cxr-app
curl -fsS http://127.0.0.1:8501/_stcore/health   # -> "ok"
```

Behind nginx, Streamlit needs websocket upgrade headers:

```nginx
server {
    listen 443 ssl;
    server_name cxr.example.com;

    location / {
        proxy_pass http://127.0.0.1:8501;
        proxy_http_version 1.1;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection "upgrade";
        proxy_set_header Host $host;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_read_timeout 3600;
    }
}
```

As a systemd unit instead of Docker:

```ini
[Unit]
Description=CXR abnormality detection
After=network.target

[Service]
User=cxr
WorkingDirectory=/opt/Chest-x-ray-Abnormalities-Detection
Environment=PORT=8501
ExecStart=/opt/Chest-x-ray-Abnormalities-Detection/.venv/bin/streamlit run app.py \
  --server.address=127.0.0.1 --server.port=8501 --server.headless=true
Restart=always

[Install]
WantedBy=multi-user.target
```

---

## Post-deploy verification

Run these against the deployed URL:

| check | expected |
|---|---|
| `GET /_stcore/health` | `200`, body `ok` |
| Upload a real chest X-ray | Stage 1 badge "Valid chest X-ray", then a class or "inconclusive" |
| Upload a phone photo or a screenshot | Stage 1 badge "OOD / Rejected", no classification, no history entry with a class |
| Upload a blank/white PNG | Rejected by the domain gate (the old model used to call it TB) |
| Download PDF report | Opens, contains date, probabilities, reliability line, Grad-CAM overlay |
| Reload the page | App starts again without re-downloading the checkpoint |

If the gate card says *"Offline radiograph screen"* instead of *"Hugging Face
DenseNet121"*, the host cannot reach `huggingface.co` (or `huggingface_hub` is
not installed). That is not a failure — the built-in screen keeps Stage 1
working, and you can force either backend with `PULMOAI_GATE_BACKEND=local|hf`.

## Persistence

Scan history and generated reports are written to
`pulmoai_history.sqlite3` next to `app.py`. On Streamlit Cloud, Render, Hugging
Face Spaces and most container platforms **that path is ephemeral**: history
disappears on redeploy/restart. Options:

* mount a volume at `/app` (keep the checkpoint outside it) and point the app at
  a persistent path, or
* accept the reset (the per-session history still works), or
* swap the SQLite calls for a hosted Postgres if history matters.

## Hardening before exposing this publicly

1. **Add authentication** if the URL is not meant to be public — Streamlit offers
   `st.login` (OIDC) or a simple password gate in `.streamlit/secrets.toml`.
   Do not put credentials in the repository.
2. **Keep the disclaimers** — they are wired into the UI, the PDF and the TXT
   exports; do not strip them when rebranding.
3. **Retrain before quoting any accuracy** — see
   [`MODEL_DIAGNOSIS.md`](MODEL_DIAGNOSIS.md). Deploying the current checkpoint
   is fine for a demo with the reliability guard on, but the Tuberculosis output
   is not trustworthy.
4. **Watch the upload limit** — 15 MB in `.streamlit/config.toml`; raise it only
   if your hosts allow larger request bodies.

## Troubleshooting

| symptom | cause / fix |
|---|---|
| Build killed (exit 137) during pip install | Use the CPU wheel index (already configured) and a host with ≥2 GB build memory |
| `ModuleNotFoundError: streamlit` | Wrong start command; use `streamlit run app.py`, not `python app.py` |
| Blank page behind a proxy | Websocket upgrade headers missing (see the nginx block) |
| "Model checkpoint not found" | `models/efficientnet_b0_best.pth` not copied into the image or excluded by `.dockerignore` |
| Gate always "unavailable" | Outbound network blocked and `PULMOAI_GATE_BACKEND=hf`; switch to `auto`/`local` |
| App restarts on each request | Platform expects `$PORT`; keep the Dockerfile's shell-form `CMD` |
| PDF download fails | ReportLab needs a writable temp dir; check the container user's permissions |
