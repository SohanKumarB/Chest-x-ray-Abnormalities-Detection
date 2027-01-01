# Deployment runbook

The app is a single Streamlit process with no API keys, no database server and no
GPU requirement. Everything it needs is in the repository:

| item | size | note |
|---|---|---|
| `models/efficientnet_b0_best.pth` | 16 MB | committed; the app refuses to classify without it |
| Python deps | ~1.2 GB installed | dominated by CPU-only PyTorch |
| CPU at inference | ~1 core | one image ≈ 0.1–0.5 s including Grad-CAM |
| RAM at runtime | ~600 MB–1 GB | EfficientNet-B0 + Streamlit + matplotlib |

**The chosen target is Option A (Streamlit Community Cloud, public app, optional
local accounts, ephemeral history).** The other options are kept for reference and
for moving later.

---

## Option A — Streamlit Community Cloud  ✅ *chosen setup*

Public app, **no login required** (accounts are optional — they only decide
whether your scan history persists), ephemeral history. Community Cloud builds
straight from GitHub: every push to the deployed branch redeploys, and a change to
`requirements.txt` triggers a dependency reinstall.

### Deploy

1. Merge this branch to `main` (or deploy the branch directly — Community Cloud
   lets you pick any branch).
2. Sign in at <https://share.streamlit.io> → **Create app** → *"Yup, I have an app"*.
3. Fill in:

   | field | value |
   |---|---|
   | Repository | `SohanKumarB/Chest-X-ray-Abnormalities-Detection` |
   | Branch | `main` |
   | Main file path | `app.py` |
   | App URL | any subdomain you like |

4. Open **Advanced settings** → **Python version: 3.11** (or 3.12). This is the
   only place the version can be set — Community Cloud ignores `runtime.txt`
   and `.python-version`, and the platform default moves forward over time
   (3.12 today, newer later). Pick 3.11/3.12: PyTorch wheels lag the newest
   Python release.
5. Deploy. The first build takes 5–10 minutes (PyTorch is ~200 MB to download);
   later pushes only reinstall when requirements change.

No secrets are required. The optional ones are in *Configure the app* below.

### Platform facts that affect this app

| fact | consequence here |
|---|---|
| 0.078–2 CPU cores, **690 MB–2.7 GB RAM**, 50 GB storage | EfficientNet-B0 + Streamlit idles around 600 MB–1 GB, so it fits, but not with several sessions loading images at once |
| Sleeps after **12 h with no traffic**; a visitor must click *"Yes, get this app back up!"* | First visitor after a quiet night waits ~30 s. There is no setting to disable it |
| **Ephemeral filesystem** | `pulmoai_history.sqlite3` holds both the accounts and the owner-scoped scan history, and it resets on every reboot/redeploy (accepted). A reset **signs everyone out** and empties stored history; guests are unaffected because they never persist anything. The Hugging Face gate cache is also lost, so it re-downloads ~40 MB on the first upload after a reboot |
| Runs in **US** only, public URL, no forced auth | Anyone with the link can upload images — the reliability guard and disclaimers are what protect the demo. Optional local accounts isolate scan history per visitor; they do not restrict access |
| `enableXsrfProtection` is forced on by the platform | Matches this repo's `.streamlit/config.toml`; nothing to change |
| No environment-variable UI, only **Secrets** | Use the `[pulmoai]` secrets table below |

### Configure the app (optional)

The app turns every key in the `[pulmoai]` secrets table into a `PULMOAI_*`
environment variable before it imports the gate and the reliability guard.
Paste this into **Advanced settings → Secrets** (or *Settings → Secrets* later):

```toml
[pulmoai]
gate_backend = "local"      # skip the 40 MB Hugging Face download after each reboot
confidence_floor = "0.60"   # below this top score the result is "inconclusive"
entropy_ceiling = "0.85"    # above this flatness the result is "inconclusive"
```

Leave the block out to keep the default (`auto`): the Stage 1 gate then uses the
Hugging Face DenseNet121 pipeline, because `huggingface.co` is reachable from
Community Cloud. That is the stronger screen, at the cost of a one-time ~40 MB
download per app reboot and a slower first upload (20–60 s). With
`gate_backend = "local"` the built-in radiograph screen answers instantly and
the app downloads nothing.

Changing secrets requires a **Reboot** from *Manage app* to take effect.

### Troubleshooting on Community Cloud

| symptom | fix |
|---|---|
| Build fails on the `--extra-index-url` line in `requirements.txt` | Delete that first line; PyTorch then comes from PyPI (larger, slower to install, still works) |
| Build fails with *"No matching distribution found for torch"* | The Python version picked in Advanced settings is too new for the torch wheels; redeploy with 3.11 |
| *"🤯 This app has gone over its resource limits"* or *"😦 Oh no"* | Open *Manage app* → **Reboot**. Usually caused by concurrent sessions; consider `gate_backend = "local"` to save memory |
| First upload hangs 20–60 s | The Hugging Face gate is downloading its files. Expected once per reboot |
| Gate card says *"Offline radiograph screen"* on Cloud | The Hub was unreachable at that moment, or `gate_backend = "local"` is in secrets |
| History disappears | Expected: the filesystem is ephemeral (see the table above) |
| Everyone is signed out after a reboot | Same cause: the `users` table lives in that ephemeral SQLite file. Accounts are demo-grade, so this is by design |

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

## Persistence and accounts

`pulmoai_history.sqlite3` next to `app.py` (override with `PULMOAI_HISTORY_DB`)
holds two things:

* `users` — one row per optional account (username, PBKDF2-SHA256 hash, salt);
* `analyses` — saved scans and PDF reports, each tagged with the owning
  `user_key` (`local:<username>` or `oidc:<email>`). Reads, deletes and clears all
  filter on that key, so accounts cannot see each other's scans. Rows without an
  owner are invisible to every viewer.

On Streamlit Cloud, Render, Hugging Face Spaces and most container platforms
**that path is ephemeral**: on redeploy/restart the history is lost *and every
account is signed out* (they would have to sign up again). Visitors who never
signed in are unaffected — their history only ever lived in the browser session.
Options:

* accept the reset (the public demo path, and what this deployment does), or
* mount a volume at `/app` (keep the checkpoint outside it) and point
  `PULMOAI_HISTORY_DB` at a persistent path, or
* swap the storage layer in `accounts.py` for a hosted Postgres if durable
  accounts matter.

Do not put a real password database behind a public demo URL: local accounts are
there to keep scan history private between visitors, not to protect a service.
For a real deployment use Streamlit's OIDC login (`st.login`) or an external
identity provider in front of the app.

## Hardening before exposing this publicly

1. **Decide who may use the URL.** The app is public by design; its local
   accounts only scope history. If the URL is not meant to be public, add
   Streamlit `st.login` (OIDC) — already supported through the sidebar — or a
   password gate in `.streamlit/secrets.toml`. Do not put credentials in the
   repository.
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
