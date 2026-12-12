# Deploying on Vercel (one repo, frontend + backend)

Everything the browser talks to runs on Vercel from this single GitHub repo:

| Piece | Where | Files |
|---|---|---|
| Web UI (static) | Vercel static output | `web/` |
| `POST /api/chat` | Vercel Python function: retrieval (RAG) runs here, then it calls the model | `api/chat.py`, `rag/webchat.py` |
| `GET/POST /api/instance` | Vercel Python function: EC2 status, password-protected start/stop | `api/instance.py`, `rag/ec2ctl.py` |
| Qwen3-4B (LoRA) generation | Your EC2 instance (llama.cpp server on port 8080), unchanged | n/a |

Vercel cannot host the 4B model, so the EC2 instance stays. The Start/Stop switch in the UI is what saves you money: switch it off when you are not using it.

## Run everything locally (Windows)

Double-click `run_local.bat`. It creates a virtual environment, installs `requirements.txt`, reads `.env.local`, and serves the UI and both API functions at http://localhost:3000. With `DEBUG_ERRORS=1` the chat box shows the real reason for a failure (for example a missing index or an AWS permission error). Keep `.env.local` out of Git: the bat adds it to `.gitignore`. On Vercel, enter the same values in the dashboard; `.env.local` is not used there.

## 1. Files to delete or rename in your project

Delete (replaced by the files in this update):

- `frontend/` (old Vite UI)
- `api/server.py` and `api/__init__.py` (old FastAPI server; Vercel would try to deploy them)
- `Dockerfile.api`, `requirements-api.txt`, `deployment/oracle/` (Oracle plan)
- Optional now: `aws_chat_app.py`, `start_vedic_chat.bat` (local UI; the web app replaces it)

`requirements.txt` is replaced by a small file with only the runtime packages (numpy, pyyaml, boto3). Vercel installs the root `requirements.txt`, so your old training list moved to `requirements-ingest.txt` (same content). Use that one for local ingestion.

## 2. The index must be NumPy/hash based

The function has no GPU and no sentence-transformers. Open `data/index/embed_meta.json`: it must say `"backend": "hash"`. If it says `"st"`, rebuild:

```
python -m rag.embed --backend hash
python -m rag.index --backend numpy
```

Commit `data/index/` (except `faiss.index`, which is not used and is excluded from the function). Also needed at runtime: `data/structured/metadata/aliases.json`, `data/structured/verses/hinglish_mantras.jsonl`, `configs/rag.yaml`.

## 3. AWS side (one-time)

**a) IAM user for Vercel**, with only this policy (replace the account id and instance id):

```json
{
  "Version": "2012-10-17",
  "Statement": [
    { "Effect": "Allow", "Action": "ec2:DescribeInstances", "Resource": "*" },
    { "Effect": "Allow", "Action": ["ec2:StartInstances", "ec2:StopInstances"],
      "Resource": "arn:aws:ec2:ap-southeast-2:<ACCOUNT_ID>:instance/<INSTANCE_ID>" }
  ]
}
```

Create an access key for that user. If your AWS project does not allow creating IAM users, tell me what it does allow and I will adapt this.

**b) Protect the model server.** Vercel has no fixed outbound IP, so port 8080 has to be reachable from the internet. Start llama.cpp with a key so only your function can use it:

```
llama-server ... --host 0.0.0.0 --port 8080 --api-key <LONG_RANDOM_KEY>
```

Open inbound TCP 8080 in the instance's security group. (`/health` stays open without the key; everything else needs it.) The key travels over plain HTTP; if you later want that encrypted, put Caddy with a domain in front of 8080.

**c)** llama-server must start by itself when the instance boots (systemd service), otherwise the UI will show "model loading" forever after Start.

## 4. GitHub

Keep large/raw material out of the repo. Append to `.gitignore`:

```
library/
data/raw/
data/cleaned/
data/datasets/
data/summaries/
data/structured/chunks/
data/structured/parents/
data/index/faiss.index
models/**/*.safetensors
models/**/*.gguf
models/base_model/
node_modules/
.env
.vercel/
```

(GitHub rejects files over 100 MB; the LoRA weights are 132 MB. They live on the EC2 instance, not here.)

## 5. Vercel project

1. Import the GitHub repo. Root Directory: the repo root. Framework Preset: **Other**. Everything else comes from `vercel.json` (output directory `web`, 300 s limit on `/api/chat`).
2. Add these Environment Variables (Production):

| Name | Value |
|---|---|
| `INSTANCE_PASSWORD` | the start/stop password |
| `EC2_ACCESS_KEY_ID` | access key id of the IAM user above |
| `EC2_SECRET_ACCESS_KEY` | its secret |
| `EC2_REGION` | `ap-southeast-2` |
| `EC2_INSTANCE_ID` | your instance id |
| `LLM_API_KEY` | the `--api-key` you gave llama-server |

Optional: `LLM_PORT` (default 8080), `LLM_MODEL_NAME` (default `vedic-ayurveda-qwen3-4b`), `LLM_TIMEOUT_S` (default 240).

3. Deploy. Then check: open the site, the top bar should show the instance state; switch it on, enter the password, wait for "Instance on · ready", ask a question.

## Things to know

- **Password strength.** A 6-digit password has only a million combinations and the endpoint is public. The function delays wrong guesses by 1.5 s, but add a Vercel Firewall rate-limit rule for `/api/instance` (or use a longer password) before sharing the link widely.
- **First question after a cold start is slower** (the function loads the index, 75 MB by your estimate). Later questions reuse it.
- **Function memory.** Hobby functions get 2 GB. If `/api/chat` dies with an out-of-memory error in the logs, the index is bigger than expected; tell me its file sizes.
- **Replies are not streamed.** The model is on CPU, so a long answer can take a minute or more; the UI shows a progress message.
- **Chats are stored in the browser (localStorage)**, not on a server. Clearing site data removes them.
- If the build complains about the root `app.py` (the Gradio UI), rename it to `gradio_app.py`.
