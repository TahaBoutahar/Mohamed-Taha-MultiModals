# MaintDoc | Mac setup, project walkthrough and teacher demo

[MaintDoc source code](https://github.com/TahaBoutahar/Mohamed-Taha-MultiModals/tree/main/maintdoc)

MaintDoc helps a maintenance technician look up a manual, interpret a photo against that manual, check previous visits and prepare a ticket for a human to review

## Choose where the AI runs

| Choice | Requirements | Processing |
|---|---|---|
| **ollama** — default | Ollama plus the three local models | AI inference stays local with the default localhost settings |
| **openai** | Internet, a personal [OpenAI API key](https://platform.openai.com/api-keys) and API billing | Processed document text, rendered pages, figures, photos, questions and retrieved passages can go to OpenAI |

Discord itself handles messages and uploads with either provider — use only material you have permission to share

**Already installed?** Activate the environment in section 2, run `python launch.py 1` and type `ollama` or `openai` — press Return for the default Ollama

**Switching providers** — restart the dashboards and Discord API with the same provider — index your PDF once per provider — your original index and annotations are preserved separately

The person running the installation chooses the provider — Discord members use that server's provider and billing account — never paste an API key in Discord or commit it to Git

**For a new computer** start at section 1 — the repository contains a sample manual and photo, while the searchable index, accounts and credentials are created on each machine

## 1 — Install once

Use Terminal on macOS — open a new tab with Command + T and keep a separate tab for each running service

If you already have the Desktop project, skip this clone command

```bash
git clone https://github.com/TahaBoutahar/Mohamed-Taha-MultiModals.git "$HOME/Desktop/Mohamed Taha MultiModals"
```

With Homebrew installed, install missing tools only

```bash
brew install python@3.12 tesseract tesseract-lang
```

**Ollama only** — install [Ollama for macOS](https://ollama.com/download/mac) if missing and open the app

```bash
cd "$HOME/Desktop/Mohamed Taha MultiModals/maintdoc"
python3.12 -m venv .venv312
source .venv312/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements_part4.txt
python -m pip check
tesseract --list-langs
```

The Discord requirements include Parts 1 and 3 and the Part 2 annotation interface — look for fra and eng for OCR

For the standalone RAG dashboard only, `python -m pip install -r requirements.txt` is sufficient — neither default provider needs PyTorch, Transformers, SentencePiece or Sentence Transformers

The Discord Docker image uses the same lightweight default dependencies — use the native installation for the optional CLIP profile

### Option A — OpenAI without Ollama

Skip the model downloads and go to section 2 — each time you select OpenAI, the launcher prompts privately for a key unless you have already configured one

[GPT-5.4 mini](https://developers.openai.com/api/docs/models/gpt-5.4-mini) handles text, images and verification — [text-embedding-3-small](https://developers.openai.com/api/docs/guides/embeddings) handles queries and document embeddings — PDF parsing, OCR and index storage stay on your computer

Indexing and answering can each make multiple billable requests — try the sample PDF first and check API usage — an error stops the request without switching providers

For repeat use you can optionally save your own key outside the repository on your private Mac — this command refuses to overwrite an existing file

```bash
python - <<'PY'
from getpass import getpass
from pathlib import Path
import os
path = Path.home() / ".maintdoc-discord" / "openai_api_key"
path.parent.mkdir(mode=0o700, exist_ok=True)
key = getpass("Your OpenAI key (hidden): ").strip()
if not key:
    raise SystemExit("No key entered")
with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w") as out:
    out.write(key)
PY
```

If using that file, set this variable in each dashboard or API tab before launch

```bash
export OPENAI_API_KEY_FILE="$HOME/.maintdoc-discord/openai_api_key"
```

A configured file takes precedence over OPENAI_API_KEY — use `unset OPENAI_API_KEY_FILE OPENAI_API_KEY` to return to the hidden prompt

### Option B — Ollama without an API key

Check available disk space before downloading models

```bash
df -h "$HOME"
ollama list
```

Only pull missing models — allow several GB of space

```bash
ollama pull embeddinggemma:latest
ollama pull qwen2.5:3b
ollama pull qwen2.5vl:7b
```

These commands download pretrained models — no training is involved

## 2 — Start here on the existing Mac

Run this block in each new Terminal tab before the service command

```bash
cd "$HOME/Desktop/Mohamed Taha MultiModals/maintdoc"
source .venv312/bin/activate
python --version
export MAINTDOC_EMBEDDINGS=ollama
```

Check what is already running

```bash
lsof -nP -iTCP:8010 -iTCP:8020 -iTCP:8501 -iTCP:8502 -iTCP:8503 -sTCP:LISTEN
pgrep -fl discord_part4.py
```

For the local provider only, if Ollama is unreachable, open the app — if only the CLI is installed, start `ollama serve` in a separate tab

| Component | Local address or process | Purpose |
|---|---|---|
| Ollama | 127.0.0.1 port 11434 | Text, image and embedding inference |
| Part 1 | http://127.0.0.1:8501 | Index manuals and ask questions |
| Part 2 | http://127.0.0.1:8502 | Optional annotations and evaluation |
| Part 3 | http://127.0.0.1:8503 | Maintenance workflow in Streamlit |
| MCP | http://127.0.0.1:8010/mcp | Maintenance tools |
| API | http://127.0.0.1:8020/health | Discord backend health check |
| Bot | discord_part4.py | Receives slash commands |

Run one copy per service — use the matching access mode for MCP and its client

## 3 — Part 1 | Multimodal RAG

RAG means retrieval augmented generation — search the manual first, then ask the model to answer using the passages it found

After the section 2 block, run

```bash
MAINTDOC_ACCESS=local python launch.py 1
```

Select the provider in Terminal or specify it directly with `python launch.py 1 --provider openai` or `python launch.py 1 --provider ollama`

The sidebar shows the active provider — MAINTDOC_ACCESS controls who can sign in, independently of the AI provider

Open [Part 1](http://127.0.0.1:8501)

1. In **Bibliothèque**, check whether HX100-demo is already available — if so, select it and skip indexing
2. Open **Ajouter des manuels** and choose `demo_hx100/HX100-demo.pdf`
3. Enter **HX-100** as the family, **1** as the version and **demo** as the group
4. Enable OCR if French and English Tesseract data are installed, then choose **Indexer les documents**
5. Select the manual and enter **Que signifie le voyant orange ?**
6. Click **Rechercher** and use **Afficher la page originale** to check the citation
7. Attach `demo_hx100/panneau.png` under **Photographie facultative** and repeat with **Que vois-tu sur la photo et que signifie ce voyant ?**

Expected for this fictional simulator — the orange indicator corresponds to F12 and a filter to check, with a quotation from page 1

Try **Quelle est la pression maximale autorisée ?** as a negative test — the demo manual does not establish a pressure limit, so a numerical answer would fail the test

### What the code does

| Function | What to explain |
|---|---|
| parse in part1/parse_v2.py | PyMuPDF reads pages and figures, pdfplumber extracts tables, Tesseract reads scans and LlamaIndex splits text |
| ingest in part1/rag_v2.py | Builds records with text, page, type, images and searchable vectors |
| Models.describe | Qwen-VL or GPT-5.4 mini describes indexed images |
| Models.embed_texts | EmbeddingGemma or text-embedding-3-small turns text into numerical vectors so related passages can be found |
| library.save | Saves source data and vectors locally in ~/.maintdoc/library.sqlite3 |
| retrieve_candidates | Scores text and visual candidates, using OCR on the query photo when available in local mode |
| retrieve | Combines semantic similarity and keyword matches in local mode, keeping up to five pieces of evidence |
| answer | Reads the photo when present, drafts a claim, checks the exact quotation while tolerating PDF line breaks and asks for a second review |

**Important for the teacher** — the default version uses SQLite and NumPy similarity scoring, with Ollama embeddings and image descriptions — the original PostgreSQL and PGVector requirement remains a difference from this implementation

For the optional CLIP profile only, install the extra libraries first

```bash
python -m pip install -r requirements_clip.txt
python -m pip check
```

With the Ollama provider, the alternate profile uses MiniLM, CLIP, BLIP and a cross-encoder — set `export MAINTDOC_EMBEDDINGS=clip` before starting the relevant apps and API, then reindex the documents for that profile — this needs additional model downloads

Return to the existing demo with `export MAINTDOC_EMBEDDINGS=ollama` and restart the affected apps — each profile has a separate index revision

## 4 — Part 2 | Fine-tuning and evaluation

### Results on 100 held-out questions

Fine-tuning improved first-place ranking from **44 to 57 out of 100** for the multilingual cross-encoder — MaintDoc’s default search ranked the preferred answer first **80 times**, so the trained model remains an option in Part 2

| Method | First place | Recall@5 | nDCG@5 | MRR@10 |
|---|---:|---:|---:|---:|
| EmbeddingGemma | 78% | 95% | 0.8740 | 0.8499 |
| MaintDoc default | 80% | 94% | 0.8744 | 0.8556 |
| Original cross-encoder | 44% | 79% | 0.6319 | 0.5900 |
| Fine-tuned cross-encoder | 57% | 82% | 0.7008 | 0.6728 |

**How to read the results** — each method ranked the same 18 candidates per question from an English [Mechanics Stack Exchange dataset](https://huggingface.co/datasets/flax-sentence-embeddings/stackexchange_titlebody_best_voted_answer_jsonl) — the reference was the top-voted answer — these scores measure retrieval, not the accuracy of generated answers, French manuals or photo interpretation

We used 800 training pairs, 100 validation pairs and 100 test pairs — the model learned from community votes and automatically selected competing answers, independently of the technician annotation workflow

| Checkpoint | Training loss | Validation loss |
|---|---:|---:|
| Before training | — | 0.5213 |
| Epoch 1 | 0.6179 | 0.4246 |
| Epoch 2 selected | 0.5228 | 0.3870 |

We selected epoch 2 by validation loss before evaluating the test questions — 7,246,081 parameters in the last four transformer layers and ranking head were trained

[Training configuration](results/mechanics/run.json) · [Split indices](results/mechanics/splits.json) · [Test ranks and metrics](results/mechanics/evaluation.json) · [Source and license information](results/mechanics/NOTICE.md)

### Download the trained checkpoint without retraining

If **Mechanics** already appears in the local Part 2 sidebar, skip the download — otherwise run these commands from the maintdoc folder with the Python environment active

```bash
(
  set -e
  dest="${MAINTDOC_DATA:-$HOME/.maintdoc}/part2/mechanics"
  if [ -e "$dest/run-20270102-092225" ]; then
    echo "Checkpoint folder already exists, leaving it unchanged"
    exit 0
  fi
  tmp=$(mktemp -d)
  checksums="$PWD/results/mechanics/SHA256SUMS"
  curl -fL 'https://github.com/TahaBoutahar/Mohamed-Taha-MultiModals/releases/download/mechanics-v1/maintdoc-mechanics-v1.tar.gz' -o "$tmp/maintdoc-mechanics-v1.tar.gz"
  (cd "$tmp" && shasum -a 256 -c "$checksums")
  mkdir -p "$dest"
  tar -xzf "$tmp/maintdoc-mechanics-v1.tar.gz" -C "$dest"
  echo "Checkpoint installed — temporary download in $tmp"
)
```

[GitHub Release](https://github.com/TahaBoutahar/Mohamed-Taha-MultiModals/releases/tag/mechanics-v1) · [Archive checksum](results/mechanics/SHA256SUMS)

To test the model, install the Part 2 dependencies below, open the dashboard and choose **Mechanics** — select a manual indexed in Part 1 and ask a question under **Essayer le modèle adapté sur vos manuels**

### Annotate your own manuals and evaluate a new model

The local **Mechanics** screen appears when an evaluated external checkpoint is available — choose **Manuels annotés** for the independent human review workflow

The [Mechanics evaluation](Mechanics-results.md) documents the completed experiment, its limitations and how to reproduce it — weights and training data stay outside Git

The annotation screen works with the default install

Only when you need to train, evaluate or test a saved ranker, install these extras in the same virtual environment and reopen Part 2

```bash
python -m pip install -r requirements_part2.txt
python -m pip check
```

Installing the extras does not start training

This part adapts a multilingual cross-encoder called `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` — it learns which retrieved passage should appear first while the text and vision models stay unchanged

To open only the workshop after section 2

```bash
MAINTDOC_ACCESS=local python launch.py 2
```

Opening [Part 2](http://127.0.0.1:8502) does not start training

1. Choose **Manuels annotés** if the corpus selector appears, enter a reviewer ID and select **Annoter**
2. Use separate manuals for train, validation and test — one demo PDF cannot fill all three partitions
3. Pick the partition and manuals, enter a question and click **Proposer des extraits**
4. Mark a passage that answers the question as positive and a plausible but incorrect one as negative — for an orange indicator question, compare an orange F12 row against a blue S02 row if both appear separately
5. Review and save the pair — keep each source manual in one partition only
6. Collect 800 to 1,500 verified pairs in total for the full protocol — the small trial option is exploratory and still requires all three partitions

**Only when ready later** — choose **Entraîner**, select the number of epochs and click **Démarrer l’entraînement** — the default is two epochs and validation selects the best checkpoint

The `pair_loss` function penalizes the model when the incorrect passage scores above the correct one — `train` updates the weights and `compare` evaluates the ranking methods

Under **Évaluer**, calculate and export the metrics

| Metric | Meaning |
|---|---|
| Recall@5 | How often the annotated answer appears in the first five results |
| MRR@10 | Rewards putting it near the top of the first ten |
| nDCG@5 | Gives more credit to better positions within the first five |

Use **Tester le modèle** to test the saved ranker — the current Discord workflow does not automatically load the Part 2 checkpoint

## 5 — Part 3 | LangGraph and MCP in Streamlit

Use this local route for a standalone teacher demo — for Discord go directly to section 6

After section 2 in a new tab start the local MCP server only if port 8010 is free

```bash
MAINTDOC_ACCESS=local python mcp_part3.py
```

After section 2 in another tab start the maintenance dashboard

```bash
MAINTDOC_ACCESS=local python launch.py 3
```

Open [Part 3](http://127.0.0.1:8503), select HX-100 and its manual, then attach the panel photo and ask

> Que signifie le voyant orange ? Consulte les dernières interventions et prépare un ticket de vérification

Click **Traiter la demande** — check the quotation, history, existing tickets and draft — choose **Annuler le brouillon** for a demonstration without creating a ticket

**If you intend to create a test ticket**, review the exact equipment, title and description, tick the confirmation and select **Approuver et créer le ticket** — verify the result in the open tickets list

### How the workflow works

- LangChain wraps document retrieval as a tool
- The `plan` function chooses actions using keywords and explicit selections
- LangGraph carries the request through access checks, search, MCP reads, answer verification, draft and human review
- MCP means Model Context Protocol — the server exposes tools over Streamable HTTP
- `get_equipment_history` reads the last five authorized interventions
- `get_open_tickets` lists outstanding tickets
- `create_ticket` requires approval tied to the reviewed content
- The workflow stops if the draft is rejected — history and tickets are demonstration data and no machine is controlled

## 6 — Part 4 | Connect Discord

### First setup on a new computer

Skip account creation if your bot and private files already exist

1. In the [Discord Developer Portal](https://discord.com/developers/applications), create or select MaintDoc and open the bot settings
2. Install the app on your server with bot and applications.commands scopes — allow the necessary channel access, messages and attachments without granting administrator rights
3. Enable Developer Mode in Discord and copy the server ID and your own numeric user ID separately
4. After the section 2 block run the configuration wizard

```bash
python configure_discord.py
```

Enter the bot token only at the hidden prompt — choose a named technician account such as your email, your Discord user ID, group `demo`, equipment `HX-100,PX-200` and your choice for ticket creation

The wizard preserves existing profiles — the private files are stored outside Git in `~/.maintdoc-discord/` and `~/.maintdoc/maintenance/users.json`

If a bot token was shared in chat and has not already been replaced, reset it in the Developer Portal, then replace the local token before restarting the bot — the wizard skips existing token files

For an existing setup, this optional replacement command prompts privately and does not display the token

```bash
python - <<'PY'
from getpass import getpass
from pathlib import Path
path = Path.home() / ".maintdoc-discord" / "discord_token"
token = getpass("New Discord bot token: ").strip()
if not path.is_file() or len(token) < 32 or not token.isascii():
    raise SystemExit("Check the existing file and token")
path.chmod(0o600)
path.write_text(token, encoding="utf-8")
PY
```

### Daily Discord startup

If the local demo MCP server from section 5 is running, stop that copy first — both modes use port 8010

Use three tabs with Command + T — repeat the section 2 block in each, then run the matching block below — replace YOUR_SERVER_ID in both tabs with your numeric Discord server ID

**Tab A — MCP with named profiles**

```bash
MAINTDOC_ACCESS=oidc python mcp_part3.py
```

**Tab B — FastAPI**

```bash
export MAINTDOC_ACCESS=oidc
export DISCORD_GUILD_ID=YOUR_SERVER_ID
export MAINTDOC_API_KEY_FILE="$HOME/.maintdoc-discord/api_key"
python launch.py api
```

Select the same provider as Part 1 in Tab B — only the API needs the OpenAI credential for Discord — wait for startup

**Tab C — health check and Discord bot**

```bash
curl -fsS http://127.0.0.1:8020/health
export MAINTDOC_ACCESS=oidc
export DISCORD_GUILD_ID=YOUR_SERVER_ID
export MAINTDOC_API_KEY_FILE="$HOME/.maintdoc-discord/api_key"
export DISCORD_BOT_TOKEN_FILE="$HOME/.maintdoc-discord/discord_token"
python discord_part4.py
```

Expect the API status to be ok — the bot may be quiet in Terminal, so check its online status and use /equipements

MAINTDOC_API_KEY_FILE holds a private key generated by the wizard for bot communication, separate from the OpenAI key — the server ID, user ID and app ID cannot substitute for that key

Discord verifies the configured server and maps your Discord user ID to a named local profile — the oidc setting selects named profiles here — browser OIDC login is a separate Streamlit feature

## 7 — Live Discord test with the photo

1. On your server, use **/equipements** first — copy the exact authorized value **HX-100**
2. Type **/question** and select the MaintDoc command
3. Fill **equipement** with **HX-100** and **demande** with **Que vois-tu sur cette photo et que signifie le voyant orange ?**
4. Select the optional **photo** field inside the command — use Tab to move between fields or click the option
5. In the Mac file picker press Command + Shift + G and paste the folder path below

```text
~/Desktop/Mohamed Taha MultiModals/maintdoc/demo_hx100/
```

6. Choose **panneau.png**, confirm the image is attached to the photo field, then press Return
7. Check for **Observation à confirmer**, visible panel text such as F12 FILTRE and an answer citing **HX100-demo.pdf**, version 1, page 1

The uploaded photo should be a JPG or PNG up to 8 MB and 24 megapixels — the demo is fictional and the filter explanation is specific to its manual

| Command | What to verify |
|---|---|
| /equipements | Your authorized machines |
| /question | Answer and supporting quotation, plus observation if a photo is attached |
| /historique | Previous interventions for the selected machine |
| /tickets | Open tickets |
| /ticket | Draft with equipment and description — cancel to avoid creating a ticket |

**Success check** — verify the observation and page citation together, since a correct text answer alone cannot prove that the photo was processed

### Diagnose the exact access message

**Accès refusé à cet équipement** means that during a photo request the bot could not find the entered equipment in the authorized list before reading the image — check /equipements, use the exact uppercase code with a normal hyphen, then retry

If the code is missing, verify the authorized account and profile with the administrator — do not add permissions just to make a test pass

**Accès refusé ou validation expirée** is a more general API refusal — check the server ID, Discord user mapping, named profile mode on both API and MCP and whether the ticket approval expired

**Les sources ne permettent pas de confirmer une réponse** means there was no verified answer — check that the manual is indexed, your profile includes its group and the API uses the same embedding profile as Part 1

## 8 — Optional web login and Docker deployment

For individual demonstrations keep the web apps on localhost — to enable named Streamlit login, copy the supplied template once

```bash
cp -n .streamlit/secrets.example.toml .streamlit/secrets.toml
```

Set the OIDC provider metadata URL, client ID, client secret and random cookie secret privately — configure the callback URL for the actual port, map verified email addresses to document groups and give indexing rights only to the intended users

For Part 3 the verified email must also match the named maintenance profile — start MCP in named mode and use `MAINTDOC_ACCESS=oidc` for the web app — the template callback uses port 8501, so update the app and provider registration together if changing ports

The optional Docker Compose setup runs MCP, API and bot — it needs accessible data and private credentials, plus either host Ollama or the OpenAI overlay

```bash
cp -n discord.env.example discord.env
id -u
id -g
```

Fill the private discord.env file with the server ID, absolute paths to the existing data directory, writable model cache and private secret directory, plus the matching user and group IDs — stop the native bot stack before using Docker

**Ollama** — verify Docker can reach Ollama on the host

```bash
docker compose --env-file discord.env -f compose.discord.yaml config --quiet
docker compose --env-file discord.env -f compose.discord.yaml up -d --build
docker compose --env-file discord.env -f compose.discord.yaml ps
```

To stop that stack

```bash
docker compose --env-file discord.env -f compose.discord.yaml down
```

**OpenAI instead** — create the private key file from section 1 and set MAINTDOC_SECRET_DIR in discord.env to its parent directory alongside the bot secrets — only the API container receives the OpenAI key

```bash
docker compose --env-file discord.env -f compose.discord.yaml -f compose.openai.yaml config --quiet
docker compose --env-file discord.env -f compose.discord.yaml -f compose.openai.yaml up -d --build
docker compose --env-file discord.env -f compose.discord.yaml -f compose.openai.yaml ps
```

Use the same pair of Compose files with `down` when finished

**Direct launches without launch.py** — set `MAINTDOC_PROVIDER=openai` and configure OPENAI_API_KEY_FILE or OPENAI_API_KEY in the dashboard or backend environment only — when unset, the provider defaults to Ollama

## 9 — Tests and troubleshooting

After section 2, run the unit tests without training

```bash
python -m unittest test_part1 test_part2 test_part3 test_part4 test_providers
```

Unit tests exercise logic — use the manual and Discord steps above to verify real model answers and live delivery

| Problem | What to check |
|---|---|
| No module named maintdoc.part4 | Start inside the outer maintdoc folder containing discord_part4.py and activate .venv312 |
| Address already in use | Check the listener with section 2 and reuse it if it belongs to the correct service and mode |
| OCR missing | Check tesseract --list-langs for fra and eng or temporarily disable OCR for a selectable-text PDF |
| No indexed manual | Confirm demo group, embedding profile and data location |
| OpenAI error | Check 401 for an invalid key, 403 for project access and 429 for billing or rate limits |
| Empty library after switching | Index the PDF with the selected provider and match the dashboard and API choices |
| Local model unavailable | Check ollama list and pull only missing models |
| Slow photo reply | Try the supplied PNG, check free memory and keep only one request active |
| No Discord commands | Check installation on the correct server, configured guild ID, running bot process and app permissions |

To stop a foreground service on Mac, use Command + W on its dedicated Terminal tab and confirm termination if prompted — avoid closing unrelated tabs

## 10 — Three-minute teacher demonstration

**First minute — evidence**

Open Part 1, show the sample PDF and ask about the orange light — compare the quotation with page 1 and show the photo as a separate source of observations

**Second minute — workflow**

Open Part 3 or use Discord — retrieve history, check existing tickets and prepare a draft — cancel it to demonstrate human control

**Third minute — evaluation and limits**

Explain how positive and negative passages teach a ranker — identify the separate validation and test sets — compare the original and adapted rankers against the default search using the measured results

### Short explanation in French

> MaintDoc est un assistant documentaire destiné aux techniciens de maintenance
>
> On peut choisir Ollama sur la machine ou OpenAI avec une clé personnelle — ce choix détermine où les documents et les photos sont traités
>
> Quand on ajoute un manuel, le système extrait les textes, les tableaux et les images, puis construit un index local
>
> Quand le technicien pose une question avec une photo, le modèle de vision relève les inscriptions visibles et le moteur de recherche retrouve les extraits pertinents
>
> Sur notre simulateur HX-100, la photo montre le code F12 et le manuel indique que le filtre est à vérifier — la réponse cite la page pour permettre au technicien de contrôler cette interprétation
>
> LangGraph organise les étapes et MCP donne accès à l’historique et aux tickets — la création exige une validation humaine
>
> Le réentraînement sur Mechanics a fait passer le nombre de bonnes réponses classées en tête de 44 à 57 sur 100 — la recherche par défaut reste meilleure avec 80 sur 100 — les votes de la communauté ne remplacent pas une validation technique
>
> Le système ne pilote aucune machine et le technicien reste responsable de la décision
