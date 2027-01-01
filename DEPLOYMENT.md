# Deployment notes

## Local

Follow the setup in [README.md](README.md). Run `streamlit run app.py` from the repository root so the local Chroma path resolves as expected.

## Streamlit Community Cloud

The public demo is deployed from `main` with `app.py` as the entry point and Python 3.13:

**URL:** <https://intelliassist-ai-c6xpue7x4hmzslynvnbl37.streamlit.app/>

The repository includes `.streamlit/config.toml` and `requirements.txt`, which Community Cloud uses for app configuration and dependency installation. To enable Gemini features:

1. Open the app in the [Streamlit Community Cloud workspace](https://share.streamlit.io/).
2. Select the app, then open **Manage app → Settings → Secrets**.
3. Add this TOML entry, replacing the placeholder locally in the private settings field:

   ```toml
   GOOGLE_API_KEY = "your_google_api_key"
   ```

4. Save the setting and allow the app to restart. Never put the key in chat, source code, `.env` committed to GitHub, or `.streamlit/secrets.toml` committed to GitHub.

Community Cloud installs the dependencies from `requirements.txt`. The app was verified to start with Python 3.13. Synthetic PDF, TXT, and DOCX uploads were extracted, and ChromaDB reported storing the resulting chunks. A hosted search smoke test exposed a Chroma `count(where=...)` `TypeError`; this was fixed in commit `b201e0d`. The exact-phrase issue was reproduced after raising the cosine cutoff to `0.75`: the complete document text retrieved at distance `0.0000`, but the contained sentence was initially filtered. Commit `6c0a966` added a narrow literal-match fallback while preserving the distance cutoff for other candidates. After Community Cloud reported updating the app from `main`, the same sentence query returned the correct `sample.txt` passage and source card at distance `0.6801`. Scoped retrieval also returned the selected document. Conversation switching and TXT/PDF downloads were exercised with synthetic chat text.

The Streamlit Secrets editor was inspected using presence checks only; it has neither a `GOOGLE_API_KEY` nor a retrieval-threshold override. The hosted chat, summary, and insights flows therefore cannot complete Gemini generation yet. The chat path recorded a synthetic question and displayed a handled `ValueError` when generation reached the missing-key check; no answer or citations were produced. Summary and document analysis showed a clear missing-credentials message. Local smoke tests with the configured Gemini key completed answer generation with source references, summarisation, and document insights. These local results do not verify hosted Gemini calls. Add the key using the private steps above, then retest those three hosted workflows.

### Storage, limits, and redeployment

The app's Chroma records are local files under `chroma_db/`. Community Cloud does not provide durable storage for this local database: records and uploaded files can be lost when the app sleeps, restarts, or rebuilds. Conversation state is session-only as well. Use non-sensitive demo documents, and re-upload/re-index after a reset. Do not use this as a private multi-user service.

The app is connected to the GitHub `main` branch. Pushing a commit to `main` triggers a Community Cloud rebuild/redeploy. You can also use **Manage app → Reboot app** for a restart without a code change. Check the app page and deployment logs in the workspace if a rebuild fails. Community Cloud provides a `*.streamlit.app` subdomain; it does not connect an external custom domain. The generated app subdomain can be renamed if an available name is found in app settings.

## Render

Use a Python web service with the start command `streamlit run app.py --server.address 0.0.0.0 --server.port $PORT`. Store `GOOGLE_API_KEY` in the service's environment settings. If using local Chroma persistence, mount a persistent disk and set `CHROMA_DB_PATH` to a directory beneath its mount path (for example `/var/data/chroma_db`); a disk attached to one service instance does not provide multi-instance scaling or user isolation. No Render service or disk has been created.

## Deployment limits

There is no authentication, authorization, encrypted document storage, or durable conversation database. The app is suitable for controlled demos using non-sensitive sample files, not private multi-user document hosting. The sentence-transformer model and ChromaDB need memory and startup time on the free Community Cloud runtime; monitor resource and deployment logs. Gemini calls require a valid key, available model, network access, and quota. Community Cloud limits and availability can change, so review the current platform documentation before relying on the service.
