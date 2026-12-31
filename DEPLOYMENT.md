# Deployment notes

## Local

Follow the setup in [README.md](README.md). Run `streamlit run app.py` from the repository root so the local Chroma path resolves as expected.

## Streamlit Community Cloud

The repository includes `.streamlit/config.toml` and `requirements.txt`, the locations Community Cloud uses for app configuration and dependency installation. Configure `GOOGLE_API_KEY` in the app's deployment secrets. The current code reads environment variables and `.env`; it also reads `st.secrets` for the key when environment variables are absent. Never paste a key into source code or commit `.streamlit/secrets.toml`.

The app's Chroma records are local files under `chroma_db/`. Do not treat this as durable cloud storage: use an external managed vector database and explicit user isolation before relying on deployed records. No public deployment has been performed as part of this project.

## Render

Use a Python web service with the start command `streamlit run app.py --server.address 0.0.0.0 --server.port $PORT`. Store `GOOGLE_API_KEY` in the service's environment settings. If using local Chroma persistence, mount a persistent disk and set `CHROMA_DB_PATH` to a directory beneath its mount path (for example `/var/data/chroma_db`); a disk attached to one service instance does not provide multi-instance scaling or user isolation. No Render service or disk has been created.

## Deployment limits

There is no authentication, authorization, encrypted document storage, or durable conversation database. The app is suitable for controlled demos using non-sensitive sample files, not private multi-user document hosting. Review platform resource limits, model quotas, and current pricing before deploying.
