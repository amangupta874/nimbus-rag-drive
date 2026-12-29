# Google Drive Setup Guide

This guide connects Nimbus RAG to a real Google Drive folder using either a **Service Account** (recommended for servers/Docker) or **OAuth 2.0** (quickest for personal Google Drive testing).

## 1. Prepare the Test Folder

1. In Google Drive, create a folder named **`Nimbus_RAG_Test`**.
2. Upload the contents of `nimbus_sample_data/drive_upload/`, keeping all subfolders (`Policies/`, `HR/`, `SOPs/`, `Archive/`, `Restricted/`, `Edge_Cases/`).
3. Convert the two `.docx` files into native Google Docs to exercise Google Docs export:
   - Open `Policies/Compliance_Policy.docx` → **File → Save as Google Docs** → delete the original `.docx`.
   - Open `HR/Leave_Policy.docx` → **File → Save as Google Docs** → delete the original `.docx`.
4. Copy the folder ID from the Drive URL:
   ```
   https://drive.google.com/drive/folders/<THIS_IS_YOUR_GDRIVE_FOLDER_ID>
   ```

## 2. Option A — Service Account (Recommended)

1. Go to [Google Cloud Console](https://console.cloud.google.com/) → create or select a project.
2. Enable **Google Drive API** (`APIs & Services → Library → Google Drive API → Enable`).
3. Create a Service Account (`IAM & Admin → Service Accounts → Create Service Account`).
4. On the service account's **Keys** tab → **Add Key → Create new key → JSON** and save it as:
   ```
   ./credentials/service_account.json
   ```
5. Share your `Nimbus_RAG_Test` folder in Google Drive with the service account's email (`...@...iam.gserviceaccount.com`) as **Viewer**.
6. Configure `.env`:
   ```env
   CONNECTOR_TYPE=gdrive
   GDRIVE_AUTH_MODE=service_account
   GDRIVE_FOLDER_ID=<your-folder-id>
   GOOGLE_APPLICATION_CREDENTIALS=./credentials/service_account.json
   ```

## 3. Option B — OAuth 2.0 (Personal Google Drive)

1. Enable **Google Drive API** in Google Cloud Console.
2. Configure the **OAuth consent screen** (External → add your email as a Test User).
3. Under **Credentials → Create Credentials → OAuth client ID → Desktop app**, download the JSON to:
   ```
   ./credentials/client_secret.json
   ```
4. Configure `.env`:
   ```env
   CONNECTOR_TYPE=gdrive
   GDRIVE_AUTH_MODE=oauth
   GDRIVE_FOLDER_ID=<your-folder-id>
   GDRIVE_OAUTH_CLIENT_SECRETS=./credentials/client_secret.json
   GDRIVE_OAUTH_TOKEN_PATH=./credentials/token.json
   ```
5. On first `POST /sync-drive`, a browser window opens for read-only Drive consent (`drive.readonly`) and caches `./credentials/token.json` for future headless syncs.

## 4. Test Incremental Sync (`sync_changes/INSTRUCTIONS.txt`)

After your first successful `POST /sync-drive`:
1. **EDIT:** In Drive, right-click `Policies/Refund_Policy.pdf` → **File information → Manage versions → Upload new version** → pick `nimbus_sample_data/sync_changes/Refund_Policy.pdf` (preserves the Drive file ID!).
2. **RENAME:** Rename `SOPs/IT_Security_SOP.txt` → `SOP-SEC-014.txt`.
3. **DELETE:** Move `HR/Leave_Policy` to Trash.
4. Call `POST /sync-drive` again and inspect the response diff (`updated: 1`, `renamed: 1`, `deleted: 1`, `cache_invalidated: 1`).
