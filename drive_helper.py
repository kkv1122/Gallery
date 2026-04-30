import io
import os
import logging
from PIL import Image
from google.oauth2 import service_account
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload

log = logging.getLogger("drive-helper")

SCOPES      = ["https://www.googleapis.com/auth/drive.readonly"]
THUMB_SIZE  = (400, 400)   # smaller = faster loading
SA_KEY_FILE = os.environ.get("GOOGLE_SA_KEY", "service_account.json")


class DriveHelper:
    def __init__(self):
        self.service    = self._authenticate()
        self._name_cache = {}   # (folder_id, filename) → file_id  — avoid repeat API calls

    def _authenticate(self):
        try:
            import json as _json

            # Method 1: load from environment variable (HF Secrets as text)
            sa_json = os.environ.get("GOOGLE_SA_KEY", "")
            if sa_json:
                info  = _json.loads(sa_json)
                creds = service_account.Credentials.from_service_account_info(
                    info, scopes=SCOPES
                )
            # Method 2: load from file (local development)
            elif os.path.exists(SA_KEY_FILE):
                creds = service_account.Credentials.from_service_account_file(
                    SA_KEY_FILE, scopes=SCOPES
                )
            else:
                log.warning("No service account found — Drive disabled.")
                return None

            service = build("drive", "v3", credentials=creds)
            log.info("✅ Google Drive authenticated via service account.")
            return service
        except Exception as e:
            log.warning("Drive auth failed: %s — photo streaming disabled.", e)
            return None

    def search_file_by_name(self, folder_id: str, filename: str) -> str | None:
        """
        Search for a file by name inside a Drive folder.
        Returns the Drive file_id or None if not found.
        Uses in-memory cache to avoid repeated API calls.
        """
        cache_key = (folder_id, filename)
        if cache_key in self._name_cache:
            return self._name_cache[cache_key]

        if not self.service:
            return None

        try:
            # Escape single quotes in filename
            safe_name = filename.replace("'", "\\'")
            query     = (
                f"'{folder_id}' in parents "
                f"and name = '{safe_name}' "
                f"and trashed = false"
            )
            resp = self.service.files().list(
                q=query,
                spaces="drive",
                fields="files(id, name)",
                pageSize=1,
            ).execute()

            files = resp.get("files", [])
            file_id = files[0]["id"] if files else None
            self._name_cache[cache_key] = file_id
            return file_id

        except Exception as e:
            log.error("Drive search error [%s / %s]: %s", folder_id, filename, e)
            return None

    def download_file(self, file_id: str, size: str = "full") -> tuple[bytes, str]:
        """
        Download a file from Google Drive by file_id.
        size = 'thumb' → resized JPEG preview
        size = 'full'  → original full resolution
        """
        if not self.service:
            raise RuntimeError("Google Drive not authenticated.")

        request = self.service.files().get_media(fileId=file_id)
        buffer  = io.BytesIO()
        dl      = MediaIoBaseDownload(buffer, request)
        done    = False
        while not done:
            _, done = dl.next_chunk()
        buffer.seek(0)

        if size == "thumb":
            img = Image.open(buffer).convert("RGB")
            img.thumbnail(THUMB_SIZE, Image.LANCZOS)
            out = io.BytesIO()
            img.save(out, format="JPEG", quality=72, optimize=True)
            return out.getvalue(), "image/jpeg"

        return buffer.getvalue(), "image/jpeg"

    def list_folder(self, folder_id: str) -> list[dict]:
        """List all image files in a Drive folder."""
        if not self.service:
            return []
        files, token = [], None
        query = (
            f"'{folder_id}' in parents "
            f"and trashed=false "
            f"and mimeType contains 'image/'"
        )
        while True:
            resp = self.service.files().list(
                q=query, spaces="drive",
                fields="nextPageToken, files(id, name, mimeType)",
                pageToken=token, pageSize=1000,
            ).execute()
            files.extend(resp.get("files", []))
            token = resp.get("nextPageToken")
            if not token:
                break
        return files
