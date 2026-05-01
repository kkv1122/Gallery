import io
import os
import logging
from PIL import Image
from google.oauth2 import service_account
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload

log = logging.getLogger("drive-helper")

SCOPES         = ["https://www.googleapis.com/auth/drive.readonly"]
THUMB_SIZE     = (600, 600)
SA_KEY_FILE    = os.environ.get("GOOGLE_SA_KEY", "service_account.json")


class DriveHelper:
    def __init__(self):
        self.service = self._authenticate()

    def _authenticate(self):
        """
        Authenticate using a Service Account JSON key file.
        On Hugging Face: upload service_account.json as a Secret File.
        Locally: place service_account.json in the app folder.
        """
        try:
            creds   = service_account.Credentials.from_service_account_file(
                SA_KEY_FILE, scopes=SCOPES
            )
            service = build("drive", "v3", credentials=creds)
            log.info("✅ Google Drive authenticated via service account.")
            return service
        except Exception as e:
            log.warning("Drive auth failed: %s — photo streaming disabled.", e)
            return None

    def download_file(self, file_id: str, size: str = "full") -> tuple[bytes, str]:
        """
        Download a file from Google Drive.
        size = 'thumb' → resized preview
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
            img.save(out, format="JPEG", quality=82)
            return out.getvalue(), "image/jpeg"

        return buffer.getvalue(), "image/jpeg"

    def list_folder(self, folder_id: str) -> list[dict]:
        """List all image files in a Drive folder."""
        if not self.service:
            return []
        files  = []
        token  = None
        query  = f"'{folder_id}' in parents and trashed=false and mimeType contains 'image/'"
        while True:
            resp = self.service.files().list(
                q=query,
                spaces="drive",
                fields="nextPageToken, files(id, name, mimeType)",
                pageToken=token,
                pageSize=1000,
            ).execute()
            files.extend(resp.get("files", []))
            token = resp.get("nextPageToken")
            if not token:
                break
        return files
