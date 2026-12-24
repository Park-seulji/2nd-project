import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app import app, jobs, worker


class WebTests(unittest.TestCase):
    def test_no_people_and_duplicate_submit(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(
            app.config, TESTING=True, UPLOAD_FOLDER=folder
        ), patch.dict(jobs, {}, clear=True), patch(
            "video_analysis.analyze_faces", return_value={}
        ), patch("video_mosaic.process_video") as process:
            process.return_value = Path(folder) / "result.mp4"
            client = app.test_client()
            response = client.post("/", data={"video": (io.BytesIO(b"x"), "test.mp4")})
            url = response.location
            worker.submit(lambda: None).result()
            self.assertEqual(client.get(url + "/status").json["state"], "select")
            self.assertIn("2초 이상", client.get(url).get_data(as_text=True))
            self.assertEqual(client.post(url, data={"person": "1"}).status_code, 400)
            for _ in range(2):
                self.assertEqual(client.post(url).status_code, 303)
            worker.submit(lambda: None).result()
            process.assert_called_once()
            self.assertEqual(process.call_args.args[2], set())

    def test_invalid_upload(self):
        client = app.test_client()
        self.assertEqual(client.post("/").status_code, 400)
        response = client.post("/", data={"video": (io.BytesIO(b"x"), "test.txt")})
        self.assertEqual(response.status_code, 400)
        self.assertEqual(client.get("/tasks/unknown/download").status_code, 404)


if __name__ == "__main__":
    unittest.main()
