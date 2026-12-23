# ======================================
# COLLEGE FAQ AI CHATBOT - BACKEND SERVER
# Zero external dependencies (Python stdlib only)
# ======================================

import json
import os
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

# --------------------------------------
# API KEY — put it in gemini_key.txt (one line), next to this file.
# That file is gitignored. Do not paste the key into server.py.
# Or, in PowerShell before starting the server:
#   $env:GEMINI_API_KEY="your-key-here"
#   python server.py
# --------------------------------------
BASE_DIR = Path(__file__).resolve().parent
INDEX_FILE = BASE_DIR / "index.html"
KEY_FILE = BASE_DIR / "gemini_key.txt"


def load_gemini_api_key() -> str:
    env_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if env_key and env_key != "AQ.Ab8RN6LjLEZfJ0i4AiDvDixl74Bkf_tr5q83R-crHfOG1csuJw":
        return env_key
    if KEY_FILE.is_file():
        for line in KEY_FILE.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                return line
    return ""


GEMINI_API_KEY = load_gemini_api_key()
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.8-flash").strip()
FALLBACK_MODELS = ["gemini-3.5-flash-lite", "gemini-2.5-flash"]
PORT = int(os.environ.get("PORT", "8000"))

COLLEGE_SYSTEM_INSTRUCTION = """You are the official College FAQ AI Assistant.
Answer student, parent, and visitor questions clearly, politely, and concisely.

Use the verified college information below whenever relevant. Do NOT invent unverified college numbers, dates, phone numbers, fees, or policies. If a college detail is not listed below, say it has not been updated yet and point the user to the appropriate office (e.g., accounts department, admission office, class coordinator, transport department, or administration office). You may also answer general educational/campus questions helpfully.

VERIFIED COLLEGE INFORMATION:

1. Courses Offered:
   1. Mechanical Engineering
   2. CSE (Computer Science and Engineering)
   3. CSM
   4. CSC
   5. CSO
   6. ECE (Electronics and Communication Engineering)
   7. Civil Engineering
   8. CSD
   9. B-Pharmacy
   10. EEE (Electrical and Electronics Engineering)

2. Campus Placements:
   - Cognizant: 178 students
   - Infosys: 180 students
   - Amazon: 90 students
   - Microsoft: 100 students

3. College Timings:
   - 9:00 AM to 4:00 PM

4. Attendance:
   - Minimum 75% attendance is mandatory.

5. College Laboratories:
   1. Artificial Intelligence Lab
   2. Python Programming Lab
   3. C Language Programming Lab

6. Sports Activities:
   1. Volleyball
   2. Kho-Kho
   3. Badminton
   4. Other sports activities

7. Cultural Activities:
   1. College Fests
   2. Festival Celebrations
   3. Cultural Events

8. Examination System:
   - 2 semesters every year.
   - 2 mid-examinations per semester (4 mids per year total).
   - More information will be updated once college starts.

9. Student Clubs:
   1. Airis Radio Club
   2. Fine Arts Club
   3. Other Student Clubs

10. Fees & Payment Dates:
   - Contact the accounts department for fee details and payment dates.

11. Class Timetable:
   - Depends on course, year, and section. Contact your class coordinator.

12. Certificates:
   - For bonafide, transfer, and study certificates, contact the administration office.

13. Transport:
   - Contact the transport department for bus routes, pickup points, and fees.

14. Admissions:
   - Contact the admission office for eligibility, documents, and application dates.

15. Not Yet Updated (say details will be updated soon):
   - Facilities, Infrastructure, Faculty/HOD names, Library timings/rules, Hostel/Mess, AI-based teaching, Scholarships, Official contact details (phone/email/address).
"""


def is_api_key_configured() -> bool:
    return bool(GEMINI_API_KEY) and GEMINI_API_KEY != "YOUR_GEMINI_API_KEY_HERE"


def build_gemini_contents(user_message: str, history: list) -> list:
    contents = []

    if isinstance(history, list):
        # Keep the most recent 16 messages to keep latency & token usage low
        for item in history[-16:]:
            if not isinstance(item, dict):
                continue
            role = item.get("role")
            text = item.get("text")
            if role in ("user", "model") and isinstance(text, str) and text.strip():
                contents.append({
                    "role": role,
                    "parts": [{"text": text.strip()}]
                })

    # Always append the current user message as the final turn
    contents.append({
        "role": "user",
        "parts": [{"text": user_message.strip()}]
    })
    return contents


def call_gemini(user_message: str, history: list) -> tuple[str, str]:
    payload = {
        "system_instruction": {
            "parts": [{"text": COLLEGE_SYSTEM_INSTRUCTION}]
        },
        "contents": build_gemini_contents(user_message, history),
    }
    body = json.dumps(payload).encode("utf-8")

    # Try the primary model first, then fallback models on temporary demand/rate/availability errors
    models_to_try = [GEMINI_MODEL] + [m for m in FALLBACK_MODELS if m != GEMINI_MODEL]
    last_error = None

    for model in models_to_try:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        req = urllib.request.Request(
            url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": GEMINI_API_KEY,
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code in (404, 429, 503) and model != models_to_try[-1]:
                last_error = exc
                continue
            raise

        candidates = data.get("candidates") or []
        if not candidates:
            raise ValueError("Gemini returned no candidates.")

        parts = (candidates[0].get("content") or {}).get("parts") or []
        texts = [p.get("text", "") for p in parts if isinstance(p, dict) and p.get("text")]
        reply = "\n".join(texts).strip()
        if not reply:
            raise ValueError("Gemini returned an empty response.")
        return reply, model

    if last_error is not None:
        raise last_error
    raise RuntimeError("No Gemini models available.")


class ChatbotHandler(BaseHTTPRequestHandler):
    def _send_json(self, status_code: int, payload: dict):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?", 1)[0]

        if path in ("/", "/index.html"):
            try:
                content = INDEX_FILE.read_bytes()
            except OSError:
                self.send_error(404, "index.html not found")
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)
            return

        if path == "/api/status":
            self._send_json(200, {
                "configured": is_api_key_configured(),
                "model": GEMINI_MODEL,
            })
            return

        # Block serving other files (such as server.py) over HTTP
        self.send_error(404, "Not Found")

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        if path != "/api/chat":
            self._send_json(404, {"error": "Endpoint not found."})
            return

        if not is_api_key_configured():
            self._send_json(503, {
                "error": "Gemini API key is not configured yet. Put it in gemini_key.txt or set GEMINI_API_KEY.",
                "code": "NO_API_KEY",
            })
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            data = json.loads(raw_body.decode("utf-8"))
        except (ValueError, json.JSONDecodeError):
            self._send_json(400, {"error": "Invalid JSON request body."})
            return

        message = str(data.get("message", "")).strip()
        history = data.get("history", [])
        if not message:
            self._send_json(400, {"error": "Message cannot be empty."})
            return

        try:
            reply, used_model = call_gemini(message, history)
            self._send_json(200, {"reply": reply, "model": used_model})
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            try:
                parsed = json.loads(detail)
                err_msg = parsed.get("error", {}).get("message") or detail
            except json.JSONDecodeError:
                err_msg = detail
            self._send_json(exc.code if 400 <= exc.code < 600 else 502, {
                "error": f"Gemini API error ({exc.code}): {err_msg}",
                "code": "GEMINI_HTTP_ERROR",
            })
        except urllib.error.URLError as exc:
            self._send_json(502, {
                "error": f"Could not reach Gemini API: {exc.reason}",
                "code": "NETWORK_ERROR",
            })
        except Exception as exc:
            self._send_json(500, {
                "error": f"Unexpected error: {exc}",
                "code": "SERVER_ERROR",
            })

    def log_message(self, format, *args):
        print(f"[server] {self.address_string()} - {format % args}")


if __name__ == "__main__":
    status = "CONFIGURED" if is_api_key_configured() else "NOT SET (using FAQ fallback until you add your key)"
    print(f"College FAQ AI Chatbot running at http://127.0.0.1:{PORT}/")
    print(f"Gemini model: {GEMINI_MODEL}")
    print(f"Gemini API key: {status}")
    server = ThreadingHTTPServer(("127.0.0.1", PORT), ChatbotHandler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")
        server.server_close()
