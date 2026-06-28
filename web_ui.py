from __future__ import annotations

import errno
from email import policy
from email.parser import BytesParser
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlparse

from omr_utils import OUTPUT_DIR, format_answers, process_answer_card


HOST = "127.0.0.1"
PORT = 8000
DEFAULT_IMAGE = Path("b9a8bcd8598ea4a32d4049c6a5770503.jpg")
UPLOAD_DIR = OUTPUT_DIR / "uploads"


def parse_multipart_form(handler: BaseHTTPRequestHandler) -> tuple[dict[str, str], dict[str, tuple[str, bytes]]]:
    length = int(handler.headers.get("Content-Length", "0"))
    content_type = handler.headers.get("Content-Type", "")
    body = handler.rfile.read(length)
    message = BytesParser(policy=policy.default).parsebytes(
        b"Content-Type: " + content_type.encode("utf-8") + b"\r\n"
        b"MIME-Version: 1.0\r\n\r\n" + body
    )

    fields: dict[str, str] = {}
    files: dict[str, tuple[str, bytes]] = {}
    for part in message.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if not name:
            continue
        filename = part.get_filename()
        payload = part.get_payload(decode=True) or b""
        if filename:
            files[name] = (filename, payload)
        else:
            charset = part.get_content_charset() or "utf-8"
            fields[name] = payload.decode(charset, errors="replace")
    return fields, files


def page(body: str) -> bytes:
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>答题卡识别系统</title>
  <style>
    body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: #f5f7fb; color: #172033; }}
    header {{ padding: 18px 28px; background: #ffffff; border-bottom: 1px solid #dce3ee; }}
    h1 {{ margin: 0; font-size: 22px; }}
    main {{ display: grid; grid-template-columns: minmax(420px, 1.4fr) minmax(360px, 1fr); gap: 18px; padding: 18px; }}
    section {{ background: #ffffff; border: 1px solid #dce3ee; border-radius: 8px; padding: 16px; }}
    img {{ max-width: 100%; height: auto; border: 1px solid #c9d3e1; }}
    label {{ display: block; font-size: 14px; margin-top: 10px; color: #45546a; }}
    input[type=text], input[type=file] {{ width: 100%; box-sizing: border-box; padding: 8px; margin-top: 4px; border: 1px solid #c9d3e1; border-radius: 6px; }}
    button {{ margin-top: 12px; padding: 9px 14px; border: 0; border-radius: 6px; background: #1f5fbf; color: #fff; cursor: pointer; }}
    pre {{ white-space: pre-wrap; line-height: 1.55; background: #f8fafc; border: 1px solid #dce3ee; border-radius: 6px; padding: 12px; }}
    .meta {{ display: grid; grid-template-columns: 90px 1fr; gap: 8px; margin: 12px 0; }}
    .meta span:nth-child(odd) {{ color: #64748b; }}
    .regions {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; }}
    .regions a {{ color: #1f5fbf; text-decoration: none; }}
  </style>
</head>
<body>
  <header><h1>答题卡识别系统</h1></header>
  {body}
</body>
</html>""".encode("utf-8")


def render_result(image_path: Path, fields: dict[str, str] | None = None) -> bytes:
    result = process_answer_card(image_path)
    auto_fields = result.get("student_info", {})
    fields = {
        "学校": (fields or {}).get("学校") or auto_fields.get("学校", ""),
        "姓名": (fields or {}).get("姓名") or auto_fields.get("姓名", ""),
        "学号": (fields or {}).get("学号") or auto_fields.get("学号", ""),
        "座位号": (fields or {}).get("座位号") or auto_fields.get("座位号", ""),
    }
    answers = result["answers"]
    report = (
        f"学校：{fields.get('学校', '')}\n"
        f"姓名：{fields.get('姓名', '')}\n"
        f"学号：{fields.get('学号', '')}\n"
        f"座位号：{fields.get('座位号', '')}\n"
        f"科目：{result['subject']}\n"
        f"准考证号：{result['exam_number']}\n"
        "答案识别结果：\n"
        f"{format_answers(answers)}"
    )
    region_links = "".join(
        f'<a href="/file?path={quote(str(path))}" target="_blank">{escape(name)}</a>'
        for name, path in result["regions"].items()
    )
    body = f"""<main>
  <section>
    <h2>识别预览</h2>
    <img src="/file?path={quote(str(result['answer_debug_path']))}" alt="答案标注预览">
    <h2>七个板块</h2>
    <div class="regions">{region_links}</div>
  </section>
  <section>
    <form method="post" enctype="multipart/form-data">
      <label>选择答题卡图片<input type="file" name="image" accept="image/*"></label>
      <label>学校<input type="text" name="school" value="{escape(fields.get('学校', ''))}"></label>
      <label>姓名<input type="text" name="name" value="{escape(fields.get('姓名', ''))}"></label>
      <label>学号<input type="text" name="student_id" value="{escape(fields.get('学号', ''))}"></label>
      <label>座位号<input type="text" name="seat" value="{escape(fields.get('座位号', ''))}"></label>
      <button type="submit">识别并输出</button>
    </form>
    <div class="meta">
      <span>科目</span><strong>{escape(str(result['subject']))}</strong>
      <span>准考证号</span><strong>{escape(str(result['exam_number']))}</strong>
      <span>答案数量</span><strong>{len(answers)}</strong>
    </div>
    <pre>{escape(report)}</pre>
  </section>
</main>"""
    return page(body)


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/file":
            query = parse_qs(parsed.query)
            path = Path(unquote(query.get("path", [""])[0]))
            if not path.exists() or OUTPUT_DIR.resolve() not in path.resolve().parents:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.end_headers()
            self.wfile.write(path.read_bytes())
            return
        image_path = DEFAULT_IMAGE if DEFAULT_IMAGE.exists() else next(Path(".").glob("*.jpg"))
        self._send(render_result(image_path))

    def do_POST(self) -> None:
        fields, files = parse_multipart_form(self)
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        image_file = files.get("image")
        if image_file and image_file[0]:
            filename, payload = image_file
            suffix = Path(filename).suffix or ".jpg"
            image_path = UPLOAD_DIR / f"answer_card{suffix}"
            image_path.write_bytes(payload)
        else:
            image_path = DEFAULT_IMAGE
        report_fields = {
            "学校": fields.get("school", ""),
            "姓名": fields.get("name", ""),
            "学号": fields.get("student_id", ""),
            "座位号": fields.get("seat", ""),
        }
        self._send(render_result(image_path, report_fields))

    def _send(self, data: bytes) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def create_server() -> ThreadingHTTPServer:
    for port in range(PORT, PORT + 20):
        try:
            return ThreadingHTTPServer((HOST, port), Handler)
        except OSError as exc:
            if exc.errno != errno.EADDRINUSE:
                raise
    raise OSError(f"{PORT}-{PORT + 19} 端口都已被占用")


if __name__ == "__main__":
    server = create_server()
    host, port = server.server_address
    print(f"答题卡识别 Web UI: http://{host}:{port}")
    server.serve_forever()
