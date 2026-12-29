import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from localrag.config import Settings
from localrag.llm import LocalModel, ModelError


class Handler(BaseHTTPRequestHandler):
    """The two endpoints of an OpenAI-compatible server that the app uses."""

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/v1/embeddings":
            reply = {"object": "list", "model": body["model"],
                     "data": [{"object": "embedding", "index": 0, "embedding": [len(body["input"]), 1.0]}]}  # fmt: skip
        else:
            message = {"role": "assistant", "content": f" {body['model']}: {body['messages'][0]['content']} "}
            reply = {"id": "1", "object": "chat.completion", "created": 0, "model": body["model"],
                     "choices": [{"index": 0, "finish_reason": "stop", "message": message}]}  # fmt: skip
        data = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


@pytest.fixture
def server():
    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/v1"
    server.shutdown()


def test_embeddings_and_chat(server):
    model = LocalModel(Settings(base_url=server, embed_model="e", chat_model="c"))
    shares = []
    assert model.embed(["a", "bcd"], shares.append)[:, 0].tolist() == [1, 3]
    assert shares == [0.5, 1.0]
    assert model.chat([{"role": "user", "content": "merhaba"}]) == "c: merhaba"


def test_missing_server_gives_a_readable_error():
    with pytest.raises(ModelError, match="Yerel model sunucusuna ulaşılamadı"):
        LocalModel(Settings(base_url="http://127.0.0.1:9/v1")).embed(["a"])


def test_only_this_machine_counts_as_local():
    assert Settings(base_url="http://localhost:11434/v1").is_local
    assert not Settings(base_url="https://localhost.example.com/v1").is_local
