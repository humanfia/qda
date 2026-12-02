"""Check the HTTP scorer through both CLIs against independently reduced dense logits."""

import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread

import numpy as np
import pytest
import yaml
from qda_kl import cli
from qda_kl.sglang import Endpoint, SGLangScorer
from qda_kl.store import Reference
from qda_quant.step import Refused

TOKENS = [1, 4, 2, 5, 3, 0, 2]
VOCAB = 7


def logits(model, prefix):
    # Context-dependent, so dropping the prefix or shifting one row changes the answer.
    rng = np.random.default_rng(sum(i * token for i, token in enumerate(prefix, 1)))
    x = rng.normal(size=VOCAB)
    x[0 if model == "teacher" else 1] += 20
    return x


@pytest.fixture
def endpoint():
    state = {"model": "teacher", "corruption": None}

    class Handler(BaseHTTPRequestHandler):
        def reply(self, obj):
            data = json.dumps(obj).encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if state["corruption"] == "legacy":
                if self.path == "/model_info":
                    self.send_error(404)
                elif self.path == "/get_model_info":
                    self.reply({"model_path": "snapshot"})
                elif self.path == "/v1/models":
                    self.reply(
                        {"data": [{"id": state["model"]}, {"id": "adapter", "parent": state["model"]}]}
                    )
                return
            assert self.path == "/model_info"
            self.reply({"served_model_name": state["model"], "weight_version": "1"})

        def do_POST(self):
            assert self.path == "/generate"
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            ids, tokens, start = body["token_ids_logprob"], body["input_ids"], body["logprob_start_len"]
            assert len(ids) <= 3 and len(tokens) - start - 1 <= 2
            native, selected = [[None, tokens[start], None]], [None]
            for pos in range(start + 1, len(tokens)):
                x = logits(state["model"], tokens[:pos])
                lp = (x - np.logaddexp.reduce(x)).astype(np.float32)
                native.append([float(lp[tokens[pos]]), tokens[pos], None])
                selected.append([[float(lp[i]), i, None] for i in reversed(ids)])
            if state["corruption"] == "ids":
                selected[-1].pop()
            if state["corruption"] == "alignment":
                native[-1][1] += 1
            if state["corruption"] == "target":
                native[-1][0] -= 1
            self.reply({"meta_info": {"input_token_ids_logprobs": selected, "input_token_logprobs": native}})

        def log_message(self, *args):
            pass

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", state
        finally:
            server.shutdown()
            thread.join()


def test_reference_and_score_against_dense_logits(endpoint, tmp_path):
    url, state = endpoint
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import LlamaConfig, PreTrainedTokenizerFast

    snapshot = tmp_path / "metadata"
    LlamaConfig(vocab_size=VOCAB).save_pretrained(snapshot)
    tok = Tokenizer(WordLevel({str(i): i for i in range(VOCAB)}, unk_token="0"))
    PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="0").save_pretrained(snapshot)
    corpus, ref, out = tmp_path / "tokens.jsonl", tmp_path / "ref", tmp_path / "out"
    corpus.write_text(json.dumps({"id": "a", "tokens": TOKENS, "start": 2, "kind": "answer"}) + "\n")
    assert (
        cli.main(
            [
                "ref",
                "sglang",
                "--model",
                str(snapshot),
                "--served-model-name",
                "teacher",
                "--url",
                url,
                "--tokens",
                str(corpus),
                "--out",
                str(ref),
                "--top-k",
                "2",
                "--positions-per-request",
                "2",
                "--ids-per-request",
                "3",
            ]
        )
        == 0
    )
    r = Reference(ref, verify=True)
    anchor = r.topk(r.sequences[0])
    assert np.isfinite(anchor.log_rest.numpy()).all()
    state["model"] = "candidate"
    cfg = tmp_path / "score.yaml"
    cfg.write_text(
        yaml.safe_dump(
            {
                "out": str(out),
                "reference": str(ref),
                "checkpoint": str(snapshot),
                "scorer": {
                    "sglang": {
                        "served_model_name": "candidate",
                        "url": url,
                        "positions_per_request": 2,
                        "ids_per_request": 3,
                    }
                },
            }
        )
    )
    assert cli.main(["score", str(cfg)]) == 0
    got = json.loads((out / "score.json").read_text())
    expected = []
    for pos in range(2, len(TOKENS)):
        a, b = (logits(model, TOKENS[:pos]) for model in ("teacher", "candidate"))
        ids = np.argsort(a)[-2:]

        def buckets(x, ids):
            probs = np.exp(x - np.logaddexp.reduce(x))
            return np.append(probs[ids], np.delete(probs, ids).sum())

        teacher, candidate = buckets(a, ids), buckets(b, ids)
        assert anchor.log_rest[pos - 2].item() == pytest.approx(np.log(teacher[-1]), abs=2e-6)
        expected.append(np.sum(teacher * np.log(teacher / candidate)))
    assert got["kl"] == pytest.approx(np.mean(expected), abs=5e-6)
    assert got["tokens"] == len(expected)
    assert got["flip_rate"] == 1
    assert got["reference"]["content_sha256"] == r.content_sha256
    # Same number of tokens, different meanings: resuming against it would silently corrupt KL.
    vocab = {str(i): i for i in range(VOCAB)}
    vocab["1"], vocab["2"] = 2, 1
    changed = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="0")), unk_token="0"
    )
    changed.save_pretrained(snapshot)
    with pytest.raises(ValueError, match="tokenizer fingerprint mismatch"):
        SGLangScorer(url=url, served_model_name="candidate").run(str(snapshot), ref)


@pytest.mark.parametrize("corruption", ["ids", "alignment", "target"])
def test_refuse_corrupt_response(endpoint, corruption):
    url, state = endpoint
    state["corruption"] = corruption
    with pytest.raises(Refused, match="SGLang"):
        list(Endpoint(url=url, positions_per_request=2, ids_per_request=3).blocks(TOKENS, 2, VOCAB))


def test_legacy_identity_excludes_lora_models(endpoint):
    url, state = endpoint
    state["corruption"] = "legacy"
    assert Endpoint(url=url).identity("teacher")["served_model_name"] == "teacher"
    with pytest.raises(Refused, match="expected"):
        Endpoint(url=url).identity("adapter")


def test_live_logits_against_transformers():
    """Opt-in parity test against a running SGLang server and the same small, unquantized checkpoint."""
    import os

    import torch
    from transformers import AutoModelForCausalLM

    url = os.getenv("QDA_TEST_SGLANG_URL")
    if not url:
        pytest.skip("set QDA_TEST_SGLANG_URL and QDA_TEST_SGLANG_MODEL for live logit parity")
    checkpoint = os.environ["QDA_TEST_SGLANG_MODEL"]
    model = AutoModelForCausalLM.from_pretrained(checkpoint, dtype=torch.float32).eval()
    client = Endpoint(
        url=url,
        served_model_name=os.getenv("QDA_TEST_SGLANG_NAME"),
        positions_per_request=2,
        ids_per_request=47,
    )
    client.identity(checkpoint)
    with torch.inference_mode():
        expected = model(torch.tensor([TOKENS])).logits[0, 1:-1].log_softmax(-1)
    blocks = [lp for _, lp in client.blocks(TOKENS, 2, expected.shape[-1])]
    actual = torch.cat(blocks)
    print(f"live max |log p - HF| = {(actual - expected).abs().max().item():.6g}")
    torch.testing.assert_close(actual, expected, atol=0.02, rtol=0)
