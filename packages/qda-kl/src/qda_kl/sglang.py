"""Teacher-forced KL over SGLang's native HTTP API for short, frozen token sequences."""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import ClassVar, Literal
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

import torch
from pydantic import BaseModel, ConfigDict, Field, field_validator
from qda_quant.exit import refuse
from qda_quant.intake.model_ref import parse
from qda_quant.step import Refused

from qda_kl.engine import VALIDATE_TOL
from qda_kl.reference import model_identity, output_lock, staged_tokenizer, tokenizer_identity
from qda_kl.scorers import KLScorer, Outcome
from qda_kl.store import Reference, ReferenceWriter
from qda_kl.tally import Reading, SeqSum, reading
from qda_kl.tokenizer import check_tokenizer, declared_stops
from qda_kl.tokenizer_check import effective_tokenizer, tokenizer_dir
from qda_kl.topk import TOPK, TopK, anchor_topk, kl_topk


class Endpoint(BaseModel):
    """Limits on the positions and requested token IDs returned by each native /generate call."""

    model_config = ConfigDict(extra="forbid")
    url: str
    served_model_name: str | None = None
    api_key_env: str | None = None
    positions_per_request: int = Field(default=8, ge=1)
    ids_per_request: int = Field(default=1024, ge=1)

    @field_validator("url")
    @classmethod
    def _url(cls, value: str) -> str:
        u = urlsplit(value)
        if (
            u.scheme not in {"http", "https"}
            or not u.hostname
            or u.username is not None
            or u.query
            or u.fragment
        ):
            raise ValueError("use an HTTP(S) base URL without credentials, query or fragment")
        return value.rstrip("/")

    def request(self, path: str, body: dict | None = None) -> dict:
        """Read one native JSON response. Credentials are resolved at request time."""
        data = json.dumps(body).encode() if body is not None else None
        req = Request(self.url.rstrip("/") + path, data=data, headers={"Content-Type": "application/json"})
        if self.api_key_env:
            key = os.environ.get(self.api_key_env)
            if not key:
                raise Refused(f"SGLang API key environment variable {self.api_key_env} is unset")
            req.add_unredirected_header("Authorization", f"Bearer {key}")
        with urlopen(req, timeout=120) as response:
            value = json.load(response)
        if not isinstance(value, dict):
            raise Refused(f"SGLang {path} returned a non-object response")
        return value

    def identity(self, checkpoint: str) -> dict:
        """Read the actual served alias and weight identity before and after a run."""
        try:
            info = self.request("/model_info")
        except HTTPError as error:
            if error.code != 404:
                raise
            info = self.request("/get_model_info")
        name = info.get("served_model_name")
        if not name:
            bases = [row["id"] for row in self.request("/v1/models")["data"] if not row.get("parent")]
            if len(bases) != 1:
                raise Refused("SGLang native /generate requires an unambiguous base model")
            name = bases[0]
        expected = self.served_model_name or parse(checkpoint).name
        if name != expected:
            raise Refused(f"SGLang serves {name!r}, expected {expected!r}")
        return {"served_model_name": name, **{k: info.get(k) for k in ("model_path", "weight_version")}}

    def blocks(self, tokens: list[int], start: int, vocab: int) -> Iterator[tuple[slice, torch.Tensor]]:
        """Yield aligned raw log-probability rows, preserving the full causal prefix in every request."""
        if not 0 < start < len(tokens) or any(not 0 <= t < vocab for t in tokens):
            raise Refused("invalid scored start or input token outside the declared vocabulary")
        # SGLang returns a null first score at logprob_start_len. Keep the preceding token so the
        # first scored row in every block has its causal context, including across block boundaries.
        for left in range(start, len(tokens), self.positions_per_request):
            end = min(left + self.positions_per_request, len(tokens))
            targets = tokens[left:end]
            rows = torch.empty((len(targets), vocab), dtype=torch.float32)
            observed = None
            for first in range(0, vocab, self.ids_per_request):
                ids = list(range(first, min(first + self.ids_per_request, vocab)))
                response = self.request(
                    "/generate",
                    {
                        "input_ids": tokens[:end],
                        "sampling_params": {"temperature": 0, "max_new_tokens": 1},
                        "return_logprob": True,
                        "logprob_start_len": left - 1,
                        "token_ids_logprob": ids,
                        "return_text_in_logprobs": False,
                    },
                )
                meta = response.get("meta_info")
                if not isinstance(meta, dict):
                    raise Refused("SGLang response has no generation metadata")
                block, current = _unpack(meta, tokens[left - 1 : end], ids, end)
                if observed is None:
                    observed = current
                elif not torch.allclose(current, observed, atol=VALIDATE_TOL, rtol=0):
                    raise Refused("SGLang target scores changed across vocabulary blocks")
                rows[:, first : first + len(ids)] = block
            if torch.isnan(rows).any() or (rows > 0).any():
                raise Refused("SGLang returned invalid log probabilities")
            if rows.double().logsumexp(1).abs().max() > 1e-5:
                raise Refused("SGLang probabilities do not sum to one over the declared vocabulary")
            actual = rows.gather(1, torch.tensor(targets)[:, None]).flatten()
            if not torch.allclose(actual, observed, atol=VALIDATE_TOL, rtol=0):
                raise Refused("SGLang requested-token and target-token scores disagree")
            yield slice(left - start, end - start), rows


def _unpack(
    meta: dict, suffix: list[int], ids: list[int], prompt_len: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Validate SGLang's leading null row and recover selected scores in requested-ID order."""
    native, selected = meta.get("input_token_logprobs"), meta.get("input_token_ids_logprobs")
    if not isinstance(native, list) or not isinstance(selected, list):
        raise Refused("SGLang response is missing native prompt or requested-token log probabilities")
    if (
        meta.get("prompt_tokens", prompt_len) != prompt_len
        or len(native) != len(suffix)
        or len(selected) != len(native)
        or selected[0]
        or native[0][0] is not None
        or [entry[1] for entry in native] != suffix
    ):
        raise Refused("SGLang prompt-score alignment differs from the requested token sequence")
    expected = set(ids)
    values = []
    for row in selected[1:]:
        if not isinstance(row, list):
            raise Refused("SGLang returned no requested log probabilities for a scored row")
        by_id = {token: value for value, token, *_ in row}
        if len(row) != len(ids) or by_id.keys() != expected:
            raise Refused("SGLang returned missing, duplicate or unexpected requested token IDs")
        if any(not isinstance(value, (int, float)) for value in by_id.values()):
            raise Refused("SGLang returned a non-numeric requested log probability")
        values.append([by_id[token] for token in ids])
    targets = [entry[0] for entry in native[1:]]
    if any(not isinstance(value, (int, float)) for value in targets):
        raise Refused("SGLang returned a non-numeric target log probability")
    return torch.tensor(values, dtype=torch.float32), torch.tensor(targets, dtype=torch.float32)


class FrozenRow(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    id: str
    tokens: list[int]
    start: int = Field(ge=1)
    kind: Literal["answer", "text"]
    domain: str = "default"
    group: str = ""
    split: str = ""


def _metadata(checkpoint: str) -> tuple[Path, int]:
    snapshot = tokenizer_dir(checkpoint, fetch=True)
    if snapshot is None or not (snapshot / "config.json").is_file():
        raise Refused(f"{checkpoint}: missing checkpoint metadata (config.json and tokenizer files)")
    config = json.loads((snapshot / "config.json").read_text())
    vocab = (config.get("text_config") or {}).get("vocab_size") or config.get("vocab_size")
    if not isinstance(vocab, int) or vocab < 1:
        raise Refused(f"{snapshot}: no positive output vocabulary size in config.json")
    return snapshot, vocab


def build_reference(endpoint: Endpoint, model: str, corpus: Path, out: Path, k: int) -> None:
    """Build a standard QDA reference from frozen prompt and continuation IDs."""
    with output_lock(out), staged_tokenizer(out) as stage:
        if os.path.lexists(out):
            raise Refused(f"{out} already exists")
        identity = endpoint.identity(model)
        snapshot, vocab = _metadata(model)
        k = min(k, vocab)
        if k < 1:
            raise Refused("top-k must be positive")
        tokenizer = tokenizer_identity(snapshot, stage)
        if not tokenizer["dir"]:
            raise Refused(f"{snapshot}: cannot save the reference tokenizer")
        stops = declared_stops(snapshot)
        writer = ReferenceWriter(
            out,
            k,
            vocab,
            tokenizer=stage,
            model={
                **model_identity(snapshot),
                "source": model,
                "engine": "sglang",
                "tokenizer": tokenizer,
                **identity,
            },
            build={
                "frozen_tokens": str(corpus),
                "sampling": {"stop_token_ids": [stops] if isinstance(stops, int) else stops or []},
            },
        )
        n = 0
        with corpus.open() as f:
            for line in f:
                if not line.strip():
                    continue
                row = FrozenRow.model_validate_json(line)
                parts = [anchor_topk(lp, k) for _, lp in endpoint.blocks(row.tokens, row.start, vocab)]
                top = TopK(*(torch.cat(arrays) for arrays in zip(*parts, strict=True)))
                writer.add(
                    row.id,
                    row.domain,
                    row.tokens,
                    row.start,
                    top,
                    kind=row.kind,
                    group=row.group,
                    split=row.split,
                )
                n += 1
        if not n:
            raise Refused("empty frozen token corpus")
        if endpoint.identity(model) != identity:
            raise Refused("SGLang weight identity changed during reference build")
        writer.close()


class SGLangReading(Reading):
    checkpoint: dict
    tokenizer_sha256: str
    reference: dict


class SGLangScorer(KLScorer, Endpoint):
    """Score an existing QDA reference against the currently deployed SGLang checkpoint."""

    name: ClassVar[str] = "sglang"

    def run(self, checkpoint: str, reference: Path, *, subset: str | None = None) -> Outcome:
        ref = Reference(reference, verify=True, subset=subset)
        identity = self.identity(checkpoint)
        snapshot, vocab = _metadata(checkpoint)
        if vocab != ref.manifest.vocab:
            raise Refused(f"SGLang checkpoint vocabulary {vocab} differs from reference {ref.manifest.vocab}")
        fingerprint = check_tokenizer(
            ref.manifest.model,
            effective_tokenizer(snapshot),
            copy=ref.tokenizer,
            original_stop_ids=ref.manifest.build.get("sampling", {}).get("stop_token_ids"),
            stop_ids=declared_stops(snapshot),
        )
        sums = {}
        for seq in ref.sequences:
            tokens, anchor = ref.tokens(seq), ref.topk(seq)
            total, flips, target_sum = 0.0, 0, 0.0
            for span, lp in self.blocks(tokens, seq.start, ref.manifest.vocab):
                top = TopK(*(arr[span] for arr in anchor))
                total += kl_topk(top, lp).double().sum().item()
                flips += (top.topi[:, 0] != lp.argmax(1)).sum().item()
                ids = tokens[seq.start + span.start : seq.start + span.stop]
                target_sum += lp.gather(1, torch.tensor(ids)[:, None]).double().sum().item()
            sums[seq.id] = SeqSum(kl=total, tokens=seq.n_scored, flips=flips, cand_logp=target_sum)
        if self.identity(checkpoint) != identity:
            raise Refused("SGLang weight identity changed during scoring")
        rd = reading(ref.sequences, sums)
        if rd.tokens == 0:
            raise Refused("no answer tokens scored")
        result = SGLangReading(
            **rd.model_dump(),
            checkpoint={**model_identity(snapshot), "source": checkpoint, **identity},
            tokenizer_sha256=fingerprint,
            reference={"content_sha256": ref.content_sha256, "subset": subset},
        )
        return Outcome([result], result, None)


def ref_command(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="qda-kl ref sglang", description=build_reference.__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", required=True, help="checkpoint metadata directory or Hub ID[@revision]")
    parser.add_argument(
        "--tokens", required=True, type=Path, help="frozen token sequences, one JSON object per line"
    )
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--served-model-name", help="endpoint alias when it differs from --model")
    parser.add_argument("--api-key-env", help="name of the environment variable holding the endpoint key")
    parser.add_argument("--top-k", default=TOPK, type=int)
    parser.add_argument("--positions-per-request", default=8, type=int)
    parser.add_argument("--ids-per-request", default=1024, type=int)
    args = parser.parse_args(argv)
    try:
        ep = Endpoint(
            url=args.url,
            served_model_name=args.served_model_name,
            api_key_env=args.api_key_env,
            positions_per_request=args.positions_per_request,
            ids_per_request=args.ids_per_request,
        )
        build_reference(ep, args.model, args.tokens, args.out, args.top_k)
    except (ValueError, OSError) as why:
        return refuse(str(why))
    print(json.dumps({"out": str(args.out)}))
    return 0
