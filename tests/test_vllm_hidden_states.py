"""vLLM hidden-state extraction indexes layers as HF does: aux id ``k`` (the
state after ``k`` layers) lands at index ``k``, HF's ``hidden_states[k]``."""

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import sys
from threading import Event
from types import ModuleType, SimpleNamespace, SimpleNamespace as NS

import pytest
import torch
from safetensors.torch import load_file, save_file

import abliterix.core.vllm_compat as compat
import abliterix.core.vllm_hidden_states as hs
from abliterix.settings import AbliterixConfig
from abliterix.types import ChatMessage

N, H = 5, 8


def _reference(prompt: int, length: int) -> torch.Tensor:
    """HF's ``hidden_states`` for a prompt, ``[N + 1, length, H]``: row ``k`` is
    the state after ``k`` layers, every value tagged with ``(prompt, k, pos)``."""
    k = torch.arange(N + 1).view(-1, 1, 1)
    pos = torch.arange(length).view(1, -1, 1)
    return (1000.0 * prompt + 10.0 * k + 0.01 * pos).expand(N + 1, length, H).clone()


class _Tokenizer:
    def apply_chat_template(self, chat, **kwargs):
        return chat[-1]["content"]


def _fake_vllm(tmp_path, seen):
    class LLM:
        def __init__(self, **kwargs):
            seen.update(kwargs)
            self.ids = kwargs["speculative_config"]["draft_model_config"]["hf_config"][
                "eagle_aux_hidden_state_layer_ids"]

        def generate(self, prompts, sampling_params):
            outs = []
            for p, text in enumerate(prompts):
                ref = _reference(int(text), 3 + p)
                # The connector stores [prompt_len, len(ids), H], aux id k is ref[k].
                stored = torch.stack([ref[k] for k in self.ids], dim=1)
                path = tmp_path / f"{p}.safetensors"
                save_file({"hidden_states": stored.contiguous()}, str(path))
                outs.append(NS(request_id=str(p), kv_transfer_params={"hidden_states_path": str(path)}))
            return outs

    return NS(LLM=LLM, SamplingParams=lambda **kw: None)


def _install_fake_vllm(monkeypatch, tmp_path, seen):
    monkeypatch.setitem(sys.modules, "vllm", _fake_vllm(tmp_path, seen))
    pkg = ModuleType("vllm.distributed.kv_transfer.kv_connector.v1")
    pkg.example_hidden_states_connector = ModuleType("example_hidden_states_connector")
    monkeypatch.setitem(sys.modules, pkg.__name__, pkg)


def test_aux_id_k_lands_at_hf_index_k(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(compat, "install_gemma4_transformers_compat", lambda: None)
    _install_fake_vllm(monkeypatch, tmp_path, seen)
    monkeypatch.setattr(hs, "_load_text_config_data", lambda *a: {"num_hidden_layers": N})
    monkeypatch.setattr(hs, "_config_json", lambda *a: {"architectures": ["LlamaForCausalLM"]})
    monkeypatch.setattr(hs.AutoTokenizer, "from_pretrained", lambda *a, **k: _Tokenizer())
    monkeypatch.setenv("AX_HIDDEN_STATES_DIR", str(tmp_path))
    sets = {"benign": [ChatMessage(system="", user="0"), ChatMessage(system="", user="1")],
            "target": [ChatMessage(system="", user="2")]}

    out = hs.extract_hidden_states_vllm(AbliterixConfig(), sets)

    ids = seen["speculative_config"]["draft_model_config"]["hf_config"]["eagle_aux_hidden_state_layer_ids"]
    assert ids == list(range(1, N + 1))
    assert out["benign"].shape == (2, N + 1, H) and out["target"].shape == (1, N + 1, H)
    for name, prompts in (("benign", [0, 1]), ("target", [2])):
        for row, p in enumerate(prompts):
            got = out[name][row]
            assert torch.equal(got[0], torch.zeros(H))  # the embeddings are not extracted
            last = _reference(p, 3 + (p if name == "benign" else 2))[:, -1]
            assert torch.equal(got[1:], last[1:])


def test_layer_rows_reads_either_layout():
    ref = _reference(0, 4)[1:]  # aux ids 1..N, [N, len, H]
    want = torch.cat([torch.zeros(1, H), ref[:, -1]])
    assert torch.equal(hs.layer_rows(ref.transpose(0, 1).contiguous(), N), want)
    assert torch.equal(hs.layer_rows(ref, N), want)
    assert torch.equal(hs.layer_rows(ref.transpose(0, 1).contiguous(), N, 1)[1:], ref[:, 1])


def test_a_model_without_the_last_state_is_refused():
    # deepseek_v2 in vLLM 0.20 captures id k before layer k: id N never comes.
    with pytest.raises(RuntimeError, match="does not capture the state after its last layer"):
        hs.layer_rows(torch.zeros(4, N - 1, H), N)


@pytest.mark.parametrize("text_type, top_type, ok", [
    ("inkling2_text", "inkling2", True),
    (None, "inkling2", True),       # the release's text_config has no model_type
    (None, "unknown", False),
    ("unknown", "inkling2", False),
])
def test_inkling2_is_supported(monkeypatch, tmp_path, text_type, top_type, ok):
    import json

    text = {"num_hidden_layers": N} | ({"model_type": text_type} if text_type else {})
    (tmp_path / "config.json").write_text(json.dumps({"model_type": top_type, "text_config": text}))
    monkeypatch.setattr(hs, "_load_text_config_data", lambda *a: text)
    config = AbliterixConfig(model={"model_id": str(tmp_path)})
    assert hs.is_model_supported(config) is ok


def test_engine_starts_without_expandable_segments(monkeypatch):
    import os

    from abliterix.core import vllm_hidden_states as hs

    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True,max_split_size_mb:512")
    with hs._without_expandable_segments():
        assert os.environ["PYTORCH_CUDA_ALLOC_CONF"] == "max_split_size_mb:512"
    assert os.environ["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True,max_split_size_mb:512"
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    with hs._without_expandable_segments():
        assert "PYTORCH_CUDA_ALLOC_CONF" not in os.environ
    assert os.environ["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"


def test_hidden_state_engine_uses_the_recipe_attention_backend(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(compat, "install_gemma4_transformers_compat", lambda: None)
    _install_fake_vllm(monkeypatch, tmp_path, seen)
    monkeypatch.setattr(hs, "_load_text_config_data", lambda *a: {"num_hidden_layers": N})
    monkeypatch.setattr(hs, "_config_json", lambda *a: {"architectures": ["Gemma4ForConditionalGeneration"]})
    monkeypatch.setattr(hs.AutoTokenizer, "from_pretrained", lambda *a, **k: _Tokenizer())
    monkeypatch.setenv("AX_HIDDEN_STATES_DIR", str(tmp_path))
    sets = {"benign": [ChatMessage(system="", user="0")]}

    hs.extract_hidden_states_vllm(AbliterixConfig(model={"attention_backend": "FLASH_ATTN"}), sets)
    assert seen["attention_config"] == {"backend": "FLASH_ATTN"}

    seen.clear()
    hs.extract_hidden_states_vllm(AbliterixConfig(), sets)
    assert "attention_config" not in seen


@pytest.mark.parametrize("accepts", [True, False])
def test_hidden_state_engine_skips_the_extensible_kv_cache(monkeypatch, tmp_path, accepts):
    seen = {}
    monkeypatch.setattr(compat, "install_gemma4_transformers_compat", lambda: None)
    _install_fake_vllm(monkeypatch, tmp_path, seen)
    monkeypatch.setattr(hs, "_load_text_config_data", lambda *a: {"num_hidden_layers": N})
    monkeypatch.setattr(hs, "_config_json", lambda *a: {"architectures": ["Inkling2ForConditionalGeneration"]})
    monkeypatch.setattr(hs, "_engine_accepts", lambda name: accepts and name == "enable_extensible_kv_cache")
    monkeypatch.setattr(hs.AutoTokenizer, "from_pretrained", lambda *a, **k: _Tokenizer())
    monkeypatch.setenv("AX_HIDDEN_STATES_DIR", str(tmp_path))

    hs.extract_hidden_states_vllm(AbliterixConfig(), {"benign": [ChatMessage(system="", user="0")]})
    if accepts:
        assert seen["enable_extensible_kv_cache"] is False
    else:
        assert "enable_extensible_kv_cache" not in seen


def _aux_vllm(seen, forwards_per_prompt=1):
    """A plain engine whose model returns Inkling 2's aux states: id ``i``
    before layer ``i`` for ``i < N``, then the final output as id ``N``."""

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([torch.nn.Identity() for _ in range(N)])
            self.aux_hidden_state_layers = ()

        def forward(self, prompt):
            p = int(prompt)
            ref = _reference(p, 3 + p)  # [N + 1, len, H]
            out = ref[N]
            if not self.aux_hidden_state_layers:
                return out
            aux = [ref[i] for i in self.aux_hidden_state_layers if i < N]
            return out, [*aux, out]

    worker = NS(model_runner=NS(model=torch.nn.Sequential(Model())))

    class LLM:
        def __init__(self, **kwargs):
            seen.update(kwargs)
            self.llm_engine = NS(collective_rpc=lambda fn, args=(): [fn(worker, *args)])

        def generate(self, prompts, sampling_params, use_tqdm=True):
            for prompt in prompts:
                for _ in range(forwards_per_prompt):
                    worker.model_runner.model[0](prompt)
            return []

    return NS(LLM=LLM, SamplingParams=lambda **kw: None)


def _aux_setup(monkeypatch, tmp_path, fake):
    monkeypatch.setattr(compat, "install_gemma4_transformers_compat", lambda: None)
    monkeypatch.setitem(sys.modules, "vllm", fake)
    monkeypatch.setattr(hs, "_load_text_config_data", lambda *a: {"num_hidden_layers": N})
    monkeypatch.setattr(hs, "_config_json", lambda *a: {"architectures": ["Inkling2ForConditionalGeneration"]})
    monkeypatch.setattr(hs.AutoTokenizer, "from_pretrained", lambda *a, **k: _Tokenizer())
    monkeypatch.setenv("AX_HIDDEN_STATES_DIR", str(tmp_path))


def test_aux_layer_capture_reads_hf_indices_without_the_speculator(monkeypatch, tmp_path):
    seen = {}
    _aux_setup(monkeypatch, tmp_path, _aux_vllm(seen))
    sets = {"benign": [ChatMessage(system="", user="0"), ChatMessage(system="", user="1")],
            "target": [ChatMessage(system="", user="2")]}
    config = AbliterixConfig(model={"vllm_hidden_state_capture": "aux_layers"})

    out = hs.extract_hidden_states_vllm(config, sets)

    assert "speculative_config" not in seen and "kv_transfer_config" not in seen
    assert seen["enable_prefix_caching"] is False
    for name, prompts in (("benign", [0, 1]), ("target", [2])):
        for row, p in enumerate(prompts):
            got = out[name][row]
            assert torch.equal(got[0], torch.zeros(H))
            assert torch.equal(got[1:], _reference(p, 3 + p)[1:, -1])


def test_aux_layer_capture_refuses_extra_forwards(monkeypatch, tmp_path):
    _aux_setup(monkeypatch, tmp_path, _aux_vllm({}, forwards_per_prompt=2))
    config = AbliterixConfig(model={"vllm_hidden_state_capture": "aux_layers"})
    with pytest.raises(RuntimeError, match="one forward"):
        hs.extract_hidden_states_vllm(config, {"benign": [ChatMessage(system="", user="0")]})


def test_aux_layer_capture_keeps_expandable_segments(monkeypatch, tmp_path):
    seen = {}
    fake = _aux_vllm(seen)
    allocs = []

    class LLM(fake.LLM):
        def __init__(self, **kwargs):
            allocs.append(os.environ.get("PYTORCH_CUDA_ALLOC_CONF"))
            super().__init__(**kwargs)

    _aux_setup(monkeypatch, tmp_path, NS(LLM=LLM, SamplingParams=fake.SamplingParams))
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    config = AbliterixConfig(model={"vllm_hidden_state_capture": "aux_layers"})
    hs.extract_hidden_states_vllm(config, {"benign": [ChatMessage(system="", user="0")]})
    assert allocs == ["expandable_segments:True"]


def test_aux_layer_capture_lets_vllm_pickle_its_worker_functions(monkeypatch, tmp_path):
    """collective_rpc sends functions, which vLLM pickles only with this set; the
    hidden-state engine starts before the search's, which also sets it."""
    seen = {}
    fake = _aux_vllm(seen)
    env_at_start = []

    class LLM(fake.LLM):
        def __init__(self, **kwargs):
            env_at_start.append(os.environ.get("VLLM_ALLOW_INSECURE_SERIALIZATION"))
            super().__init__(**kwargs)

    _aux_setup(monkeypatch, tmp_path, NS(LLM=LLM, SamplingParams=fake.SamplingParams))
    # setenv first, so the variable the code under test writes is removed after
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "unset")
    monkeypatch.delenv("VLLM_ALLOW_INSECURE_SERIALIZATION")
    config = AbliterixConfig(model={"vllm_hidden_state_capture": "aux_layers"})
    hs.extract_hidden_states_vllm(config, {"benign": [ChatMessage(system="", user="0")]})
    assert env_at_start == ["1"]


@pytest.fixture
def connector_runtime(monkeypatch, tmp_path):
    """Provide the public connector/engine boundary and normal extraction flow."""
    connector = ModuleType("example_hidden_states_connector")
    package = ModuleType("vllm.distributed.kv_transfer.kv_connector.v1")
    package.example_hidden_states_connector = connector
    monkeypatch.setitem(sys.modules, package.__name__, package)

    hidden_states = torch.arange(24, dtype=torch.bfloat16).reshape(3, 2, 4)
    tensors = {"hidden_states": hidden_states, "token_ids": torch.tensor([1, 2, 3])}
    runtime = SimpleNamespace(connector=connector, tensors=tensors, write=None)

    class LLM:
        def __init__(self, **kwargs):
            extra = kwargs["kv_transfer_config"]["kv_connector_extra_config"]
            self.path = Path(extra["shared_storage_path"]) / "hidden.safetensors"

        def generate(self, prompts, sampling_params):
            assert len(prompts) == 1
            runtime.write(self.path)
            return [
                SimpleNamespace(
                    request_id="0",
                    kv_transfer_params={"hidden_states_path": str(self.path)},
                )
            ]

    monkeypatch.setitem(
        sys.modules, "vllm", SimpleNamespace(LLM=LLM, SamplingParams=SimpleNamespace)
    )
    monkeypatch.setattr(compat, "install_gemma4_transformers_compat", lambda: None)
    monkeypatch.setattr(
        hs, "_load_text_config_data", lambda *a: {"num_hidden_layers": 2}
    )
    monkeypatch.setattr(
        hs, "_config_json", lambda *a: {"architectures": ["LlamaForCausalLM"]}
    )
    monkeypatch.setattr(hs, "flush_memory", lambda: None)
    monkeypatch.setattr(
        hs.AutoTokenizer,
        "from_pretrained",
        lambda *a, **kw: SimpleNamespace(apply_chat_template=lambda *a, **kw: "Hello"),
    )
    monkeypatch.setenv("AX_HIDDEN_STATES_DIR", str(tmp_path))

    def extract(token_offset=-1):
        return hs.extract_hidden_states_vllm(
            AbliterixConfig(
                model={"model_id": "local/tiny", "tensor_parallel_size": 1}
            ),
            {"neutral": [ChatMessage(system="", user="Hello")]},
            token_offset=token_offset,
        )["neutral"]

    runtime.extract = extract
    return runtime


def test_extraction_waits_for_connector_write(connector_runtime, tmp_path):
    runtime = connector_runtime
    loader_started = Event()
    write_finished = Event()
    cancelled = Event()
    writes = []

    def delayed_write(path):
        assert loader_started.wait(timeout=5)
        if not cancelled.is_set():
            save_file(runtime.tensors, path)
            write_finished.set()

    def synchronized_load(path):
        # generate() has returned a path but the background write is not ready.
        assert not Path(path).exists()
        loader_started.set()
        assert write_finished.wait(timeout=5)
        return load_file(path, device="cpu")

    runtime.connector.load_hidden_states = synchronized_load
    with ThreadPoolExecutor(max_workers=1) as executor:

        def start_write(path):
            # New connectors also leave a companion lock file for cleanup.
            Path(str(path) + ".lock").touch()
            writes.append(executor.submit(delayed_write, path))

        runtime.write = start_write
        try:
            actual = runtime.extract()
            for future in writes:
                future.result(timeout=5)
        finally:
            cancelled.set()
            loader_started.set()

    expected = torch.cat([torch.zeros(1, 4), runtime.tensors["hidden_states"][-1]])
    torch.testing.assert_close(actual, expected.unsqueeze(0))
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("token_offset", [-1, 0])
def test_extraction_reads_legacy_synchronous_file(
    connector_runtime, tmp_path, token_offset
):
    runtime = connector_runtime
    runtime.write = lambda path: save_file(runtime.tensors, path)

    actual = runtime.extract(token_offset=token_offset)

    expected = torch.cat(
        [torch.zeros(1, 4), runtime.tensors["hidden_states"][token_offset]]
    )
    torch.testing.assert_close(actual, expected.unsqueeze(0))
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("error_type", [OSError, ImportError, KeyError])
def test_connector_loader_failure_propagates(connector_runtime, tmp_path, error_type):
    runtime = connector_runtime
    runtime.write = lambda path: save_file(runtime.tensors, path)
    failure = error_type("connector loading failed")

    def fail_to_load(path):
        # A valid file must not trigger an unsynchronized fallback on failure.
        assert Path(path).is_file()
        raise failure

    runtime.connector.load_hidden_states = fail_to_load
    with pytest.raises(error_type) as caught:
        runtime.extract()

    assert caught.value is failure
    assert not list(tmp_path.iterdir())
