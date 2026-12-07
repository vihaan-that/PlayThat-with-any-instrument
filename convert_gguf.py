"""Convert a muscriptor.cpp GGUF checkpoint back to the safetensors layout the official
`muscriptor` Python package loads, so the pipeline can run it on the Apple GPU via PyTorch.

  .venv/bin/python convert_gguf.py models/gguf/muscriptor-large-f16.gguf models/muscriptor-large/model.safetensors

Mapping from DamRsn/muscriptor.cpp docs/MODEL.md ("Tensor map"). The GGUF reader only parses
tensor data; nothing in the file is executed. The loader's strict load_state_dict is the check
that every tensor is present with the right shape.
"""
import re
import sys
from pathlib import Path

import numpy as np
import torch
from gguf import GGUFReader
from muscriptor import transcription_model as tm
from safetensors.torch import save_file

BLOCK = {
    "attn_norm.weight": "norm1.weight", "attn_norm.bias": "norm1.bias",
    "attn_qkv.weight": "self_attn.in_proj_weight", "attn_out.weight": "self_attn.out_proj.weight",
    "ffn_norm.weight": "norm2.weight", "ffn_norm.bias": "norm2.bias",
    "ffn_up.weight": "linear1.weight", "ffn_down.weight": "linear2.weight",
}


def main(src: str, dst: str):
    # full names of the conditioner tensors, taken from the reference architecture
    ref = list(tm._build_model(torch.device("cpu"), tm._CONFIGS["small"]).state_dict().keys())

    def find(suffix: str) -> str:
        hits = [k for k in ref if k.endswith(suffix)]
        if len(hits) != 1:
            raise SystemExit(f"cannot map {suffix!r}: {hits}")
        return hits[0]

    static = {
        "token_embd.weight": "emb.0.weight",
        "output.weight": "linears.0.weight",
        "output_norm.weight": "out_norm.weight",
        "output_norm.bias": "out_norm.bias",
        "cond.mel_fb.weight": find("self_wav.mel_spec_transform.mel_scale.fb"),
        "cond.stft_window": find("self_wav.mel_spec_transform.spectrogram.window"),
        "cond.proj.weight": find("self_wav.output_proj.weight"),
        "cond.proj.bias": find("self_wav.output_proj.bias"),
        "cond.instrument_group.weight": find("instrument_group.embed.weight"),
        "cond.dataset_name.weight": find("dataset_name.embed.weight"),
    }
    reader = GGUFReader(src)
    meta = {f.name: f for f in reader.fields.values()}
    print("format_version:", bytes(meta["muscriptor.format_version"].parts[-1]).decode(errors="ignore")
          if "muscriptor.format_version" in meta else "?")
    out = {}
    for t in reader.tensors:
        m = re.match(r"blk\.(\d+)\.(.+)", t.name)
        key = f"transformer.layers.{m.group(1)}.{BLOCK[m.group(2)]}" if m else static.get(t.name)
        if key is None:
            raise SystemExit(f"unknown GGUF tensor {t.name}")
        arr = np.array(t.data)  # numpy shape is ggml's ne reversed == torch (out, in)
        if t.name == "cond.mel_fb.weight":
            arr = arr.T  # transposed on conversion, see docs/MODEL.md
        out[key] = torch.from_numpy(np.ascontiguousarray(arr))
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    save_file(out, dst)
    print(f"wrote {len(out)} tensors -> {dst}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
