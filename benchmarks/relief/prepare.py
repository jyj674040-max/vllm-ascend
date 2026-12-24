# SPDX-License-Identifier: Apache-2.0
import json
import pathlib


def prepare_model(p: pathlib.Path):
    q = pathlib.Path("model").resolve()
    q.mkdir(exist_ok=True)
    idx = json.loads((p / "model.safetensors.index.json").read_text())["weight_map"]
    layers = {int(k.split(".")[2]) for k in idx if k.startswith("model.layers.")}
    assert layers == set(range(48))
    assert all((p / f).exists() for f in set(idx.values()))
    assert all(
        f"model.layers.{i}.mlp.experts.{e}.{g}_proj.weight" in idx
        for i in layers
        for e in range(128)
        for g in ["gate", "up", "down"]
    )
    cfg = json.loads((p / "config.json").read_text())
    cfg["num_hidden_layers"] = len(layers)
    (q / "config.json").write_text(json.dumps(cfg, indent=2))
    for f in p.iterdir():
        if f.name != "config.json" and not (q / f.name).is_symlink():
            (q / f.name).symlink_to(f)
    print(len(layers), len(set(idx.values())))
