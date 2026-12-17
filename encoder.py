"""Extract the input to DistilBERT's last learned scale and bias."""
import json
from pathlib import Path
import sys

import numpy as np
import onnx
import onnxruntime as ort
from tokenizers import Tokenizer


def encoder(folder):
    model = onnx.load(folder / "distil.onnx")
    graph = model.graph
    target = "/distilbert/transformer/layer.5/output_layer_norm/Div_output_0"
    params = [onnx.numpy_helper.to_array(next(v for v in graph.initializer if
              v.name == "distilbert.transformer.layer.5.output_layer_norm."+k))
              for k in ["weight", "bias"]]
    stop = next(i for i,n in enumerate(graph.node) if target in n.output)
    del graph.node[stop+1:]
    used = {v for n in graph.node for v in n.input}
    keep = [v for v in graph.initializer if v.name in used]
    del graph.initializer[:]
    graph.initializer.extend(keep)
    del graph.output[:]
    graph.output.append(onnx.helper.make_tensor_value_info(target, onnx.TensorProto.FLOAT, [None,None,768]))
    options = ort.SessionOptions()
    options.log_severity_level = 3
    options.intra_op_num_threads = 3
    session = ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])
    tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
    tok.enable_truncation(max_length=32)
    tok.enable_padding(length=32)
    return tok, session, params


def pool(session, ids):
    mask = (ids != 0).astype(np.int64)
    z = session.run(None, {"input_ids":ids, "attention_mask":mask})[0]
    return ((z * mask[:,:,None]).sum(1) / mask.sum(1,keepdims=True)).astype(np.float32)


def extract(folder):
    from inference import download
    from benchmark import load
    download(folder)
    texts, _, _, digest = load(folder / "emscad.zip")
    assert digest == json.loads(Path("results.json").read_text())["csv_sha256"]
    tok, session, params = encoder(folder)
    ids = np.array([tok.encode(t[:768]).ids for t in texts], dtype=np.int64)
    unique, inverse = np.unique(ids, axis=0, return_inverse=True)
    dest = np.zeros((len(unique),768), dtype=np.float32)
    for i in range(0,len(unique),32):
        dest[i:i+32] = pool(session, unique[i:i+32])
        if i % 640 == 0:
            print(i, len(unique), flush=True)
    np.savez(folder / "states.npz", x=dest[inverse.reshape(-1)], gamma=params[0], beta=params[1])


if __name__ == "__main__":
    extract(Path(sys.argv[1]))

