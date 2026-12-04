"""End-to-end through ONNX Runtime with a tiny synthetic model (no download).

The model ignores its input and always outputs one known YOLO prediction,
so we can check that backend -> decode -> un-letterbox -> CLI all agree.
"""

import json

import cv2
import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
from onnx import TensorProto, helper  # noqa: E402

from edgevision.backends import load_backend  # noqa: E402
from edgevision.cli import main  # noqa: E402
from edgevision.diagnostics import inspect_model  # noqa: E402
from edgevision.pipeline import DetectionPipeline  # noqa: E402

SIZE, N = 64, 100


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory):
    const = np.zeros((1, 84, N), np.float32)
    const[0, :4, 0] = [32, 32, 16, 8]  # box centred in the 64x64 input
    const[0, 4 + 2, 0] = 0.9            # class 2 = car
    graph = helper.make_graph(
        [
            helper.make_node("ReduceSum", ["images"], ["s"], keepdims=0),
            helper.make_node("Mul", ["s", "zero"], ["z"]),
            helper.make_node("Add", ["z", "pred"], ["output0"]),
        ],
        "tiny_yolo",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, SIZE, SIZE])],
        [helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 84, N])],
        [helper.make_tensor("zero", TensorProto.FLOAT, [], [0.0]),
         helper.make_tensor("pred", TensorProto.FLOAT, const.shape, const.ravel())],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    path = tmp_path_factory.mktemp("m") / "tiny_64.onnx"
    onnx.save(model, str(path))
    return path


def test_backend_reads_input_size_from_model(tiny_model):
    b = load_backend(tiny_model, threads=1)
    assert (b.name, b.layout, b.input_size, b.threads) == ("onnxruntime", "NCHW", SIZE, 1)


def test_pipeline_maps_box_back_to_original_frame(tiny_model):
    pipe = DetectionPipeline(load_backend(tiny_model, threads=1))
    frame = np.zeros((128, 256, 3), np.uint8)  # 2:1 -> scale 0.25, 16 px bars top/bottom
    (d,) = pipe(frame)
    assert d.class_id == 2 and d.score == pytest.approx(0.9)
    # input box x 24..40, y 28..36 ; minus padding (0, 16) ; / 0.25
    assert (d.x1, d.y1, d.x2, d.y2) == pytest.approx((96, 48, 160, 80))
    assert len(pipe.times.inference_ms) == 1 and pipe.last_raw.shape == (1, 84, N)


def test_inspect_model(tiny_model):
    info = inspect_model(tiny_model)
    assert info["inputs"][0]["shape"] == [1, 3, SIZE, SIZE]
    assert info["quantized"] is False and info["ops"]["ReduceSum"] == 1


def test_cli_detect_benchmark_compare(tiny_model, tmp_path, capsys):
    src = tmp_path / "img"
    src.mkdir()
    cv2.imwrite(str(src / "a.jpg"), np.zeros((128, 256, 3), np.uint8))
    main(["detect", "--model", str(tiny_model), "--source", str(src), "--save-dir", str(tmp_path / "out"),
          "--threads", "1"])
    assert (tmp_path / "out" / "frame_0000.jpg").exists()
    assert "car 0.90" in capsys.readouterr().out

    csv_out = tmp_path / "bench.csv"
    main(["benchmark", "--models", str(tiny_model), "--source", str(src), "--runs", "3", "--warmup", "1",
          "--output", str(csv_out), "--threads", "1"])
    header = csv_out.read_text().splitlines()[0]
    assert "infer_p95_ms" in header and "usable_cpus" in header

    capsys.readouterr()
    main(["compare", "--ref", str(tiny_model), "--test", str(tiny_model), "--source", str(src), "--threads", "1"])
    line = capsys.readouterr().out.strip().splitlines()[-1]
    result = json.loads(line.split(": ", 1)[1])
    assert result["matched"] == 1 and result["score_cosine"] == pytest.approx(1.0)


def test_cli_eval(tiny_model, tmp_path, capsys):
    (tmp_path / "images").mkdir()
    (tmp_path / "labels").mkdir()
    cv2.imwrite(str(tmp_path / "images" / "a.jpg"), np.zeros((128, 256, 3), np.uint8))
    # ground truth = exactly the box the tiny model predicts (96..160, 48..80 in a 256x128 frame)
    (tmp_path / "labels" / "a.txt").write_text("2 0.5 0.5 0.25 0.25\n")
    main(["eval", "--model", str(tiny_model), "--data", str(tmp_path), "--threads", "1"])
    res = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert res["mAP50_95"] == pytest.approx(1.0) and res["images"] == 1
