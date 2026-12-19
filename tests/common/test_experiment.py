import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from qcrypto.common.experiment import (
    ExperimentPaths,
    base_parser,
    load_csv,
    load_json,
    project_root,
    run_metadata,
    save_csv,
    save_figure,
    save_json,
    timed,
)


def test_project_root_has_pyproject():
    assert (project_root() / "pyproject.toml").exists()


def test_paths_created(tmp_path):
    paths = ExperimentPaths.at(tmp_path)
    assert paths.results.is_dir()
    assert paths.figures.is_dir()


def test_parser_defaults_and_flags(tmp_path):
    parser = base_parser("demo", default_seed=7)
    args = parser.parse_args([])
    assert (args.seed, args.quick, args.plot_only, args.out_root) == (7, False, False, None)
    args = parser.parse_args(["--seed", "3", "--quick", "--plot-only", "--out-root", str(tmp_path)])
    assert (args.seed, args.quick, args.plot_only, args.out_root) == (3, True, True, tmp_path)


def test_metadata_is_serialisable():
    meta = run_metadata("e00", 5, {"sizes": [1, 2]})
    assert meta["seed"] == 5
    assert meta["params"] == {"sizes": [1, 2]}
    assert meta["packages"]["numpy"] == np.__version__
    json.dumps(meta)


def test_json_roundtrip_keeps_big_ints_and_numpy(tmp_path):
    paths = ExperimentPaths.at(tmp_path)
    payload = {
        "n": 2**2048 + 1,
        "x": np.float64(0.5),
        "k": np.int64(3),
        "arr": np.arange(3),
        "b": np.bool_(True),
    }
    save_json(paths, "demo", payload)
    back = load_json(paths, "demo")
    assert back == {"n": 2**2048 + 1, "x": 0.5, "k": 3, "arr": [0, 1, 2], "b": True}
    with pytest.raises(TypeError, match="serialise"):
        save_json(paths, "bad", {"x": object()})


def test_csv_roundtrip(tmp_path):
    paths = ExperimentPaths.at(tmp_path)
    save_csv(paths, "rows", [{"a": 1, "b": 2}, {"a": 3, "c": 4}])
    assert load_csv(paths, "rows") == [
        {"a": "1", "b": "2", "c": ""},
        {"a": "3", "b": "", "c": "4"},
    ]
    with pytest.raises(ValueError, match="no rows"):
        save_csv(paths, "empty", [])


def test_save_figure_writes_pdf_and_png(tmp_path):
    paths = ExperimentPaths.at(tmp_path)
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    pdf, png = save_figure(fig, paths, "fig")
    plt.close(fig)
    assert pdf.stat().st_size > 0
    assert png.stat().st_size > 0


def test_timed():
    result, seconds = timed(lambda: sum(range(1000)))
    assert result == 499500
    assert seconds >= 0.0
