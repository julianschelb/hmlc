"""Tests of the command-line tool."""

import json
from pathlib import Path

import pytest

import hmlc
from hmlc.cli import main


def test_methods(capsys):
    assert main(["methods"]) == 0
    assert "hierarchical-gliclass *" in capsys.readouterr().out


def test_train_predict_evaluate(tmp_path, example_dir, capsys):
    model = tmp_path / "prior"
    assert (
        main(
            [
                "-q",
                "train",
                "label-prior",
                "--data",
                str(example_dir),
                "--out",
                str(model),
                "--set",
                "seed=3",
            ]
        )
        == 0
    )
    assert (model / "hmlc.json").exists()
    out = tmp_path / "p.jsonl.gz"
    assert (
        main(["-q", "predict", str(model), str(example_dir / "test.jsonl"), "--out", str(out)]) == 0
    )
    capsys.readouterr()
    assert main(["-q", "evaluate", str(model), str(example_dir / "test.jsonl"), "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["test_docs"] == 8 and "bands" in report


def test_evaluate_prediction_files_with_the_research_protocol(fixtures, example_dir, capsys):
    expected = json.loads((fixtures / "expected_metrics.json").read_text())
    args = [
        "-q",
        "evaluate",
        str(fixtures / "predictions.jsonl.gz"),
        str(example_dir / "test.jsonl"),
        "--dev-predictions",
        str(fixtures / "predictions_dev.jsonl.gz"),
        "--dev-gold",
        str(example_dir / "dev.jsonl"),
        "--json",
    ]
    assert main(args) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["threshold"] == expected["threshold"]
    assert out["dev_hf1"] == pytest.approx(expected["dev_hf1"], abs=1e-12)
    assert out["hf1"] == pytest.approx(expected["test"]["hf1"], abs=1e-12)


def test_errors_exit_with_2(fixtures, example_dir, capsys):
    args = [
        "-q",
        "evaluate",
        str(fixtures / "predictions.jsonl.gz"),
        str(example_dir / "test.jsonl"),
    ]
    assert main(args) == 2
    assert "needs a threshold" in capsys.readouterr().err


def test_bad_setting(tmp_path, example_dir, capsys):
    args = [
        "-q",
        "train",
        "label-prior",
        "--data",
        str(example_dir),
        "--out",
        str(tmp_path / "m"),
        "--set",
        "sed=3",
    ]
    assert main(args) == 2
    assert "Did you mean 'seed'" in capsys.readouterr().err


def test_version(capsys):
    import hmlc

    with pytest.raises(SystemExit) as stop:
        main(["--version"])
    assert stop.value.code == 0
    assert capsys.readouterr().out.strip() == f"hmlc {hmlc.__version__}"


def test_help_shows_examples(capsys):
    with pytest.raises(SystemExit):
        main(["--help"])
    assert "hmlc finetune label-prior --data my-data/ --out my-model/" in capsys.readouterr().out


def test_train_checks_the_output_folder_before_it_trains(tmp_path, monkeypatch, capsys):
    from hmlc.methods.baselines.label_prior import LabelPrior

    occupied = tmp_path / "notes"
    occupied.mkdir()
    (occupied / "todo.txt").write_text("keep me")

    def no_fit(*args, **kwargs):
        raise AssertionError("fit must not run when the output folder is refused")

    monkeypatch.setattr(LabelPrior, "fit", no_fit)
    example = Path(hmlc.datasets.__file__).parent / "data" / "example"
    assert main(["-q", "train", "label-prior", "--data", str(example), "--out", str(occupied)]) == 2
    assert "is not empty and holds no saved model" in capsys.readouterr().err
    assert (occupied / "todo.txt").read_text() == "keep me"


def test_predict_creates_the_folder_of_its_output(tmp_path, capsys):
    example = Path(hmlc.datasets.__file__).parent / "data" / "example"
    model = tmp_path / "prior"
    assert main(["-q", "train", "label-prior", "--data", str(example), "--out", str(model)]) == 0
    out = tmp_path / "new" / "folder" / "predictions.jsonl.gz"
    assert main(["-q", "predict", str(model), str(example / "test.jsonl"), "--out", str(out)]) == 0
    assert out.exists()


def test_a_missing_file_gives_an_error_line_not_a_traceback(tmp_path, capsys):
    example = Path(hmlc.datasets.__file__).parent / "data" / "example"
    model = tmp_path / "prior"
    assert main(["-q", "train", "label-prior", "--data", str(example), "--out", str(model)]) == 0
    code = main(
        [
            "-q",
            "predict",
            str(model),
            str(tmp_path / "nothing.jsonl"),
            "--out",
            str(tmp_path / "o.jsonl"),
        ]
    )
    assert code == 2 and capsys.readouterr().err.startswith("error: ")


@pytest.mark.parametrize("top", ["0", "-3", "many"])
def test_predict_needs_a_positive_number_of_nodes(top, tmp_path, capsys):
    with pytest.raises(SystemExit) as stop:
        main(["predict", str(tmp_path), "x.jsonl", "--out", "o.jsonl", "--top", top])
    assert stop.value.code == 2 and "--top" in capsys.readouterr().err


def test_train_refuses_an_output_folder_it_cannot_write_before_it_trains(
    tmp_path, monkeypatch, capsys
):
    from hmlc.methods.baselines.label_prior import LabelPrior

    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0o500)
    monkeypatch.setattr(LabelPrior, "fit", lambda *a, **k: pytest.fail("fit must not run"))
    example = Path(hmlc.datasets.__file__).parent / "data" / "example"
    try:
        code = main(
            ["-q", "train", "label-prior", "--data", str(example), "--out", str(locked / "m")]
        )
    finally:
        locked.chmod(0o700)
    assert code == 2 and "cannot be written" in capsys.readouterr().err


def test_train_refuses_the_current_folder_as_output(tmp_path, monkeypatch, capsys):
    from hmlc.methods.baselines.label_prior import LabelPrior

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(LabelPrior, "fit", lambda *a, **k: pytest.fail("fit must not run"))
    example = Path(hmlc.datasets.__file__).parent / "data" / "example"
    assert main(["-q", "train", "label-prior", "--data", str(example), "--out", "."]) == 2
    assert "folder of its own" in capsys.readouterr().err


def test_methods_refuses_an_unknown_family(capsys):
    assert main(["methods", "--family", "nope"]) == 2
    assert "zero-shot" in capsys.readouterr().err


def test_evaluate_reads_the_gold_file_whatever_its_name(tmp_path, example_dir, capsys):
    model = tmp_path / "prior"
    assert (
        main(["-q", "finetune", "label-prior", "--data", str(example_dir), "--out", str(model)])
        == 0
    )
    gold = tmp_path / "gold.json"
    gold.write_bytes((example_dir / "test.jsonl").read_bytes())
    capsys.readouterr()
    assert main(["-q", "evaluate", str(model), str(gold), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["test_docs"] == 8


def test_finetune_names_the_option_for_missing_training_documents(example_dir, tmp_path, capsys):
    out = tmp_path / "model"
    args = ["--taxonomy", str(example_dir / "taxonomy.tsv"), "--out", str(out)]
    assert (
        main(["-q", "finetune", "label-prior", *args, "--dev", str(example_dir / "dev.jsonl")]) == 2
    )
    assert "--train" in capsys.readouterr().err
    assert main(["-q", "finetune", "name-match", *args]) == 2
    assert "--dev" in capsys.readouterr().err
    assert not out.exists()


def test_the_help_of_finetune_says_what_the_command_does(capsys):
    with pytest.raises(SystemExit):
        main(["finetune", "--help"])
    assert "Fine-tune a method" in capsys.readouterr().out
