from detgraph.cli import main


def test_cli_synthetic_smoke():
    # Keep this tiny so CI/dev is fast.
    rc = main(
        [
            "synthetic",
            "--model",
            "planted",
            "--n",
            "80",
            "--p",
            "0.08",
            "--s",
            "12",
            "--p_plant",
            "0.3",
            "--reps",
            "5",
            "--stat",
            "projector",
            "--k",
            "5",
            "--seed",
            "0",
        ]
    )
    assert rc == 0


def test_cli_sbm_sweep_smoke():
    rc = main(
        [
            "sbm-sweep",
            "--n",
            "80",
            "--p_in0",
            "0.10",
            "--p_out0",
            "0.02",
            "--delta-min",
            "0.0",
            "--delta-max",
            "0.02",
            "--delta-num",
            "3",
            "--reps",
            "6",
            "--stat",
            "eigvals",
            "--k",
            "5",
            "--seed",
            "0",
        ]
    )
    assert rc == 0


def test_cli_localize_smoke():
    rc = main(
        [
            "localize",
            "--n",
            "80",
            "--p",
            "0.08",
            "--s",
            "12",
            "--p_plant",
            "0.3",
            "--k",
            "5",
            "--seed",
            "0",
        ]
    )
    assert rc == 0


def test_cli_sbmflip_synthetic_smoke():
    rc = main(
        [
            "synthetic",
            "--model",
            "sbmflip",
            "--n",
            "80",
            "--p_in0",
            "0.10",
            "--p_out0",
            "0.02",
            "--flip-s",
            "10",
            "--reps",
            "8",
            "--stat",
            "eigvals",
            "--k",
            "5",
            "--seed",
            "0",
        ]
    )
    assert rc == 0


def test_cli_localize_sbmflip_smoke():
    rc = main(
        [
            "localize-sbmflip",
            "--n",
            "80",
            "--p_in",
            "0.10",
            "--p_out",
            "0.02",
            "--flip-s",
            "10",
            "--k",
            "5",
            "--seed",
            "0",
        ]
    )
    assert rc == 0


def test_cli_sbm_grid_smoke():
    rc = main(
        [
            "sbm-grid",
            "--ns",
            "60,80",
            "--p_in0",
            "0.10",
            "--p_out0",
            "0.02",
            "--delta-min",
            "0.0",
            "--delta-max",
            "0.01",
            "--delta-num",
            "3",
            "--reps",
            "6",
            "--stat",
            "eigvals",
            "--k",
            "5",
            "--seed",
            "0",
        ]
    )
    assert rc == 0


def test_cli_combine_grid_smoke(tmp_path):
    # Generate two small grid files with different delta ranges and then combine them.
    # We use the artifacts/ folder (not tmp_path) because detgraph writes artifacts via artifact_path.
    rc1 = main(
        [
            "sbm-grid",
            "--ns",
            "60",
            "--delta-min",
            "0.0",
            "--delta-max",
            "0.0",
            "--delta-num",
            "1",
            "--reps",
            "2",
            "--stat",
            "eigvals",
            "--k",
            "5",
            "--seed",
            "123",
        ]
    )
    assert rc1 == 0

    rc2 = main(
        [
            "sbm-grid",
            "--ns",
            "60",
            "--delta-min",
            "0.01",
            "--delta-max",
            "0.01",
            "--delta-num",
            "1",
            "--reps",
            "2",
            "--stat",
            "eigvals",
            "--k",
            "5",
            "--seed",
            "456",
        ]
    )
    assert rc2 == 0

    # Combine whatever grid CSVs exist (pattern-restricted) into one.
    rc3 = main(
        [
            "combine-grid",
            "--root",
            "artifacts",
            "--pattern",
            "sbm_grid_constdens_stateigvals_ns60_*.csv",
            "--out-prefix",
            "test_sbm_grid_constdens_ns60",
        ]
    )
    assert rc3 == 0


def test_cli_paper_constdens_smoke():
    # Tiny run: one n, one delta, two reps, two seeds.
    rc = main(
        [
            "paper-constdens",
            "--ns",
            "60",
            "--seeds",
            "1,2",
            "--delta-min",
            "0.0",
            "--delta-max",
            "0.0",
            "--delta-num",
            "1",
            "--reps",
            "2",
            "--stat",
            "eigvals",
            "--k",
            "5",
            "--out-prefix",
            "test_paper_constdens",
        ]
    )
    assert rc == 0
