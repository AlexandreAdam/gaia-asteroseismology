"""Study 88's scoring (studies/88_gold_v3_scoring.py) on fake reference and arm files: the per-star constant cancels,
a wrong star fails, LSP roles stay apart, and the cells are weighted."""
import importlib.util
import json
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("s88", Path(__file__).parent.parent / "studies" / "88_gold_v3_scoring.py")
s88 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s88)


def _ref(folder, i, terms, lsp=False, role=None, seconds=(100.0, 200.0)):
    folder.mkdir(parents=True, exist_ok=True)
    meta = {"index": i, "snr": 1.0, "runs": [{"seconds": t} for t in seconds],
            **({"lsp": True, "lsp_role": role} if lsp else {})}
    runs = np.stack([terms + 0.01, terms - 0.01])
    np.savez(folder / f"star_{i:03d}.npz", terms=terms, terms_runs=runs, meta=np.array(json.dumps(meta)))


def _arm(folder, i, terms, lsp=False):
    folder.mkdir(parents=True, exist_ok=True)
    meta = {"index": i, "lsp": lsp, "arms": {"is4096": {"k_hat": 0.3, "seconds": 2.0}}}
    np.savez(folder / f"star_{i:03d}.npz", **{"is4096/terms": terms, "is4096/se": np.full(terms.size, 0.02)},
             meta=np.array(json.dumps(meta)))


def test_the_scoring_centres_each_star_flags_the_wrong_ones_and_keeps_roles_apart(tmp_path):
    rng = np.random.default_rng(0)
    runs = tmp_path / "runs"
    truth = {i: rng.normal(0, 1, 27) for i in range(4)}
    _ref(runs / "gold-v2" / "reference", 0, truth[0])                          # cell 0, no LSP
    _ref(runs / "gold-v3-no-lsp" / "reference", 120, truth[1])                 # cell 14
    _ref(runs / "gold-v3-lsp" / "reference", 0, truth[2], lsp=True, role="physical")
    _ref(runs / "gold-v3-lsp" / "reference", 1, truth[3], lsp=True, role="adversarial")
    arm = runs / "production-is-v0" / "production"
    _arm(arm, 0, truth[0] + 5.0)                                               # a constant: no error
    _arm(arm, 120, truth[1] + np.linspace(-1, 1, 27))                          # a slope: wrong
    arm_lsp = runs / "production-is-lsp-v0" / "production"                    # the LSP stars: a run of their own
    _arm(arm_lsp, 0, truth[2] - 2.0 + rng.normal(0, 0.02, 27), lsp=True)
    _arm(arm_lsp, 1, truth[3] + 0.3 * rng.normal(0, 1, 27), lsp=True)
    refs = s88.load_references(runs, counts_lsp=(1, 1) + (0,) * 13)
    assert {k[0] for k in refs} == {False, True} and refs[(False, 120)]["cell"] == 14
    a = {**s88.load_arm(arm, "is4096"), **s88.load_arm(arm_lsp, "is4096")}
    r = s88.score(a, refs, weights=np.full(15, 1 / 15))
    by = {(s["lsp"], s["star"]): s for s in r["stars"]}
    assert by[(False, 0)]["spread"] < 1e-9 and not by[(False, 0)]["fail"]
    assert by[(False, 120)]["fail"] and by[(True, 1)]["fail"] and not by[(True, 0)]["fail"]
    assert {t["role"] for t in r["cells"]} == {"none", "physical", "adversarial"}
    assert set(r["weighted"]) == {"none", "physical", "adversarial"}


def test_the_reference_cost_is_its_runs_summed_and_weighted_by_cell(tmp_path):
    runs = tmp_path / "runs"
    _ref(runs / "gold-v2" / "reference", 0, np.zeros(27), seconds=(100.0, 300.0))          # cell 0: 400 s
    _ref(runs / "gold-v2" / "reference", 1, np.zeros(27), seconds=(200.0, 400.0))          # cell 0: 600 s
    _ref(runs / "gold-v3-no-lsp" / "reference", 120, np.zeros(27), seconds=(1000.0, 1000.0))   # cell 14
    _ref(runs / "gold-v3-lsp" / "reference", 0, np.zeros(27), lsp=True, role="physical", seconds=(5000.0,))
    refs = s88.load_references(runs, counts_lsp=(1,) + (0,) * 14)
    w = np.zeros(15)
    w[0], w[14], w[7] = 0.25, 0.25, 0.5                                        # cell 7 has no reference: left out
    cost = s88.reference_cost(refs, w)
    assert cost["cells"][0]["seconds"] == 500.0 and cost["cells"][14]["seconds"] == 2000.0
    assert abs(cost["seconds"] - 1250.0) < 1e-9
    assert s88.reference_cost(refs, w, lsp=True)["cells"][0]["seconds"] == 5000.0
