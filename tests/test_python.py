import numpy as np
import torch

import qzero
from qzero.net import MIRROR_PLANES, MIRROR_POLICY, NetConfig, QNet, mirror_batch


def mirror_move(name: str) -> str:
    a = qzero.parse_action(name)
    return qzero.action_name(qzero.mirror_action(a))


def test_mirror_augmentation_matches_engine():
    rng = np.random.default_rng(0)
    for _ in range(30):
        st, ms = qzero.State(), qzero.State()
        for _ in range(int(rng.integers(0, 30))):
            legal = st.legal_moves()
            if not legal:
                break
            m = legal[int(rng.integers(len(legal)))]
            st.play(m)
            ms.play(mirror_move(m))
        x = torch.from_numpy(st.encode()[None])
        flip = st.to_move == 1
        canon = lambda a: qzero.flip_action(a) if flip else a  # noqa: E731
        pol = torch.zeros(1, qzero.NUM_ACTIONS)
        legal = [canon(a) for a in st.legal_actions()]
        pol[0, legal] = torch.rand(len(legal)) + 0.01
        xm, pm = mirror_batch(x, pol)
        assert torch.equal(xm[0], torch.from_numpy(ms.encode()))
        # Mirrored policy mass sits exactly on the mirrored position's legal moves.
        mirrored_legal = sorted(canon(a) for a in ms.legal_actions())
        assert sorted(torch.nonzero(pm[0]).flatten().tolist()) == mirrored_legal


def test_mirror_is_involution():
    assert np.array_equal(MIRROR_POLICY[MIRROR_POLICY], np.arange(qzero.NUM_ACTIONS))
    assert np.array_equal(MIRROR_PLANES[MIRROR_PLANES], np.arange(len(MIRROR_PLANES)))


def test_network_shapes():
    net = QNet(NetConfig(blocks=2, channels=16)).eval()
    x = torch.from_numpy(np.stack([qzero.State().encode()] * 3))
    logits, v = net(x)
    assert logits.shape == (3, qzero.NUM_ACTIONS)
    assert v.shape == (3,)
    assert torch.all(v.abs() <= 1)


def test_position_parsing_site_format():
    st = qzero.State.from_position("e4 / d7 / e3 e8 / 9 9 / 2", glendenning=True)
    assert st.pawns == ("e3", "e8")
    assert st.to_move == 1
    assert st.to_position() == "e3 / d6 / e3 e8 / 9 9 / 2"
    import pytest

    with pytest.raises(ValueError):
        st.play("e4h", glendenning=True)  # same wall as e3h in official notation


def test_engine_protocol_roundtrip():
    from qzero.engine import EngineSession
    from qzero.net import UniformEvaluator

    out = []
    eng = EngineSession(UniformEvaluator(), out.append, visits=64, batch=8, multipv=3)
    for line in [
        '{"token":"x","version":"0.0.0"}',
        "setoption name multipv value 2",
        "setposition  /  / e1 e9 / 10 10 / 1",
        "makemove e2 e8",
        "setoption name visits value 50",
        "go",
    ]:
        eng.handle(line)
    eng.wait()
    best = [l for l in out if l.startswith("bestmove")]
    assert len(best) == 1
    st = qzero.State.from_position("/ / e2 e8 / 10 10 / 1")
    assert best[0].split()[1] in st.legal_moves()
    infos = [l for l in out if l.startswith("info multipv")]
    assert infos and all(" pv " in l for l in infos)
    assert not any(l.startswith("log Error") for l in out)

    out.clear()
    eng.handle("go ponder")
    import time

    time.sleep(0.3)
    eng.handle("stop")
    assert any(l.startswith("info playertomove") for l in out)
    assert not any(l.startswith("bestmove") for l in out)

    out.clear()
    eng.handle("makemove z9")
    assert out and out[0].startswith("log Warning")


def test_tree_reuse_and_memory_limit():
    from qzero.net import UniformEvaluator
    from qzero.player import MctsPlayer

    player = MctsPlayer(UniformEvaluator(), visits=400, batch=8)
    st = qzero.State()
    s = player.search(st)
    total = s.visits
    best = s.top_moves(1)[0]
    # Searching the same position again reuses everything: no new work needed.
    assert player.search(st).visits == total
    # After the best move, the search starts from that move's subtree.
    st.play(best["move"])
    assert player.searcher.set_position(st) == best["visits"]
    # Reuse can be switched off.
    assert player.searcher.set_position(st, reuse=False) == 0
    # A tiny memory budget stops the search early instead of growing forever.
    player.searcher.set_memory_limit(1 << 20)
    s = player.search(qzero.State(), visits=1_000_000)
    assert s.full and s.visits < 1_000_000


def test_engine_ponderlimit_and_reuse():
    from qzero.engine import EngineSession
    from qzero.net import UniformEvaluator

    out = []
    eng = EngineSession(UniformEvaluator(), out.append, visits=300, batch=8)
    eng.handle("setoption name ponderlimit value 2000")
    assert eng.ponder_visit_limit == 2000
    eng.handle("setposition / / e1 e9 / 10 10 / 1")
    eng.handle("go ponder")
    eng.wait()  # stops by itself at the limit
    visits = [int(l.split()[l.split().index("visits") + 1]) for l in out if l.startswith("info playertomove")]
    assert visits[-1] >= 2000
    out.clear()
    eng.handle("go")  # the tree already holds >= 300 visits: answers immediately
    eng.wait()
    assert any(l.startswith("bestmove") for l in out)


def test_stop_control_file_and_url(tmp_path):
    import functools
    import http.server
    import threading

    from qzero.control import StopControl

    # Stop file: a leftover file is ignored, a new one stops (and is removed).
    f = tmp_path / "STOP"
    f.write_text("old")
    sc = StopControl(stop_file=f, handle_signals=False)
    assert not f.exists() and not sc.check()
    f.write_text("now")
    assert sc.check() and not f.exists()

    # Stop URL served locally.
    web = tmp_path / "web"
    web.mkdir()
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(web))
    handler.log_message = lambda *a: None
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_port}/STOP"
    try:
        (web / "STOP").write_text("running")
        sc = StopControl(stop_url=url, poll_seconds=0, handle_signals=False)
        assert not sc.check()  # same text as at start
        (web / "STOP").write_text("stop please")
        assert sc.check()
        # File missing at start, created later -> stop.
        (web / "STOP").unlink()
        sc = StopControl(stop_url=url, poll_seconds=0, handle_signals=False)
        assert not sc.check()
        (web / "STOP").write_text("x")
        assert sc.check()
        # Unreachable at start: the first answer becomes the baseline (no false stop).
        sc = StopControl(stop_url="http://127.0.0.1:9/STOP", poll_seconds=0, handle_signals=False)
        sc.stop_url = url
        assert not sc.check()
        assert not sc.check()
        (web / "STOP").write_text("changed")
        assert sc.check()
    finally:
        srv.shutdown()


def test_batch_sizes_scale_with_budget():
    from qzero.net import UniformEvaluator
    from qzero.player import MctsPlayer

    p = MctsPlayer(UniformEvaluator(), batch=512)
    # Quick moves: small batches while the tree is small.
    assert p.effective_batch(800, 0) == 8
    assert p.effective_batch(3200, 0) == 8
    # Long searches start big (like Ishtar's Medium/Long), within 2*sqrt(budget).
    assert p.effective_batch(20_000, 0) == 50
    assert p.effective_batch(100_000, 0) == 250
    assert p.effective_batch(1_000_000, 0) == 256
    # Grows with the tree, up to the cap.
    assert p.effective_batch(1_000_000, 40_000) == 400
    assert p.effective_batch(1_000_000, 1_000_000) == 512
    assert MctsPlayer(UniformEvaluator(), batch=32).effective_batch(1_000_000, 0) == 32


def test_engine_reports_recent_speed():
    import time

    from qzero.engine import EngineSession
    from qzero.net import UniformEvaluator

    out = []
    eng = EngineSession(UniformEvaluator(), out.append, visits=300, batch=8, info_interval=0.1)
    eng.handle("setoption name ponderlimit value 1000000")
    eng.handle("go ponder")
    time.sleep(3.0)
    eng.handle("stop")
    speeds = [int(l.split()[l.split().index("nps") + 1]) for l in out if l.startswith("info playertomove")]
    assert len(speeds) > 10 and all(v >= 0 for v in speeds) and speeds[-1] > 0


class FakeGitHub:
    """Stands in for the GitHub releases API in publisher tests."""

    def __init__(self):
        self.releases = []
        self.n = 0

    def net_releases(self):
        return sorted(self.releases, key=lambda r: r["published_at"], reverse=True)

    def create_release(self, tag, name, body):
        if any(r["tag_name"] == tag for r in self.releases):
            import io
            import urllib.error

            raise urllib.error.HTTPError("u", 422, "exists", {}, io.BytesIO())
        self.n += 1
        rel = {"id": self.n, "tag_name": tag, "name": name, "body": body, "created_at": "same-commit", "published_at": f"{self.n:04d}",
               "assets": [], "html_url": f"https://example/{tag}"}
        self.releases.append(rel)
        return rel

    def upload_asset(self, release, path, name):
        release["assets"].append({"name": name, "data": path.read_bytes()})
        return {}

    def delete_release(self, release):
        self.releases.remove(release)

    def download_asset(self, release, name, dest):
        for a in release["assets"]:
            if a["name"] == name:
                dest.write_bytes(a["data"])
                return True
        return False


def test_publisher_gates_publishes_and_prunes(tmp_path):
    from qzero.net import NetConfig, QNet
    from qzero.publish import Publisher

    gh = FakeGitHub()
    model = QNet(NetConfig(blocks=1, channels=8)).eval()
    pub = Publisher("o/r", tmp_path / "main", games=2, visits=4, threshold=0.55, keep=2, github=gh, log=lambda m: None)

    # Nothing published yet: published without a match.
    r = pub.maybe_publish(model, "cpu", 5, {})
    assert r["published"] == "net-main-iter0005" and "vs" not in r
    assert {a["name"] for a in gh.releases[0]["assets"]} == {"model.onnx", "qzero.pt"}
    assert (tmp_path / "main" / "publish" / "best.pt").exists()

    # Not good enough: kept.
    pub.threshold = 1.01
    r = pub.maybe_publish(model, "cpu", 10, {})
    assert r["published"] is None and r["vs"] == "net-main-iter0005" and r["wins"] + r["losses"] + r["draws"] == 2
    assert len(gh.releases) == 1

    # Good enough: published, becomes the one to beat, old releases pruned to `keep`.
    pub.threshold = 0.0
    for it in (15, 20):
        assert pub.maybe_publish(model, "cpu", it, {})["published"] == f"net-main-iter{it:04d}"
    assert [r["tag_name"] for r in gh.net_releases()] == ["net-main-iter0020", "net-main-iter0015"]
    assert pub.best_tag() == "net-main-iter0020"

    # Same iteration again (run restarted from an older checkpoint): a unique tag.
    assert pub.maybe_publish(model, "cpu", 20, {})["published"].startswith("net-main-iter0020-")

    # A fresh machine (no local copy) fetches the newest release as the one to beat.
    fresh = Publisher("o/r", tmp_path / "other" / "main", games=2, visits=4, threshold=1.01, github=gh,
                      log=lambda m: None)
    r = fresh.maybe_publish(model, "cpu", 25, {})
    assert r["published"] is None and r["vs"].startswith("net-main-iter0020-")


def test_aux_predictions_train_and_old_networks_load(tmp_path):
    import numpy as np
    import torch

    from qzero.net import AUX_PREFIX, NetConfig, QNet, load_model, save_checkpoint
    from qzero.train import ReplayBuffer, train_steps

    torch.manual_seed(0)
    model = QNet(NetConfig(blocks=1, channels=8))
    x = torch.zeros(3, model.cfg.in_planes, 9, 9)
    assert len(model.eval()(x)) == 2  # search, ONNX and the website see only policy and value
    assert model(x, aux=True)[2].shape == (3, 2)

    # Old data (no targets) mixed with new data: trains, and reports errors from the new part only.
    rng = np.random.default_rng(0)
    n = 64
    planes = np.zeros((n, model.cfg.in_planes, 9, 9), np.float32)
    policy = np.full((n, 209), 1 / 209, np.float32)
    z = np.ones(n, np.float32)
    buf = ReplayBuffer(10_000)
    buf.add(planes, policy, z, z)
    buf.add(planes, policy, z, z, np.full(n, 30.0, np.float32), np.full(n, 4.0, np.float32))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    cfg = {"batch_size": 32, "q_weight": 0.0, "value_weight": 1.0, "aux_weight": 1.0}
    first = train_steps(model, opt, buf, 5, cfg, torch.device("cpu"), rng)
    last = train_steps(model, opt, buf, 150, cfg, torch.device("cpu"), rng)
    assert last["moves_left_err"] < first["moves_left_err"] and last["moves_left_err"] < 6.0
    assert last["margin_err"] < 1.5

    # A checkpoint saved before the extra predictions existed still loads.
    old = {k: v for k, v in model.state_dict().items() if not k.startswith(AUX_PREFIX)}
    torch.save({"net_config": model.cfg.to_dict(), "model": old}, tmp_path / "old.pt")
    loaded, _ = load_model(tmp_path / "old.pt")
    assert torch.allclose(loaded(x)[1], model.eval()(x)[1])
    save_checkpoint(tmp_path / "new.pt", model)
    assert len(load_model(tmp_path / "new.pt")[0](x)) == 2


def test_hub_collects_worker_games_and_drops_stale(tmp_path):
    import numpy as np

    from qzero.hub import DirHub, parse_shard
    from qzero.train import HubLink, load_samples, save_samples

    hub = DirHub(tmp_path / "hub")
    run = tmp_path / "run"
    (run / "data").mkdir(parents=True)

    def shard(n, worker, net_it):
        f = tmp_path / f"{worker}-{net_it}.npz"
        z = np.ones(n, np.float32)
        save_samples(f, np.zeros((n, 12, 9, 9), np.float32), np.zeros((n, 209), np.float32), z, z,
                     np.full(n, 7.0, np.float32), np.full(n, 2.0, np.float32))
        return hub.upload_shard(f, worker, net_it, n)

    name = shard(5, "colab-1", 30)
    assert parse_shard(name).net_iteration == 30 and parse_shard(name).samples == 5
    shard(3, "mac", 28)
    shard(4, "colab-1", 10)  # played by a network 20 iterations old
    assert len(hub.shards()) == 3

    link = HubLink(hub, run, max_stale=10, log=lambda m: None)
    fields, summary = link.collect(iteration=31)
    assert summary == {"files": 2, "samples": 8, "workers": 2, "dropped_stale": 1}
    assert len(fields[2]) == 8 and float(fields[4][0]) == 7.0
    assert hub.shards() == []  # used and stale files removed
    saved = list((run / "data").glob("iter_0031_hub*.npz"))
    assert len(saved) == 1 and len(load_samples(saved[0])[2]) == 8
    assert link.collect(iteration=32)[0] is None


def test_portable_run_moves_between_machines(tmp_path):
    import json
    import time

    import pytest

    from qzero.hub import DirHub
    from qzero.portable import RunBusy, RunSync

    hub = DirHub(tmp_path / "hub")

    def fake_run(root, iteration, data_iters):
        run = root / "main"
        (run / "data").mkdir(parents=True)
        (run / "latest.pt").write_bytes(b"weights-%d" % iteration)
        (run / "config.json").write_text("{}")
        (run / "log.jsonl").write_text("".join(json.dumps({"iteration": i}) + "\n" for i in range(1, iteration + 1)))
        for i in data_iters:
            (run / "data" / f"iter_{i:04d}.npz").write_bytes(b"data-%d" % i)
        return run

    a = fake_run(tmp_path / "A", 5, [4, 5])
    sa = RunSync(hub, a, owner="kaggle")
    sa.claim()
    assert sa.restore_if_newer() is None  # nothing newer on the hub
    sa.push(5, wait=True)

    # Another machine must wait while the first one trains, unless it takes over.
    b_root = tmp_path / "B" / "main"
    b_root.mkdir(parents=True)
    with pytest.raises(RunBusy):
        RunSync(hub, b_root, owner="colab").claim()
    sa.release(5)

    sb = RunSync(hub, b_root, owner="colab")
    sb.claim()
    assert sb.restore_if_newer() == 5
    assert (b_root / "latest.pt").read_bytes() == b"weights-5"
    assert sorted(p.name for p in (b_root / "data").iterdir()) == ["iter_0004.npz", "iter_0005.npz"]

    # B trains on: new data, the oldest file pruned; the hub follows.
    time.sleep(0.01)
    (b_root / "latest.pt").write_bytes(b"weights-6")
    (b_root / "data" / "iter_0006.npz").write_bytes(b"data-6")
    (b_root / "data" / "iter_0004.npz").unlink()
    with open(b_root / "log.jsonl", "a") as f:
        f.write(json.dumps({"iteration": 6}) + "\n")
    sb.release(6)
    assert sorted(hub.files("runs/main/data/")) == ["runs/main/data/iter_0005.npz", "runs/main/data/iter_0006.npz"]

    # Back on A (older local copy): the newer run replaces it, stale local data included.
    sa2 = RunSync(hub, a, owner="kaggle-2")
    sa2.claim()
    assert sa2.restore_if_newer() == 6
    assert (a / "latest.pt").read_bytes() == b"weights-6"
    assert sorted(p.name for p in (a / "data").iterdir()) == ["iter_0005.npz", "iter_0006.npz"]
    assert sa2.restore_if_newer() is None
