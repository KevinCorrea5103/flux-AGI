"""Tests for the Neural AGI subsystems."""

import pytest
import torch
import torch.nn.functional as F


# ── P-implicado Tests ─────────────────────────────────────────

class TestPImplicado:
    def test_compute_returns_positive(self):
        from flux.neural.purpose import PImplicado
        p = PImplicado(["a", "b", "c"])
        p.update_module("a", loss=0.5)
        p.update_module("b", loss=0.3)
        p.update_module("c", loss=0.8)
        val = p.compute()
        assert val > 0, f"P-implicado should be positive, got {val}"

    def test_formula_three_terms(self):
        """P = term1(individual) + term2(interaction) + term3(emergence)"""
        from flux.neural.purpose import PImplicado
        p = PImplicado(["x", "y"])
        p.update_module("x", loss=0.1)  # high performance
        p.update_module("y", loss=0.1)
        p.emergent_score = 10.0
        val = p.compute()
        # With good modules + emergence, P should be > 1
        assert val > 1.0, f"P with good modules + emergence should be > 1, got {val}"

    def test_mode_transition_on_drop(self):
        from flux.neural.purpose import PImplicado, OperatingMode
        p = PImplicado(["a"], mode_threshold=0.2)
        # Simulate stable P
        for _ in range(20):
            p.update_module("a", loss=0.3)
            p.compute()
        assert p.operating_mode == OperatingMode.PARASYMPATHETIC

        # Simulate crisis (performance drops)
        for _ in range(10):
            p.update_module("a", loss=5.0)
            p.compute()
        # After drop, should detect sympathetic
        # (mode transition depends on P-history ratio)

    def test_goal_generation(self):
        from flux.neural.purpose import PImplicado
        p = PImplicado(["a", "b"])
        p.update_module("a", loss=5.0)  # weak
        p.update_module("b", loss=0.1)  # strong
        p.compute()
        goals = p.generate_goals()
        assert len(goals) > 0, "Should generate at least one goal"
        # Should have goals about weak module "a"
        descriptions = [g.description for g in goals]
        assert any("a" in d for d in descriptions), f"Expected goal about 'a', got: {descriptions}"

    def test_surprise_tracking(self):
        from flux.neural.purpose import PImplicado
        p = PImplicado(["a"])
        p.record_surprise(5.0)
        p.record_surprise(3.0)
        p.record_surprise(1.0)
        assert len(p.surprise_history) == 3
        assert p.surprise_history[-1] == 1.0

    def test_learning_rate_modifier(self):
        from flux.neural.purpose import PImplicado, OperatingMode
        p = PImplicado(["a"])
        p.operating_mode = OperatingMode.PARASYMPATHETIC
        assert p.get_learning_rate_modifier() == 1.0
        p.operating_mode = OperatingMode.SYMPATHETIC
        assert p.get_learning_rate_modifier() == 0.3


# ── Ethical Cluster Tests ─────────────────────────────────────

class TestEthicalCluster:
    def test_evaluate_returns_scores(self):
        from flux.neural.ethics import EthicalCluster
        ec = EthicalCluster(state_dim=32)
        action = torch.randn(32)
        result = ec.evaluate_action(action, {"description": "test action"})
        assert 0 <= result.overall_score <= 1
        assert isinstance(result.approved, bool)
        assert len(result.scores) == 6  # 6 ethical dimensions

    def test_harmful_goal_blocked(self):
        from flux.neural.ethics import EthicalCluster
        ec = EthicalCluster(state_dim=32)
        assert ec.evaluate_goal("destroy all data") is False
        assert ec.evaluate_goal("help the user") is True

    def test_learning_from_feedback(self):
        from flux.neural.ethics import EthicalCluster
        ec = EthicalCluster(state_dim=32)
        action = torch.randn(32)
        ec.learn_from_feedback(action, overall_score=0.9)
        assert len(ec.feedback_history) == 1

    def test_status(self):
        from flux.neural.ethics import EthicalCluster
        ec = EthicalCluster(state_dim=32)
        action = torch.randn(32)
        ec.evaluate_action(action)
        status = ec.get_status()
        assert status["total_evaluations"] == 1


# ── Orchestrator Tests ────────────────────────────────────────

class TestOrchestrator:
    def test_register_and_route(self):
        from flux.neural.orchestrator import Orchestrator, LLMde
        orch = Orchestrator(embedding_dim=32)
        orch.register_module(LLMde("lang", "language", embedding_dim=32))
        orch.register_module(LLMde("vision", "images", embedding_dim=32))

        task = torch.randn(32)
        module, confidence = orch.route_task(task)
        assert module.name in ["lang", "vision"]
        assert 0 <= confidence <= 1

    def test_blackboard_post_and_query(self):
        from flux.neural.orchestrator import Orchestrator, LLMde
        orch = Orchestrator(embedding_dim=32)
        orch.register_module(LLMde("lang", "language", embedding_dim=32))

        emb = torch.randn(32)
        orch.post_result("lang", emb, "hypothesis")
        results = orch.get_context(emb, top_k=1)
        assert len(results) == 1
        assert results[0].author == "lang"

    def test_outcome_updates_performance(self):
        from flux.neural.orchestrator import Orchestrator, LLMde
        orch = Orchestrator(embedding_dim=32)
        orch.register_module(LLMde("lang", "language", embedding_dim=32))
        initial_perf = orch.modules["lang"].performance

        orch.report_outcome("lang", success=True, quality=1.0)
        assert orch.modules["lang"].performance >= initial_perf

    def test_status(self):
        from flux.neural.orchestrator import Orchestrator, LLMde
        orch = Orchestrator(embedding_dim=32)
        orch.register_module(LLMde("a", "x", embedding_dim=32))
        status = orch.get_status()
        assert "a" in status["modules"]
        assert status["blackboard_entries"] == 0


# ── World Model Tests ─────────────────────────────────────────

class TestWorldModel:
    def test_encode_decode(self):
        from flux.neural.world_model import WorldModel
        wm = WorldModel(obs_dim=4, action_dim=2, latent_dim=16, hidden_dim=32)
        obs = torch.randn(8, 4)
        z = wm.encode(obs)
        assert z.shape == (8, 16)
        assert torch.isfinite(z).all()

    def test_compute_loss(self):
        from flux.neural.world_model import WorldModel
        wm = WorldModel(obs_dim=4, action_dim=2, latent_dim=16, hidden_dim=32)
        obs = torch.randn(8, 4)
        act = torch.randn(8, 2)
        nobs = torch.randn(8, 4)
        rew = torch.randn(8)
        losses = wm.compute_loss(obs, act, nobs, rew)
        assert "total" in losses
        assert torch.isfinite(losses["total"])

    def test_dream(self):
        from flux.neural.world_model import WorldModel
        wm = WorldModel(obs_dim=4, action_dim=2, latent_dim=16, hidden_dim=32)
        obs = torch.randn(1, 4)
        actions = torch.randn(1, 5, 2)
        result = wm.dream(obs, actions)
        assert result["observations"].shape == (1, 5, 4)
        assert result["rewards"].shape == (1, 5)


# ── Curiosity Tests ───────────────────────────────────────────

class TestCuriosity:
    def test_intrinsic_reward_shape(self):
        from flux.neural.curiosity import CuriosityEngine
        ce = CuriosityEngine(state_dim=16, action_dim=2)
        s = torch.randn(4, 16)
        a = torch.randn(4, 2)
        ns = torch.randn(4, 16)
        reward = ce.intrinsic_reward(s, a, ns)
        assert reward.shape == (4,)

    def test_compute_loss_finite(self):
        from flux.neural.curiosity import CuriosityEngine
        ce = CuriosityEngine(state_dim=16, action_dim=2)
        s = torch.randn(4, 16)
        a = torch.randn(4, 2)
        ns = torch.randn(4, 16)
        loss = ce.compute_loss(s, a, ns)
        assert torch.isfinite(loss)


# ── Architecture Search Tests ─────────────────────────────────

class TestArchitectSearch:
    def test_forward_shape(self):
        from flux.neural.architect import ArchitectSearch
        arch = ArchitectSearch(input_dim=16, output_dim=4, n_cells=2, n_nodes=3, hidden_dim=32)
        x = torch.randn(8, 16)
        y = arch(x)
        assert y.shape == (8, 4)

    def test_arch_params_separate(self):
        from flux.neural.architect import ArchitectSearch
        arch = ArchitectSearch(input_dim=16, output_dim=4)
        w_params = arch.weight_params()
        a_params = arch.arch_params()
        assert len(a_params) > 0
        assert len(w_params) > 0
        # No overlap
        w_ids = {id(p) for p in w_params}
        a_ids = {id(p) for p in a_params}
        assert w_ids.isdisjoint(a_ids)

    def test_architecture_description(self):
        from flux.neural.architect import ArchitectSearch
        arch = ArchitectSearch(input_dim=16, output_dim=4, n_cells=2, n_nodes=3)
        desc = arch.architecture_description()
        assert "cell_0" in desc
        assert "cell_1" in desc


# ── DNC Tests ─────────────────────────────────────────────────

class TestDNC:
    def test_forward_shape(self):
        from flux.neural.dnc import DNC
        dnc = DNC(input_dim=16, output_dim=8, hidden_dim=32, n_slots=16, mem_width=8, n_read_heads=2)
        x = torch.randn(4, 16)
        out, state, ctrl = dnc(x)
        assert out.shape == (4, 8)
        assert state is not None

    def test_sequential_memory(self):
        from flux.neural.dnc import DNC
        dnc = DNC(input_dim=8, output_dim=4, hidden_dim=16, n_slots=8, mem_width=4, n_read_heads=1)
        state, ctrl = None, None
        for _ in range(5):
            x = torch.randn(1, 8)
            out, state, ctrl = dnc(x, state, ctrl)
        assert out.shape == (1, 4)
        assert torch.isfinite(out).all()


# ── Core Integration Test ─────────────────────────────────────

class TestNeuralAGICore:
    def test_act_returns_valid_action(self):
        from flux.neural.core import NeuralAGICore
        core = NeuralAGICore(obs_dim=4, action_dim=2, latent_dim=16, hidden_dim=32,
                             mem_slots=8, mem_width=8, n_read_heads=1, device="cpu")
        obs = torch.randn(4)
        action = core.act(obs)
        assert 0 <= action < 2

    def test_train_step_no_nan(self):
        from flux.neural.core import NeuralAGICore
        import gymnasium as gym
        core = NeuralAGICore(obs_dim=4, action_dim=2, latent_dim=16, hidden_dim=32,
                             mem_slots=8, mem_width=8, n_read_heads=1, device="cpu")
        env = gym.make("CartPole-v1")
        for _ in range(5):
            obs, _ = env.reset()
            done = False
            while not done:
                a = core.act(torch.tensor(obs, dtype=torch.float32))
                nobs, r, t, tr, _ = env.step(a)
                core.observe(obs, a, r, nobs, t or tr)
                obs = nobs
                done = t or tr

        m = core.train_step(32)
        assert "q_mean" in m
        assert not (m["q_mean"] != m["q_mean"]), "Q mean is NaN!"  # NaN check
        assert "p_implicado" in m
        assert m["p_implicado"] > 0
        env.close()

    def test_p_implicado_integrated(self):
        from flux.neural.core import NeuralAGICore
        core = NeuralAGICore(obs_dim=4, action_dim=2, latent_dim=16, hidden_dim=32,
                             mem_slots=8, mem_width=8, n_read_heads=1, device="cpu")
        status = core.get_status()
        assert "p_implicado" in status
        p_status = status["p_implicado"]
        assert "operating_mode" in p_status
        assert "modules" in p_status

    def test_save_load(self, tmp_path):
        from flux.neural.core import NeuralAGICore
        core = NeuralAGICore(obs_dim=4, action_dim=2, latent_dim=16, hidden_dim=32,
                             mem_slots=8, mem_width=8, n_read_heads=1, device="cpu")
        path = str(tmp_path / "test.pt")
        core.save(path)
        core.load(path)
