"""Deterministic CI replay test across c01-c30 and unseen cases."""

from __future__ import annotations

from eval.replay import run_replay


def test_chronological_replay_mock_passes_all_checkpoints_and_slas() -> None:
    summary = run_replay(mode="mock", embedder_mode="tfidf", include_unseen=True)
    assert summary.conversations_replayed == 30
    assert summary.unseen_replayed == 12
    assert summary.p95_retrieval_ms < 300.0
    assert summary.cost_per_user_month_usd < 0.02

    failures = [
        f"{rep.checkpoint}: {rep.failures}"
        for rep in summary.checkpoint_reports
        if not rep.passed
    ]
    assert not failures, "Checkpoint failures:\n" + "\n".join(failures)
