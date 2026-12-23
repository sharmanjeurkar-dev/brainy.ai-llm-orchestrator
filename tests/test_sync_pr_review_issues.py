"""Unit tests verifying CI PR-review-to-issue fixes (Issues #12, #13, #16, #17, #18)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from scripts import sync_pr_review_issues as sync_mod

WORKFLOW_PATH = (
    Path(__file__).resolve().parent.parent / ".github" / "workflows" / "pr-review-to-issues.yml"
)


def test_workflow_concurrency_and_fork_safety() -> None:
    """Issues #12 & #13: Verify workflow serializes per-PR runs and checks out trusted base branch only."""
    wf = yaml.safe_load(WORKFLOW_PATH.read_text(encoding="utf-8"))

    # Issue #13: Per-PR concurrency lock with cancel-in-progress: false
    assert "concurrency" in wf
    assert "pr_number" in str(wf["concurrency"]["group"])
    assert wf["concurrency"]["cancel-in-progress"] is False

    # Issue #12: Fork guard & trusted default_branch checkout
    job = wf["jobs"]["sync-review-issues"]
    assert "head.repo.full_name == github.repository" in str(job["if"])
    checkout_step = job["steps"][0]
    assert checkout_step["uses"].startswith("actions/checkout")
    assert checkout_step["with"]["ref"] == "${{ github.event.repository.default_branch }}"


def test_extract_proposed_fix_preserves_language_tagged_fences() -> None:
    """Issue #16: Verify diff/python/text fences and ai-agent-prompt blocks extract cleanly without HTML bleed."""
    comment_with_diff_and_prompt = """
**Minor** · **Functional Correctness**

**Skip bot replies when collecting findings.**

<details>
<summary>Suggested fix</summary>
```diff
+ if comment.get("in_reply_to_id") is not None:
+     continue
```
</details>

<!-- ai-agent-prompt:start -->
<details>
<summary>Prompt to fix issue</summary>
```text
Skip bot comments when in_reply_to_id is non-null.
```
</details>
<!-- ai-agent-prompt:end -->
"""
    extracted = sync_mod.extract_proposed_fix(comment_with_diff_and_prompt)
    assert extracted == "Skip bot comments when in_reply_to_id is non-null."
    assert "</details>" not in extracted

    comment_with_python_fence_only = """
<details>
<summary>Fix</summary>
```python
def safe_check(x: int) -> bool:
    return x > 0
```
</details>
"""
    extracted_py = sync_mod.extract_proposed_fix(comment_with_python_fence_only)
    assert "def safe_check(x: int) -> bool:" in extracted_py


def test_sync_paginates_all_issues_and_skips_bot_replies(monkeypatch: pytest.MonkeyPatch) -> None:
    """Issues #17 & #18: Verify full paginated issue deduplication and skipping threaded bot replies."""
    created_titles: list[str] = []

    def fake_run_gh(args: list[str]) -> str:
        if args[:3] == ["api", "--paginate", "--slurp"] and "/issues?" in args[3]:
            # Simulate 2 pages of repository issues; marker 1001 lives on page 2!
            return json.dumps(
                [
                    [{"number": 1, "body": "Unrelated open issue"}],
                    [{"number": 205, "body": "<!-- review-comment-id: 1001 -->\nClosed old finding"}],
                ]
            )
        if args[:3] == ["api", "--paginate", "--slurp"] and "/comments?" in args[3]:
            return json.dumps(
                [
                    [
                        # Already synced on page 2 -> must skip!
                        {
                            "id": 1001,
                            "user": {"login": "coderabbitai[bot]"},
                            "in_reply_to_id": None,
                            "path": "a.py",
                            "line": 10,
                            "body": "**Major** **Already tracked issue**",
                        },
                        # Bot reply inside a thread -> must skip (Issue #18)!
                        {
                            "id": 1002,
                            "user": {"login": "coderabbitai[bot]"},
                            "in_reply_to_id": 1001,
                            "path": "a.py",
                            "line": 10,
                            "body": "Looks fixed, thanks!",
                        },
                        # Brand new top-level bot finding -> must create!
                        {
                            "id": 1003,
                            "user": {"login": "coderabbitai[bot]"},
                            "in_reply_to_id": None,
                            "path": "b.py",
                            "line": 42,
                            "body": "**Minor** **Handle timeout cleanly**\n```python\ntimeout = 10\n```",
                        },
                    ]
                ]
            )
        if args[:2] == ["issue", "create"]:
            title_idx = args.index("--title") + 1
            created_titles.append(args[title_idx])
            return "https://github.com/owner/repo/issues/999\n"
        raise AssertionError(f"Unexpected gh command: {args}")

    monkeypatch.setattr(sync_mod, "ensure_labels", lambda repo: None)
    monkeypatch.setattr(sync_mod, "_run_gh", fake_run_gh)
    monkeypatch.setattr(sync_mod.time, "sleep", lambda _: None)

    urls = sync_mod.sync_pr_issues("owner/repo", pr_number=1)
    assert urls == ["https://github.com/owner/repo/issues/999"]
    assert len(created_titles) == 1
    assert "Handle timeout cleanly" in created_titles[0]
