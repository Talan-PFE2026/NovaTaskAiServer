from __future__ import annotations

from pathlib import Path

from app.prompts.registry import PromptRegistry


def test_sprint_overload_prompt_handles_missing_optional_carryover_metrics() -> None:
    registry = PromptRegistry(Path("app/prompts"))

    _, user_prompt, _ = registry.render(
        "sprint_overload_explain",
        "v1",
        {
            "metrics": {
                "sprint_id": "sprint-1",
                "sprint_name": "Overload Detection Sprint",
                "project_name": "NovaTask",
                "overload_status": "OVERLOADED",
                "overload_score": "82.5",
                "confidence": "MEDIUM",
                "planned_story_points": 42,
                "average_team_velocity": "20.0",
                "load_ratio": "2.10",
                "total_issue_count": 6,
                "overloaded_developer_count": 1,
                "total_developer_count": 2,
                "overloaded_developer_ratio": "0.50",
                "blocked_issue_count": 1,
                "blocked_issue_ratio": "0.17",
                "dependency_issue_count": 2,
                "dependency_issue_ratio": "0.33",
                "high_priority_issue_count": 3,
                "high_priority_ratio": "0.50",
                "wip_issue_count": 2,
                "wip_ratio": "0.33",
                "reasons": [
                    "Planned 42 story points against an average team velocity of 20.0 story points.",
                ],
            },
        },
    )

    assert "Carryover issues: not available" in user_prompt
    assert "Carryover ratio: not available" in user_prompt


def test_onboarding_briefing_prompt_renders_snake_case_context() -> None:
    registry = PromptRegistry(Path("app/prompts"))

    system_prompt, user_prompt, _ = registry.render(
        "onboarding_briefing",
        "v1",
        {
            "context": {
                "project": {"id": "project-1", "name": "NovaTask", "description": "Planning workspace"},
                "member_id": "member-1",
                "member_display_name": "Amina",
                "member_project_role": "CONTRIBUTOR",
                "member_skills": ["Angular"],
                "active_sprint": None,
                "active_epics": [],
                "member_focus": [],
                "recent_audit": [],
                "top_commenters": [],
                "team_pointer_candidates": [],
                "project_maturity": "EMPTY",
            },
            "project_maturity": "EMPTY",
        },
    )

    assert 'member "Amina"' in user_prompt
    assert "The project has no real activity yet" in user_prompt
    rendered_prompt = system_prompt + "\n" + user_prompt
    assert "your_focus" not in rendered_prompt
    assert "watch_outs" not in rendered_prompt
    assert "source_warnings" not in rendered_prompt
    assert "checklist_seed" not in rendered_prompt
