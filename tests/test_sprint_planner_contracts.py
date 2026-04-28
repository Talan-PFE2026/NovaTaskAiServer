from app.schemas.contracts import (
    AiActorDto,
    BacklogPlanEpicDraftDto,
    BacklogPlanIssueDraftDto,
    AiExecuteRequest,
    EstimatePointsRequest,
    SuggestSprintScopeResultDto,
    SuggestSprintScopeRequest,
)


def test_estimate_points_contract_accepts_spring_payload_aliases() -> None:
    request = AiExecuteRequest[EstimatePointsRequest].model_validate(
        {
            "requestId": "req-1",
            "feature": "estimate-story-points",
            "projectId": "project-1",
            "actor": {
                "userId": "user-1",
                "email": "pm@example.test",
                "displayName": "PM",
                "globalRole": "MEMBER",
                "projectRole": "MANAGER",
            },
            "payload": {
                "issues": [
                    {
                        "id": "issue-1",
                        "title": "Build sprint advisor",
                        "description": None,
                        "type": "TASK",
                    }
                ]
            },
            "contextHints": {"projectName": "NovaTask"},
        }
    )
    dumped = request.model_dump(by_alias=True, mode="json")

    assert request.feature == "estimate-story-points"
    assert request.payload.issues[0].id == "issue-1"
    assert dumped["requestId"] == "req-1"
    assert dumped["payload"]["issues"][0]["id"] == "issue-1"


def test_suggest_sprint_scope_contract_accepts_spring_payload_aliases() -> None:
    actor = AiActorDto(
        user_id="user-1",
        email="pm@example.test",
        display_name="PM",
        global_role="MEMBER",
        project_role="MANAGER",
    )
    request = AiExecuteRequest[SuggestSprintScopeRequest](
        request_id="req-2",
        feature="suggest-sprint-scope",
        project_id="project-1",
        actor=actor,
        payload=SuggestSprintScopeRequest(
            sprint_id="sprint-1",
            sprint_goal="Stabilize sprint planning",
            capacity_target=20,
            current_points=8,
            candidates=[
                {
                    "id": "issue-2",
                    "title": "Add carryover preview",
                    "type": "TASK",
                    "priority": "HIGH",
                    "storyPoints": 5,
                }
            ],
            member_load=[],
        ),
        context_hints={"sprintName": "Sprint 4"},
    )
    dumped = request.model_dump(by_alias=True, mode="json")

    assert dumped["feature"] == "suggest-sprint-scope"
    assert dumped["payload"]["sprintId"] == "sprint-1"
    assert dumped["payload"]["capacityTarget"] == 20
    assert dumped["payload"]["currentPoints"] == 8


def test_suggest_sprint_scope_contract_treats_null_dependency_lists_as_empty() -> None:
    result = SuggestSprintScopeResultDto.model_validate(
        {
            "headline": "Suggested 1 issue",
            "projectedPoints": 13,
            "warnings": [],
            "suggestions": [
                {
                    "issueId": "issue-2",
                    "title": "Add carryover preview",
                    "storyPoints": 5,
                    "rank": 1,
                    "reasoning": "Fits the sprint goal.",
                    "deterministicSignals": None,
                    "blockedBy": None,
                    "unblocks": None,
                }
            ],
        }
    )

    candidate = result.suggestions[0]
    assert candidate.deterministic_signals == []
    assert candidate.blocked_by == []
    assert candidate.unblocks == []


def test_backlog_plan_contract_generates_missing_client_ids_for_ai_drafts() -> None:
    epic = BacklogPlanEpicDraftDto.model_validate(
        {
            "title": "Admin analytics",
            "description": "Improve admin insight workflows.",
            "issues": [
                {
                    "title": "User Management",
                    "description": "Create user administration screens.",
                    "type": "TASK",
                    "priority": "HIGH",
                    "acceptanceCriteria": [],
                    "subtasks": [
                        {
                            "title": "Wire table filters",
                            "type": "SUBTASK",
                        }
                    ],
                },
                {
                    "title": "Audit Logs",
                    "description": "Expose audit trail filters.",
                    "type": "TASK",
                    "priority": "MEDIUM",
                    "acceptanceCriteria": [],
                    "subtasks": [],
                },
            ],
        }
    )

    assert epic.client_id.startswith("epic-")
    assert all(issue.client_id.startswith("issue-") for issue in epic.issues)
    assert epic.issues[0].subtasks[0].client_id.startswith("issue-")


def test_backlog_plan_contract_preserves_existing_client_ids() -> None:
    issue = BacklogPlanIssueDraftDto.model_validate(
        {
            "clientId": "issue-existing-1",
            "title": "Keep generated id",
            "subtasks": [
                {
                    "clientId": "subtask-existing-1",
                    "title": "Keep subtask id",
                    "type": "SUBTASK",
                }
            ],
        }
    )

    assert issue.client_id == "issue-existing-1"
    assert issue.subtasks[0].client_id == "subtask-existing-1"
