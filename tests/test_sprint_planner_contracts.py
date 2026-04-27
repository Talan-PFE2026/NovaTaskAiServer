from app.schemas.contracts import (
    AiActorDto,
    AiExecuteRequest,
    EstimatePointsRequest,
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
