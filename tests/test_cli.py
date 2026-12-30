from types import SimpleNamespace

import pytest

from agentbridge import cli


def test_build_parser_defaults_and_new_flags():
    parser = cli.build_parser()

    defaults = parser.parse_args(["Choose a framework"])
    assert defaults.docs == []
    assert defaults.profile == "fast"
    assert defaults.version == "v2"

    parsed = parser.parse_args(
        [
            "Choose a framework",
            "--doc",
            "arch.md",
            "--doc",
            "notes.pdf",
            "--profile",
            "quality",
            "--version",
            "v1",
        ]
    )
    assert parsed.docs == ["arch.md", "notes.pdf"]
    assert parsed.profile == "quality"
    assert parsed.version == "v1"


@pytest.mark.parametrize("profile", ["fast", "balanced", "quality"])
@pytest.mark.parametrize("version", ["v1", "v2"])
def test_build_parser_accepts_valid_profile_and_version_choices(profile, version):
    args = cli.build_parser().parse_args(
        ["Choose a framework", "--profile", profile, "--version", version]
    )
    assert args.profile == profile
    assert args.version == version


@pytest.mark.parametrize("bad_args", [["--profile", "turbo"], ["--version", "v3"]])
def test_build_parser_rejects_invalid_profile_or_version(bad_args):
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["Choose a framework", *bad_args])


def test_run_cli_session_forwards_docs_profile_and_version(monkeypatch):
    results = iter(
        [
            {
                "__interrupt__": [
                    SimpleNamespace(value={"message": "Need context", "questions": ["What stack?"]})
                ]
            },
            {"final_recommendation": "Use LangGraph"},
        ]
    )
    calls = []

    def fake_run(question, **kwargs):
        calls.append(("run", question, kwargs))
        return next(results)

    def fake_resume(answer, **kwargs):
        calls.append(("resume", answer, kwargs))
        return next(results)

    monkeypatch.setattr(cli, "run_recommendation", fake_run)
    monkeypatch.setattr(cli, "resume_recommendation", fake_resume)

    response = cli.run_cli_session(
        "Choose a framework",
        thread_id="t-123",
        docs=["arch.md", "notes.pdf"],
        profile="quality",
        version="v1",
        input_fn=lambda _: "Python on AWS",
        output_fn=lambda _: None,
    )

    assert response == "Use LangGraph"
    assert calls == [
        (
            "run",
            "Choose a framework",
            {
                "thread_id": "t-123",
                "require_langsmith": False,
                "uploaded_document_ids": ["arch.md", "notes.pdf"],
                "profile": "quality",
                "version": "v1",
            },
        ),
        (
            "resume",
            "Python on AWS",
            {
                "thread_id": "t-123",
                "require_langsmith": False,
                "profile": "quality",
                "version": "v1",
            },
        ),
    ]


def test_run_cli_session_resumes_clarification_on_the_same_thread(monkeypatch):
    results = iter(
        [
            {
                "__interrupt__": [
                    SimpleNamespace(value={"message": "Need context", "questions": ["What stack?"]})
                ]
            },
            {"final_recommendation": "Use LangGraph"},
        ]
    )
    calls = []

    def fake_run(question, **kwargs):
        calls.append(("run", question, kwargs))
        return next(results)

    def fake_resume(answer, **kwargs):
        calls.append(("resume", answer, kwargs))
        return next(results)

    monkeypatch.setattr(cli, "run_recommendation", fake_run)
    monkeypatch.setattr(cli, "resume_recommendation", fake_resume)

    displayed = []
    prompts = []
    response = cli.run_cli_session(
        "Choose a framework",
        input_fn=lambda prompt: prompts.append(prompt) or "Python on AWS",
        output_fn=displayed.append,
    )

    assert response == "Use LangGraph"
    assert displayed == ["Need context\n\n- What stack?"]
    assert prompts == ["Clarification: "]
    assert calls[0][0] == "run"
    assert calls[1] == ("resume", "Python on AWS", {"thread_id": calls[0][2]["thread_id"], "require_langsmith": False})


def test_run_cli_session_non_interactive_returns_pending_prompt(monkeypatch):
    pending_result = {
        "__interrupt__": [SimpleNamespace(value={"message": "Need context", "questions": ["What stack?"]})]
    }
    monkeypatch.setattr(cli, "run_recommendation", lambda *args, **kwargs: pending_result)

    response = cli.run_cli_session(
        "Choose a framework",
        interactive=False,
        input_fn=lambda _: (_ for _ in ()).throw(AssertionError("input should not be read")),
    )

    assert response == "Need context\n\n- What stack?"
