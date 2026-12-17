import json
from typing import Literal, Self
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from langgraph.types import Command
from pydantic import BaseModel, Field, StrictBool, model_validator

from splatops.agent.diagnostic_graph import resolve_review_action

router = APIRouter(prefix="/diagnostics", tags=["diagnostics"])


class DiagnosticRequest(BaseModel):
    baseline_id: str
    current_id: str
    top_k: int = Field(default=3, ge=1)
    thread_id: str | None = None


class ApprovalRequest(BaseModel):
    action: Literal["approve", "reject", "revise"] | None = None
    approved: StrictBool | None = None
    filename: str | None = None
    comment: str = ""
    feedback: str = ""

    @model_validator(mode="after")
    def validate_review(self) -> Self:
        resolve_review_action(self.action, self.approved, self.feedback)
        return self


class DiagnosticResponse(BaseModel):
    thread_id: str
    awaiting_approval: bool
    status: str
    export_status: str
    exported_path: str | None = None
    review_comment: str = ""
    revision_count: int = 0
    report: str = ""
    citations: list[str] = Field(default_factory=list)
    trace: list[str] = Field(default_factory=list)
    llm_calls: int = 0
    total_tokens: int = 0
    approval_proposal: dict | None = None


def _config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


def _response(thread_id: str, state: dict, interrupts=()) -> DiagnosticResponse:
    interrupts = state.get("__interrupt__", interrupts)
    if interrupts:
        state = {**state, "export_status": "pending", "approval_proposal": interrupts[0].value}
    return DiagnosticResponse(thread_id=thread_id, awaiting_approval=bool(interrupts), **state)


@router.post("/run")
def run_diagnostic(body: DiagnosticRequest, request: Request) -> DiagnosticResponse:
    thread_id = body.thread_id or str(uuid4())
    graph = request.app.state.diagnostic_graph
    try:
        state = graph.invoke(body.model_dump(exclude={"thread_id"}), _config(thread_id))
    except LookupError as err:
        raise HTTPException(404, str(err)) from err
    except RuntimeError as err:
        raise HTTPException(503, str(err)) from err
    return _response(thread_id, state)


@router.post("/stream", response_class=StreamingResponse, responses={200: {"content": {"text/event-stream": {}}}})
def stream_diagnostic(body: DiagnosticRequest, request: Request) -> StreamingResponse:
    for exp_id in (body.baseline_id, body.current_id):
        if request.app.state.repo.get_experiment(exp_id) is None:
            raise HTTPException(404, f"找不到实验 {exp_id}")
    graph = request.app.state.diagnostic_graph
    thread_id = body.thread_id or str(uuid4())
    config = _config(thread_id)

    def sse(event: str, **fields) -> str:
        data = json.dumps({"event": event, "thread_id": thread_id, **fields}, ensure_ascii=False)
        return f"data: {data}\n\n"

    def events():
        inputs = body.model_dump(exclude={"thread_id"})
        try:
            for update in graph.stream(inputs, config, stream_mode="updates"):
                for node, change in update.items():
                    if node == "__interrupt__":
                        yield sse("interrupt", approval_proposal=change[0].value)
                    else:
                        yield sse("node", node=node)
        except RuntimeError as err:
            yield sse("error", detail=str(err))
            return
        snapshot = graph.get_state(config)
        result = _response(thread_id, snapshot.values, snapshot.interrupts)
        yield sse("done", result=result.model_dump())

    headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    return StreamingResponse(events(), media_type="text/event-stream", headers=headers)


@router.post("/{thread_id}/approve")
def approve_diagnostic(thread_id: str, body: ApprovalRequest, request: Request) -> DiagnosticResponse:
    graph = request.app.state.diagnostic_graph
    config = _config(thread_id)
    with request.app.state.approval_lock:
        snapshot = graph.get_state(config)
        if not snapshot.values:
            raise HTTPException(404, "诊断会话不存在")
        if "approve_export" not in snapshot.next or not snapshot.interrupts:
            raise HTTPException(409, "该会话当前没有待审批的报告")
        try:
            state = graph.invoke(Command(resume=body.model_dump(exclude_none=True)), config)
        except (ValueError, FileExistsError, RuntimeError) as err:
            # 从提交前的检查点恢复，避免失败的修订污染旧证据、计数和执行轨迹。
            restored = graph.update_state(snapshot.config, {}, as_node="verify")
            graph.invoke(None, restored)
            if isinstance(err, RuntimeError):
                raise HTTPException(503, str(err)) from err
            if isinstance(err, FileExistsError):
                raise HTTPException(409, "报告文件已存在，请更换文件名") from err
            raise HTTPException(422, str(err)) from err
    return _response(thread_id, state)
