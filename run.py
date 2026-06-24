import asyncio
import json
import logging
import os
import random
import string
import threading
import time
import uvicorn
import google.cloud.logging
from typing import Optional
from fastapi import FastAPI, Request, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from concurrent.futures import ThreadPoolExecutor
from agents.ca_workflow_composer_agent.utils.bulk_trigger_helper import build_assessment_payload, prepare_assessment_execution
from agents.ca_workflow_composer_agent.ca_sql_executer import CASQLExecuter
import Config
import uuid
import json
from agents.ca_workflow_composer_agent.ca_workflow_composer_agent import CAWorkflowComposerAgent
from agents.ca_workflow_composer_agent.stream_utils.redis_stream_service import RedisStreamService
from utils.agent_enums import input_enum
from utils.templates.health_check import health_bp
from utils.utils import deep_update_dict, get_setup_details, process_config
from agents.ca_workflow_composer_agent.utils.websocket_api import router as websocket_router
from agents.ca_workflow_composer_agent.models.web_citations_model import GetCitationRequest
from agents.ca_workflow_composer_agent.utils.web_citations_helpers import get_citation_helper

from typing import Any, Optional


# logging.getLogger().handlers = []
try:
    client = google.cloud.logging.Client()
    client.setup_logging()
except Exception:
    logging.basicConfig(level=logging.INFO)

app = FastAPI()

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

PREFIX = "/utility/ca-workflow-composer-agent"
AGENT_NAME = CAWorkflowComposerAgent

# Register WebSocket routes
app.include_router(websocket_router, prefix=PREFIX)

@app.get(f"{PREFIX}/")
async def home():
    return {"message": f"{AGENT_NAME.__name__} is running!"}


def prediction(data: dict, trace: dict):
    agent = AGENT_NAME()
    logging.info("######################### INPUT DATA #########################")
    logging.info(f"Input data: {data}")

    if data.get("agent_config", None):
        logging.info("Got the setup config from the input data payload")
        agent_config = data.get("agent_config")
    else:
        logging.info("Calling MongoDB to fetch the setup config")
        agent_config = get_setup_details(data["concierge_id"], data["agent_id"])

    if agent_config is None:
        raise Exception("Could not fetch setup config from MongoDB")

    agent_settings = data.get(input_enum.AGENT_SETTINGS.value, {})
    override_section = agent_settings.get(input_enum.OVERRIDE_AGENT_CONFIG.value) or {}
    override_config = override_section.get(agent.__class__.__name__)

    if override_config:
        logging.info("Overriding the config.")
        agent_config = deep_update_dict(agent_config, override_config)

    agent_config = process_config(config=agent_config, sub_level="tools")
    agent.setup(config=agent_config, data=data)

    next_trace = {}
    logging.info("Setup completed")
    response, citations, bypass_orchestrator_response = agent.run(
        next_trace=next_trace,
        trace=trace,
        **data["agent_arguments"],
    )
    return response, citations, bypass_orchestrator_response

@app.post(f"{PREFIX}/prediction")
async def predict_api(data: dict):
    trace = {}
    try:
       
        loop = asyncio.get_running_loop()
        response, citations, bypass_orchestrator_response = await loop.run_in_executor(
            prediction_executor, prediction, data, trace
        )
        return {
            "response": response,
            "sources": citations,
            "bypass_orchestrator_response": bypass_orchestrator_response,
            "trace": trace,
            "trace_root": trace.pop("root", None),
        }
    except Exception as e:
        logging.error(f"Error in prediction: {str(e)}", exc_info=True)
        return {"error": str(e), "trace": trace, "trace_root": trace.pop("root", None)}

executor = ThreadPoolExecutor(
    max_workers=Config.BULK_ASSESSMENT_MAX_WORKERS
)

prediction_executor = ThreadPoolExecutor(
    max_workers=Config.PREDICTION_MAX_WORKERS,
    thread_name_prefix="prediction",
)

def execute_assessment(prediction_payload):
    trace = {}
    try:
        prediction(
            prediction_payload,
            trace,
        )
    except Exception:
        logging.exception(
            "Assessment execution failed"
        )

@app.post(f"{PREFIX}/bulk_assessment_trigger")
async def bulk_assessment_trigger(request: Request):
    try:
        req = await request.json()
        logging.info("[BULK_ASSESSMENT_TRIGGER] Received request: %s", req)
        assessments = req.get("assessments", [])
        if not assessments:
            return JSONResponse(
                content={"error": "assessments list is required"},
                status_code=400,
            )
        metadata = {}
        try:
            metadata = json.loads(req.get("metadata", "{}"))
        except Exception:
            pass
        user_email = metadata.get("userEmailId") or req.get("userId")
        workflow_batch_id = str(uuid.uuid4())
        sql = CASQLExecuter()
        sql.open()
        accepted_runs = []
        pending_submissions = []
        try:
            for assessment in assessments:
                execution_context = prepare_assessment_execution(
                    sql=sql,
                    workflow_composer_id=assessment["workflow_composer_id"],
                    artifact_id=assessment["artifact_id"],
                    project_id=assessment["project_id"],
                    user_email=user_email,
                    tools=assessment.get("tools", {"ASSESSMENT": {}}),
                )
                execution_context["workflow_batch_id"] = workflow_batch_id
                prediction_payload = build_assessment_payload(req, execution_context)
                accepted_runs.append(
                    {
                        "workflow_composer_id": execution_context["workflow_composer_id"],
                        "workflow_run_id": execution_context["workflow_run_id"],
                        "assessment_run_id": execution_context.get("assessment_run_id"),
                    }
                )
                pending_submissions.append(prediction_payload)

            run_ids = [r["workflow_run_id"] for r in accepted_runs]
            sql.create_batch(
                workflow_batch_id=workflow_batch_id,
                run_ids=run_ids,
                owner_user_id=user_email or "",
                created_by=user_email or "",
            )

            for payload in pending_submissions:
                executor.submit(execute_assessment, payload)
        finally:
            sql.close()
        return JSONResponse(
            content={
                "message": "Assessments accepted for processing",
                "count": len(accepted_runs),
                "runs": accepted_runs,
                "workflow_batch_id": workflow_batch_id,
            },
            status_code=202,
        )
    except Exception as e:
        logging.exception("bulk_assessment_trigger failed")
        return JSONResponse(content={"error": str(e)}, status_code=500)
    
@app.get(f"{PREFIX}/get_config")
async def get_config_api():
    try:
        response = AGENT_NAME.get_setup_config()
        if response:
            return response
        return {"message": "No configuration found"}
    except Exception as e:
        logging.error(f"Error in get_config_api: {str(e)}", exc_info=True)
        return {"error": str(e)}

@app.get(f"{PREFIX}/get_llm_config")
async def get_llm_config_api():
    try:
        response = AGENT_NAME().get_llm_config()
        if response:
            return response
        return {"message": "No LLM configuration found"}
    except Exception as e:
        logging.error(f"Error in get_llm_config_api: {str(e)}", exc_info=True)
        return {"error": str(e)}


# ---------------------------------------------------------------------------
# Redis Stream APIs
# ---------------------------------------------------------------------------

def _get_stream_service(key_prefix: str) -> RedisStreamService:
    return RedisStreamService(key_prefix=key_prefix)


_SAMPLE_STEPS = ["data_extraction", "validation", "scoring", "summarisation", "finalisation"]
_SAMPLE_STATUSES = ["in_progress", "completed", "reviewing"]


def _random_event(seq: int, extra: dict) -> dict:
    return {
        **extra,
        "seq": seq,
        "step": random.choice(_SAMPLE_STEPS),
        "status": random.choice(_SAMPLE_STATUSES),
        "score": round(random.uniform(0.5, 1.0), 3),
        "message": "".join(random.choices(string.ascii_lowercase + " ", k=40)).strip(),
        "ts": time.time(),
    }


def _publish_loop(service, stream_id, extra, duration_seconds, interval_ms, ttl):
    deadline = time.time() + duration_seconds
    seq = 0
    while time.time() < deadline:
        seq += 1
        service.publish(stream_id, _random_event(seq, extra), ttl=ttl)
        time.sleep(interval_ms / 1000)
    service.publish(stream_id, {**extra, "seq": seq + 1, "status": "done", "ts": time.time()}, ttl=ttl)
    logging.info("[stream_publish_api] test publish finished stream_id=%s events=%d", stream_id, seq + 1)


@app.post(f"{PREFIX}/stream/publish")
async def stream_publish_api(request: Request):
    try:
        body = await request.json()
        stream_id = body.get("stream_id")
        if not stream_id:
            return JSONResponse({"error": "'stream_id' is required"}, status_code=400)

        key_prefix       = body.get("key_prefix", "assessment_stream")
        duration_seconds = int(body.get("duration_seconds", 120))
        interval_ms      = int(body.get("interval_ms", 500))
        ttl              = body.get("ttl")
        extra            = body.get("extra", {})

        service = _get_stream_service(key_prefix)

        t = threading.Thread(
            target=_publish_loop,
            args=(service, stream_id, extra, duration_seconds, interval_ms, ttl),
            daemon=True,
        )
        t.start()

        return JSONResponse({
            "status": "publishing",
            "stream_id": stream_id,
            "stream_key": service.stream_key(stream_id),
            "duration_seconds": duration_seconds,
            "interval_ms": interval_ms,
        })
    except Exception as e:
        logging.error(f"[stream_publish_api] {e}", exc_info=True)
        return JSONResponse({"error": str(e)}, status_code=500)


@app.get(f"{PREFIX}/consume")
async def stream_consume_api(
    stream_id: str = Query(...),
    key_prefix: str = Query(default="assessment_stream"),
    start_id: str = Query(default="0"),
    count: Optional[int] = Query(default=None),
    block_ms: Optional[int] = Query(default=None),
    max_idle_cycles: int = Query(default=0),
):
    service = _get_stream_service(key_prefix)

    def generate():
        yield from service.consume_sse(stream_id, start_id, count, block_ms, max_idle_cycles)

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get(f"{PREFIX}/stream/reconnect")
async def stream_reconnect_api(
    stream_id: str = Query(...),
    last_processed_id: str = Query(...),
    key_prefix: str = Query(default="assessment_stream"),
    page_size: Optional[int] = Query(default=None),
    count: Optional[int] = Query(default=None),
    block_ms: Optional[int] = Query(default=None),
):
    service = _get_stream_service(key_prefix)

    def generate():
        kwargs = {}
        if page_size is not None:
            kwargs["page_size"] = page_size

        missed = service.fetch_missed_events(stream_id, last_processed_id, **kwargs)
        resume_from = last_processed_id

        for entry_id, payload in missed:
            resume_from = entry_id
            yield f"data: {json.dumps({'entry_id': entry_id, 'event': payload}, default=str)}\n\n"

        yield from service.consume_sse(stream_id, start_id=resume_from, count=count, block_ms=block_ms)

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post(f"{PREFIX}/get_citation")
async def get_citation_api(request: Request):
    try:
        req_json = await request.json()
        req = GetCitationRequest(**req_json)

        logging.info(
            "[GET_CITATION] Received request: %s",
            req.model_dump(),
        )
        result = await get_citation_helper(req)

        return result

    except Exception as e:
        logging.error(
            "Error in get_citation_api: %s",
            str(e),
            exc_info=True,
        )

        return {
            "success": False,
            "error": str(e),
        }



if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=5002)



