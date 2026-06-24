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



if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=5002)


