import os
import yaml
from pathlib import Path
from typing import List, Optional
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from rag import LMStudioRAG

app = FastAPI(title="Pilzys Headspace")

# CORS for local development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize RAG Engine
rag = LMStudioRAG("config.yaml")

# Data Models
class ChatRequest(BaseModel):
    message: str
    model: Optional[str] = None
    skill_name: Optional[str] = None

class IngestRequest(BaseModel):
    path: str
    name: Optional[str] = "New Source"
    recursive: bool = True

class Skill(BaseModel):
    name: str
    description: str
    system_prompt: str
    preferred_model: Optional[str] = None
    temperature: Optional[float] = None

class WorkspaceRequest(BaseModel):
    path: str

# Routes

@app.get("/api/sources")
def get_sources():
    return rag.config.get("sources", [])

@app.get("/api/files")
def list_files():
    """List all files in the registered source directories."""
    all_files = []
    sources = rag.config.get("sources", [])
    for src in sources:
        try:
            path = Path(src["path"])
            if path.exists():
                if path.is_dir():
                    # Get all files, limited to a reasonable number to avoid UI lag
                    files = []
                    for f in path.rglob("*"):
                        if f.is_file() and ".git" not in str(f) and "__pycache__" not in str(f):
                            # Show path relative to the source directory for better readability
                            files.append(str(f.relative_to(path)))
                    all_files.extend(files[:200]) # Limit to 200 files
                else:
                    all_files.append(path.name)
        except Exception as e:
            print(f"Error listing files for {src.get('path')}: {e}")
    return sorted(list(set(all_files))) # Unique sorted files

@app.post("/api/ingest")
async def ingest(request: IngestRequest, background_tasks: BackgroundTasks):
    """
    Trigger ingestion in background and save source to config.
    """
    if not os.path.exists(request.path):
        raise HTTPException(status_code=404, detail="Path not found")
    
    # Save to config if not already there
    if "sources" not in rag.config:
        rag.config["sources"] = []
    
    exists = any(s["path"] == request.path for s in rag.config["sources"])
    if not exists:
        rag.config["sources"].append({
            "name": request.name,
            "path": request.path,
            "recursive": request.recursive
        })
        with open("config.yaml", "w", encoding="utf-8") as f:
            yaml.dump(rag.config, f, sort_keys=False)

    def run_ingestion():
        try:
            rag.ingest(request.path, recursive=request.recursive)
        except Exception as e:
            print(f"Ingestion error: {e}")

    background_tasks.add_task(run_ingestion)
    return {"status": "Ingestion started", "path": request.path}

@app.delete("/api/sources")
def delete_source(path: str):
    if "sources" in rag.config:
        rag.config["sources"] = [s for s in rag.config["sources"] if s["path"] != path]
        with open("config.yaml", "w", encoding="utf-8") as f:
            yaml.dump(rag.config, f, sort_keys=False)
    return {"status": "Source removed from list (Note: vectors remain in DB)"}

@app.post("/api/chat")
async def chat(request: ChatRequest):
    """
    Chat endpoint.
    If skill_name is provided, it applies the skill's system prompt and model.
    """
    # Apply skill settings if requested
    original_system_prompt = rag.system_prompt
    original_temp = rag.temperature
    
    if request.skill_name:
        skills = rag.config.get("skills", [])
        skill = next((s for s in skills if s["name"] == request.skill_name), None)
        if skill:
            rag.system_prompt = skill["system_prompt"]
            if "preferred_model" in skill:
                 # Map 'coding' -> actual model ID if it's a key in 'experts'
                 experts = rag.config["models"].get("experts", {})
                 request.model = experts.get(skill["preferred_model"], skill["preferred_model"])
            if "temperature" in skill:
                rag.temperature = skill["temperature"]
    
    try:
        response = rag.query(request.message, model_override=request.model)
        return response
    finally:
        # Reset RAG to defaults
        rag.system_prompt = original_system_prompt
        rag.temperature = original_temp

@app.get("/api/status")
def get_status():
    return rag.status()

@app.get("/api/skills")
def get_skills():
    return rag.config.get("skills", [])

@app.post("/api/skills/build")
async def build_skill(request: dict):
    """
    Use Qwen Coder Next to build a skill and test it.
    """
    requirement = request.get("requirement")
    if not requirement:
        raise HTTPException(status_code=400, detail="Requirement required")
    
    # Analyze, design, and test with Qwen Coder Next
    skill_data = rag.generate_and_test_skill(requirement)
    
    if "error" in skill_data:
        raise HTTPException(status_code=500, detail=skill_data["error"])
        
    # If successful, auto-add to skills if verified
    if skill_data.get("verified"):
        if "skills" not in rag.config:
            rag.config["skills"] = []
        
        new_skill = {
            "name": skill_data["name"],
            "description": skill_data["description"],
            "system_prompt": skill_data["system_prompt"],
            "preferred_model": skill_data["preferred_model"]
        }
        
        # Check if already exists
        exists = any(s["name"] == new_skill["name"] for s in rag.config["skills"])
        if not exists:
            rag.config["skills"].append(new_skill)
            with open("config.yaml", "w", encoding="utf-8") as f:
                yaml.dump(rag.config, f, sort_keys=False)
        
    return skill_data

@app.post("/api/skills")
def add_skill(skill: Skill):
    if "skills" not in rag.config:
        rag.config["skills"] = []
    
    # Check if exists
    for s in rag.config["skills"]:
        if s["name"] == skill.name:
            raise HTTPException(status_code=400, detail="Skill already exists")

    new_skill = skill.dict(exclude_unset=True)
    rag.config["skills"].append(new_skill)
    
    # Save back to config.yaml
    with open("config.yaml", "w", encoding="utf-8") as f:
        yaml.dump(rag.config, f, sort_keys=False)
    
    return {"status": "Skill added", "skill": new_skill}

@app.get("/api/models")
def get_models():
    """Return configured models and experts."""
    return {
        "router": rag.config["routing"]["router_model"],
        "chat": rag.config["models"]["chat"],
        "experts": rag.config["models"].get("experts", {})
    }

@app.get("/api/workspace")
def get_workspace():
    """Get the current workspace directory."""
    workspace = rag.config.get("workspace", {"path": "", "active": False})
    return workspace

@app.post("/api/workspace")
def set_workspace(request: WorkspaceRequest):
    """Set the workspace directory for focused context."""
    if not os.path.exists(request.path):
        raise HTTPException(status_code=404, detail="Directory not found")
    
    if not os.path.isdir(request.path):
        raise HTTPException(status_code=400, detail="Path must be a directory")
    
    rag.config["workspace"] = {
        "path": request.path,
        "active": True
    }
    
    with open("config.yaml", "w", encoding="utf-8") as f:
        yaml.dump(rag.config, f, sort_keys=False)
    
    return {"status": "Workspace directory set", "path": request.path}

@app.delete("/api/workspace")
def clear_workspace():
    """Clear the workspace directory."""
    rag.config["workspace"] = {"path": "", "active": False}
    
    with open("config.yaml", "w", encoding="utf-8") as f:
        yaml.dump(rag.config, f, sort_keys=False)
    
    return {"status": "Workspace cleared"}

# Serve Frontend
# Ensure web_ui directory exists, else create it
if not os.path.exists("web_ui"):
    os.makedirs("web_ui")
    with open("web_ui/index.html", "w") as f:
        f.write("<h1>UI Placeholder</h1>")

app.mount("/", StaticFiles(directory="web_ui", html=True), name="web_ui")

if __name__ == "__main__":
    import uvicorn
    import subprocess as sp

    port = int(os.getenv("PORT", 8000))

    # Kill any stale process occupying the port
    def free_port(p):
        try:
            result = sp.run(["netstat", "-ano"], capture_output=True, text=True)
            for line in result.stdout.splitlines():
                if f":{p}" in line and "LISTENING" in line:
                    pid = line.strip().split()[-1]
                    print(f"Killing stale process {pid} on port {p}...")
                    sp.run(["taskkill", "/F", "/PID", pid], capture_output=True)
        except Exception as e:
            print(f"Warning: could not free port {p}: {e}")

    free_port(port)

    print(f"Starting server on port {port}...")
    uvicorn.run(app, host="0.0.0.0", port=port)
