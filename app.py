"""
Gemini OpenAI-compatible proxy with Search Grounding
Run with: uvicorn app:app --reload
"""

import time
from typing import Any, Dict, List, Optional

import httpx
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

app = FastAPI(
    title="Gemini OpenAI Proxy",
    description="OpenAI-compatible API proxy for Gemini with Search Grounding",
    version="1.0.0"
)

class OpenAIMessage(BaseModel):
    role: str
    content: Any

class OpenAIModel(BaseModel):
    id: str
    object: str = "model"
    created: Optional[int] = None
    owned_by: str = "google"

class ModelsResponse(BaseModel):
    object: str = "list"
    data: List[OpenAIModel]

class ChatCompletionsRequest(BaseModel):
    model: str
    messages: List[OpenAIMessage]
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    max_tokens: Optional[int] = Field(default=None, alias="max_tokens")
    stream: Optional[bool] = False
    inline_citations: Optional[bool] = True

class OpenAIChoiceMessage(BaseModel):
    role: str
    content: str

class OpenAIChoice(BaseModel):
    index: int
    message: OpenAIChoiceMessage
    finish_reason: Optional[str] = "stop"

class OpenAIUsage(BaseModel):
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    total_tokens: Optional[int] = None

class ChatCompletionsResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: List[OpenAIChoice]
    usage: Optional[OpenAIUsage] = None
    gemini_grounding: Optional[Dict[str, Any]] = None

def openai_messages_to_gemini_contents(messages: List[OpenAIMessage]):
    system_text = None
    contents: List[types.Content] = []
    
    for m in messages:
        if m.role == "system":
            if isinstance(m.content, list):
                system_text = " ".join(
                    p.get("text", "") for p in m.content
                    if isinstance(p, dict) and p.get("type") in (None, "text")
                )
            else:
                system_text = str(m.content)
            continue

        gem_role = "model" if m.role == "assistant" else "user"
        if isinstance(m.content, list):
            text = " ".join(
                p.get("text", "") for p in m.content
                if isinstance(p, dict) and p.get("type") in (None, "text")
            )
        else:
            text = str(m.content)
        contents.append(types.Content(role=gem_role, parts=[types.Part(text=text)]))
    
    return system_text, contents

def add_citations_inline(response: types.GenerateContentResponse) -> str:
    try:
        text = response.text or ""
        meta = response.candidates[0].grounding_metadata
        supports = meta.grounding_supports or []
        chunks = meta.grounding_chunks or []
        supports_sorted = sorted(supports, key=lambda s: s.segment.end_index, reverse=True)
        
        for s in supports_sorted:
            end_idx = s.segment.end_index
            if s.grounding_chunk_indices:
                links = []
                for i in s.grounding_chunk_indices:
                    if i < len(chunks) and getattr(chunks[i], "web", None):
                        web_metadata = getattr(chunks[i], "web", None)
                        url = web_metadata.uri if web_metadata and hasattr(web_metadata, "uri") else "#"
                        # Create Markdown link format [i+1](url)
                        links.append(f"[{i+1}]({url})")
                if links:
                    citation_str = " " + ", ".join(links)
                    text = text[:end_idx] + citation_str + text[end_idx:]
        return text
    except Exception:
        return response.text or ""

def build_openai_response(model: str, text: str, grounding_meta: Optional[Dict[str, Any]] = None) -> ChatCompletionsResponse:
    return ChatCompletionsResponse(
        id=f"chatcmpl-{int(time.time()*1000)}",
        created=int(time.time()),
        model=model,
        choices=[OpenAIChoice(index=0, message=OpenAIChoiceMessage(role="assistant", content=text))],
        usage=OpenAIUsage(),
        gemini_grounding=grounding_meta,
    )

@app.get("/")
async def root():
    return {"message": "Gemini OpenAI Proxy with Search Grounding"}

@app.get("/v1/models", response_model=ModelsResponse)
async def list_models(request: Request):
    """List available Gemini models in OpenAI format"""
    # Extract Gemini API key from Authorization header
    auth = request.headers.get("Authorization", "")
    if not auth.startswith("Bearer ") or len(auth.split(" ", 1)) != 2:
        raise HTTPException(status_code=401, detail="Missing or invalid Authorization header")
    
    gemini_api_key = auth.split(" ", 1)[1].strip()
    if not gemini_api_key:
        raise HTTPException(status_code=401, detail="Empty API key")
    
    # Proxy request to Gemini's OpenAI-compatible models endpoint
    try:
        async with httpx.AsyncClient() as client:
            response = await client.get(
                "https://generativelanguage.googleapis.com/v1beta/openai/models",
                headers={"Authorization": f"Bearer {gemini_api_key}"},
                timeout=30.0
            )
            response.raise_for_status()
            return response.json()
    except httpx.HTTPStatusError as e:
        if e.response.status_code == 401:
            raise HTTPException(status_code=401, detail="Invalid Gemini API key")
        elif e.response.status_code == 403:
            raise HTTPException(status_code=403, detail="Gemini API access forbidden")
        else:
            raise HTTPException(status_code=e.response.status_code, detail=f"Gemini API error: {e.response.text}")
    except httpx.RequestError as e:
        raise HTTPException(status_code=500, detail=f"Network error: {str(e)}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Unexpected error: {str(e)}")

@app.post("/v1/chat/completions", response_model=ChatCompletionsResponse)
async def chat_completions(req: ChatCompletionsRequest, request: Request):
    # Extract Gemini API key from Authorization header
    auth = request.headers.get("Authorization", "")
    if not auth.startswith("Bearer ") or len(auth.split(" ", 1)) != 2:
        raise HTTPException(status_code=401, detail="Missing or invalid Authorization header")
    
    gemini_api_key = auth.split(" ", 1)[1].strip()
    if not gemini_api_key:
        raise HTTPException(status_code=401, detail="Empty API key")

    # Create per-request Gemini client
    client = genai.Client(api_key=gemini_api_key)

    if not req.messages:
        raise HTTPException(status_code=400, detail="messages must not be empty")

    # Convert messages and enable Search Grounding
    system_text, contents = openai_messages_to_gemini_contents(req.messages)
    grounding_tool = types.Tool(google_search=types.GoogleSearch())

    gen_config = types.GenerateContentConfig(
        tools=[grounding_tool],
        system_instruction=system_text,
        temperature=req.temperature,
        top_p=req.top_p,
        max_output_tokens=req.max_tokens,
    )

    try:
        resp = client.models.generate_content(
            model=req.model,
            contents=contents if contents else req.messages[-1].content,
            config=gen_config,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Gemini error: {e}")

    # Handle response with optional citations
    text = add_citations_inline(resp) if req.inline_citations else (resp.text or "")
    
    grounding_meta = None
    try:
        cand = resp.candidates[0]
        if getattr(cand, "grounding_metadata", None):
            grounding_meta = (
                cand.grounding_metadata.to_dict() 
                if hasattr(cand.grounding_metadata, "to_dict") 
                else None
            )
    except Exception:
        grounding_meta = None

    return build_openai_response(req.model, text, grounding_meta)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
