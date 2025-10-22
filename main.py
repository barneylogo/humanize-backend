from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import openai
import os
from dotenv import load_dotenv
import json

load_dotenv()

app = FastAPI(title="Humanizer Chat API")

# CORS middleware for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize OpenAI client
openai.api_key = os.getenv("OPENAI_API_KEY")

# Global variable to store the last standard response
# This allows the humanizer to transform the exact same response
last_standard_response: Optional[str] = None


class ChatRequest(BaseModel):
    message: str
    humanize: bool = False
    role: Optional[str] = "assistant"  # For role-play scenarios
    persona: Optional[str] = None  # Optional persona description


class ChatResponse(BaseModel):
    response: str
    humanized: bool


class CompareRequest(BaseModel):
    message: str
    persona: Optional[str] = None


# Humanizer transformation prompt
HUMANIZER_PROMPT = """You are a text humanizer. Your job is to transform the given AI response into a more natural, human-like, and emotionally expressive version.

Apply these transformations to the text:
- Use contractions (I'm, you're, don't, can't, etc.)
- Add subtle hesitations and fillers (well, hmm, you know, I mean)
- use similar sentence length
- do not add any new information or unnecessary details
- Add occasional informal phrasing
- Break up overly formal or robotic patterns
 
Keep the core meaning and intent intact, but make it sound like a real person speaking naturally in a conversation.

Transform the following text:"""


def get_standard_response(message: str, persona: Optional[str] = None) -> str:
    """Get standard AI response (non-humanized)"""
    system_prompt = "You are a helpful assistant in a role-play chat."
    if persona:
        system_prompt += f" {persona}"

    response = openai.ChatCompletion.create(
        model="gpt-3.5-turbo",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": message},
        ],
        temperature=0.7,
        max_tokens=500,
    )

    return response.choices[0].message.content


async def stream_chat_response(
    message: str, humanize: bool, persona: Optional[str] = None
):
    """Stream chat response from OpenAI with optional humanization"""
    global last_standard_response

    try:
        if not humanize:
            # For standard responses: generate and save
            system_prompt = "You are a helpful assistant in a role-play chat."
            if persona:
                system_prompt += f" {persona}"

            # Get the complete response first (to save it)
            response = openai.ChatCompletion.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": message},
                ],
                temperature=0.7,
                max_tokens=500,
            )

            # Save the standard response globally
            standard_text = response.choices[0].message.content
            last_standard_response = standard_text

            # Stream it character by character for consistent UI experience
            for char in standard_text:
                yield f"data: {json.dumps({'content': char, 'humanized': False})}\n\n"

            yield f"data: {json.dumps({'done': True, 'humanized': False})}\n\n"

        else:
            # For humanized responses: use the saved standard response
            if last_standard_response is None:
                raise Exception(
                    "No standard response available. Please get standard response first."
                )

            # Humanize the saved standard response (streaming)
            humanize_prompt = f"{HUMANIZER_PROMPT}\n\n{last_standard_response}"

            response = openai.ChatCompletion.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "user", "content": humanize_prompt},
                ],
                stream=True,
                temperature=0.9,  # Higher temperature for more varied output
                max_tokens=500,
            )

            # Stream the humanized response
            for chunk in response:
                if chunk.choices[0].delta.get("content"):
                    content = chunk.choices[0].delta.content
                    yield f"data: {json.dumps({'content': content, 'humanized': True})}\n\n"

            yield f"data: {json.dumps({'done': True, 'humanized': True})}\n\n"

    except Exception as e:
        error_msg = f"Error: {str(e)}"
        yield f"data: {json.dumps({'error': error_msg})}\n\n"


@app.get("/")
async def root():
    """Health check endpoint"""
    return {"status": "online", "service": "Humanizer Chat API", "version": "1.0.0"}


@app.post("/chat/compare")
async def chat_compare(request: CompareRequest):
    """
    Stream comparison of standard vs humanized responses
    First sends the complete standard response, then streams the humanized version

    Args:
        request: CompareRequest with message and optional persona

    Returns:
        StreamingResponse with Server-Sent Events (SSE)
    """
    if not request.message or not request.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    async def stream_comparison():
        try:
            # Step 1: Get the standard response
            standard_text = get_standard_response(request.message, request.persona)

            # Send the complete standard response first
            yield f"data: {json.dumps({'type': 'standard', 'content': standard_text, 'done': True})}\n\n"

            # Step 2: Stream the humanized version of the standard response
            humanize_prompt = f"{HUMANIZER_PROMPT}\n\n{standard_text}"

            response = openai.ChatCompletion.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "user", "content": humanize_prompt},
                ],
                stream=True,
                temperature=0.9,
                max_tokens=500,
            )

            # Stream the humanized response
            for chunk in response:
                if chunk.choices[0].delta.get("content"):
                    content = chunk.choices[0].delta.content
                    yield f"data: {json.dumps({'type': 'humanized', 'content': content})}\n\n"

            # Send completion signal for humanized
            yield f"data: {json.dumps({'type': 'humanized', 'done': True})}\n\n"

        except Exception as e:
            error_msg = f"Error: {str(e)}"
            yield f"data: {json.dumps({'error': error_msg})}\n\n"

    return StreamingResponse(
        stream_comparison(),
        media_type="text/event-stream",
    )


@app.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    """
    Stream chat responses with optional humanization layer

    Args:
        request: ChatRequest with message, humanize flag, and optional persona

    Returns:
        StreamingResponse with Server-Sent Events (SSE)
    """
    if not request.message or not request.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    return StreamingResponse(
        stream_chat_response(request.message, request.humanize, request.persona),
        media_type="text/event-stream",
    )


@app.post("/chat")
async def chat(request: ChatRequest):
    """
    Non-streaming chat endpoint for simple requests

    Args:
        request: ChatRequest with message, humanize flag, and optional persona

    Returns:
        ChatResponse with complete response
    """
    if not request.message or not request.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    try:
        if not request.humanize:
            # Standard response
            standard_text = get_standard_response(request.message, request.persona)
            return ChatResponse(response=standard_text, humanized=False)

        else:
            # Two-step process for humanization
            # Step 1: Get standard response
            standard_text = get_standard_response(request.message, request.persona)

            # Step 2: Humanize it
            humanize_prompt = f"{HUMANIZER_PROMPT}\n\n{standard_text}"

            response = openai.ChatCompletion.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "user", "content": humanize_prompt},
                ],
                temperature=0.9,
                max_tokens=500,
            )

            return ChatResponse(
                response=response.choices[0].message.content, humanized=True
            )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
