from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import uvicorn
from Agents.websearch import SimpleSpaceSearchAgent

# Initialize FastAPI app
app = FastAPI(
    title="Space Search API",
    description="A FastAPI backend for processing space-related queries",
    version="1.0.0",
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods
    allow_headers=["*"],  # Allows all headers
)

# Initialize the Space Search Agent
try:
    search_agent = SimpleSpaceSearchAgent()
except Exception as e:
    print(f"Failed to initialize Space Search Agent: {e}")
    search_agent = None


# Request model
class QueryRequest(BaseModel):
    query: str

    class Config:
        schema_extra = {
            "example": {"query": "What is the largest planet in our solar system?"}
        }


# Response model
class QueryResponse(BaseModel):
    success: bool
    query: str
    response: str
    error: Optional[str] = None


@app.get("/")
async def root():
    """Health check endpoint"""
    return {"message": "Space Search API is running!", "status": "healthy"}


@app.post("/process_query", response_model=QueryResponse)
async def process_query(request: QueryRequest):
    """
    Process a space-related query and return the agent's response

    Args:
        request (QueryRequest): The query request containing the user's question

    Returns:
        QueryResponse: The processed response from the space search agent
    """
    try:
        # Check if agent is initialized
        if search_agent is None:
            raise HTTPException(
                status_code=500, detail="Space Search Agent is not available"
            )

        # Validate input
        if not request.query or len(request.query.strip()) < 3:
            return QueryResponse(
                success=False,
                query=request.query,
                response="",
                error="Please provide a valid question (at least 3 characters)",
            )

        # Process the query using the search agent
        agent_response = search_agent.search(request.query)

        return QueryResponse(
            success=True, query=request.query, response=agent_response, error=None
        )

    except Exception as e:
        return QueryResponse(
            success=False,
            query=request.query,
            response="",
            error=f"An error occurred while processing your query: {str(e)}",
        )


@app.get("/health")
async def health_check():
    """Health check endpoint with agent status"""
    return {
        "status": "healthy",
        "agent_available": search_agent is not None,
        "message": "Space Search API is operational",
    }


if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
