from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.routers import face,chat,health


app = FastAPI(
    title="FaceAuth AI API",
    description="Face recognition + Mistral AI Agent",
    version="1.0.0",
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Lock down to your Laravel domain in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


app.include_router(health.router, prefix="/api/v1", tags=["Health"])
app.include_router(face.router,   prefix="/api/v1/face", tags=["Face Recognition"])
app.include_router(chat.router,   prefix="/api/v1/chat", tags=["Mistral AI Agent"])

if __name__ == "__main__":  
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)