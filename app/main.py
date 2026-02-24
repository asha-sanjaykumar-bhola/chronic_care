from fastapi import FastAPI, Request, Depends
from fastapi.templating import Jinja2Templates
from sqlalchemy.orm import Session
from app.database import SessionLocal, Patient, get_vector_db
from app.engine import care_agent
import uvicorn

app = FastAPI()
templates = Jinja2Templates(directory="templates")

def get_db():
    db = SessionLocal()
    try: yield db
    finally: db.close()

@app.get("/")
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/consult")
async def consult(patient_id: str, query: str, db: Session = Depends(get_db)):
    # 1. Fetch Patient Info
    patient = db.query(Patient).filter(Patient.id == patient_id).first()
    history = patient.history if patient else "No prior history."

    # 2. RAG: Fetch Guidelines
    vdb = get_vector_db()
    docs = vdb.similarity_search(query, k=2)
    guidelines = "\n".join([d.page_content for d in docs])

    # 3. Run Agentic AI
    inputs = {
        "query": query,
        "context": f"History: {history}\nGuidelines: {guidelines}",
        "iterations": 0
    }
    result = await care_agent.ainvoke(inputs)
    
    return {"status": "Success", "output": result["reflection"]}

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)