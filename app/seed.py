import os
import time
from dotenv import load_dotenv
from sqlalchemy.orm import Session
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

from app.database import SessionLocal, Patient, engine, Base

load_dotenv()

def seed_data():
    print("🚀 Initializing databases...")
    
    # 1. Create SQL Tables and Sample Patient
    Base.metadata.create_all(bind=engine)
    db: Session = SessionLocal()
    
    if not db.query(Patient).filter(Patient.id == "P101").first():
        sample_patient = Patient(
            id="P101",
            history="Diagnosed with Type 2 Diabetes in 2022. History of mild hypertension. Allergic to Sulfa drugs. Current medication: Metformin 500mg."
        )
        db.add(sample_patient)
        db.commit()
        print("✅ SQLite: Sample patient P101 created.")

    # 2. Seed Vector DB (RAG Guidelines) with Throttling
    # We use a specific embedding model known for stability
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    
    medical_guidelines = [
        "Metformin is the first-line pharmacological treatment for type 2 diabetes.",
        "For diabetic patients, blood pressure should be maintained below 130/80 mmHg.",
        "Patients with chronic kidney disease should limit protein intake to 0.8g/kg of body weight.",
        "Regular aerobic exercise (150 mins/week) significantly improves glycemic control.",
        "Sulfa drugs are contraindicated in patients with known sulfonamide hypersensitivity."
    ]
    
    documents = [Document(page_content=text, metadata={"source": "Clinical Guidelines 2025"}) for text in medical_guidelines]
    
    print(f"📥 Seeding {len(documents)} guidelines into ChromaDB...")
    print("⚠️ Applying 3-second delay between chunks to avoid '429 Resource Exhausted' errors.")

    vector_db = None
    persist_dir = "./medical_indices"

    for i, doc in enumerate(documents):
        try:
            if vector_db is None:
                # Initialize the database with the first document
                vector_db = Chroma.from_documents(
                    documents=[doc],
                    embedding=embeddings,
                    persist_directory=persist_dir
                )
            else:
                # Add subsequent documents one at a time
                vector_db.add_documents([doc])
            
            print(f"   [{i+1}/{len(documents)}] Indexed: {doc.page_content[:40]}...")
            
            # Rate limit protection: Pause for 10 seconds
            time.sleep(10) 
            
        except Exception as e:
            print(f"❌ Error indexing document {i+1}: {e}")
            print("💡 Suggestion: Check your internet connection or if the API key is valid.")
            break

    if vector_db:
        print("✅ Vector DB: Medical guidelines indexed successfully.")
    
    db.close()

if __name__ == "__main__":
    seed_data()