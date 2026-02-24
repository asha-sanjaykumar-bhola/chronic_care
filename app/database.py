import os
from sqlalchemy import create_engine, Column, String, Text
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma

# --- SQL Database (Patient History) ---
DATABASE_URL = "sqlite:///./chronic_care.db"
engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class Patient(Base):
    __tablename__ = "patients"
    id = Column(String, primary_key=True)
    history = Column(Text)  # Past diagnoses, allergies

Base.metadata.create_all(bind=engine)

# --- Vector Database (Medical Guidelines) ---
def get_vector_db():
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    return Chroma(persist_directory="./medical_indices", embedding_function=embeddings)