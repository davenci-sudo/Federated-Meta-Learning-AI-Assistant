# Federated Meta-Learning Framework for Personalized AI Assistants Across Edge Devices

## About the Project
This project aims to develop an AI assistant that learns individual user preferences while maintaining data privacy. It uses Federated Learning and Meta-Learning to provide personalized responses across multiple edge devices.

## Objectives
- Develop an intelligent AI assistant.
- Personalize responses according to user preferences.
- Use Meta-Learning (MAML) for fast adaptation to new users.
- Apply Federated Learning to support collaborative model training.
- Reduce the need to share private user data.

## Technologies Used
- **Programming Language:** Python
- **Deep Learning:** PyTorch
- **Meta-Learning:** Model-Agnostic Meta-Learning (MAML)
- **Backend:** FastAPI
- **Machine Learning:** Scikit-learn
- **Federated Learning:** Flower
- **Version Control:** Git and GitHub

## Project Modules
1. **AI Assistant:** Handles user messages and generates responses.
2. **Meta-Learning & Personalization:** Learns user preferences and adapts the model.
3. **Federated Learning:** Supports collaborative learning across devices.
4. **Backend:** Provides API endpoints for communication.
5. **Frontend:** Provides the user interface.

## Installation

Clone the repository:

```bash
git clone https://github.com/arjunthorat433-netizen/Federated-Meta-Learning-AI-Assistant.git
cd Federated-Meta-Learning-AI-Assistant
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Running the Backend

```bash
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8001
```

Open the API documentation:

http://127.0.0.1:8001/docs

## Current Development Status
The project is under development. The MAML-based personalization module has been implemented with synthetic user preference data and connected to a FastAPI endpoint. Federated integration and real-user preference learning are ongoing development tasks.

## Team Project
**Project Title:** Federated Meta-Learning Framework for Personalized AI Assistants Across Edge Devices

**Repository:** [GitHub Repository](https://github.com/arjunthorat433-netizen/Federated-Meta-Learning-AI-Assistant)

## Quick Start (Windows - ORION)

Use three separate PowerShell terminals.

### 1. Start Ollama

If Ollama is not already running, open the first terminal:

```powershell
ollama serve
```

Check that the required model is installed:

```powershell
ollama list
```

Required model: `qwen2.5:3b`

### 2. Start the Backend

Open the second terminal:

```powershell
cd C:\UMAR-Federated-Meta-Learning-AI-Assistant
.\.venv\Scripts\Activate.ps1
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8001
```

Backend: http://127.0.0.1:8001

API documentation: http://127.0.0.1:8001/docs

### 3. Start the React Frontend

Open the third terminal:

```powershell
cd C:\UMAR-Federated-Meta-Learning-AI-Assistant\frontend\react-app
npm run dev -- --host 127.0.0.1
```

### 4. Open ORION

Open http://localhost:5173 in your browser.

### Important Notes

- Keep all three services running while using ORION.
- Do not close their terminals while using ORION.
- Conversations and personal memories are stored in `data\conversations.db`.
- Never delete the `data` folder or database.
- If Ollama is already running, do not start another instance.
