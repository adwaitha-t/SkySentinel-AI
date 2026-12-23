# SkySentinel AI 🚁
### AI-Powered Drone Security Analyst Agent

SkySentinel AI is an intelligent drone security monitoring prototype that transforms drone observations into searchable information, security alerts, connected incidents, and actionable insights.

The system processes simulated drone frame descriptions and telemetry, tracks vehicles and people across observations, identifies suspicious activities, and helps security operators investigate events through an interactive dashboard and AI-assisted question-answering system.

---

## 🌟 Project Overview

Security monitoring through drones can generate large amounts of observational data. Manually reviewing every observation makes it difficult to identify suspicious patterns and connect related events.

SkySentinel AI addresses this challenge by providing an automated security analysis workflow.

The system can:
- Process drone observation frames and telemetry.
- Track vehicles and people across multiple observations.
- Identify suspicious activities using rule-based detection.
- Generate security and flight-safety alerts.
- Group related alerts into incidents.
- Search historical observations using keywords and vehicle identifiers.
- Answer natural-language questions using retrieved database evidence.

## 🎯 Key Features

### 1. Security Monitoring Dashboard
An interactive Streamlit dashboard providing an overview of monitoring activities, alerts, and property observations.

### 2. Live Monitor
Displays simulated drone observations and allows operators to explore activities across different frames.

### 3. Intelligent Alert Generation
Identifies suspicious activities and flight-safety violations, assigns severity levels, and provides supporting evidence.

Examples include:
- Suspicious loitering near the property entrance.
- Fence-climbing activity.
- Suspected theft-related activity.
- Unusual drone altitude.
- High-wind conditions.

### 4. Object Tracking
Connects observations across frames using:
- Vehicle registration numbers.
- Appearance-based matching.
- Position and time-based matching.

### 5. Frame Search
Allows operators to retrieve relevant observations using natural-language keywords and vehicle identifiers.

Example searches:
- All truck events.
- Vehicle registration number.
- Specific suspicious activities.

### 6. AI Security Assistant
Provides a conversational interface for investigating monitoring events.

The assistant retrieves relevant information from the database before generating responses. It also includes a rule-based fallback when the AI service is unavailable.

### 7. Scalability Benchmarking
Includes a benchmarking workflow to evaluate processing and search performance with larger simulated datasets.

---

## 🏗️ System Architecture

```text
       Simulated Drone Observations
                    |
                    v
             Data Processing
                    |
                    v
              Perception
                    |
                    v
             Object Tracking
                    |
                    v
          Intelligence Engine
                    |
                    v
             Alert Engine
                    |
                    v
             SQLite Database
                    |
          +---------+---------+
          |                   |
          v                   v
     FastAPI Backend     Search Engine
          |                   |
          +---------+---------+
                    |
                    v
          AI Assistant / RAG
                    |
                    v
          Streamlit Dashboard
                    |
                    v
           Security Operator
```

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python 3.11 |
| Backend | FastAPI |
| Frontend | Streamlit |
| Database | SQLite |
| Search | SQLite FTS5 |
| Data Validation | Pydantic |
| Database Operations | SQLAlchemy |
| Visualization | Plotly |
| AI Integration | Google Gemini (optional) |
| Testing | Pytest, Streamlit AppTest |
| Deployment | Render |
| Development Assistance | Claude Code |

## 📂 Project Structure

```text
SkySentinel-AI/
│
├── dashboard.py
├── main.py
├── simulator.py
├── perception.py
├── intelligence.py
├── alert_engine.py
├── pipeline.py
├── database.py
├── ai_assistant.py
├── service.py
├── client.py
├── config.py
│
├── data/
│
├── tests/
│
├── docs/
│
├── requirements.txt
├── render.yaml
├── .gitignore
└── README.md
```

*The structure above highlights the main project components; consult the repository for the complete file tree.*

## ⚙️ Installation and Setup

### Prerequisites

- Python 3.11
- Git
- pip
- A Google Gemini API key (optional, for live AI integration)

### Step 1: Clone the Repository

```bash
git clone https://github.com/adwaitha-t/SkySentinel-AI.git

cd SkySentinel-AI
```

### Step 2: Create a Virtual Environment

**Windows PowerShell:**

```powershell
py -3.11 -m venv .venv

.\.venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
python3.11 -m venv .venv

source .venv/bin/activate
```

### Step 3: Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 4: Run the Dashboard

```bash
streamlit run dashboard.py
```

### Step 5: Run the Backend API

In a separate terminal:

```bash
uvicorn main:app --reload
```

The API documentation will be available at:

`http://127.0.0.1:8000/docs`

*If your local configuration uses a different startup command or module path, follow the repository configuration.*

---

## 🧪 Testing

The project includes automated tests covering core processing, tracking, alert generation, database operations, search, and dashboard functionality.

**Test command:**

```bash
pytest
```

**Test results:**

- Total tests passed: **211**
- Test status: PASS

## 📊 Performance and Benchmarking

The project includes scalability experiments using simulated monitoring data.

| Dataset Size | Analysis Throughput | Indexing Throughput | Search Latency |
|---|---:|---:|---:|
| 1,000 frames | 45,952 frames/s | 2,256 frames/s | 4.9 ms |
| 20,000 frames | 30,191 frames/s | 1,613 frames/s | 28.4 ms |

A separate benign-data experiment processed 50,000 simulated frames and generated zero alerts.

These are prototype benchmark results, not guarantees of real-time performance on physical drone hardware.

## 🌐 Live Deployment

The project is deployed using Render.

| Component | Link |
|---|---|
| Streamlit Dashboard | https://skysentinel-dashboard.onrender.com |
| FastAPI Backend | https://skysentinel-api-edd5.onrender.com |
| API Documentation | https://skysentinel-api-edd5.onrender.com/docs |
| GitHub Repository | https://github.com/adwaitha-t/SkySentinel-AI |
| Demo Video | [Watch Project Demo](https://drive.google.com/file/d/1o-sdrV7QsfsSKgPCChmVan_4JG2THtoe/view?usp=sharing) |

*Note: Render free-tier services may take some time to respond after periods of inactivity.*

## 🤖 AI-Assisted Development

Claude Code was used throughout the development process to assist with:

- Architecture and implementation planning.
- Code generation and refinement.
- Test development and execution.
- Documentation.
- Debugging and validation.
- Dashboard development and testing.

The project was tested using an automated suite of 211 passing tests.

## ⚠️ Limitations

SkySentinel AI is currently a simulation-based prototype.

- It uses simulated drone frame captions and telemetry rather than actual video streams.
- It does not perform real-time computer vision detection on drone footage.
- Object tracking relies on available simulated identifiers and observation information.
- Role inference based on appearance may be unreliable.
- The current architecture focuses on a single property and drone-monitoring scenario.
- Live Gemini API integration has not been fully validated in production.
- SQLite is used as the prototype database.
- Data added to ephemeral deployment storage may not persist across service restarts.

## 🚀 Future Improvements

Potential future development includes:

- Integration with real-time drone video feeds.
- Computer vision using YOLO or similar object-detection models.
- Real-time drone telemetry integration.
- Multi-drone coordination.
- Advanced multi-object tracking.
- Persistent cloud database integration.
- Improved incident correlation and anomaly detection.
- More advanced agentic investigation and response workflows.

## 👩‍💻 Author

**Adwaitha**

Final-Year Undergraduate  
Ceramic Engineering  
National Institute of Technology, Rourkela

### Project Links

- GitHub: https://github.com/adwaitha-t/SkySentinel-AI
- Dashboard: https://skysentinel-dashboard.onrender.com
- Demo: https://drive.google.com/file/d/1o-sdrV7QsfsSKgPCChmVan_4JG2THtoe/view?usp=sharing

---

*SkySentinel AI — Turning drone observations into actionable security intelligence.*
