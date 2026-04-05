# 🌍 AI Travel Planner

![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.111-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-18.3-61DAFB?logo=react&logoColor=black)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

An AI-powered multi-agent travel planning system that generates two optimized travel plans — one minimizing cost and one maximizing experience — for any destination, budget, and group size. The system coordinates seven specialized agents (Budget, Flight, Hotel, Transport, Activities, Composer, and Planner) through a LangGraph state machine, with LangChain tool integrations, CrewAI crew orchestration, and a React frontend for interactive plan comparison.

## ✨ Key Features

- 🤖 **Multi-Agent Architecture** — 7 specialized agents (Planner, Budget, Flight, Hotel, Transport, Activities, Composer) coordinated via LangGraph state machine
- 📊 **Dual Plan Generation** — every request produces both a cost-optimized and an experience-optimized travel plan
- 💰 **Budget Infeasibility Detection** — when the budget is too low, the system returns an infeasibility report with suggestions and a cheapest-possible 3-day alternative plan
- ⚖️ **Automatic Rebalancing** — if composed plans exceed the budget by >10%, the Composer triggers up to 3 rebalancing iterations via the Budget agent
- ⚛️ **React UI** — form-based trip input, side-by-side plan comparison, cost visualizations (Recharts), itinerary timeline, chat Q&A, and PDF/JSON export
- 💬 **Q&A Mode** — ask natural-language travel questions answered via RAG retrieval from ChromaDB
- 🐳 **Docker Compose Deployment** — single-command startup for API, frontend, PostgreSQL, Redis, ChromaDB, and Ollama
- 📡 **Session Data Pipeline** — Redis pub/sub publishes every session record to PostgreSQL for future ML training
- 🔄 **Graceful Fallbacks** — mock providers with fallback JSON files ensure the system works without any external API keys
- 🧪 **Property-Based Testing** — Hypothesis-powered test suite alongside standard pytest unit tests

## 🏗️ Architecture

```mermaid
flowchart TB
    User([User]) --> React[React Frontend]
    React -->|REST| FastAPI[FastAPI Backend]
    FastAPI --> Planner[Planner Agent]
    Planner --> Budget[Budget Agent]
    Budget -->|feasible| Parallel
    Budget -->|infeasible| Report[Infeasibility Report]
    subgraph Parallel [Parallel Agents]
        Flight[Flight Agent]
        Hotel[Hotel Agent]
        Transport[Transport Agent]
        Activities[Activities Agent]
    end
    Parallel --> Composer[Composer Agent]
    Flight --> APIs[External APIs / Mock Providers]
    Hotel --> APIs
    Activities --> APIs
    Transport --> RAG[(ChromaDB RAG)]
    Budget --> RAG
```

## 🛠️ Tech Stack

| Layer | Technologies |
|---|---|
| **Backend** | Python 3.11 · FastAPI · LangChain · LangGraph · CrewAI · Pydantic v2 |
| **Frontend** | React 18 · TypeScript · Tailwind CSS · Recharts · React Router |
| **Infrastructure** | Docker Compose · Redis 7 · ChromaDB · PostgreSQL 16 · Ollama |
| **External APIs** | Amadeus (flights) · RapidAPI Hotels · Google Places · OpenWeatherMap |
| **Testing** | pytest · pytest-asyncio · Hypothesis · respx |

## 📋 Prerequisites

### For Docker Deployment (Recommended)

| Software | Version | Download |
|---|---|---|
| **Docker Desktop** | 4.x+ | [docker.com/products/docker-desktop](https://www.docker.com/products/docker-desktop/) |
| **Docker Compose** | v2.x+ (included with Docker Desktop) | Bundled with Docker Desktop |
| **Git** | 2.x+ | [git-scm.com](https://git-scm.com/) |

That's it — Docker handles everything else (Python, Node.js, Redis, PostgreSQL, ChromaDB, Ollama).

### For Local Development (Without Docker)

| Software | Version | Download | Purpose |
|---|---|---|---|
| **Python** | 3.11+ | [python.org/downloads](https://www.python.org/downloads/) | Backend runtime |
| **Node.js** | 20+ | [nodejs.org](https://nodejs.org/) | Frontend build & dev server |
| **npm** | 10+ (included with Node.js) | Bundled with Node.js | Frontend package manager |
| **Redis** | 7+ | [redis.io/download](https://redis.io/download/) | Caching & pub/sub |
| **PostgreSQL** | 16+ | [postgresql.org/download](https://www.postgresql.org/download/) | Session data persistence |
| **Ollama** | Latest | [ollama.com/download](https://ollama.com/download) | Local LLM inference (optional) |
| **Git** | 2.x+ | [git-scm.com](https://git-scm.com/) | Version control |

> **Note**: ChromaDB runs as a Python dependency (no separate install needed for local dev). Redis and PostgreSQL can also be run via Docker individually if you prefer not to install them natively:
> ```bash
> docker run -d --name redis -p 6379:6379 redis:7-alpine
> docker run -d --name postgres -p 5432:5432 -e POSTGRES_PASSWORD=platform postgres:16-alpine
> ```

### Optional: External API Keys

These are not required — the system works fully with mock data. Add them for real travel data:

| API | Sign Up | Environment Variable |
|---|---|---|
| Amadeus (Flights) | [developers.amadeus.com](https://developers.amadeus.com/) | `AMADEUS_API_KEY`, `AMADEUS_API_SECRET` |
| RapidAPI Hotels | [rapidapi.com/apidojo/api/hotels4](https://rapidapi.com/apidojo/api/hotels4) | `HOTELS_API_KEY` |
| Google Places | [console.cloud.google.com](https://console.cloud.google.com/apis/library/places-backend.googleapis.com) | `GOOGLE_PLACES_API_KEY` |
| OpenWeatherMap | [openweathermap.org/api](https://openweathermap.org/api) | `OWM_API_KEY` |

## 🚀 Quick Start

1. **Clone the repository**
   ```bash
   git clone https://github.com/your-username/ai-travel-planner.git
   cd ai-travel-planner
   ```

2. **Copy the environment file**
   ```bash
   cp .env.example .env
   ```
   Optionally fill in API keys (`AMADEUS_API_KEY`, `HOTELS_API_KEY`, `GOOGLE_PLACES_API_KEY`, `OWM_API_KEY`). The system works without them using mock providers.

3. **Start all services**
   ```bash
   docker-compose up --build
   ```

4. **Open the app**
   Navigate to [http://localhost:3000](http://localhost:3000) in your browser.

5. **Optional: Pre-populate fallback data**
   ```bash
   python tools/fallback_scraper.py --cities "Toronto,Dubai,Kuala Lumpur,Dhaka"
   python tools/scraper.py --cities "Toronto,Dubai,Kuala Lumpur,Dhaka" --mode initial
   ```

## 📡 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/plan` | Generate a dual travel plan (cost + experience optimized) |
| `POST` | `/api/query` | Ask a natural-language travel question (RAG-powered) |
| `POST` | `/api/feedback` | Submit star rating and comment for a session |
| `GET` | `/api/health` | Health check for all backing services |

## 📁 Project Structure

```
ai-travel-planner/
├── travel_planner/              # Backend Python package
│   ├── main.py                  # FastAPI app factory & lifespan
│   ├── dependencies.py          # DI functions for routes
│   ├── models/                  # Pydantic data models
│   │   ├── travel_models.py     # TravelRequest, QueryRequest, etc.
│   │   ├── budget_models.py     # BudgetAllocation, infeasibility
│   │   ├── agent_models.py      # Flight/Hotel/Transport/Activity results
│   │   ├── plan_models.py       # TravelPlan, DualPlanResponse, Composer
│   │   └── session_models.py    # SessionRecord, FeedbackRequest
│   ├── routes/                  # FastAPI routers
│   │   ├── plan.py              # POST /api/plan
│   │   ├── query.py             # POST /api/query
│   │   ├── feedback.py          # POST /api/feedback
│   │   └── health.py            # GET /api/health
│   ├── services/                # Core services
│   │   ├── cache_service.py     # Redis cache with graceful failure
│   │   ├── rag_service.py       # ChromaDB vector retrieval & ingestion
│   │   ├── observability.py     # JSON structured logging & tracing
│   │   ├── retry.py             # Exponential backoff for HTTP calls
│   │   ├── session_publisher.py # Redis pub/sub publisher
│   │   └── session_consumer.py  # Background PostgreSQL writer
│   ├── integrations/            # External API clients
│   │   ├── base_provider.py     # Abstract base classes
│   │   ├── mock_provider.py     # Mock providers with fallback JSON
│   │   ├── amadeus_client.py    # Amadeus flight search
│   │   ├── hotels_client.py     # RapidAPI Hotels
│   │   ├── google_places_client.py
│   │   └── openweathermap_client.py
│   └── travel_agents/           # Agent implementations
│       ├── planner_agent.py     # Top-level orchestrator
│       ├── budget_agent.py      # Budget allocation & feasibility
│       ├── flight_agent.py      # Flight search & ranking
│       ├── hotel_agent.py       # Hotel search & ranking
│       ├── transport_agent.py   # Intra-city transport evaluation
│       ├── activities_agent.py  # Day-by-day itinerary builder
│       ├── composer_agent.py    # Merges results into dual plans
│       ├── graph.py             # LangGraph state machine
│       ├── crew.py              # CrewAI crew definition
│       ├── tools.py             # LangChain Tool wrappers
│       ├── prompts.py           # ChatPromptTemplate definitions
│       ├── parsers.py           # PydanticOutputParser instances
│       └── memory.py            # Redis-backed conversation memory
├── frontend/                    # React + TypeScript + Tailwind
│   └── src/
│       ├── api/apiClient.ts     # Typed fetch wrappers
│       ├── types/travel.ts      # TS interfaces mirroring Pydantic models
│       ├── hooks/               # usePlanGeneration, useQueryChat
│       ├── components/          # Form, comparison, charts, chat, export
│       └── pages/               # HomePage, PlanResultsPage
├── tools/                       # CLI utilities
│   ├── scraper.py               # RAG data loader (ChromaDB + CSV)
│   ├── fallback_scraper.py      # Fallback JSON generator
│   └── seed_data/               # Per-city seed data generators
├── data/fallback/               # Pre-generated fallback JSON files
├── migrations/                  # PostgreSQL schema migrations
├── tests/                       # pytest + Hypothesis test suite
│   ├── unit/                    # Unit tests for all modules
│   └── property/                # Property-based tests
├── docker-compose.yml           # Full-stack orchestration
├── Dockerfile                   # Backend container
├── config.yaml                  # Platform configuration
├── requirements.txt             # Python dependencies
└── .env.example                 # Environment variable template
```

## 🧑‍💻 Development

### Run backend locally

```bash
pip install -r requirements.txt
uvicorn travel_planner.main:create_app --factory --reload --port 8000
```

### Run frontend locally

```bash
cd frontend
npm install
npm run dev
```

### Run tests

```bash
pytest tests/ -v
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

Please ensure all tests pass and follow the existing code style.

## 👤 Contributors

**Shakhawat Hossain Siddiqee** — Project Creator & Lead Developer
- GitHub: [github.com/shakhawat41](https://github.com/shakhawat41)
- LinkedIn: [linkedin.com/in/shakhawat41](https://www.linkedin.com/in/shakhawat41/)

## 📄 License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [LangChain](https://github.com/langchain-ai/langchain) and [LangGraph](https://github.com/langchain-ai/langgraph) for the agent orchestration framework
- [CrewAI](https://github.com/joaomdmoura/crewAI) for hierarchical multi-agent crew management
- [Ollama](https://ollama.ai/) for local LLM inference
- [ChromaDB](https://www.trychroma.com/) for vector storage and retrieval
- [FastAPI](https://fastapi.tiangolo.com/) for the high-performance async API layer
- [Amadeus](https://developers.amadeus.com/) for flight search APIs
