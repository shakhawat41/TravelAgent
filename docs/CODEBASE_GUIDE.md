# 🌍 AI Travel Planner — Codebase Guide

A comprehensive walkthrough of the entire AI Travel Planner codebase for developers with no prior knowledge of the project.

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [Prerequisites & Key Concepts](#2-prerequisites--key-concepts)
3. [Project Structure](#3-project-structure)
4. [Data Flow](#4-data-flow)
5. [Backend Deep Dive](#5-backend-deep-dive)
6. [Frontend Deep Dive](#6-frontend-deep-dive)
7. [CLI Tools](#7-cli-tools)
8. [Docker Compose Deployment](#8-docker-compose-deployment)
9. [Testing](#9-testing)
10. [Configuration](#10-configuration)

---

## 1. Introduction

### What the Project Does

The AI Travel Planner is a full-stack application that generates personalized travel plans. A user submits a travel request (budget, destinations, dates, preferences) and the system returns **two complete plans**:

- **Cost-Optimized Plan** — minimizes total spending by selecting the cheapest flights, budget hotels, public transport, and free/low-cost activities.
- **Experience-Optimized Plan** — maximizes travel quality by selecting the best-rated flights, premium hotels, comfortable transport, and curated premium activities.

If the user's budget is too low to cover even the cheapest possible trip, the system returns a **budget infeasibility report** with actionable suggestions and a cheapest-possible 3-day alternative plan.

### High-Level Architecture

The system follows a layered architecture:

1. **React Frontend** — collects user input via a form, displays plan results side-by-side with cost charts and itinerary timelines, and provides a chat interface for follow-up questions.
2. **FastAPI Backend** — exposes REST endpoints (`/api/plan`, `/api/query`, `/api/feedback`, `/api/health`) and orchestrates the agent pipeline.
3. **7 Specialized Agents** — each agent handles one domain (budget allocation, flight search, hotel search, transport evaluation, activity planning, plan composition, and top-level orchestration).
4. **External APIs & Mock Providers** — agents call real APIs (Amadeus, Hotels, Google Places, OpenWeatherMap) when keys are configured, or fall back to mock providers that load pre-generated JSON data.
5. **Infrastructure Services** — Redis (caching + pub/sub), ChromaDB (vector store for RAG), PostgreSQL (session persistence), and Ollama (local LLM inference).

---

## 2. Prerequisites & Key Concepts

This section explains each technology used in the project. You don't need deep expertise in all of them, but understanding what each one does will help you navigate the codebase.

### FastAPI
FastAPI is a modern Python web framework for building APIs. It uses Python type hints and Pydantic models to automatically validate request/response data and generate OpenAPI documentation. In this project, FastAPI serves the REST endpoints and manages the application lifecycle (startup/shutdown of services).
→ [FastAPI Documentation](https://fastapi.tiangolo.com/)

### Pydantic
Pydantic is a data validation library that uses Python type annotations to define data schemas. Every request, response, and intermediate data structure in the backend is a Pydantic `BaseModel` with field constraints (`ge=0`, `min_length=1`, etc.) and custom validators (`@model_validator`). This ensures data integrity at every layer boundary.
→ [Pydantic Documentation](https://docs.pydantic.dev/)

### LangChain
LangChain is a framework for building applications powered by language models. In this project, LangChain provides `Tool` wrappers (so LLM agents can call external APIs), `ChatPromptTemplate` definitions (structured prompts for each agent), `PydanticOutputParser` instances (to parse LLM output into typed models), and `ConversationBufferMemory` (Redis-backed chat history).
→ [LangChain Documentation](https://python.langchain.com/)

### LangGraph
LangGraph is a library for building stateful, multi-step agent workflows as directed graphs. The travel planner uses a `StateGraph` with typed state (`PlannerState`), conditional edges (budget feasibility check, rebalance loop), and parallel fan-out (flight/hotel/transport/activities nodes run concurrently). The compiled graph is the core orchestration engine.
→ [LangGraph Documentation](https://langchain-ai.github.io/langgraph/)

### CrewAI
CrewAI is a framework for orchestrating role-playing AI agents in a hierarchical crew. The project defines a `Crew` with 7 agents (each with a role, goal, backstory, and tools) and 6 tasks with context dependencies. The crew uses a hierarchical process where the Planner agent acts as manager, delegating to specialist agents.
→ [CrewAI Documentation](https://docs.crewai.com/)

### ChromaDB
ChromaDB is an open-source vector database for storing and querying embeddings. The RAG (Retrieval-Augmented Generation) service uses ChromaDB to store travel knowledge documents (cost-of-living data, transport costs, food costs, visa rules, travel tips) and retrieve relevant context for agent decisions using semantic similarity search.
→ [ChromaDB Documentation](https://docs.trychroma.com/)

### Redis
Redis is an in-memory data store used here for two purposes: (1) **caching** — API responses are cached with TTL-based expiry to avoid redundant external calls, and (2) **pub/sub** — after each plan generation, a `SessionRecord` is published to a Redis channel and consumed by a background task that persists it to PostgreSQL.
→ [Redis Documentation](https://redis.io/docs/)

### Ollama
Ollama is a tool for running large language models locally. The project uses Ollama to serve models like Llama 3 for generating budget rationales, ranking flight/hotel options, refining itineraries, and answering Q&A queries. All LLM calls are optional — the system works fully without an LLM using deterministic algorithms.
→ [Ollama Documentation](https://ollama.ai/)

### React
React is a JavaScript library for building user interfaces. The frontend is a single-page application with two pages (HomePage for the travel form, PlanResultsPage for viewing results), reusable UI components, and custom hooks for API communication.
→ [React Documentation](https://react.dev/)

### Tailwind CSS
Tailwind CSS is a utility-first CSS framework. Instead of writing custom CSS classes, you compose styles directly in JSX using utility classes like `bg-white`, `text-sm`, `rounded-md`. The project uses Tailwind for all styling, with the `@tailwindcss/forms` plugin for form element styling.
→ [Tailwind CSS Documentation](https://tailwindcss.com/docs)

### Recharts
Recharts is a React charting library built on D3. The project uses it in the `CostVisualization` component to render cost breakdown charts (bar charts, pie charts) comparing the two travel plans.
→ [Recharts Documentation](https://recharts.org/)

### Docker Compose
Docker Compose is a tool for defining and running multi-container applications. The project's `docker-compose.yml` orchestrates 6 services (frontend, API, PostgreSQL, ChromaDB, Redis, Ollama) with health checks, volume mounts, and a shared network.
→ [Docker Compose Documentation](https://docs.docker.com/compose/)

### Hypothesis
Hypothesis is a property-based testing library for Python. Instead of writing individual test cases, you define properties that should hold for all valid inputs, and Hypothesis generates random test data to find counterexamples. The project uses it alongside standard pytest unit tests.
→ [Hypothesis Documentation](https://hypothesis.readthedocs.io/)

---

## 3. Project Structure

```
ai-travel-planner/
│
├── travel_planner/                    # Main backend Python package
│   ├── __init__.py
│   ├── main.py                        # FastAPI app factory, lifespan handler (startup/shutdown)
│   ├── dependencies.py                # FastAPI dependency injection (get_planner_agent, etc.)
│   │
│   ├── models/                        # Pydantic data models (shared across all layers)
│   │   ├── travel_models.py           # TravelRequest, QueryRequest/Response, ScraperRequest
│   │   ├── budget_models.py           # BudgetAllocation, BudgetInfeasibilityReport
│   │   ├── agent_models.py            # FlightResults, HotelResults, TransportResults, ActivityResults
│   │   ├── plan_models.py             # TravelPlan, DualPlanResponse, CostBreakdown, ComposerInput
│   │   └── session_models.py          # SessionRecord, FeedbackRequest, APIInteraction
│   │
│   ├── routes/                        # FastAPI route handlers
│   │   ├── plan.py                    # POST /api/plan → DualPlanResponse
│   │   ├── query.py                   # POST /api/query → QueryResponse (RAG-powered Q&A)
│   │   ├── feedback.py                # POST /api/feedback → updates session_records in PostgreSQL
│   │   └── health.py                  # GET /api/health → checks Redis, ChromaDB, Ollama, PostgreSQL
│   │
│   ├── services/                      # Core infrastructure services
│   │   ├── cache_service.py           # Redis async cache (get/set/delete/ping) with graceful failure
│   │   ├── rag_service.py             # ChromaDB vector store (retrieve_context, ingest, update_document)
│   │   ├── observability.py           # JSON structured logging, agent tracing, cost deviation tracking
│   │   ├── retry.py                   # Exponential backoff for HTTP calls (retryable status codes)
│   │   ├── session_publisher.py       # Publishes SessionRecord JSON to Redis pub/sub channel
│   │   └── session_consumer.py        # Background task: subscribes to Redis, writes to PostgreSQL
│   │
│   ├── integrations/                  # External API clients
│   │   ├── base_provider.py           # Abstract base classes (BaseFlightProvider, BaseHotelProvider, etc.)
│   │   ├── mock_provider.py           # Mock implementations loading from data/fallback/ JSON files
│   │   ├── amadeus_client.py          # Amadeus flight search (OAuth2, caching, rate limiting)
│   │   ├── hotels_client.py           # RapidAPI Hotels search
│   │   ├── google_places_client.py    # Google Places activity search
│   │   └── openweathermap_client.py   # OpenWeatherMap forecast
│   │
│   └── travel_agents/                 # Agent implementations
│       ├── planner_agent.py           # PlannerAgent: top-level orchestrator
│       ├── budget_agent.py            # BudgetAgent: allocation, feasibility check, rebalancing
│       ├── flight_agent.py            # FlightAgent: route building, provider calls, ranking
│       ├── hotel_agent.py             # HotelAgent: destination stays, provider calls, ranking
│       ├── transport_agent.py         # TransportAgent: RAG-based cost evaluation, mode selection
│       ├── activities_agent.py        # ActivitiesAgent: itinerary builder with weather awareness
│       ├── composer_agent.py          # ComposerAgent: merges all results, validates budget adherence
│       ├── graph.py                   # LangGraph StateGraph definition (PlannerState, nodes, edges)
│       ├── crew.py                    # CrewAI crew factory (7 agents, 6 tasks, hierarchical process)
│       ├── tools.py                   # LangChain Tool wrappers for providers and services
│       ├── prompts.py                 # ChatPromptTemplate definitions for each agent
│       ├── parsers.py                 # PydanticOutputParser instances for structured LLM output
│       └── memory.py                  # Redis-backed ConversationBufferMemory, RetrievalQA chain
│
├── frontend/                          # React + TypeScript + Tailwind frontend
│   ├── src/
│   │   ├── main.tsx                   # React entry point
│   │   ├── App.tsx                    # Router setup (HomePage, PlanResultsPage)
│   │   ├── index.css                  # Tailwind base imports
│   │   ├── types/
│   │   │   └── travel.ts             # TypeScript interfaces mirroring backend Pydantic models
│   │   ├── api/
│   │   │   └── apiClient.ts          # Typed fetch wrappers (generatePlan, queryChat, etc.)
│   │   ├── hooks/
│   │   │   ├── usePlanGeneration.ts   # Hook for plan generation state management
│   │   │   └── useQueryChat.ts        # Hook for Q&A chat state management
│   │   ├── pages/
│   │   │   ├── HomePage.tsx           # Travel request form page
│   │   │   └── PlanResultsPage.tsx    # Plan comparison, chat, and export page
│   │   └── components/
│   │       ├── TravelRequestForm.tsx  # Multi-field form with validation
│   │       ├── PlanComparisonView.tsx # Side-by-side plan display
│   │       ├── CostVisualization.tsx  # Recharts cost breakdown charts
│   │       ├── ItineraryTimeline.tsx  # Day-by-day itinerary display
│   │       ├── ChatInterface.tsx      # Q&A chat panel
│   │       ├── ExportPanel.tsx        # PDF/JSON export buttons
│   │       ├── LoadingOverlay.tsx     # Loading spinner overlay
│   │       └── ui/                    # Reusable UI primitives
│   │           ├── Badge.tsx, Button.tsx, Card.tsx
│   │           ├── DatePicker.tsx, FormInput.tsx, FormSelect.tsx
│   │           └── Tabs.tsx
│   ├── Dockerfile                     # Nginx-based production build
│   ├── nginx.conf                     # Nginx config with API proxy
│   ├── vite.config.ts                 # Vite build config with path aliases
│   ├── tailwind.config.js             # Tailwind configuration
│   └── package.json                   # Dependencies and scripts
│
├── tools/                             # CLI utilities
│   ├── scraper.py                     # RAG data loader: seed data → ChromaDB + CSV export
│   ├── fallback_scraper.py            # Fallback JSON generator for mock providers
│   └── seed_data/                     # Per-city seed data generators
│       ├── __init__.py                # City registry and get_city_data()
│       ├── common.py                  # Shared make_doc() helper and CATEGORIES list
│       ├── toronto.py                 # Toronto seed data
│       ├── dubai.py                   # Dubai seed data
│       ├── kuala_lumpur.py            # Kuala Lumpur seed data
│       └── dhaka.py                   # Dhaka seed data
│
├── data/fallback/                     # Pre-generated fallback JSON files
│   ├── toronto/                       # flights.json, hotels.json, activities.json, etc.
│   ├── dubai/
│   ├── kuala-lumpur/
│   └── dhaka/
│
├── migrations/                        # PostgreSQL schema migrations
│   ├── 001_init.sql                   # Memory entries, model registry, training jobs
│   └── 002_session_records.sql        # Session records table for ML training data
│
├── tests/                             # Test suite
│   ├── unit/                          # Unit tests for all modules (~35 test files)
│   └── property/                      # Property-based tests (Hypothesis)
│
├── platform/                          # Platform-level modules (orchestrator, model registry, etc.)
├── docker-compose.yml                 # 6-service orchestration
├── Dockerfile                         # Backend container (Python 3.11-slim)
├── config.yaml                        # Platform configuration (Ollama, memory, RAG, agents)
├── requirements.txt                   # Python dependencies
├── pyproject.toml                     # Project metadata
└── .env.example                       # Environment variable template
```

---

## 4. Data Flow

This section traces the complete journey of a travel plan request from user input to rendered result.

### Step-by-Step Walkthrough

#### Step 1: User Submits the Form (Frontend)

The user fills out `TravelRequestForm.tsx` with budget, destinations, dates, travelers, and preferences. On submit, the form builds a `TravelRequest` object and calls the `usePlanGeneration` hook's `generate()` function.

```
User fills form → TravelRequestForm validates → usePlanGeneration.generate(request)
```

#### Step 2: API Call (Frontend → Backend)

`apiClient.ts` sends a `POST /api/plan` request with the `TravelRequest` JSON body. The `generatePlan()` function uses the native `fetch` API with `Content-Type: application/json`.

```
apiClient.generatePlan(request) → POST /api/plan → FastAPI route handler
```

#### Step 3: Route Handler (Backend)

`routes/plan.py` receives the request, validates it via Pydantic, and calls `PlannerAgent.generate_plan(request)` using FastAPI dependency injection.

```
plan.py → get_planner_agent(request) → planner.generate_plan(travel_request)
```

#### Step 4: Planner Agent Orchestration

`PlannerAgent.generate_plan()` is the top-level orchestrator:

1. **Validate** — re-validates the `TravelRequest` via Pydantic.
2. **Budget Agent** — calls `BudgetAgent.allocate_budget(request)`.
3. **Feasibility Check** — if `allocation.feasible == False`, returns immediately with `status="budget_infeasible"` and an infeasibility report.
4. **Parallel Dispatch** — if feasible, dispatches 5 concurrent tasks via `asyncio.gather()`:
   - `FlightAgent.search(request, allocation)`
   - `HotelAgent.search(request, allocation)`
   - `TransportAgent.evaluate(request, allocation)`
   - `ActivitiesAgent.plan(request, allocation, "cost_optimized")`
   - `ActivitiesAgent.plan(request, allocation, "experience_optimized")`
5. **Composer Agent** — calls `ComposerAgent.compose(composer_input)` with all results.
6. **Return** — returns the `DualPlanResponse`.

```
PlannerAgent
  → BudgetAgent.allocate_budget()
  → [infeasible?] → return infeasibility report
  → [feasible?] → asyncio.gather(Flight, Hotel, Transport, Activities×2)
  → ComposerAgent.compose()
  → DualPlanResponse
```

#### Step 5: Budget Agent

`BudgetAgent.allocate_budget()`:
1. Retrieves cost-of-living data from ChromaDB RAG for each destination.
2. Computes `minimum_viable_cost` = cheapest flights + cheapest hotels + minimal transport + minimal food.
3. If `budget < minimum_viable_cost`: returns infeasible allocation with report and suggestions.
4. If feasible: allocates budget across 6 categories (flights, accommodation, transport, activities, food, miscellaneous) using cost-of-living-weighted proportions, adjusted by user preferences.
5. Ensures miscellaneous buffer ≥ 5% of total budget.
6. Optionally generates a human-readable rationale via LLM.

#### Step 6: Parallel Agents

Each agent runs concurrently:

- **FlightAgent** — builds route segments (single destination round-trip or multi-city), calls the flight provider for each segment, parses results into `FlightOption` objects, sorts by price (cheapest) and quality (fewest stops + shortest duration), returns ≥3 options per category.
- **HotelAgent** — splits trip days across destinations, calls the hotel provider for each stay, parses into `HotelOption` objects, sorts by price (cost) and star rating + amenities (experience), returns ≥2 options per category.
- **TransportAgent** — retrieves city transport cost data from RAG, computes costs for taxi/rental_car/public_transport modes (factoring in travelers and airport transfers), selects recommended mode based on user preference.
- **ActivitiesAgent** — splits days across destinations, fetches activities from provider, retrieves food costs from RAG, optionally fetches weather data, builds `DaySchedule` objects with morning/afternoon/evening slots. For cost-optimized: selects cheapest activities. For experience-optimized: selects premium activities. Avoids repeating activities within a day.

#### Step 7: Composer Agent

`ComposerAgent.compose()`:
1. Selects cheapest flight + cheapest hotel + cheapest transport for the cost plan.
2. Selects best-rated flight + best-rated hotel + most convenient transport for the experience plan.
3. Builds `CostBreakdown` for each plan (flights + accommodation + transport + activities + food + miscellaneous).
4. Validates that `cost_breakdown.total == total_cost` (Pydantic model validator).
5. Computes confidence scores (starts at 1.0, reduced by 0.1 per mock data source, reduced by deviation from budget).
6. Checks budget adherence (±10% tolerance).
7. If either plan exceeds budget by >10%, triggers up to 3 rebalancing iterations via `BudgetAgent.rebalance()`.
8. Returns `DualPlanResponse` with `status="success"` or `status="partial"` (with warnings).

#### Step 8: Response to Frontend

The `DualPlanResponse` JSON is returned to the frontend. `usePlanGeneration` stores the result in state, the `HomePage` saves it to `sessionStorage`, and navigates to `/results`.

#### Step 9: Frontend Rendering

`PlanResultsPage` reads the response from `sessionStorage` and renders:
- `PlanComparisonView` — side-by-side display of both plans with tabs.
- `CostVisualization` — Recharts bar/pie charts of cost breakdowns.
- `ItineraryTimeline` — day-by-day schedule with morning/afternoon/evening slots.
- `ChatInterface` — Q&A panel for follow-up questions (calls `POST /api/query`).
- `ExportPanel` — PDF and JSON export buttons.

---

## 5. Backend Deep Dive

### 5.1 Data Models

All data models live in `travel_planner/models/` and use Pydantic v2 `BaseModel` with strict validation.

#### travel_models.py
- `TravelRequest` — the primary user input. Fields: `budget`, `currency`, `travelers` (adults + children), `destinations` (list), `start_date`, `end_date`, `hotel_class`, `food_preference`, `activity_interests`, `transport_preference`. Has validators ensuring `start_date < end_date` and computing total budget from per-person budget.
- `TravelersInfo` — nested model with `adults` (≥1) and `children` (≥0), plus a `total` property.
- `QueryRequest` / `QueryResponse` — for the Q&A endpoint.
- `ScraperRequest` / `ScraperReport` — for the CLI scraper tool.
- Enums: `FoodPreference` (budget/moderate/premium), `TransportPreference` (optimize_cost/optimize_comfort/balanced).

#### budget_models.py
- `BudgetAllocation` — the output of the Budget Agent. Contains per-category amounts (flights, accommodation, transport, activities, food, miscellaneous), a `feasible` flag, and an optional `infeasibility_report`. Validators ensure: category sum == total_budget, miscellaneous ≥ 5%, and infeasibility_report is present when feasible=False.
- `BudgetInfeasibilityReport` — contains `minimum_viable_cost`, `minimum_breakdown` (per-category minimums), `suggestions` (list of actionable strings), and an optional `alternative_plan`.
- `BudgetRequest` — input schema for the Budget Agent.

#### agent_models.py
- **Flight models**: `RouteSegment` (origin/destination/dates), `FlightOption` (airline, times, price, stops, duration, data_source), `FlightResults` (routes + ≥3 cheapest + ≥3 best-rated options).
- **Hotel models**: `DestinationStay` (city/dates/nights), `HotelOption` (name, star_rating, price, amenities, data_source), `HotelResults` (destinations + ≥2 cost + ≥2 experience options).
- **Transport models**: `TransportOption` (city, mode, daily_cost, total_cost, convenience_rating, airport_transfer), `TransportResults` (destinations, options, recommended_mode, total_cost).
- **Activity models**: `ActivityEntry` (name, cost, duration, travel_time, category), `DaySchedule` (day number, city, date, morning/afternoon/evening activities, food_cost), `ActivityResults` (itinerary list, total_activity_cost, total_food_cost).

#### plan_models.py
- `CostBreakdown` — 6-category cost breakdown with a `total` property.
- `TravelPlan` — a single complete plan. Contains plan_type, total_cost, cost_breakdown, flight_details, hotel_details, transport info, itinerary, confidence_score, data_sources. Validator ensures `cost_breakdown.total == total_cost`.
- `DualPlanResponse` — the top-level response. Contains status ("success"/"budget_infeasible"/"partial"), optional cost_optimized and experience_optimized plans, optional infeasibility_report, warnings, request_id, generated_at. Validators enforce field presence based on status.
- `AgentTraceEntry` — records agent name, input/output summaries, elapsed time, timestamp.
- `ComposerInput` — aggregated inputs from all agents for the Composer.

#### session_models.py
- `SessionRecord` — complete record of a planning session: session_id, request_json, api_interactions, agent_outputs, response_json, feedback_rating, feedback_comment, created_at, elapsed_seconds.
- `FeedbackRequest` — user feedback: session_id, rating (1-5), optional comment.
- `APIInteraction` — records each external API call (provider, endpoint, params, status, response, elapsed_ms).

### 5.2 Core Services

#### CacheService (`services/cache_service.py`)
An async Redis wrapper with graceful failure handling. All operations (`get`, `set`, `delete`, `ping`) catch `RedisError` and return `None`/`False` instead of crashing. This means the system continues to work without caching when Redis is unavailable. Uses `redis.asyncio` for non-blocking I/O. Default TTL is 3600 seconds (1 hour).

#### RAGService (`services/rag_service.py`)
A ChromaDB-backed vector retrieval service. Key methods:
- `retrieve_context(query, collection_name, city_filter, k)` — encodes the query using SentenceTransformer (`all-MiniLM-L6-v2`), queries ChromaDB with optional city metadata filter, returns top-k results as `[{id, content, metadata, distance}]`.
- `ingest(documents, collection_name)` — chunks text (500 chars, 50 overlap), encodes chunks, stores in ChromaDB with metadata.
- `update_document(doc_id_prefix, content, metadata, collection_name)` — deletes existing chunks matching the prefix, then re-ingests.

All operations handle ChromaDB errors gracefully and return empty results on failure.

#### Observability (`services/observability.py`)
Structured JSON logging for agent tracing, API call logging, and cost deviation tracking:
- `log_agent_step()` — logs and returns an `AgentTraceEntry` for each agent execution step.
- `log_api_call()` — logs external API calls with provider, endpoint, params, status, and timing.
- `log_cost_deviation()` — logs the difference between estimated and actual costs, with WARNING level when deviation exceeds 10%.
- `TraceLogger` — collects trace entries for a single request_id, enabling full reconstruction of agent decisions.

#### Retry (`services/retry.py`)
`retry_with_backoff()` — an async retry utility for external HTTP calls. Retries on status codes 429, 500, 502, 503, 504, plus `TimeoutException`, `ConnectError`, and `RetryableError`. Uses exponential backoff (default: 500ms base, 2x multiplier, 5000ms cap, 3 max retries).

#### Session Publisher (`services/session_publisher.py`)
Publishes `SessionRecord` JSON to the Redis pub/sub channel `travel_planner:sessions`. Fires after the API response is returned so it never blocks the user. Publish failures are logged and swallowed.

#### Session Consumer (`services/session_consumer.py`)
A background `asyncio.Task` that subscribes to the Redis pub/sub channel and writes each `SessionRecord` to the PostgreSQL `session_records` table. Retries up to 3 times with exponential backoff on write failures. Uses `ON CONFLICT (session_id) DO NOTHING` for idempotency.
tes each `SessionRecord` to the PostgreSQL `session_records` table. Retries up to 3 times with exponential backoff on write failures. Uses `ON CONFLICT (session_id) DO NOTHING` for idempotency.

### 5.3 API Integrations

The integration layer follows the **Provider Pattern** — an abstract base class defines the interface, and multiple implementations (real API clients + mock providers) implement it.

#### Base Providers (`integrations/base_provider.py`)
Four ABCs define the contract:
- `BaseFlightProvider.search_flights(origin, destination, dates, passengers) → dict`
- `BaseHotelProvider.search_hotels(city, dates, max_price, star_rating) → dict`
- `BaseActivityProvider.search_activities(city, interests, max_results) → dict`
- `BaseWeatherProvider.get_forecast(city, start_date, end_date) → dict`

#### Real Providers
Each real provider implements the corresponding ABC:
- **AmadeusClient** — OAuth2 token management, flight search via `/v2/shopping/flight-offers`, rate limiting via `asyncio.Semaphore(5)`, Redis caching, retry with backoff.
- **HotelsClient** — RapidAPI Hotels with location resolution + property listing, same caching/retry pattern.
- **GooglePlacesClient** — Text Search API with per-interest queries (`"{interest} in {city}"`), interest-hash-based cache keys.
- **OpenWeatherMapClient** — 5-day forecast API with date range filtering. Returns empty dict on failure (graceful degradation per Requirement 19.8).

All real providers detect API availability by checking environment variables (`AMADEUS_API_KEY`, `HOTELS_API_KEY`, etc.) via a `is_available()` class method.

#### Mock Providers (`integrations/mock_provider.py`)
When API keys are missing or APIs fail, mock providers serve as fallbacks:
1. Normalize city name to lowercase-hyphenated form (e.g., "Kuala Lumpur" → "kuala-lumpur").
2. Try to load `data/fallback/{city_normalized}/{category}.json`.
3. If the file exists, return its contents (stamped with `data_source="mock"`).
4. If the file is missing, return hardcoded minimal sample data.

This two-tier fallback (JSON files → hardcoded) ensures the system always produces a plan.

### 5.4 Agents

#### BudgetAgent (`travel_agents/budget_agent.py`)
**Purpose**: Allocate the total budget across 6 spending categories.

**Key Algorithm**:
1. Retrieve cost-of-living data from RAG for each destination.
2. Compute `minimum_viable_cost` (cheapest flights + cheapest hotels + minimal transport + minimal food).
3. If budget < minimum: return `feasible=False` with infeasibility report.
4. Reserve 5% miscellaneous buffer.
5. Compute proportions based on cost-of-living index (expensive >1.3, moderate 0.8-1.3, budget <0.8).
6. Apply preference adjustments (optimize_cost shifts transport down, premium food shifts food up).
7. Normalize so all categories sum exactly to total_budget.

**Rebalancing**: When the Composer detects budget overrun >10%, it calls `BudgetAgent.rebalance()` which reduces flexible categories (activities, food, transport) first, then fixed categories (flights, accommodation) by up to 15%.

#### FlightAgent (`travel_agents/flight_agent.py`)
**Purpose**: Search and rank flight options for all route segments.

Builds route segments from the TravelRequest (single destination → round-trip; multi-city → chain). Calls the flight provider for each segment, parses results into `FlightOption` objects, sorts by price (cheapest) and quality heuristic (fewest stops, shortest duration). Returns ≥3 options per category.

#### HotelAgent (`travel_agents/hotel_agent.py`)
**Purpose**: Search and rank accommodation options at each destination.

Splits trip days across destinations (last gets remainder). Calls the hotel provider for each stay, filters by star rating preference, sorts by price (cost options) and star_rating + amenities count (experience options). Returns ≥2 options per category.

#### TransportAgent (`travel_agents/transport_agent.py`)
**Purpose**: Evaluate intra-city transport options and airport transfers.

Retrieves city transport cost data from RAG. Computes costs for 3 modes: taxi (per-trip, shared), rental_car (per-vehicle), public_transport (per-person). Factors in number of travelers. Assigns convenience ratings (taxi=4, rental_car=3, public_transport=2). Selects recommended mode based on user preference.

#### ActivitiesAgent (`travel_agents/activities_agent.py`)
**Purpose**: Build day-by-day itineraries with curated activities.

Splits days across destinations. Fetches activities from provider. Retrieves food costs from RAG. Optionally fetches weather data to deprioritize outdoor activities in bad weather. Builds `DaySchedule` objects with morning/afternoon/evening slots, avoiding repeats within a day. For cost_optimized: selects cheapest activities ($15/person/day food). For experience_optimized: selects premium activities ($30/person/day food).

#### ComposerAgent (`travel_agents/composer_agent.py`)
**Purpose**: Merge all agent outputs into two complete travel plans.

Selects cheapest components for cost plan, best-rated for experience plan. Builds `CostBreakdown` for each. Computes confidence scores (1.0 base, -0.1 per mock source, -deviation×0.5 if >5%). Validates budget adherence (±10%). Triggers rebalancing loop (max 3 iterations) if exceeded. Returns `status="partial"` with warnings if still over budget.

#### PlannerAgent (`travel_agents/planner_agent.py`)
**Purpose**: Top-level orchestrator coordinating all other agents.

Validates input → calls BudgetAgent → checks feasibility (short-circuits if infeasible) → dispatches 5 concurrent tasks via `asyncio.gather` → calls ComposerAgent → returns `DualPlanResponse`. Handles agent failures gracefully with fallback data factories. Tracks elapsed time and trace entries.

### 5.5 LangChain / LangGraph / CrewAI Integration

The three frameworks serve complementary roles:

**LangChain Tools** (`travel_agents/tools.py`): Factory functions wrap each provider/service as a LangChain `Tool` with JSON string I/O. This allows CrewAI agents to invoke them declaratively. Six tools: `flight_search`, `hotel_search`, `activities_search`, `weather_forecast`, `rag_retrieve`, `cache_lookup`.

**LangChain Prompts** (`travel_agents/prompts.py`): `ChatPromptTemplate` for each agent with system prompt + human message containing context placeholders (`{travel_request}`, `{rag_context}`, `{format_instructions}`).

**LangChain Parsers** (`travel_agents/parsers.py`): `PydanticOutputParser` instances that enforce structured JSON output matching the Pydantic models.

**LangGraph** (`travel_agents/graph.py`): A `StateGraph` with `PlannerState` TypedDict defining the orchestration flow. Nodes: validate → budget → (infeasible → END | parallel agents → compose → rebalance loop → END). Conditional edges check validation errors, budget feasibility, and rebalance needs.

**CrewAI** (`travel_agents/crew.py`): A `create_travel_crew()` factory that builds 7 agents with roles/goals/backstories and 6 tasks with context dependencies. Uses `Process.hierarchical` with the Planner as manager.

### 5.6 FastAPI Endpoints

- **POST /api/plan** — accepts `TravelRequest`, calls `PlannerAgent.generate_plan()`, returns `DualPlanResponse`. HTTP 422 for validation errors, 500 for internal errors.
- **POST /api/query** — accepts `QueryRequest`, retrieves context from RAG, returns `QueryResponse`. Returns "Insufficient data available" when no context found.
- **POST /api/feedback** — accepts `FeedbackRequest` (session_id, rating 1-5, comment), updates `session_records` in PostgreSQL. HTTP 404 if session not found, 422 if rating invalid.
- **GET /api/health** — checks Redis, ChromaDB, Ollama, PostgreSQL connectivity. Returns `{"status": "ok"|"degraded", "services": {...}}`.

### 5.7 Session Data Pipeline

After each plan generation:
1. The API endpoint builds a `SessionRecord` containing the request, all API interactions, agent outputs, and the response.
2. `SessionPublisher` publishes the record as JSON to Redis pub/sub channel `travel_planner:sessions` (non-blocking, fire-and-forget).
3. `session_consumer` (background asyncio task started during FastAPI lifespan) subscribes to the channel and writes each record to the PostgreSQL `session_records` table with retry logic.
4. Users can submit feedback via `POST /api/feedback`, which updates the `feedback_rating` and `feedback_comment` columns.
5. The `session_records` table is designed for future ML pipeline consumption.

---

## 6. Frontend Deep Dive

### 6.1 TypeScript Types (`types/travel.ts`)
All TypeScript interfaces mirror the backend Pydantic models exactly. This ensures type safety across the API boundary. Key types: `TravelRequest`, `DualPlanResponse`, `TravelPlan`, `CostBreakdown`, `DaySchedule`, `ActivityEntry`, `QueryRequest`, `QueryResponse`, `FeedbackRequest`.

### 6.2 API Client (`api/apiClient.ts`)
A typed fetch wrapper with four functions: `generatePlan()`, `queryChat()`, `submitFeedback()`, `checkHealth()`. Uses `VITE_API_BASE` env var for the API URL (empty string for same-origin in production, proxied via Vite in development).

### 6.3 Custom Hooks
- **usePlanGeneration** — manages `{data, loading, error, responseStatus}` state. Calls `generatePlan()` and exposes `generate(request)` and `reset()` functions.
- **useQueryChat** — manages `{messages, loading, error}` state for the chat interface. Calls `queryChat()` and maintains message history.

### 6.4 Key Components
- **TravelRequestForm** — multi-field form with client-side validation (budget > 0, ≥1 adult, ≥1 destination, start < end date). Uses FormInput, FormSelect, DatePicker primitives.
- **PlanComparisonView** — handles all three response statuses. For `success`: side-by-side plan cards with tabs (Cost Breakdown, Itinerary). For `budget_infeasible`: infeasibility panel with suggestions + alternative plan. For `partial`: warning banner + available plans.
- **CostVisualization** — Recharts pie chart + bar chart showing cost breakdown by category.
- **ItineraryTimeline** — day-by-day display with morning/afternoon/evening activity slots, costs, durations, and daily food cost.
- **ChatInterface** — scrollable message list with user/assistant bubbles, text input, loading indicator.
- **ExportPanel** — JSON and CSV download buttons using Blob URLs.

### 6.5 Routing
Two routes via React Router:
- `/` → `HomePage` (contains `TravelRequestForm` + `LoadingOverlay`)
- `/results` → `PlanResultsPage` (contains `PlanComparisonView` + `ChatInterface` + `ExportPanel`)

Plan results are passed between pages via `sessionStorage`.

---

## 7. CLI Tools

### 7.1 RAG Scraper (`tools/scraper.py`)

Loads city travel data into ChromaDB for RAG retrieval.

```bash
python tools/scraper.py --cities "Toronto,Dubai,Kuala Lumpur,Dhaka" --mode initial --output-dir data/exports/
```

**How it works**:
1. For each city, loads seed data from `tools/seed_data/{city}.py` (each module has a `generate()` function returning 8 categories of documents).
2. Ingests documents into ChromaDB via `RAGService.ingest()` (initial mode) or `RAGService.update_document()` (refresh mode).
3. Exports a per-city CSV file to the output directory.
4. Prints a summary to stdout.

### 7.2 Fallback Scraper (`tools/fallback_scraper.py`)

Generates fallback JSON files for mock providers.

```bash
python tools/fallback_scraper.py --cities "Toronto,Dubai,Kuala Lumpur,Dhaka" --output-dir data/fallback/
```

**How it works**:
1. For each city and category (flights, hotels, activities, transport, food_costs), checks if the corresponding API key is available.
2. If available: would scrape live data (not implemented in CLI — generates sample data instead).
3. Writes JSON files to `data/fallback/{city_normalized}/{category}.json`.
4. Exports a `scrape_summary.csv` and prints a summary.

Mock providers load these JSON files at runtime via `_load_fallback_json()`.

---

## 8. Docker Compose Deployment

### Services

| Service | Image | Port | Purpose |
|---|---|---|---|
| `frontend` | nginx:alpine (custom build) | 3000:80 | Serves React SPA, proxies `/api/` to backend |
| `api` | python:3.11-slim (custom build) | 8000:8000 | FastAPI backend with all agents |
| `postgres` | postgres:16-alpine | 5432:5432 | Session records, memory entries |
| `chromadb` | chromadb/chroma:latest | 8001:8000 | Vector database for RAG |
| `redis` | redis:7-alpine | 6379:6379 | Caching + pub/sub |
| `ollama` | ollama/ollama:latest | 11434:11434 | Local LLM inference |

### Health Checks
Every service has a health check. The API service waits for postgres (healthy), chromadb (healthy), redis (healthy), and ollama (healthy) before starting. The frontend waits for the API to be healthy.

### Volumes
Named volumes persist data across container restarts: `pgdata`, `chromadata`, `redisdata`, `ollama-models`, `model-cache`.

### Startup Order
1. PostgreSQL starts and passes `pg_isready` health check.
2. ChromaDB, Redis, and Ollama start and pass their health checks.
3. API service starts, initializes all agents and services.
4. Frontend starts and begins serving the React app.

---

## 9. Testing

### Test Structure
```
tests/
├── unit/                    # ~35 test files, 625+ tests
│   ├── test_travel_models.py
│   ├── test_budget_models.py
│   ├── test_agent_models.py
│   ├── test_plan_models.py
│   ├── test_session_models.py
│   ├── test_cache_service.py
│   ├── test_rag_service.py
│   ├── test_observability.py
│   ├── test_retry.py
│   ├── test_amadeus_client.py
│   ├── test_hotels_client.py
│   ├── test_google_places_client.py
│   ├── test_openweathermap_client.py
│   ├── test_mock_provider.py
│   ├── test_tools.py
│   ├── test_graph.py
│   ├── test_budget_agent.py
│   ├── test_flight_agent.py
│   ├── test_hotel_agent.py
│   ├── test_transport_agent.py
│   ├── test_activities_agent.py
│   ├── test_composer_agent.py
│   ├── test_planner_agent.py
│   ├── test_endpoints.py
│   ├── test_session_publisher.py
│   ├── test_session_consumer.py
│   ├── test_feedback.py
│   └── ... (platform tests)
└── property/                # Property-based tests (optional)
```

### Running Tests
```bash
# All tests
pytest tests/ -v

# Just travel planner tests
pytest tests/unit/test_travel_models.py tests/unit/test_budget_agent.py -v

# With coverage
pytest tests/ --cov=travel_planner --cov-report=html
```

### Testing Approach
- **Unit tests** use mocked dependencies (no real Redis, ChromaDB, or APIs needed).
- **HTTP mocking** uses `respx` for httpx-based API clients.
- **Async tests** use `pytest-asyncio` with `asyncio_mode = "auto"`.
- **Deprecation warnings** from third-party libraries (chromadb, langchain_core) are filtered in `pyproject.toml`.

---

## 10. Configuration

### Environment Variables (`.env`)

| Variable | Default | Description |
|---|---|---|
| `FRONTEND_PORT` | 3000 | Frontend container port |
| `API_PORT` | 8000 | Backend API port |
| `POSTGRES_PORT` | 5432 | PostgreSQL port |
| `CHROMA_PORT` | 8001 | ChromaDB port |
| `REDIS_PORT` | 6379 | Redis port |
| `OLLAMA_PORT` | 11434 | Ollama port |
| `POSTGRES_DB` | platform | Database name |
| `POSTGRES_USER` | platform | Database user |
| `POSTGRES_PASSWORD` | platform | Database password |
| `AMADEUS_API_KEY` | (empty) | Amadeus flight API key |
| `AMADEUS_API_SECRET` | (empty) | Amadeus API secret |
| `HOTELS_API_KEY` | (empty) | RapidAPI Hotels key |
| `GOOGLE_PLACES_API_KEY` | (empty) | Google Places API key |
| `OWM_API_KEY` | (empty) | OpenWeatherMap API key |
| `LOG_LEVEL` | INFO | Python logging level |
| `OLLAMA_MODEL` | llama3 | Ollama model name |

### Adding API Keys
To use real travel data instead of mock providers:
1. Sign up for the respective API services.
2. Add your keys to the `.env` file.
3. Restart the API service (`docker-compose restart api`).

The system automatically detects API key presence and switches from mock to real providers. If a real API call fails, it falls back to mock data transparently.
