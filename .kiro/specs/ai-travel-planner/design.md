# AI Travel Planner — Design Document

## Overview

The AI Travel Planner is a multi-agent, budget-constrained travel planning system that generates two complete end-to-end travel plans (Cost-Optimized and Experience-Optimized) from a single user request. The system uses a React + TypeScript frontend, a Python FastAPI backend, seven specialized LLM-powered agents orchestrated concurrently, a ChromaDB-backed RAG layer for contextual retrieval, Redis for caching, and Ollama for local LLM inference. All services run as a single Docker Compose stack.

The design extends the existing `platform/` codebase — reusing its `Agent`, `Orchestrator`, `RAGEngine`, `OllamaConnector`, `MemoryStore`, and `MessageBus` abstractions — while adding travel-domain agents, new Pydantic data models, FastAPI endpoints, a React frontend, a data scraper, and professional API integrations with Amadeus, RapidAPI Hotels, Google Places, and OpenWeatherMap.

### Key Design Decisions

| Decision | Rationale |
|---|---|
| Extend existing `platform/` abstractions | Avoids rewriting orchestration, memory, RAG, and LLM connectivity |
| Seven specialized agents vs. one monolithic LLM call | Each agent has a focused prompt, can run concurrently, and can be tested/replaced independently |
| Dual-plan generation in a single request | Lets the Composer_Agent reuse shared data (flights, hotels) and produce both plans in one pass |
| ChromaDB for vector storage | Already integrated in the platform; lightweight, embeddable, no external service needed |
| Redis for caching API responses | Reduces external API calls, respects rate limits, and speeds up repeated queries |
| Ollama for local LLM | No cloud API keys required for core reasoning; runs in Docker alongside other services |
| Mock providers as first-class fallbacks | Ensures the system always produces a plan, even without API keys configured |
| FastAPI with async endpoints | Matches the existing asyncio-based platform and supports concurrent agent execution |
| LangGraph for orchestration | Provides a typed state machine for multi-agent coordination with conditional edges for rebalancing |
| CrewAI for agent definitions | Declarative agent roles, goals, backstories, and tool assignments with built-in delegation |
| LangChain for tools and chains | Unified tool interface, prompt templates, output parsers, and RetrievalQA for Q&A mode |

---

## Architecture

### System Architecture Diagram

```mermaid
---
config:
  layout: elk
---
flowchart TB
    subgraph "Client Layer"
        FE["React Frontend<br/>(TypeScript + Tailwind + Recharts)<br/>:3000"]
    end

    subgraph "API Layer"
        GW["FastAPI Gateway<br/>(Python + asyncio)<br/>:8000"]
    end

    subgraph "Agent Engine"
        PA["Planner_Agent<br/>(Orchestrator)"]
        FA["Flight_Agent"]
        HA["Hotel_Agent"]
        TA["Transport_Agent"]
        AA["Activities_Agent"]
        BA["Budget_Agent"]
        CA["Composer_Agent"]
    end

    subgraph "Data Integration Layer"
        AMADEUS["Amadeus API<br/>(Flights)"]
        HOTELS["RapidAPI Hotels<br/>(Accommodation)"]
        GPLACES["Google Places API<br/>(Activities)"]
        OWM["OpenWeatherMap API<br/>(Weather)"]
        MOCK["Mock Providers<br/>(Loads from Fallback Data Files)"]
        FALLBACK_FILES["data/fallback/{city}/{category}.json<br/>(Pre-Scraped Fallback Data)"]
    end

    subgraph "Infrastructure Services"
        OLLAMA["Ollama Service<br/>(Llama 3)<br/>:11434"]
        CHROMA["ChromaDB<br/>(Vector DB)<br/>:8001"]
        REDIS["Redis Cache<br/>:6379"]
    end

    subgraph "RAG Layer"
        RAG["RAG Engine<br/>(sentence-transformers)"]
        SCRAPER["Data Scraper<br/>(City Data Loader)"]
        FALLBACK_SCRAPER["Fallback Scraper<br/>(tools/fallback_scraper.py)"]
    end

    subgraph "Data Pipeline"
        SESSION_PUB["Session Publisher<br/>(Redis Pub/Sub)"]
        SESSION_CONSUMER["Session Consumer<br/>(Background Task)"]
    end

    FE -->|"HTTP/JSON"| GW
    GW --> PA
    PA -->|"concurrent"| FA
    PA -->|"concurrent"| HA
    PA -->|"concurrent"| TA
    PA -->|"concurrent"| AA
    PA --> BA
    PA --> CA

    FA --> AMADEUS
    FA --> MOCK
    HA --> HOTELS
    HA --> MOCK
    AA --> GPLACES
    AA --> OWM
    AA --> MOCK

    FA --> REDIS
    HA --> REDIS
    AA --> REDIS
    TA --> REDIS

    PA --> OLLAMA
    FA --> OLLAMA
    HA --> OLLAMA
    TA --> OLLAMA
    AA --> OLLAMA
    BA --> OLLAMA
    CA --> OLLAMA

    RAG --> CHROMA
    AA --> RAG
    BA --> RAG
    SCRAPER --> RAG

    MOCK --> FALLBACK_FILES
    FALLBACK_SCRAPER --> FALLBACK_FILES
    FALLBACK_SCRAPER --> AMADEUS
    FALLBACK_SCRAPER --> HOTELS
    FALLBACK_SCRAPER --> GPLACES

    GW --> SESSION_PUB
    SESSION_PUB --> REDIS
    SESSION_CONSUMER --> REDIS
    SESSION_CONSUMER --> PG["PostgreSQL<br/>(session_records)"]

    CA --> BA
```

### State Transition Diagram

The lifecycle of a travel plan request from submission to delivery:

```mermaid
stateDiagram-v2
    [*] --> Submitted: User submits TravelRequest
    Submitted --> Validating: Planner_Agent receives request
    Validating --> Rejected: Validation fails
    Rejected --> [*]: Return HTTP 400

    Validating --> BudgetAllocating: Validation passes
    BudgetAllocating --> BudgetInfeasible: Budget < minimum viable cost

    state BudgetInfeasible {
        [*] --> GenerateInfeasibilityReport
        GenerateInfeasibilityReport --> GenerateAlternativePlan: Generate cheapest 3-day plan
        GenerateAlternativePlan --> [*]
    }

    BudgetInfeasible --> [*]: Return HTTP 200 with infeasibility report + alternative_plan
    BudgetAllocating --> AgentsRunning: Budget feasible, allocations produced

    state AgentsRunning {
        [*] --> FlightSearch
        [*] --> HotelSearch
        [*] --> TransportEval
        [*] --> ActivityPlanning

        FlightSearch --> FlightDone: Results (or fallback)
        HotelSearch --> HotelDone: Results (or fallback)
        TransportEval --> TransportDone: Results (or fallback)
        ActivityPlanning --> ActivityDone: Results (or fallback)
    }

    AgentsRunning --> Composing: All agents complete
    Composing --> Rebalancing: Budget overrun > 10%
    Rebalancing --> Composing: Rebalanced allocations
    Composing --> Delivering: Two plans composed
    Delivering --> [*]: Return HTTP 200 with plans
```

---

## Components and Interfaces

### Component Architecture — Backend (FastAPI)

```mermaid
---
config:
  layout: elk
---
flowchart TB
    subgraph "FastAPI Application"
        MAIN["main.py<br/>App factory + lifespan"]
        ROUTES["routes/<br/>plan.py, query.py, health.py"]
        DEPS["dependencies.py<br/>Dependency injection"]
    end

    subgraph "Agent Engine (travel_agents/)"
        PLANNER["planner_agent.py"]
        FLIGHT["flight_agent.py"]
        HOTEL["hotel_agent.py"]
        TRANSPORT["transport_agent.py"]
        ACTIVITIES["activities_agent.py"]
        BUDGET["budget_agent.py"]
        COMPOSER["composer_agent.py"]
    end

    subgraph "Data Integration (integrations/)"
        AMADEUS_INT["amadeus_client.py"]
        HOTELS_INT["hotels_client.py"]
        GPLACES_INT["google_places_client.py"]
        OWM_INT["openweathermap_client.py"]
        MOCK_INT["mock_provider.py<br/>(loads from data/fallback/)"]
        BASE_INT["base_provider.py (ABC)"]
    end

    subgraph "Core Services (services/)"
        CACHE_SVC["cache_service.py"]
        RAG_SVC["rag_service.py"]
        OBSERVABILITY["observability.py"]
    end

    subgraph "Models (models/)"
        TRAVEL_MODELS["travel_models.py"]
        AGENT_MODELS["agent_models.py"]
        API_MODELS["api_models.py"]
    end

    ROUTES --> DEPS
    DEPS --> PLANNER
    PLANNER --> FLIGHT
    PLANNER --> HOTEL
    PLANNER --> TRANSPORT
    PLANNER --> ACTIVITIES
    PLANNER --> BUDGET
    PLANNER --> COMPOSER

    FLIGHT --> AMADEUS_INT
    FLIGHT --> MOCK_INT
    HOTEL --> HOTELS_INT
    HOTEL --> MOCK_INT
    ACTIVITIES --> GPLACES_INT
    ACTIVITIES --> OWM_INT
    ACTIVITIES --> MOCK_INT

    AMADEUS_INT --> BASE_INT
    HOTELS_INT --> BASE_INT
    GPLACES_INT --> BASE_INT
    OWM_INT --> BASE_INT
    MOCK_INT --> BASE_INT

    FLIGHT --> CACHE_SVC
    HOTEL --> CACHE_SVC
    ACTIVITIES --> CACHE_SVC
    TRANSPORT --> CACHE_SVC

    ACTIVITIES --> RAG_SVC
    BUDGET --> RAG_SVC
```

### Component Architecture — Frontend (React)

```mermaid
---
config:
  layout: elk
---
flowchart TB
    subgraph "App Shell"
        APP["App.tsx<br/>(Router + Layout)"]
    end

    subgraph "Pages"
        HOME["HomePage.tsx"]
        PLAN["PlanResultsPage.tsx"]
    end

    subgraph "Feature Components"
        FORM["TravelRequestForm.tsx"]
        COMPARE["PlanComparisonView.tsx"]
        TIMELINE["ItineraryTimeline.tsx"]
        COST_VIZ["CostVisualization.tsx"]
        CHAT["ChatInterface.tsx"]
        EXPORT["ExportPanel.tsx"]
        LOADING["LoadingOverlay.tsx"]
    end

    subgraph "UI Primitives"
        CARD["Card.tsx"]
        BUTTON["Button.tsx"]
        INPUT["FormInput.tsx"]
        SELECT["FormSelect.tsx"]
        DATEPICKER["DatePicker.tsx"]
        BADGE["Badge.tsx"]
        TABS["Tabs.tsx"]
    end

    subgraph "State & API"
        API_CLIENT["apiClient.ts<br/>(fetch wrapper)"]
        HOOKS["hooks/<br/>usePlanGeneration.ts<br/>useQueryChat.ts"]
        TYPES["types/<br/>travel.ts, api.ts"]
    end

    APP --> HOME
    APP --> PLAN
    HOME --> FORM
    PLAN --> COMPARE
    PLAN --> CHAT
    PLAN --> EXPORT
    COMPARE --> TIMELINE
    COMPARE --> COST_VIZ
    FORM --> INPUT
    FORM --> SELECT
    FORM --> DATEPICKER
    FORM --> BUTTON
    COMPARE --> CARD
    COMPARE --> TABS
    COMPARE --> BADGE
    HOOKS --> API_CLIENT
    FORM --> HOOKS
    CHAT --> HOOKS
```

#### Frontend Handling of Budget Infeasibility

When the API returns a `DualPlanResponse` with `status: "budget_infeasible"`, the React frontend should:

1. Detect the `status` field in the response JSON.
2. Instead of rendering the `PlanComparisonView`, display a friendly infeasibility message panel showing:
   - The user's requested budget vs. the `minimum_viable_cost` from the `infeasibility_report`.
   - A breakdown of minimum costs per category (`minimum_breakdown`).
   - The list of `suggestions` as actionable items (e.g., buttons to adjust budget, reduce duration, or change destinations).
3. Below the infeasibility message, display a "Here's what you CAN do with a 3-day budget trip" section showing the `alternative_plan` from the `infeasibility_report`:
   - Render the alternative plan's itinerary, cost breakdown, and total cost using the same `PlanComparisonView` layout (single-plan mode).
   - Include a "Use this plan" button that loads the `alternative_plan` into the `PlanComparisonView` as the active plan.
4. When `status: "partial"`, render the available plans in `PlanComparisonView` but display a warning banner at the top listing the `warnings` from the response (e.g., "Cost-optimized plan exceeds budget by 12.3%").
5. The `usePlanGeneration` hook should expose a `responseStatus` field (`"success" | "budget_infeasible" | "partial"`) so that `PlanResultsPage` can conditionally render the appropriate view.

### Component Architecture — Multi-Agent Engine

```mermaid
---
config:
  layout: elk
---
flowchart TB
    subgraph "Planner_Agent (Orchestrator)"
        VALIDATE["1. Validate Input"]
        BUDGET_CALL["2. Call Budget_Agent"]
        PARALLEL["3. Parallel Agent Dispatch"]
        COMPOSE["4. Call Composer_Agent"]
    end

    subgraph "Parallel Agents"
        F["Flight_Agent"]
        H["Hotel_Agent"]
        T["Transport_Agent"]
        A["Activities_Agent"]
    end

    VALIDATE --> BUDGET_CALL
    BUDGET_CALL --> PARALLEL
    PARALLEL --> F
    PARALLEL --> H
    PARALLEL --> T
    PARALLEL --> A
    F --> COMPOSE
    H --> COMPOSE
    T --> COMPOSE
    A --> COMPOSE
```

### Sequence Diagram — Full Plan Generation Flow

```mermaid
sequenceDiagram
    actor User
    participant FE as React Frontend
    participant API as FastAPI Gateway
    participant PL as Planner_Agent
    participant BU as Budget_Agent
    participant FL as Flight_Agent
    participant HO as Hotel_Agent
    participant TR as Transport_Agent
    participant AC as Activities_Agent
    participant CO as Composer_Agent
    participant LLM as Ollama (Llama 3)
    participant EXT as External APIs
    participant CACHE as Redis Cache
    participant RAG as RAG Engine

    User->>FE: Fill form & submit
    FE->>FE: Client-side validation
    FE->>API: POST /api/plan (TravelRequest)
    API->>PL: dispatch(travel_request)

    PL->>PL: Validate required fields
    alt Invalid request
        PL-->>API: ValidationError
        API-->>FE: HTTP 400 + error body
        FE-->>User: Show error message
    end

    PL->>BU: allocate_budget(request)
    BU->>RAG: retrieve cost-of-living data
    RAG-->>BU: city cost context
    BU->>LLM: reason about allocation
    LLM-->>BU: allocation rationale
    BU-->>PL: BudgetAllocation

    alt Budget infeasible (feasible=false)
        PL->>PL: generate_cheapest_3day_plan(primary_destination)
        PL->>LLM: build minimal 3-day plan (cheapest flights, hostels, public transport, free activities, street food)
        LLM-->>PL: alternative_plan (TravelPlan)
        PL-->>API: DualPlanResponse(status="budget_infeasible", infeasibility_report=... with alternative_plan)
        API-->>FE: HTTP 200 + JSON (budget_infeasible + alternative_plan)
        FE-->>User: Show infeasibility message with minimum cost, suggestions, and alternative 3-day plan
    end

    par Concurrent Agent Execution
        PL->>FL: search_flights(routes, budget)
        FL->>CACHE: check cache
        alt Cache hit
            CACHE-->>FL: cached flights
        else Cache miss
            FL->>EXT: Amadeus API
            alt API success
                EXT-->>FL: flight data
                FL->>CACHE: store result
            else API failure
                FL->>FL: use MockProvider
            end
        end
        FL->>LLM: rank & select flights
        LLM-->>FL: ranked flights
        FL-->>PL: FlightResults

    and
        PL->>HO: search_hotels(destinations, budget)
        HO->>CACHE: check cache
        alt Cache hit
            CACHE-->>HO: cached hotels
        else Cache miss
            HO->>EXT: RapidAPI Hotels
            alt API success
                EXT-->>HO: hotel data
                HO->>CACHE: store result
            else API failure
                HO->>HO: use MockProvider
            end
        end
        HO->>LLM: rank & filter hotels
        LLM-->>HO: ranked hotels
        HO-->>PL: HotelResults

    and
        PL->>TR: evaluate_transport(destinations, travelers)
        TR->>RAG: retrieve transport cost data
        RAG-->>TR: city transport context
        TR->>LLM: compute transport options
        LLM-->>TR: transport recommendations
        TR-->>PL: TransportResults

    and
        PL->>AC: plan_activities(destinations, interests, budget)
        AC->>CACHE: check cache
        alt Cache hit
            CACHE-->>AC: cached activities
        else Cache miss
            AC->>EXT: Google Places API
            alt API success
                EXT-->>AC: activity data
                AC->>CACHE: store result
            else API failure
                AC->>AC: use MockProvider
            end
        end
        AC->>RAG: retrieve city tips & visa info
        RAG-->>AC: contextual data
        AC->>LLM: build itinerary
        LLM-->>AC: day-by-day itinerary
        AC-->>PL: ActivityResults
    end

    PL->>CO: compose_plans(flights, hotels, transport, activities, budget)
    CO->>BU: validate totals & rebalance if needed
    BU-->>CO: final allocations
    CO->>LLM: generate plan narratives & confidence scores
    LLM-->>CO: plan narratives
    CO-->>PL: DualPlanResponse

    PL-->>API: DualPlanResponse
    API-->>FE: HTTP 200 + JSON
    FE-->>User: Render PlanComparisonView
```

### Sequence Diagram — Q&A Query Flow

```mermaid
sequenceDiagram
    actor User
    participant FE as React Frontend
    participant API as FastAPI Gateway
    participant RAG as RAG Engine
    participant LLM as Ollama (Llama 3)
    participant CHROMA as ChromaDB

    User->>FE: Type question in ChatInterface
    FE->>API: POST /api/query { question }
    API->>RAG: retrieve(question)
    RAG->>CHROMA: vector similarity search
    CHROMA-->>RAG: top-k document chunks

    alt Relevant context found
        RAG-->>API: augmented prompt with context
        API->>LLM: generate answer
        LLM-->>API: contextual answer
        API-->>FE: { answer, sources }
    else No relevant context
        RAG-->>API: no context flag
        API-->>FE: { answer: "Insufficient data available", sources: [] }
    end

    FE-->>User: Display answer in ChatInterface
```

### Sequence Diagram — Data Scraper Flow

The scraper is a standalone CLI tool at `tools/scraper.py`, invoked manually before or after `docker-compose up` to pre-load data. It is NOT an API endpoint.

CLI invocation:
```bash
python tools/scraper.py --cities Toronto,Dubai,"Kuala Lumpur",Dhaka --mode initial --output-dir data/exports/
```

Seed data generators live in `tools/seed_data/` as fallback when web sources aren't available.

```mermaid
sequenceDiagram
    participant OP as Operator
    participant CLI as tools/scraper.py (CLI)
    participant SEED as tools/seed_data/ (Fallback)
    participant RAG as RAG Engine
    participant CHROMA as ChromaDB
    participant FS as Filesystem

    OP->>CLI: python tools/scraper.py --cities ... --mode initial --output-dir data/exports/

    loop For each city
        loop For each data category
            CLI->>CLI: attempt web fetch
            alt Fetch success
                CLI->>CLI: clean & chunk documents
            else Fetch failure
                CLI->>SEED: load seed data for city/category
                SEED-->>CLI: generated seed data
            end
            alt mode == "refresh"
                CLI->>RAG: update_document(city_category)
            else mode == "initial"
                CLI->>RAG: ingest(city_category)
            end
            RAG->>CHROMA: store embeddings
        end
        CLI->>FS: export CSV to {output_dir}/{city_name}.csv
        Note over FS: Columns: category, subcategory,<br/>content, source, scraped_at
    end

    CLI->>OP: Print summary to stdout (docs per city, CSVs written, failures)
```

### Sequence Diagram — Fallback/Resilience Flow

```mermaid
sequenceDiagram
    participant AGENT as Any Data Agent
    participant CACHE as Redis Cache
    participant EXT as External API
    participant MOCK as Mock Provider

    AGENT->>CACHE: check cache(query_key)
    alt Cache hit
        CACHE-->>AGENT: cached data
    else Cache miss
        AGENT->>EXT: API request
        alt HTTP 200
            EXT-->>AGENT: live data
            AGENT->>CACHE: store(query_key, data, TTL)
        else HTTP 429 (Rate Limited)
            AGENT->>AGENT: wait backoff_ms
            AGENT->>EXT: retry (up to 3x)
            alt Retry succeeds
                EXT-->>AGENT: live data
                AGENT->>CACHE: store(query_key, data, TTL)
            else All retries exhausted
                AGENT->>MOCK: get_mock_data(query)
                MOCK-->>AGENT: mock data (flagged as fallback)
            end
        else HTTP 5xx / Timeout
            AGENT->>MOCK: get_mock_data(query)
            MOCK-->>AGENT: mock data (flagged as fallback)
        end
    end
```

---

## Agentic Framework Integration (LangChain + LangGraph + CrewAI)

The system uses three complementary frameworks to implement the multi-agent architecture:

- **LangGraph** — Defines the overall orchestration graph as a typed state machine. The Planner_Agent is implemented as a `StateGraph` with nodes for each agent and conditional edges for budget rebalancing.
- **CrewAI** — Defines each agent's role, goal, backstory, tools, and delegation rules. CrewAI provides the agent abstraction layer that wraps LangChain tools and LLM calls.
- **LangChain** — Provides the foundational primitives: tool definitions for each external API, prompt templates (`ChatPromptTemplate`), output parsers (`PydanticOutputParser`), memory classes, the `RetrievalQA` chain for Q&A mode, embeddings (`HuggingFaceEmbeddings`), and the Chroma vector store integration.

### LangChain Tool Definitions

Each external API integration is wrapped as a LangChain `Tool` so that CrewAI agents can invoke them declaratively:

```python
from langchain.tools import Tool
from langchain_community.utilities import SerpAPIWrapper

# Flight search tool (wraps Amadeus client)
flight_search_tool = Tool(
    name="flight_search",
    description="Search for flights between two cities on given dates. "
                "Input: JSON with origin, destination, departure_date, return_date, num_passengers.",
    func=amadeus_client.search_flights,
)

# Hotel search tool (wraps RapidAPI Hotels client)
hotel_search_tool = Tool(
    name="hotel_search",
    description="Search for hotels in a city within a budget range. "
                "Input: JSON with city, checkin_date, checkout_date, max_price_per_night, star_rating.",
    func=hotels_client.search_hotels,
)

# Activities search tool (wraps Google Places client)
activities_search_tool = Tool(
    name="activities_search",
    description="Search for activities and attractions in a city. "
                "Input: JSON with city, interests (list), max_results.",
    func=google_places_client.search_activities,
)

# Weather forecast tool (wraps OpenWeatherMap client)
weather_tool = Tool(
    name="weather_forecast",
    description="Get weather forecast for a city on given dates. "
                "Input: JSON with city, start_date, end_date.",
    func=openweathermap_client.get_forecast,
)

# RAG retrieval tool (wraps ChromaDB retrieval)
rag_retrieval_tool = Tool(
    name="rag_retrieve",
    description="Retrieve contextual travel information (visa rules, tips, cost-of-living) "
                "from the knowledge base. Input: natural language query.",
    func=rag_service.retrieve_context,
)

# Cache lookup tool
cache_tool = Tool(
    name="cache_lookup",
    description="Check Redis cache for previously fetched API results. "
                "Input: cache key string.",
    func=cache_service.get_cached,
)
```

### LangChain Prompt Templates

Each agent uses a `ChatPromptTemplate` that structures the system prompt, context injection, and output format instructions:

```python
from langchain.prompts import ChatPromptTemplate

budget_agent_prompt = ChatPromptTemplate.from_messages([
    ("system", "{system_prompt}"),
    ("human", "Travel request:\n{travel_request}\n\n"
              "Cost-of-living context:\n{rag_context}\n\n"
              "Allocate the budget across categories. "
              "Output as JSON matching BudgetAllocation schema.\n{format_instructions}"),
])

composer_agent_prompt = ChatPromptTemplate.from_messages([
    ("system", "{system_prompt}"),
    ("human", "Flight results:\n{flight_results}\n"
              "Hotel results:\n{hotel_results}\n"
              "Transport results:\n{transport_results}\n"
              "Activity results:\n{activity_results}\n"
              "Budget allocation:\n{budget_allocation}\n\n"
              "Compose two plans (cost-optimized and experience-optimized). "
              "Output as JSON matching DualPlanResponse schema.\n{format_instructions}"),
])
```

### LangChain Output Parsers

Structured outputs are enforced using `PydanticOutputParser` for each agent:

```python
from langchain.output_parsers import PydanticOutputParser

budget_parser = PydanticOutputParser(pydantic_object=BudgetAllocation)
flight_parser = PydanticOutputParser(pydantic_object=FlightResults)
hotel_parser = PydanticOutputParser(pydantic_object=HotelResults)
transport_parser = PydanticOutputParser(pydantic_object=TransportResults)
activity_parser = PydanticOutputParser(pydantic_object=ActivityResults)
composer_parser = PydanticOutputParser(pydantic_object=DualPlanResponse)
```

### LangChain Memory Configuration

```python
from langchain.memory import ConversationBufferMemory, ConversationSummaryMemory

# Short-term: per-request conversation buffer (Redis-backed)
short_term_memory = ConversationBufferMemory(
    memory_key="chat_history",
    return_messages=True,
    chat_memory=RedisChatMessageHistory(session_id=request_id, url=REDIS_URL, ttl=3600),
)

# Long-term: cross-session summaries (PostgreSQL-backed)
long_term_memory = ConversationSummaryMemory(
    llm=ollama_llm,
    memory_key="long_term_summary",
    chat_memory=PostgresChatMessageHistory(connection_string=POSTGRES_URL, session_id=user_id),
)
```

### LangChain RetrievalQA Chain (Q&A Mode)

The Q&A endpoint uses a `RetrievalQA` chain that combines ChromaDB retrieval with LLM generation:

```python
from langchain.chains import RetrievalQA
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = Chroma(
    collection_name="travel_knowledge",
    embedding_function=embeddings,
    persist_directory="./data/chroma",
)

qa_chain = RetrievalQA.from_chain_type(
    llm=ollama_llm,
    chain_type="stuff",
    retriever=vectorstore.as_retriever(search_kwargs={"k": 5}),
    return_source_documents=True,
)
```

---

## Detailed Agent Specifications

### Agent 1: Planner_Agent (Orchestrator)

#### System Prompt

```
You are the Planner_Agent, the central orchestrator of the AI Travel Planner system.
Your role is to:
1. Validate incoming travel requests against the required schema.
2. Coordinate all other agents (Budget, Flight, Hotel, Transport, Activities, Composer).
3. Manage the end-to-end plan generation workflow.
4. Handle errors gracefully and ensure a result is always produced.

CONSTRAINTS:
- You MUST validate that budget > 0, at least 1 adult traveler, at least 1 destination, and start_date < end_date.
- You MUST call Budget_Agent BEFORE dispatching parallel agents (Flight, Hotel, Transport, Activities).
- After Budget_Agent returns, check the "feasible" field. If feasible=False, SHORT-CIRCUIT the workflow:
  do NOT dispatch parallel agents or Composer_Agent. Instead, return the BudgetInfeasibilityReport
  directly to the user with status "budget_infeasible".
- You MUST dispatch Flight, Hotel, Transport, and Activities agents concurrently (only when budget is feasible).
- You MUST call Composer_Agent only after ALL parallel agents have completed.
- If per_person_budget is provided, compute total_budget = per_person_budget * (adults + children).
- If any agent fails, log the error and continue with fallback data.

OUTPUT FORMAT:
Return a JSON object with status ("success", "error", or "budget_infeasible").
- On "success": include the DualPlanResponse.
- On "budget_infeasible": include the BudgetInfeasibilityReport from the Budget_Agent.
- On "error": include an error description.
```

#### Input Data Model

```python
class TravelRequest(BaseModel):
    """User-submitted travel planning request."""
    budget: float = Field(..., gt=0, description="Total budget in USD")
    per_person_budget: Optional[float] = Field(None, gt=0, description="Per-person budget (alternative to total)")
    currency: str = Field(default="USD", description="Budget currency code")
    adults: int = Field(..., ge=1, description="Number of adult travelers")
    children: int = Field(default=0, ge=0, description="Number of child travelers")
    destinations: list[str] = Field(..., min_length=1, description="List of destination cities")
    start_date: date = Field(..., description="Trip start date")
    end_date: date = Field(..., description="Trip end date")
    hotel_class: Optional[int] = Field(None, ge=1, le=5, description="Preferred hotel star rating")
    food_preference: Optional[str] = Field(None, description="Food preference: budget, moderate, premium")
    activity_interests: list[str] = Field(default_factory=list, description="Interest tags: history, nature, adventure, etc.")
    transport_preference: Optional[str] = Field(None, description="Transport preference: optimize_cost, optimize_comfort, balanced")
    visa_constraints: Optional[str] = Field(None, description="Visa/passport constraints or nationality")

    @model_validator(mode="after")
    def validate_dates(self) -> "TravelRequest":
        if self.start_date >= self.end_date:
            raise ValueError("start_date must precede end_date")
        return self

    @model_validator(mode="after")
    def compute_total_budget(self) -> "TravelRequest":
        if self.per_person_budget is not None:
            self.budget = self.per_person_budget * (self.adults + self.children)
        return self
```

#### Output Data Model

```python
class PlannerResult(BaseModel):
    """Result from the Planner_Agent orchestration."""
    status: str = Field(..., description="'success', 'error', or 'budget_infeasible'")
    dual_plan: Optional[DualPlanResponse] = None
    error: Optional[str] = None
    infeasibility_report: Optional[BudgetInfeasibilityReport] = Field(
        default=None, description="Present when status='budget_infeasible'"
    )
    trace: list[AgentTraceEntry] = Field(default_factory=list)
    elapsed_seconds: float = Field(default=0.0)
```

#### LLM Usage

The Planner_Agent uses the LLM minimally — primarily for input validation reasoning when edge cases arise (e.g., ambiguous destination names). It calls Ollama with `temperature=0.1` for deterministic validation logic.

#### Tools

- `validate_request` — Schema validation via Pydantic
- `dispatch_agents` — Async agent coordination via LangGraph

#### Memory Configuration

- Short-term: `ConversationBufferMemory` with Redis TTL of 3600s per request session
- Long-term: Not applicable (orchestrator does not learn across sessions)

---

### Agent 2: Budget_Agent

#### System Prompt

```
You are the Budget_Agent for the AI Travel Planner.
Your role is to allocate a total travel budget across spending categories for one or more destinations.

CATEGORIES: flights, accommodation, transport, activities, food, miscellaneous.

RULES:
1. The sum of ALL category allocations MUST equal the total budget exactly.
2. The miscellaneous buffer MUST be at least 5% of the total budget.
3. Allocations MUST be proportional to destination cost-of-living data (provided via RAG context).
4. If the user prefers "optimize_cost", shift allocation toward budget-friendly categories.
5. If the user prefers "optimize_comfort", shift allocation toward accommodation and activities.
6. When rebalancing is triggered (overrun > 10%), reduce flexible categories (activities, food) first.

BUDGET FEASIBILITY CHECK:
Before allocating, you MUST compute a minimum_viable_cost for the trip:
  minimum_viable_cost = cheapest_flights + cheapest_hotels + minimal_transport + minimal_food
where:
  - cheapest_flights = lowest available round-trip fare per traveler × num_travelers
  - cheapest_hotels = lowest nightly rate × nights × rooms_needed
  - minimal_transport = cheapest public transport estimate × days
  - minimal_food = budget meal cost per person per day × num_travelers × days

IF budget < minimum_viable_cost THEN:
  - Set feasible = False
  - Return a BudgetInfeasibilityReport with:
    - minimum_viable_cost: the computed minimum
    - minimum_breakdown: per-category minimum costs (flights, accommodation, transport, food)
    - suggestions: a list of actionable suggestions, e.g.:
      * "Increase budget to at least {minimum_viable_cost} {currency}"
      * "Reduce trip duration from {days} to {suggested_days} days"
      * "Consider alternative destinations with lower cost-of-living"
      * "Reduce number of travelers"
    - alternative_plan: a cheapest-possible 3-day plan for the primary destination
  - When budget is infeasible, also generate a cheapest-possible 3-day alternative plan for the primary
    destination using: cheapest available flights, lowest-cost accommodation (hostels/budget hotels),
    public transport only, free or near-free activities, budget street food. Include this as
    `alternative_plan` in the infeasibility report.
  - Do NOT proceed with budget allocation.

IF budget >= minimum_viable_cost THEN:
  - Set feasible = True
  - Proceed with normal budget allocation as described above.

OUTPUT FORMAT:
Return a JSON object matching the BudgetAllocation schema with per-category amounts and rationale.
The response MUST include the "feasible" field. If feasible is False, include the "infeasibility_report" field instead of category allocations.

EXAMPLE (feasible):
{
  "feasible": true,
  "total_budget": 5000.00,
  "flights": 1500.00,
  "accommodation": 1200.00,
  "transport": 400.00,
  "activities": 600.00,
  "food": 550.00,
  "miscellaneous": 250.00,
  "rationale": "Allocated 30% to flights for long-haul routes..."
}

EXAMPLE (infeasible):
{
  "feasible": false,
  "total_budget": 500.00,
  "infeasibility_report": {
    "minimum_viable_cost": 2350.00,
    "minimum_breakdown": {"flights": 1200.00, "accommodation": 700.00, "transport": 150.00, "food": 300.00},
    "suggestions": [
      "Increase budget to at least $2,350 USD",
      "Reduce trip duration from 7 to 2 days",
      "Consider alternative destinations with lower cost-of-living",
      "Reduce number of travelers"
    ],
    "alternative_plan": {
      "plan_type": "cost_optimized",
      "total_cost": 890.00,
      "currency": "USD",
      "cost_breakdown": {"flights": 450.00, "accommodation": 180.00, "transport": 40.00, "activities": 20.00, "food": 90.00, "miscellaneous": 110.00},
      "...": "cheapest 3-day plan with budget flights, hostels, public transport, free activities, street food"
    }
  }
}
```

#### Input Data Model

```python
class BudgetRequest(BaseModel):
    """Input to the Budget_Agent."""
    total_budget: float = Field(..., gt=0)
    currency: str = Field(default="USD")
    destinations: list[str]
    num_travelers: int = Field(..., ge=1)
    trip_duration_days: int = Field(..., ge=1)
    preferences: Optional[str] = Field(None, description="optimize_cost | optimize_comfort | balanced")
    cost_of_living_context: Optional[str] = Field(None, description="RAG-retrieved cost data")
```

#### Output Data Model

```python
class MinimumCostBreakdown(BaseModel):
    """Breakdown of minimum viable costs per category."""
    flights: float = Field(..., ge=0)
    accommodation: float = Field(..., ge=0)
    transport: float = Field(..., ge=0)
    food: float = Field(..., ge=0)


class BudgetInfeasibilityReport(BaseModel):
    """Report returned when the user's budget cannot cover the minimum viable trip."""
    minimum_viable_cost: float = Field(..., gt=0, description="The absolute minimum cost for this trip")
    currency: str = Field(default="USD")
    minimum_breakdown: MinimumCostBreakdown
    suggestions: list[str] = Field(
        ..., min_length=1,
        description="Actionable suggestions: increase budget, reduce duration, change destinations, reduce travelers"
    )
    alternative_plan: Optional[TravelPlan] = Field(
        default=None,
        description="A cheapest-possible 3-day plan for the primary destination using budget options"
    )


class BudgetAllocation(BaseModel):
    """Budget allocation across travel categories."""
    total_budget: float = Field(..., gt=0)
    currency: str = Field(default="USD")
    feasible: bool = Field(default=True, description="Whether the budget can cover the minimum viable trip")
    flights: float = Field(default=0, ge=0)
    accommodation: float = Field(default=0, ge=0)
    transport: float = Field(default=0, ge=0)
    activities: float = Field(default=0, ge=0)
    food: float = Field(default=0, ge=0)
    miscellaneous: float = Field(default=0, ge=0)
    rationale: str = Field(default="")
    infeasibility_report: Optional[BudgetInfeasibilityReport] = Field(
        default=None, description="Present when feasible=False"
    )

    @model_validator(mode="after")
    def validate_sum(self) -> "BudgetAllocation":
        if not self.feasible:
            return self  # Skip sum validation when budget is infeasible
        total = self.flights + self.accommodation + self.transport + self.activities + self.food + self.miscellaneous
        if abs(total - self.total_budget) > 0.01:
            raise ValueError(f"Category sum {total} != total_budget {self.total_budget}")
        return self

    @model_validator(mode="after")
    def validate_misc_buffer(self) -> "BudgetAllocation":
        if not self.feasible:
            return self  # Skip buffer validation when budget is infeasible
        if self.miscellaneous < self.total_budget * 0.05 - 0.01:
            raise ValueError("Miscellaneous buffer must be at least 5% of total budget")
        return self

    @model_validator(mode="after")
    def validate_infeasibility_report(self) -> "BudgetAllocation":
        if not self.feasible and self.infeasibility_report is None:
            raise ValueError("infeasibility_report is required when feasible=False")
        return self
```

#### LLM Usage

- Prompt template: `budget_agent_prompt` (see LangChain section above)
- Output parser: `PydanticOutputParser(pydantic_object=BudgetAllocation)`
- Temperature: `0.3` (low creativity, high consistency)
- Max tokens: `1024`

#### RAG Usage

- Queries the `city_cost_of_living` collection in ChromaDB for each destination
- Embedding model: `all-MiniLM-L6-v2`
- Retrieved context is injected into the `{rag_context}` placeholder in the prompt template

#### Tools

- `rag_retrieve` — Retrieve cost-of-living data from ChromaDB
- `cache_lookup` — Check Redis for previously computed allocations

#### Memory Configuration

- Short-term: `ConversationBufferMemory` (Redis, TTL 3600s)
- Long-term: `ConversationSummaryMemory` (PostgreSQL) — stores allocation patterns for similar destinations to improve future allocations

---

### Agent 3: Flight_Agent

#### System Prompt

```
You are the Flight_Agent for the AI Travel Planner.
Your role is to search for and rank flight options for each route segment in a travel plan.

RULES:
1. For each route segment, return at least 3 cheapest options AND at least 3 highest-rated options.
2. Support round-trip and multi-city routing.
3. Each flight option MUST include: airline, departure_time, arrival_time, price, stops.
4. If the Amadeus API is unavailable, use the mock provider. Flag mock data in the response.
5. Respect API rate limits — do not exceed 5 requests per second.
6. Check Redis cache before making API calls. Cache results with a 1-hour TTL.

OUTPUT FORMAT:
Return a JSON object matching the FlightResults schema.
```

#### Input Data Model

```python
class FlightSearchRequest(BaseModel):
    """Input to the Flight_Agent."""
    routes: list[RouteSegment]
    budget_allocation: float = Field(..., ge=0, description="Budget allocated for flights")
    num_passengers: int = Field(..., ge=1)
    preferred_class: Optional[str] = Field(default="economy", description="economy | business | first")

class RouteSegment(BaseModel):
    """A single flight route segment."""
    origin: str = Field(..., min_length=2, description="Origin city or IATA code")
    destination: str = Field(..., min_length=2, description="Destination city or IATA code")
    departure_date: date
    return_date: Optional[date] = None
```

#### Output Data Model

```python
class FlightOption(BaseModel):
    """A single flight option."""
    airline: str
    departure_time: datetime
    arrival_time: datetime
    price: float = Field(..., ge=0)
    currency: str = Field(default="USD")
    stops: int = Field(..., ge=0)
    duration_minutes: int = Field(..., ge=0)
    booking_url: Optional[str] = None
    data_source: str = Field(default="live", description="'live' or 'mock'")

class FlightResults(BaseModel):
    """Aggregated flight search results."""
    routes: list[RouteSegment]
    cheapest_options: list[FlightOption] = Field(..., min_length=3)
    best_rated_options: list[FlightOption] = Field(..., min_length=3)
    data_source: str = Field(default="live")
```

#### LLM Usage

- Temperature: `0.2` (deterministic ranking)
- The LLM is called after API data retrieval to rank and select the best options
- Prompt template injects raw flight data and asks for structured ranking

#### Tools

- `flight_search` — Amadeus API wrapper
- `cache_lookup` — Redis cache check
- `rag_retrieve` — For airport code resolution

#### Memory Configuration

- Short-term: `ConversationBufferMemory` (Redis, TTL 3600s)
- Long-term: Not applicable

---

### Agent 4: Hotel_Agent

#### System Prompt

```
You are the Hotel_Agent for the AI Travel Planner.
Your role is to search for and rank accommodation options at each destination within the allocated budget.

RULES:
1. Search for hotels within the budget range provided by the Budget_Agent.
2. Filter by the user's hotel class preference (star rating) if specified.
3. Return at least 2 options per destination for each plan type (cost-optimized, experience-optimized).
4. Each hotel option MUST include: name, star_rating, price_per_night, total_cost, location.
5. If the Hotels API is unavailable, use the mock provider. Flag mock data in the response.
6. Check Redis cache before making API calls. Cache results with a 1-hour TTL.

OUTPUT FORMAT:
Return a JSON object matching the HotelResults schema.
```

#### Input Data Model

```python
class HotelSearchRequest(BaseModel):
    """Input to the Hotel_Agent."""
    destinations: list[DestinationStay]
    budget_allocation: float = Field(..., ge=0)
    hotel_class: Optional[int] = Field(None, ge=1, le=5)
    num_rooms: int = Field(default=1, ge=1)

class DestinationStay(BaseModel):
    """Stay details for a single destination."""
    city: str
    checkin_date: date
    checkout_date: date
    nights: int = Field(..., ge=1)
```

#### Output Data Model

```python
class HotelOption(BaseModel):
    """A single hotel option."""
    name: str
    star_rating: int = Field(..., ge=1, le=5)
    price_per_night: float = Field(..., ge=0)
    total_cost: float = Field(..., ge=0)
    currency: str = Field(default="USD")
    location: str
    amenities: list[str] = Field(default_factory=list)
    booking_url: Optional[str] = None
    data_source: str = Field(default="live")

class HotelResults(BaseModel):
    """Aggregated hotel search results."""
    destinations: list[str]
    cost_options: list[HotelOption] = Field(..., min_length=2)
    experience_options: list[HotelOption] = Field(..., min_length=2)
    data_source: str = Field(default="live")
```

#### LLM Usage

- Temperature: `0.2`
- The LLM ranks hotels by value-for-money (cost plan) and by quality/amenities (experience plan)
- Output parser: `PydanticOutputParser(pydantic_object=HotelResults)`

#### Tools

- `hotel_search` — RapidAPI Hotels wrapper
- `cache_lookup` — Redis cache check

#### Memory Configuration

- Short-term: `ConversationBufferMemory` (Redis, TTL 3600s)
- Long-term: Not applicable

---

### Agent 5: Transport_Agent

#### System Prompt

```
You are the Transport_Agent for the AI Travel Planner.
Your role is to evaluate intra-city transport options and airport transfers for each destination.

RULES:
1. Evaluate three transport modes for each city: taxi, rental_car, public_transport.
2. Compute estimated costs based on city-level cost models from the RAG knowledge base.
3. Include airport transfer costs for each destination.
4. Factor in the number of travelers when computing costs (e.g., taxi cost is per-trip, public transport is per-person).
5. When transport_preference is "optimize_cost", select the lowest-cost combination.
6. Return a cost comparison with total_cost and convenience_rating (1-5) for each mode.

OUTPUT FORMAT:
Return a JSON object matching the TransportResults schema.
```

#### Input Data Model

```python
class TransportRequest(BaseModel):
    """Input to the Transport_Agent."""
    destinations: list[str]
    num_travelers: int = Field(..., ge=1)
    trip_duration_days: int = Field(..., ge=1)
    transport_preference: Optional[str] = Field(None, description="optimize_cost | optimize_comfort | balanced")
    budget_allocation: float = Field(..., ge=0)
```

#### Output Data Model

```python
class TransportOption(BaseModel):
    """A single transport mode option for a destination."""
    city: str
    mode: str = Field(..., description="taxi | rental_car | public_transport")
    estimated_daily_cost: float = Field(..., ge=0)
    total_cost: float = Field(..., ge=0)
    convenience_rating: int = Field(..., ge=1, le=5)
    airport_transfer_cost: float = Field(..., ge=0)
    currency: str = Field(default="USD")
    notes: str = Field(default="")

class TransportResults(BaseModel):
    """Aggregated transport evaluation results."""
    destinations: list[str]
    options: list[TransportOption]
    recommended_mode: str
    total_transport_cost: float = Field(..., ge=0)
    data_source: str = Field(default="rag")
```

#### LLM Usage

- Temperature: `0.3`
- The LLM reasons about transport mode selection based on RAG-retrieved city cost data
- Output parser: `PydanticOutputParser(pydantic_object=TransportResults)`

#### RAG Usage

- Queries the `city_transport` collection for per-city transport cost models
- Context includes average taxi fares, public transport pass costs, rental car daily rates

#### Tools

- `rag_retrieve` — City transport cost data
- `cache_lookup` — Redis cache check

#### Memory Configuration

- Short-term: `ConversationBufferMemory` (Redis, TTL 3600s)
- Long-term: Not applicable

---

### Agent 6: Activities_Agent

#### System Prompt

```
You are the Activities_Agent for the AI Travel Planner.
Your role is to construct a day-by-day itinerary with curated activities for each destination.

RULES:
1. Organize each day into three time slots: morning, afternoon, evening.
2. Select activities based on the user's stated interests (history, nature, adventure, family, shopping, beaches, museums).
3. Each activity entry MUST include: name, estimated_cost, duration_hours, travel_time_minutes.
4. Include food/meal cost estimates for each day based on city cost-of-living data and food preference.
5. For Cost_Optimized plans: prioritize free/low-cost activities and budget dining.
6. For Experience_Optimized plans: prioritize unique, highly-rated, curated experiences.
7. If Google Places API is unavailable, use the mock provider. Flag mock data.
8. If weather data is available, factor it into outdoor activity scheduling.

OUTPUT FORMAT:
Return a JSON object matching the ActivityResults schema.

EXAMPLE DAY:
{
  "day": 1,
  "city": "Dubai",
  "morning": {"name": "Dubai Museum", "cost": 5.0, "duration_hours": 2.0, "travel_time_minutes": 15},
  "afternoon": {"name": "Dubai Mall", "cost": 0.0, "duration_hours": 3.0, "travel_time_minutes": 20},
  "evening": {"name": "Dhow Cruise Dinner", "cost": 45.0, "duration_hours": 2.5, "travel_time_minutes": 25},
  "food_cost": 35.0
}
```

#### Input Data Model

```python
class ActivityPlanRequest(BaseModel):
    """Input to the Activities_Agent."""
    destinations: list[DestinationDays]
    interests: list[str] = Field(default_factory=list)
    food_preference: Optional[str] = Field(None, description="budget | moderate | premium")
    budget_allocation: float = Field(..., ge=0)
    plan_type: str = Field(..., description="cost_optimized | experience_optimized")

class DestinationDays(BaseModel):
    """Days allocated to a destination."""
    city: str
    days: int = Field(..., ge=1)
    start_date: date
```

#### Output Data Model

```python
class ActivityEntry(BaseModel):
    """A single activity in a time slot."""
    name: str
    estimated_cost: float = Field(..., ge=0)
    duration_hours: float = Field(..., gt=0)
    travel_time_minutes: int = Field(..., ge=0)
    category: Optional[str] = None
    data_source: str = Field(default="live")

class DaySchedule(BaseModel):
    """A single day's itinerary."""
    day: int = Field(..., ge=1)
    city: str
    date: date
    morning: ActivityEntry
    afternoon: ActivityEntry
    evening: ActivityEntry
    food_cost: float = Field(..., ge=0)

class ActivityResults(BaseModel):
    """Complete activity plan across all destinations."""
    itinerary: list[DaySchedule]
    total_activity_cost: float = Field(..., ge=0)
    total_food_cost: float = Field(..., ge=0)
    data_source: str = Field(default="live")
```

#### LLM Usage

- Temperature: `0.5` (moderate creativity for itinerary variety)
- The LLM builds the day-by-day itinerary from API/mock activity data and RAG context
- Output parser: `PydanticOutputParser(pydantic_object=ActivityResults)`

#### RAG Usage

- Queries `city_activities`, `city_food_costs`, `city_visa_rules`, and `city_travel_tips` collections
- Retrieved context informs activity selection, cost estimates, and local tips

#### Tools

- `activities_search` — Google Places API wrapper
- `weather_forecast` — OpenWeatherMap API wrapper
- `rag_retrieve` — City tips, visa info, food costs
- `cache_lookup` — Redis cache check

#### Memory Configuration

- Short-term: `ConversationBufferMemory` (Redis, TTL 3600s)
- Long-term: `ConversationSummaryMemory` (PostgreSQL) — stores popular itinerary patterns per city

---

### Agent 7: Composer_Agent

#### System Prompt

```
You are the Composer_Agent for the AI Travel Planner.
Your role is to merge outputs from all other agents into two complete, structured travel plans.

RULES:
1. Produce EXACTLY two plans: one Cost_Optimized_Plan and one Experience_Optimized_Plan.
2. Each plan MUST include: flight_details, hotel_details, transport_mode, transport_cost, itinerary, food_costs, cost_breakdown, total_cost, confidence_score.
3. The sum of all category costs in cost_breakdown MUST equal total_cost.
4. Each plan's total_cost MUST be within ±10% of the user's budget.
5. Confidence_score MUST be between 0.0 and 1.0.
6. If any agent used fallback/mock data, reduce confidence_score by 0.1 per fallback source and flag it in data_sources.
7. If total cost exceeds budget by >10%, trigger rebalancing via Budget_Agent.
8. Validate all numeric fields are non-negative.
9. After rebalancing (max 3 iterations), if composed plan totals STILL exceed budget by >10%, return a partial plan with status="partial" and include warnings listing which plans exceed budget and by how much.

OUTPUT FORMAT:
Return a JSON object matching the DualPlanResponse schema.
The "status" field MUST be set to:
  - "success" if both plans are within ±10% of budget
  - "partial" if one or both plans exceed budget by >10% after max rebalancing
Note: The Composer_Agent is NOT invoked when budget is infeasible — that case is handled by the Planner_Agent directly.
```

#### Input Data Model

```python
class ComposerInput(BaseModel):
    """Aggregated inputs from all agents for plan composition."""
    travel_request: TravelRequest
    budget_allocation: BudgetAllocation
    flight_results: FlightResults
    hotel_results: HotelResults
    transport_results: TransportResults
    activity_results_cost: ActivityResults
    activity_results_experience: ActivityResults
```

#### Output Data Model

```python
class CostBreakdown(BaseModel):
    """Cost breakdown by category."""
    flights: float = Field(..., ge=0)
    accommodation: float = Field(..., ge=0)
    transport: float = Field(..., ge=0)
    activities: float = Field(..., ge=0)
    food: float = Field(..., ge=0)
    miscellaneous: float = Field(..., ge=0)

    @property
    def total(self) -> float:
        return self.flights + self.accommodation + self.transport + self.activities + self.food + self.miscellaneous

class TravelPlan(BaseModel):
    """A single complete travel plan."""
    plan_type: str = Field(..., description="cost_optimized | experience_optimized")
    total_cost: float = Field(..., ge=0)
    currency: str = Field(default="USD")
    cost_breakdown: CostBreakdown
    flight_details: list[FlightOption]
    hotel_details: list[HotelOption]
    transport_mode: str
    transport_cost: float = Field(..., ge=0)
    itinerary: list[DaySchedule]
    confidence_score: float = Field(..., ge=0.0, le=1.0)
    data_sources: list[str] = Field(default_factory=list, description="List of data sources used, including 'mock' flags")

    @model_validator(mode="after")
    def validate_cost_sum(self) -> "TravelPlan":
        if abs(self.cost_breakdown.total - self.total_cost) > 0.01:
            raise ValueError(f"Cost breakdown sum {self.cost_breakdown.total} != total_cost {self.total_cost}")
        return self

class DualPlanResponse(BaseModel):
    """Response containing both travel plans OR an infeasibility report."""
    status: str = Field(
        default="success",
        description="'success' | 'budget_infeasible' | 'partial'"
    )
    cost_optimized: Optional[TravelPlan] = None
    experience_optimized: Optional[TravelPlan] = None
    infeasibility_report: Optional[BudgetInfeasibilityReport] = Field(
        default=None,
        description="Present when status='budget_infeasible'"
    )
    warnings: list[str] = Field(
        default_factory=list,
        description="Present when status='partial' — explains which plans exceed budget"
    )
    request_id: str
    generated_at: datetime

    @model_validator(mode="after")
    def validate_status_fields(self) -> "DualPlanResponse":
        if self.status == "success":
            if self.cost_optimized is None or self.experience_optimized is None:
                raise ValueError("Both plans are required when status='success'")
        elif self.status == "budget_infeasible":
            if self.infeasibility_report is None:
                raise ValueError("infeasibility_report is required when status='budget_infeasible'")
        elif self.status == "partial":
            if self.cost_optimized is None and self.experience_optimized is None:
                raise ValueError("At least one plan is required when status='partial'")
        return self
```

#### LLM Usage

- Temperature: `0.3`
- The LLM generates plan narratives, computes confidence scores, and validates budget adherence
- Output parser: `PydanticOutputParser(pydantic_object=DualPlanResponse)`

#### Tools

- None (Composer_Agent works purely with data from other agents)

#### Memory Configuration

- Short-term: `ConversationBufferMemory` (Redis, TTL 3600s)
- Long-term: Not applicable

---

## Memory Architecture

The system uses four distinct memory types that serve different purposes during plan generation and Q&A interactions.

### Memory Types

| Memory Type | Purpose | Storage | TTL | Scope |
|---|---|---|---|---|
| Short-term (Buffer) | Current request conversation context | Redis | 3600s | Per-request session |
| Long-term (Summary) | Cross-session learning from past plans | PostgreSQL | Permanent | Per-user |
| Episodic | Specific past plan results for recall | PostgreSQL | 90 days | Per-user |
| Semantic (RAG) | City data, visa rules, travel tips | ChromaDB | Permanent (refreshable) | Global |

### Short-Term Memory

Per-request conversation buffer stored in Redis with a 1-hour TTL. Each agent maintains its own buffer within the session scope. Used to track intermediate results during a single plan generation request.

```python
# Redis key format: memory:{session_id}:{agent_id}
# TTL: 3600 seconds (1 hour)
# Structure: list of (role, content) message tuples
```

### Long-Term Memory

Cross-session summaries stored in PostgreSQL via the existing `MemoryStore`. When a plan is successfully generated, the system creates a summary of the request parameters and key allocation decisions. This allows the Budget_Agent and Activities_Agent to reference patterns from similar past requests.

```python
# PostgreSQL table: memory_entries (existing schema)
# memory_type: "long_term"
# Summarization triggered when token count exceeds token_limit (4096)
```

### Episodic Memory

Stores complete plan results (not just summaries) for a configurable retention period (default 90 days). When a new request is similar to a past request (measured by embedding similarity > 0.85), the system can recall the previous plan as a starting point.

```python
# PostgreSQL table: episodic_plans
# Columns: user_id, request_embedding (vector), plan_json, created_at, expires_at
# Similarity search via pgvector extension
```

### Semantic Memory (RAG)

The ChromaDB vector store holds all city-level travel knowledge. This is the primary knowledge base for the Budget_Agent, Transport_Agent, and Activities_Agent. Documents are ingested by the Data Scraper and refreshed on demand.

### Memory Flow Diagram

```mermaid
graph TB
    subgraph "Request Lifecycle"
        REQ["Incoming TravelRequest"]
        STM["Short-Term Memory<br/>(Redis)"]
        AGENTS["Agent Processing"]
        RESULT["DualPlanResponse"]
    end

    subgraph "Persistent Memory"
        LTM["Long-Term Memory<br/>(PostgreSQL)"]
        EPIS["Episodic Memory<br/>(PostgreSQL + pgvector)"]
    end

    subgraph "Knowledge Base"
        SEM["Semantic Memory<br/>(ChromaDB)"]
        SCRAPER["Data Scraper"]
    end

    REQ --> STM
    STM --> AGENTS
    AGENTS -->|"read context"| SEM
    AGENTS -->|"read past patterns"| LTM
    AGENTS -->|"recall similar plans"| EPIS
    AGENTS --> RESULT

    RESULT -->|"summarize & store"| LTM
    RESULT -->|"store full plan"| EPIS
    SCRAPER -->|"ingest documents"| SEM

    style STM fill:#ff9999
    style LTM fill:#99ccff
    style EPIS fill:#99ff99
    style SEM fill:#ffcc99
```

---

## Embedding Strategy

### Embedding Model

- Model: `all-MiniLM-L6-v2` via `sentence-transformers` / `HuggingFaceEmbeddings`
- Dimensions: 384
- Similarity metric: Cosine similarity (configured in ChromaDB via `hnsw:space: cosine`)
- Inference: CPU-based (no GPU required for embedding generation)

### Chunk Size and Overlap

- Chunk size: 500 characters (matching existing `RAGEngine.CHUNK_SIZE`)
- Chunk overlap: 50 characters (matching existing `RAGEngine.CHUNK_OVERLAP`)
- Rationale: 500-char chunks balance context completeness with retrieval precision for travel data

### ChromaDB Collection Schema

| Collection Name | Description | Metadata Fields |
|---|---|---|
| `city_cost_of_living` | Cost-of-living data per city | `city`, `category`, `currency`, `last_updated` |
| `city_activities` | Activities and attractions | `city`, `activity_type`, `price_range`, `rating` |
| `city_visa_rules` | Visa requirements by nationality | `city`, `country`, `visa_type`, `last_updated` |
| `city_travel_tips` | Local travel tips and advice | `city`, `topic`, `source` |
| `city_transport` | Transport options and costs | `city`, `transport_mode`, `cost_per_unit` |
| `city_hotels` | Hotel price ranges and areas | `city`, `star_rating`, `area`, `price_range` |
| `city_food_costs` | Food and dining cost estimates | `city`, `meal_type`, `price_level` |
| `city_weather` | Weather patterns by month | `city`, `month`, `avg_temp_c`, `rainfall_mm` |

### Embedding Generation

- **Ingestion time** (scraper): Documents are chunked, embedded, and stored in ChromaDB with metadata. Batch embedding is used for efficiency (`SentenceTransformer.encode(batch)`).
- **Query time** (retrieval): The user query or agent prompt is embedded on-the-fly and used for cosine similarity search against the relevant collection. Top-k results (default k=5) above the similarity threshold (0.7) are returned.

---

## LangGraph State Machine

### State Schema

```python
from typing import TypedDict, Optional, Annotated
from langgraph.graph import StateGraph, END
import operator

class PlannerState(TypedDict):
    """Typed state for the LangGraph orchestration graph."""
    # Input
    travel_request: TravelRequest
    request_id: str

    # Budget phase
    budget_allocation: Optional[BudgetAllocation]

    # Parallel agent results
    flight_results: Optional[FlightResults]
    hotel_results: Optional[HotelResults]
    transport_results: Optional[TransportResults]
    activity_results_cost: Optional[ActivityResults]
    activity_results_experience: Optional[ActivityResults]

    # Composition phase
    dual_plan: Optional[DualPlanResponse]
    needs_rebalance: bool
    rebalance_count: int

    # Budget infeasibility
    budget_infeasible_response: Optional[dict]

    # Metadata
    errors: Annotated[list[str], operator.add]
    trace: Annotated[list[AgentTraceEntry], operator.add]
```

### Node Definitions

```python
async def validate_node(state: PlannerState) -> PlannerState:
    """Validate the incoming TravelRequest."""
    try:
        TravelRequest.model_validate(state["travel_request"])
        return state
    except ValidationError as e:
        return {**state, "errors": [str(e)]}

async def budget_node(state: PlannerState) -> PlannerState:
    """Run Budget_Agent to allocate budget across categories."""
    allocation = await budget_agent.allocate(state["travel_request"])
    return {**state, "budget_allocation": allocation}

async def budget_infeasible_node(state: PlannerState) -> PlannerState:
    """Format the infeasibility report and generate a cheapest-possible 3-day alternative plan."""
    report = state["budget_allocation"].infeasibility_report

    # Generate a minimal 3-day alternative plan for the primary destination
    primary_destination = state["travel_request"].destinations[0]
    alternative_plan = await generate_cheapest_3day_plan(
        destination=primary_destination,
        num_travelers=state["travel_request"].travelers.total,
        currency=state["travel_request"].currency,
    )
    report.alternative_plan = alternative_plan

    return {
        **state,
        "budget_infeasible_response": {
            "status": "budget_infeasible",
            "request_id": state["request_id"],
            "infeasibility_report": report.model_dump(),
        },
    }

async def flight_node(state: PlannerState) -> PlannerState:
    """Run Flight_Agent to search for flights."""
    results = await flight_agent.search(state["travel_request"], state["budget_allocation"])
    return {**state, "flight_results": results}

async def hotel_node(state: PlannerState) -> PlannerState:
    """Run Hotel_Agent to search for hotels."""
    results = await hotel_agent.search(state["travel_request"], state["budget_allocation"])
    return {**state, "hotel_results": results}

async def transport_node(state: PlannerState) -> PlannerState:
    """Run Transport_Agent to evaluate transport options."""
    results = await transport_agent.evaluate(state["travel_request"], state["budget_allocation"])
    return {**state, "transport_results": results}

async def activities_node(state: PlannerState) -> PlannerState:
    """Run Activities_Agent for both plan types."""
    cost_results = await activities_agent.plan(state["travel_request"], state["budget_allocation"], "cost_optimized")
    exp_results = await activities_agent.plan(state["travel_request"], state["budget_allocation"], "experience_optimized")
    return {**state, "activity_results_cost": cost_results, "activity_results_experience": exp_results}

async def compose_node(state: PlannerState) -> PlannerState:
    """Run Composer_Agent to merge all results into two plans."""
    dual_plan = await composer_agent.compose(state)
    needs_rebalance = check_budget_overrun(dual_plan, state["travel_request"].budget)
    return {**state, "dual_plan": dual_plan, "needs_rebalance": needs_rebalance}

async def rebalance_node(state: PlannerState) -> PlannerState:
    """Re-run Budget_Agent with overrun data, then re-compose."""
    new_allocation = await budget_agent.rebalance(state["budget_allocation"], state["dual_plan"])
    return {**state, "budget_allocation": new_allocation, "rebalance_count": state["rebalance_count"] + 1}

def should_rebalance(state: PlannerState) -> str:
    """Conditional edge: rebalance if overrun > 10% and rebalance_count < 3."""
    if state["needs_rebalance"] and state["rebalance_count"] < 3:
        return "rebalance"
    return "finish"

def has_validation_errors(state: PlannerState) -> str:
    """Conditional edge: check for validation errors."""
    if state.get("errors"):
        return "error"
    return "budget"

def is_budget_feasible(state: PlannerState) -> str:
    """Conditional edge: check if budget is feasible after Budget_Agent."""
    if not state["budget_allocation"].feasible:
        return "infeasible"
    return "feasible"
```

### Graph Construction

```python
graph = StateGraph(PlannerState)

# Add nodes
graph.add_node("validate", validate_node)
graph.add_node("budget", budget_node)
graph.add_node("budget_infeasible", budget_infeasible_node)
graph.add_node("flights", flight_node)
graph.add_node("hotels", hotel_node)
graph.add_node("transport", transport_node)
graph.add_node("activities", activities_node)
graph.add_node("compose", compose_node)
graph.add_node("rebalance", rebalance_node)

# Entry point
graph.set_entry_point("validate")

# Conditional edge after validation
graph.add_conditional_edges("validate", has_validation_errors, {
    "error": END,
    "budget": "budget",
})

# Conditional edge after budget: check feasibility
graph.add_conditional_edges("budget", is_budget_feasible, {
    "infeasible": "budget_infeasible",
    "feasible": "flights",  # triggers parallel fan-out
})

# Budget infeasible -> END (early exit, skip all other agents)
graph.add_edge("budget_infeasible", END)

# Budget (feasible) -> parallel agents
graph.add_edge("budget", "hotels")
graph.add_edge("budget", "transport")
graph.add_edge("budget", "activities")

# Parallel agents -> compose (all must complete)
graph.add_edge("flights", "compose")
graph.add_edge("hotels", "compose")
graph.add_edge("transport", "compose")
graph.add_edge("activities", "compose")

# Conditional edge after composition
graph.add_conditional_edges("compose", should_rebalance, {
    "rebalance": "rebalance",
    "finish": END,
})

# Rebalance -> compose (retry loop)
graph.add_edge("rebalance", "compose")

# Compile
planner_graph = graph.compile()
```

### LangGraph State Machine Diagram

```mermaid
graph TD
    START((Start)) --> VALIDATE["validate_node"]
    VALIDATE -->|"errors"| ERROR_END((END - Error))
    VALIDATE -->|"valid"| BUDGET["budget_node"]

    BUDGET -->|"feasible=false"| BUDGET_INFEASIBLE["budget_infeasible_node"]
    BUDGET_INFEASIBLE --> ALT_PLAN["generate_cheapest_3day_plan"]
    ALT_PLAN --> INFEASIBLE_END((END - Budget Infeasible<br/>+ Alternative Plan))

    BUDGET -->|"feasible=true"| FLIGHTS["flight_node"]
    BUDGET -->|"feasible=true"| HOTELS["hotel_node"]
    BUDGET -->|"feasible=true"| TRANSPORT["transport_node"]
    BUDGET -->|"feasible=true"| ACTIVITIES["activities_node"]

    FLIGHTS --> COMPOSE["compose_node"]
    HOTELS --> COMPOSE
    TRANSPORT --> COMPOSE
    ACTIVITIES --> COMPOSE

    COMPOSE -->|"needs_rebalance=true<br/>rebalance_count < 3"| REBALANCE["rebalance_node"]
    COMPOSE -->|"needs_rebalance=false<br/>OR rebalance_count >= 3"| SUCCESS_END((END - Success))

    REBALANCE --> COMPOSE

    style START fill:#333,color:#fff
    style ERROR_END fill:#ff4444,color:#fff
    style INFEASIBLE_END fill:#ff8800,color:#fff
    style SUCCESS_END fill:#44aa44,color:#fff
    style COMPOSE fill:#ffaa44
    style REBALANCE fill:#ff6666
    style BUDGET_INFEASIBLE fill:#ff8800,color:#fff
```

---

## CrewAI Crew Definition

### Agent Definitions

```python
from crewai import Agent, Task, Crew, Process

planner_crew_agent = Agent(
    role="Travel Plan Orchestrator",
    goal="Validate travel requests and coordinate all specialist agents to produce two optimized travel plans",
    backstory="You are a seasoned travel planning coordinator with 20 years of experience managing complex multi-destination trips. You excel at breaking down travel requests into actionable tasks and ensuring all components come together seamlessly.",
    tools=[],
    llm=ollama_llm,
    verbose=True,
    allow_delegation=True,
    memory=True,
)

budget_crew_agent = Agent(
    role="Travel Budget Analyst",
    goal="Allocate travel budgets optimally across categories based on destination costs and traveler preferences",
    backstory="You are a financial analyst specializing in travel economics. You have deep knowledge of cost-of-living indices across global cities and can balance budgets to maximize value while maintaining a safety buffer.",
    tools=[rag_retrieval_tool, cache_tool],
    llm=ollama_llm,
    verbose=True,
    allow_delegation=False,
    memory=True,
)

flight_crew_agent = Agent(
    role="Flight Search Specialist",
    goal="Find the best flight options balancing cost and quality for each route segment",
    backstory="You are an airline industry expert who knows how to find the best deals across carriers. You understand routing, layovers, and seasonal pricing patterns.",
    tools=[flight_search_tool, cache_tool],
    llm=ollama_llm,
    verbose=True,
    allow_delegation=False,
    memory=False,
)

hotel_crew_agent = Agent(
    role="Accommodation Specialist",
    goal="Find the best hotel options matching budget constraints and quality preferences",
    backstory="You are a hospitality industry expert with extensive knowledge of hotel chains, boutique properties, and local accommodations worldwide.",
    tools=[hotel_search_tool, cache_tool],
    llm=ollama_llm,
    verbose=True,
    allow_delegation=False,
    memory=False,
)

transport_crew_agent = Agent(
    role="Transport Logistics Analyst",
    goal="Evaluate and recommend the most suitable intra-city transport options for each destination",
    backstory="You are an urban mobility expert who understands public transit systems, taxi economics, and rental car markets across global cities.",
    tools=[rag_retrieval_tool, cache_tool],
    llm=ollama_llm,
    verbose=True,
    allow_delegation=False,
    memory=False,
)

activities_crew_agent = Agent(
    role="Itinerary Curator",
    goal="Create engaging day-by-day itineraries with curated activities matching traveler interests and budget",
    backstory="You are a travel content creator and local experience curator. You know the hidden gems and must-see attractions in cities worldwide, and you excel at building balanced daily schedules.",
    tools=[activities_search_tool, weather_tool, rag_retrieval_tool, cache_tool],
    llm=ollama_llm,
    verbose=True,
    allow_delegation=False,
    memory=True,
)

composer_crew_agent = Agent(
    role="Travel Plan Composer",
    goal="Merge all agent outputs into two polished, validated travel plans with accurate cost breakdowns",
    backstory="You are a detail-oriented travel plan editor who ensures every number adds up, every itinerary flows logically, and every plan meets the traveler's budget constraints.",
    tools=[],
    llm=ollama_llm,
    verbose=True,
    allow_delegation=False,
    memory=False,
)
```

### Task Definitions

```python
budget_task = Task(
    description="Allocate the total budget of {budget} {currency} across categories for destinations: {destinations}. "
                "Use cost-of-living data from the knowledge base. Reserve at least 5% for miscellaneous.",
    expected_output="A JSON BudgetAllocation with per-category amounts summing to the total budget.",
    agent=budget_crew_agent,
)

flight_task = Task(
    description="Search for flights for routes: {routes}. Return at least 3 cheapest and 3 best-rated options per segment.",
    expected_output="A JSON FlightResults with cheapest_options and best_rated_options lists.",
    agent=flight_crew_agent,
    context=[budget_task],
)

hotel_task = Task(
    description="Search for hotels at {destinations} within the accommodation budget. Filter by {hotel_class}-star if specified.",
    expected_output="A JSON HotelResults with at least 2 cost options and 2 experience options per destination.",
    agent=hotel_crew_agent,
    context=[budget_task],
)

transport_task = Task(
    description="Evaluate taxi, rental car, and public transport for {destinations} with {num_travelers} travelers.",
    expected_output="A JSON TransportResults with options per city and a recommended mode.",
    agent=transport_crew_agent,
    context=[budget_task],
)

activities_task = Task(
    description="Build day-by-day itineraries for {destinations} based on interests: {interests}. "
                "Create both cost-optimized and experience-optimized versions.",
    expected_output="Two JSON ActivityResults (cost and experience) with daily schedules.",
    agent=activities_crew_agent,
    context=[budget_task],
)

compose_task = Task(
    description="Merge all agent outputs into two complete travel plans. Validate that costs sum correctly "
                "and each plan is within ±10% of the budget. Compute confidence scores.",
    expected_output="A JSON DualPlanResponse with cost_optimized and experience_optimized TravelPlan objects.",
    agent=composer_crew_agent,
    context=[budget_task, flight_task, hotel_task, transport_task, activities_task],
)
```

### Crew Configuration

```python
travel_crew = Crew(
    agents=[
        planner_crew_agent,
        budget_crew_agent,
        flight_crew_agent,
        hotel_crew_agent,
        transport_crew_agent,
        activities_crew_agent,
        composer_crew_agent,
    ],
    tasks=[budget_task, flight_task, hotel_task, transport_task, activities_task, compose_task],
    process=Process.hierarchical,
    manager_agent=planner_crew_agent,
    verbose=True,
    memory=True,
)
```

The crew uses `Process.hierarchical` with the `planner_crew_agent` as the manager. The manager delegates tasks to specialist agents and coordinates the workflow. Tasks with `context` dependencies ensure proper data flow (e.g., all search tasks depend on `budget_task`).

---

## Deployment Diagram

```mermaid
---
config:
  layout: elk
---
flowchart LR
    subgraph "Docker Network: travel-planner-net"
        subgraph "Frontend Container"
            FE_IMG["nginx:alpine<br/>+ React build"]
            FE_PORT["Port: 3000:80"]
            FE_VOL["Volume: ./frontend/dist → /usr/share/nginx/html"]
        end

        subgraph "API Gateway Container"
            API_IMG["python:3.11-slim<br/>+ FastAPI app"]
            API_PORT["Port: 8000:8000"]
            API_VOL["Volumes:<br/>./config.yaml → /app/config.yaml<br/>./data → /app/data"]
            API_ENV["Env: OLLAMA_BASE_URL, REDIS_URL,<br/>CHROMA_HOST, POSTGRES_HOST,<br/>AMADEUS_API_KEY, HOTELS_API_KEY,<br/>GOOGLE_PLACES_API_KEY, OWM_API_KEY"]
        end

        subgraph "ChromaDB Container"
            CHROMA_IMG["chromadb/chroma:latest"]
            CHROMA_PORT["Port: 8001:8000"]
            CHROMA_VOL["Volume: chromadata → /chroma/chroma"]
            CHROMA_HC["Healthcheck: curl http://localhost:8000/api/v1/heartbeat"]
        end

        subgraph "Redis Container"
            REDIS_IMG["redis:7-alpine"]
            REDIS_PORT["Port: 6379:6379"]
            REDIS_VOL["Volume: redisdata → /data"]
            REDIS_HC["Healthcheck: redis-cli ping"]
        end

        subgraph "Ollama Container"
            OLLAMA_IMG["ollama/ollama:latest"]
            OLLAMA_PORT["Port: 11434:11434"]
            OLLAMA_VOL["Volume: ollama-models → /root/.ollama"]
            OLLAMA_HC["Healthcheck: curl http://localhost:11434/api/tags"]
        end

        subgraph "PostgreSQL Container"
            PG_IMG["postgres:16-alpine"]
            PG_PORT["Port: 5432:5432"]
            PG_VOL["Volume: pgdata → /var/lib/postgresql/data"]
            PG_HC["Healthcheck: pg_isready -U platform"]
        end
    end

    FE_IMG -->|"HTTP :8000"| API_IMG
    API_IMG -->|"HTTP :11434"| OLLAMA_IMG
    API_IMG -->|"HTTP :8000"| CHROMA_IMG
    API_IMG -->|"TCP :6379"| REDIS_IMG
    API_IMG -->|"TCP :5432"| PG_IMG

    style FE_IMG fill:#61dafb
    style API_IMG fill:#009688
    style CHROMA_IMG fill:#ff9800
    style REDIS_IMG fill:#d32f2f
    style OLLAMA_IMG fill:#7c4dff
    style PG_IMG fill:#336791
```

---

## Security Architecture Diagram

```mermaid
graph TB
    subgraph "External"
        USER["User Browser"]
        EXT_API["External APIs<br/>(Amadeus, Hotels, Google, OWM)"]
    end

    subgraph "Edge / Ingress"
        TLS["HTTPS/TLS Termination<br/>(nginx or reverse proxy)"]
        CORS["CORS Policy<br/>Allowed origins: frontend domain only"]
    end

    subgraph "Application Layer"
        API["FastAPI Gateway"]
        VALIDATE["Input Validation<br/>(Pydantic models)"]
        SANITIZE["Input Sanitization<br/>(strip PII, validate types)"]
    end

    subgraph "Secrets Management"
        ENV["Environment Variables<br/>(.env file, not committed)"]
        API_KEYS["API Keys:<br/>AMADEUS_API_KEY<br/>AMADEUS_API_SECRET<br/>HOTELS_API_KEY<br/>GOOGLE_PLACES_API_KEY<br/>OWM_API_KEY"]
        DB_CREDS["DB Credentials:<br/>POSTGRES_PASSWORD<br/>REDIS_PASSWORD"]
    end

    subgraph "Data at Rest"
        REDIS_ENC["Redis: AOF persistence<br/>No PII stored<br/>TTL-based expiry"]
        CHROMA_ENC["ChromaDB: Public travel data only<br/>No PII in embeddings"]
        PG_ENC["PostgreSQL: Memory entries<br/>Encrypted via disk encryption<br/>No credit card data"]
    end

    subgraph "Data in Transit"
        INTERNAL["Internal Docker network<br/>Service-to-service: HTTP<br/>(isolated network, no external exposure)"]
        EXTERNAL["External API calls:<br/>HTTPS only"]
    end

    subgraph "Data Retention Policy"
        NO_PII["No PII Storage Policy:<br/>- No credit card data<br/>- No passport numbers<br/>- Request data purged after response<br/>- Redis TTL: 3600s<br/>- Episodic memory: 90-day expiry"]
    end

    USER -->|"HTTPS"| TLS
    TLS --> CORS
    CORS --> API
    API --> VALIDATE
    VALIDATE --> SANITIZE
    API -->|"HTTPS"| EXT_API
    ENV --> API_KEYS
    ENV --> DB_CREDS
    API_KEYS --> API

    style TLS fill:#4caf50,color:#fff
    style CORS fill:#ff9800,color:#fff
    style NO_PII fill:#f44336,color:#fff
```

---

## Detailed Algorithm — Budget Allocation

### Initial Proportional Allocation

```
FUNCTION allocate_budget(request: TravelRequest, cost_data: dict) -> BudgetAllocation:
    total = request.budget
    destinations = request.destinations
    num_travelers = request.adults + request.children
    days = (request.end_date - request.start_date).days

    # Step 0: Budget feasibility check
    min_flights = estimate_cheapest_flights(destinations, num_travelers, cost_data)
    min_hotels = estimate_cheapest_hotels(destinations, days, cost_data)
    min_transport = estimate_minimal_transport(destinations, days, cost_data)
    min_food = estimate_minimal_food(destinations, days, num_travelers, cost_data)
    minimum_viable_cost = min_flights + min_hotels + min_transport + min_food

    IF total < minimum_viable_cost:
        RETURN BudgetAllocation(
            total_budget=total,
            feasible=False,
            infeasibility_report=BudgetInfeasibilityReport(
                minimum_viable_cost=minimum_viable_cost,
                minimum_breakdown=MinimumCostBreakdown(
                    flights=min_flights,
                    accommodation=min_hotels,
                    transport=min_transport,
                    food=min_food,
                ),
                suggestions=[
                    f"Increase budget to at least {minimum_viable_cost} {request.currency}",
                    f"Reduce trip duration from {days} days",
                    "Consider alternative destinations with lower cost-of-living",
                    "Reduce number of travelers",
                ],
            ),
        )

    # Step 1: Reserve miscellaneous buffer (minimum 5%)
    misc_rate = max(0.05, 0.05)  # Can be increased for high-risk destinations
    misc = total * misc_rate
    remaining = total - misc

    # Step 2: Compute base proportions from cost-of-living index
    # Cost-of-living index: 1.0 = global average
    avg_col = mean([cost_data[city]["col_index"] for city in destinations])

    IF avg_col > 1.3:  # Expensive destinations (Dubai, Tokyo)
        flight_pct = 0.30
        hotel_pct  = 0.28
        transport_pct = 0.08
        activity_pct = 0.15
        food_pct = 0.19
    ELIF avg_col > 0.8:  # Moderate destinations (KL, Toronto)
        flight_pct = 0.32
        hotel_pct  = 0.25
        transport_pct = 0.08
        activity_pct = 0.17
        food_pct = 0.18
    ELSE:  # Budget destinations (Dhaka, Hanoi)
        flight_pct = 0.40
        hotel_pct  = 0.20
        transport_pct = 0.07
        activity_pct = 0.15
        food_pct = 0.18

    # Step 3: Apply preference adjustments
    IF request.transport_preference == "optimize_cost":
        transport_pct -= 0.02
        activity_pct += 0.02
    ELIF request.transport_preference == "optimize_comfort":
        transport_pct += 0.03
        activity_pct -= 0.03

    IF request.food_preference == "premium":
        food_pct += 0.05
        activity_pct -= 0.05
    ELIF request.food_preference == "budget":
        food_pct -= 0.05
        activity_pct += 0.05

    # Step 4: Compute absolute amounts
    flights = remaining * flight_pct
    accommodation = remaining * hotel_pct
    transport = remaining * transport_pct
    activities = remaining * activity_pct
    food = remaining * food_pct

    # Step 5: Normalize to ensure sum == remaining
    raw_sum = flights + accommodation + transport + activities + food
    scale = remaining / raw_sum
    flights *= scale
    accommodation *= scale
    transport *= scale
    activities *= scale
    food *= scale

    RETURN BudgetAllocation(
        total_budget=total, flights=flights, accommodation=accommodation,
        transport=transport, activities=activities, food=food, miscellaneous=misc
    )
```

### Rebalancing Algorithm

```
FUNCTION rebalance(allocation: BudgetAllocation, actual_costs: dict) -> BudgetAllocation:
    budget = allocation.total_budget
    overrun = sum(actual_costs.values()) - budget

    IF overrun <= budget * 0.10:
        RETURN allocation  # Within tolerance

    # Priority order for reduction (most flexible first)
    flexible_categories = ["activities", "food", "transport"]
    fixed_categories = ["flights", "accommodation"]

    remaining_overrun = overrun
    new_allocation = copy(allocation)

    # Step 1: Reduce flexible categories proportionally
    FOR category IN flexible_categories:
        current = getattr(new_allocation, category)
        max_reduction = current * 0.30  # Never reduce by more than 30%
        reduction = min(max_reduction, remaining_overrun * 0.4)
        setattr(new_allocation, category, current - reduction)
        remaining_overrun -= reduction
        IF remaining_overrun <= 0:
            BREAK

    # Step 2: If still over, reduce fixed categories by up to 15%
    IF remaining_overrun > 0:
        FOR category IN fixed_categories:
            current = getattr(new_allocation, category)
            max_reduction = current * 0.15
            reduction = min(max_reduction, remaining_overrun)
            setattr(new_allocation, category, current - reduction)
            remaining_overrun -= reduction
            IF remaining_overrun <= 0:
                BREAK

    # Step 3: Ensure miscellaneous buffer is maintained at >= 5%
    IF new_allocation.miscellaneous < budget * 0.05:
        deficit = budget * 0.05 - new_allocation.miscellaneous
        new_allocation.activities -= deficit
        new_allocation.miscellaneous = budget * 0.05

    # Step 4: Normalize to ensure sum == total_budget
    normalize(new_allocation)

    RETURN new_allocation
```

### Cost-Optimized vs Experience-Optimized Allocation Differences

| Category | Cost-Optimized Shift | Experience-Optimized Shift |
|---|---|---|
| Flights | Prefer cheapest options, accept more stops | Prefer direct flights, better airlines |
| Accommodation | Lower star rating, budget areas | Higher star rating, central locations |
| Transport | Public transport priority | Taxi/rental car priority |
| Activities | Free/low-cost activities | Premium/curated experiences |
| Food | Budget dining, street food | Mid-range to premium restaurants |
| Miscellaneous | Minimum 5% buffer | Minimum 5% buffer |

---

## Detailed Algorithm — Plan Composition

### Merging Agent Outputs

```
FUNCTION compose_plans(state: PlannerState) -> DualPlanResponse:
    request = state.travel_request
    budget = state.budget_allocation
    flights = state.flight_results
    hotels = state.hotel_results
    transport = state.transport_results
    activities_cost = state.activity_results_cost
    activities_exp = state.activity_results_experience

    # Step 0: Pre-check — validate that composed totals don't exceed budget by more than 10%
    # After selecting components for both plans, if either plan's total exceeds budget by >10%
    # even after rebalancing, return a partial plan with warnings.

    # Step 1: Select components for Cost-Optimized Plan
    cost_flights = select_cheapest(flights.cheapest_options, budget.flights)
    cost_hotels = select_cheapest(hotels.cost_options, budget.accommodation)
    cost_transport_mode = transport.recommended_mode IF request.transport_preference == "optimize_cost"
                          ELSE select_cheapest_mode(transport.options)
    cost_transport_total = sum_transport_cost(transport.options, cost_transport_mode)

    # Step 2: Select components for Experience-Optimized Plan
    exp_flights = select_best_rated(flights.best_rated_options, budget.flights)
    exp_hotels = select_best_rated(hotels.experience_options, budget.accommodation)
    exp_transport_mode = select_most_convenient(transport.options)
    exp_transport_total = sum_transport_cost(transport.options, exp_transport_mode)

    # Step 3: Build cost breakdowns
    cost_breakdown_cost = CostBreakdown(
        flights=sum(f.price for f in cost_flights),
        accommodation=sum(h.total_cost for h in cost_hotels),
        transport=cost_transport_total,
        activities=activities_cost.total_activity_cost,
        food=activities_cost.total_food_cost,
        miscellaneous=budget.miscellaneous,
    )

    cost_breakdown_exp = CostBreakdown(
        flights=sum(f.price for f in exp_flights),
        accommodation=sum(h.total_cost for h in exp_hotels),
        transport=exp_transport_total,
        activities=activities_exp.total_activity_cost,
        food=activities_exp.total_food_cost,
        miscellaneous=budget.miscellaneous,
    )

    # Step 4: Compute confidence scores
    cost_confidence = compute_confidence(cost_breakdown_cost, state)
    exp_confidence = compute_confidence(cost_breakdown_exp, state)

    # Step 5: Validate budget adherence
    cost_total = cost_breakdown_cost.total
    exp_total = cost_breakdown_exp.total
    IF abs(cost_total - request.budget) / request.budget > 0.10:
        state.needs_rebalance = True
    IF abs(exp_total - request.budget) / request.budget > 0.10:
        state.needs_rebalance = True

    # Step 5b: Post-rebalance overflow check
    # If after max rebalancing iterations the totals still exceed budget by >10%,
    # mark the response as "partial" with warnings instead of failing.
    warnings = []
    status = "success"
    IF state.rebalance_count >= 3:
        IF abs(cost_total - request.budget) / request.budget > 0.10:
            warnings.append(f"Cost-optimized plan exceeds budget by {((cost_total - request.budget) / request.budget * 100):.1f}%")
            status = "partial"
        IF abs(exp_total - request.budget) / request.budget > 0.10:
            warnings.append(f"Experience-optimized plan exceeds budget by {((exp_total - request.budget) / request.budget * 100):.1f}%")
            status = "partial"

    # Step 6: Assemble plans
    RETURN DualPlanResponse(
        cost_optimized=TravelPlan(
            plan_type="cost_optimized", total_cost=cost_total,
            cost_breakdown=cost_breakdown_cost, flight_details=cost_flights,
            hotel_details=cost_hotels, transport_mode=cost_transport_mode,
            transport_cost=cost_transport_total, itinerary=activities_cost.itinerary,
            confidence_score=cost_confidence, data_sources=collect_sources(state),
        ),
        experience_optimized=TravelPlan(
            plan_type="experience_optimized", total_cost=exp_total,
            cost_breakdown=cost_breakdown_exp, flight_details=exp_flights,
            hotel_details=exp_hotels, transport_mode=exp_transport_mode,
            transport_cost=exp_transport_total, itinerary=activities_exp.itinerary,
            confidence_score=exp_confidence, data_sources=collect_sources(state),
        ),
        request_id=state.request_id,
        generated_at=datetime.utcnow(),
    )
```

### Confidence Score Computation

```
FUNCTION compute_confidence(breakdown: CostBreakdown, state: PlannerState) -> float:
    score = 1.0

    # Reduce confidence for each fallback data source
    fallback_sources = count_fallback_sources(state)
    score -= fallback_sources * 0.10

    # Reduce confidence for budget deviation
    deviation = abs(breakdown.total - state.travel_request.budget) / state.travel_request.budget
    IF deviation > 0.05:
        score -= deviation * 0.5

    # Reduce confidence for missing data
    IF state.flight_results is None:
        score -= 0.15
    IF state.hotel_results is None:
        score -= 0.15

    # Clamp to [0.0, 1.0]
    RETURN max(0.0, min(1.0, score))
```

### Budget Adherence Validation

```
FUNCTION check_budget_overrun(plan: DualPlanResponse, budget: float) -> bool:
    cost_deviation = abs(plan.cost_optimized.total_cost - budget) / budget
    exp_deviation = abs(plan.experience_optimized.total_cost - budget) / budget
    RETURN cost_deviation > 0.10 OR exp_deviation > 0.10
```

---

## Data Models — Complete Pydantic Models

### Core Request/Response Models

```python
from datetime import date, datetime
from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field, model_validator


class FoodPreference(str, Enum):
    BUDGET = "budget"
    MODERATE = "moderate"
    PREMIUM = "premium"


class TransportPreference(str, Enum):
    OPTIMIZE_COST = "optimize_cost"
    OPTIMIZE_COMFORT = "optimize_comfort"
    BALANCED = "balanced"


class TravelersInfo(BaseModel):
    """Traveler count information."""
    adults: int = Field(..., ge=1, description="Number of adult travelers")
    children: int = Field(default=0, ge=0, description="Number of child travelers")

    @property
    def total(self) -> int:
        return self.adults + self.children


class TravelRequest(BaseModel):
    """User-submitted travel planning request."""
    budget: float = Field(..., gt=0, description="Total budget in specified currency")
    per_person_budget: Optional[float] = Field(None, gt=0, description="Per-person budget alternative")
    currency: str = Field(default="USD", min_length=3, max_length=3)
    travelers: TravelersInfo
    destinations: list[str] = Field(..., min_length=1)
    start_date: date
    end_date: date
    hotel_class: Optional[int] = Field(None, ge=1, le=5)
    food_preference: Optional[FoodPreference] = None
    activity_interests: list[str] = Field(default_factory=list)
    transport_preference: Optional[TransportPreference] = None
    visa_constraints: Optional[str] = None

    @model_validator(mode="after")
    def validate_dates(self) -> "TravelRequest":
        if self.start_date >= self.end_date:
            raise ValueError("start_date must precede end_date")
        return self

    @model_validator(mode="after")
    def compute_total_budget(self) -> "TravelRequest":
        if self.per_person_budget is not None:
            self.budget = self.per_person_budget * self.travelers.total
        return self

    @property
    def trip_duration_days(self) -> int:
        return (self.end_date - self.start_date).days
```

### Budget Models

```python
class MinimumCostBreakdown(BaseModel):
    """Breakdown of minimum viable costs per category."""
    flights: float = Field(..., ge=0)
    accommodation: float = Field(..., ge=0)
    transport: float = Field(..., ge=0)
    food: float = Field(..., ge=0)


class BudgetInfeasibilityReport(BaseModel):
    """Report returned when the user's budget cannot cover the minimum viable trip."""
    minimum_viable_cost: float = Field(..., gt=0)
    currency: str = Field(default="USD")
    minimum_breakdown: MinimumCostBreakdown
    suggestions: list[str] = Field(..., min_length=1)
    alternative_plan: Optional[TravelPlan] = Field(
        default=None,
        description="A cheapest-possible 3-day plan for the primary destination using budget options"
    )


class BudgetAllocation(BaseModel):
    """Budget allocation across travel categories."""
    total_budget: float = Field(..., gt=0)
    currency: str = Field(default="USD")
    feasible: bool = Field(default=True, description="Whether the budget can cover the minimum viable trip")
    flights: float = Field(default=0, ge=0)
    accommodation: float = Field(default=0, ge=0)
    transport: float = Field(default=0, ge=0)
    activities: float = Field(default=0, ge=0)
    food: float = Field(default=0, ge=0)
    miscellaneous: float = Field(default=0, ge=0)
    rationale: str = Field(default="")
    infeasibility_report: Optional[BudgetInfeasibilityReport] = Field(
        default=None, description="Present when feasible=False"
    )

    @model_validator(mode="after")
    def validate_sum(self) -> "BudgetAllocation":
        if not self.feasible:
            return self
        total = self.flights + self.accommodation + self.transport + self.activities + self.food + self.miscellaneous
        if abs(total - self.total_budget) > 0.01:
            raise ValueError(f"Category sum {total:.2f} != total_budget {self.total_budget:.2f}")
        return self

    @model_validator(mode="after")
    def validate_misc_buffer(self) -> "BudgetAllocation":
        if not self.feasible:
            return self
        if self.miscellaneous < self.total_budget * 0.05 - 0.01:
            raise ValueError("Miscellaneous buffer must be >= 5% of total budget")
        return self

    @model_validator(mode="after")
    def validate_infeasibility_report(self) -> "BudgetAllocation":
        if not self.feasible and self.infeasibility_report is None:
            raise ValueError("infeasibility_report is required when feasible=False")
        return self
```

### Flight Models

```python
class RouteSegment(BaseModel):
    """A single flight route segment."""
    origin: str = Field(..., min_length=2)
    destination: str = Field(..., min_length=2)
    departure_date: date
    return_date: Optional[date] = None


class FlightOption(BaseModel):
    """A single flight option."""
    airline: str
    departure_time: datetime
    arrival_time: datetime
    price: float = Field(..., ge=0)
    currency: str = Field(default="USD")
    stops: int = Field(..., ge=0)
    duration_minutes: int = Field(..., ge=0)
    booking_url: Optional[str] = None
    data_source: str = Field(default="live")


class FlightResults(BaseModel):
    """Aggregated flight search results."""
    routes: list[RouteSegment]
    cheapest_options: list[FlightOption] = Field(..., min_length=3)
    best_rated_options: list[FlightOption] = Field(..., min_length=3)
    data_source: str = Field(default="live")
```

### Hotel Models

```python
class DestinationStay(BaseModel):
    """Stay details for a single destination."""
    city: str
    checkin_date: date
    checkout_date: date
    nights: int = Field(..., ge=1)


class HotelOption(BaseModel):
    """A single hotel option."""
    name: str
    star_rating: int = Field(..., ge=1, le=5)
    price_per_night: float = Field(..., ge=0)
    total_cost: float = Field(..., ge=0)
    currency: str = Field(default="USD")
    location: str
    amenities: list[str] = Field(default_factory=list)
    booking_url: Optional[str] = None
    data_source: str = Field(default="live")


class HotelResults(BaseModel):
    """Aggregated hotel search results."""
    destinations: list[str]
    cost_options: list[HotelOption] = Field(..., min_length=2)
    experience_options: list[HotelOption] = Field(..., min_length=2)
    data_source: str = Field(default="live")
```

### Transport Models

```python
class TransportOption(BaseModel):
    """A single transport mode option for a destination."""
    city: str
    mode: str = Field(..., description="taxi | rental_car | public_transport")
    estimated_daily_cost: float = Field(..., ge=0)
    total_cost: float = Field(..., ge=0)
    convenience_rating: int = Field(..., ge=1, le=5)
    airport_transfer_cost: float = Field(..., ge=0)
    currency: str = Field(default="USD")
    notes: str = Field(default="")


class TransportResults(BaseModel):
    """Aggregated transport evaluation results."""
    destinations: list[str]
    options: list[TransportOption]
    recommended_mode: str
    total_transport_cost: float = Field(..., ge=0)
    data_source: str = Field(default="rag")
```

### Activity and Itinerary Models

```python
class ActivityEntry(BaseModel):
    """A single activity in a time slot."""
    name: str
    estimated_cost: float = Field(..., ge=0)
    duration_hours: float = Field(..., gt=0)
    travel_time_minutes: int = Field(..., ge=0)
    category: Optional[str] = None
    data_source: str = Field(default="live")


class DaySchedule(BaseModel):
    """A single day's itinerary."""
    day: int = Field(..., ge=1)
    city: str
    date: date
    morning: ActivityEntry
    afternoon: ActivityEntry
    evening: ActivityEntry
    food_cost: float = Field(..., ge=0)


class ActivityResults(BaseModel):
    """Complete activity plan across all destinations."""
    itinerary: list[DaySchedule]
    total_activity_cost: float = Field(..., ge=0)
    total_food_cost: float = Field(..., ge=0)
    data_source: str = Field(default="live")
```

### Plan Output Models

```python
class CostBreakdown(BaseModel):
    """Cost breakdown by category."""
    flights: float = Field(..., ge=0)
    accommodation: float = Field(..., ge=0)
    transport: float = Field(..., ge=0)
    activities: float = Field(..., ge=0)
    food: float = Field(..., ge=0)
    miscellaneous: float = Field(..., ge=0)

    @property
    def total(self) -> float:
        return self.flights + self.accommodation + self.transport + self.activities + self.food + self.miscellaneous


class TravelPlan(BaseModel):
    """A single complete travel plan."""
    plan_type: str = Field(..., description="cost_optimized | experience_optimized")
    total_cost: float = Field(..., ge=0)
    currency: str = Field(default="USD")
    cost_breakdown: CostBreakdown
    flight_details: list[FlightOption]
    hotel_details: list[HotelOption]
    transport_mode: str
    transport_cost: float = Field(..., ge=0)
    itinerary: list[DaySchedule]
    confidence_score: float = Field(..., ge=0.0, le=1.0)
    data_sources: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_cost_sum(self) -> "TravelPlan":
        if abs(self.cost_breakdown.total - self.total_cost) > 0.01:
            raise ValueError(f"Cost breakdown sum {self.cost_breakdown.total:.2f} != total_cost {self.total_cost:.2f}")
        return self


class DualPlanResponse(BaseModel):
    """Response containing both travel plans OR an infeasibility report."""
    status: str = Field(
        default="success",
        description="'success' | 'budget_infeasible' | 'partial'"
    )
    cost_optimized: Optional[TravelPlan] = None
    experience_optimized: Optional[TravelPlan] = None
    infeasibility_report: Optional[BudgetInfeasibilityReport] = Field(
        default=None,
        description="Present when status='budget_infeasible'"
    )
    warnings: list[str] = Field(
        default_factory=list,
        description="Present when status='partial' — explains which plans exceed budget"
    )
    request_id: str
    generated_at: datetime

    @model_validator(mode="after")
    def validate_status_fields(self) -> "DualPlanResponse":
        if self.status == "success":
            if self.cost_optimized is None or self.experience_optimized is None:
                raise ValueError("Both plans are required when status='success'")
        elif self.status == "budget_infeasible":
            if self.infeasibility_report is None:
                raise ValueError("infeasibility_report is required when status='budget_infeasible'")
        elif self.status == "partial":
            if self.cost_optimized is None and self.experience_optimized is None:
                raise ValueError("At least one plan is required when status='partial'")
        return self
```

### Q&A Models

```python
class QueryRequest(BaseModel):
    """Natural language query request."""
    question: str = Field(..., min_length=1, max_length=2000)
    session_id: Optional[str] = None


class QueryResponse(BaseModel):
    """Response to a natural language query."""
    answer: str
    sources: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
```

### Scraper Models

```python
class ScraperRequest(BaseModel):
    """Request to run the data scraper."""
    cities: list[str] = Field(default_factory=lambda: ["Toronto", "Dubai", "Kuala Lumpur", "Dhaka"])
    mode: str = Field(default="initial", description="initial | refresh")
    categories: list[str] = Field(
        default_factory=lambda: [
            "cost_of_living", "activities", "visa_rules", "travel_tips",
            "transport", "hotels", "food_costs", "weather"
        ]
    )


class ScraperCityReport(BaseModel):
    """Scraper results for a single city."""
    city: str
    documents_ingested: int = Field(default=0, ge=0)
    categories_completed: list[str] = Field(default_factory=list)
    failures: list[str] = Field(default_factory=list)


class ScraperReport(BaseModel):
    """Summary report from a scraper run."""
    total_documents: int = Field(default=0, ge=0)
    cities: list[ScraperCityReport]
    mode: str
    started_at: datetime
    completed_at: datetime
    overall_failures: list[str] = Field(default_factory=list)
```

---

## Docker Compose Configuration

> **Note:** The data scraper (`tools/scraper.py`) is NOT a Docker service. It is a standalone CLI tool that should be run manually before or after `docker-compose up` to pre-load data into ChromaDB. Example: `python tools/scraper.py --cities Toronto,Dubai,"Kuala Lumpur",Dhaka --mode initial --output-dir data/exports/`

```yaml
version: "3.9"

services:
  frontend:
    build:
      context: ./frontend
      dockerfile: Dockerfile
    ports:
      - "${FRONTEND_PORT:-3000}:80"
    depends_on:
      api:
        condition: service_healthy
    networks:
      - travel-planner-net
    restart: unless-stopped

  api:
    build:
      context: .
      dockerfile: Dockerfile
    ports:
      - "${API_PORT:-8000}:8000"
    volumes:
      - ./config.yaml:/app/config.yaml:ro
      - ./data:/app/data
      - model-cache:/app/models
    environment:
      - OLLAMA_BASE_URL=http://ollama:11434
      - POSTGRES_HOST=postgres
      - POSTGRES_PORT=5432
      - POSTGRES_DB=${POSTGRES_DB:-platform}
      - POSTGRES_USER=${POSTGRES_USER:-platform}
      - POSTGRES_PASSWORD=${POSTGRES_PASSWORD:-platform}
      - CHROMA_HOST=chromadb
      - CHROMA_PORT=8001
      - REDIS_URL=redis://redis:6379/0
      - AMADEUS_API_KEY=${AMADEUS_API_KEY:-}
      - AMADEUS_API_SECRET=${AMADEUS_API_SECRET:-}
      - HOTELS_API_KEY=${HOTELS_API_KEY:-}
      - GOOGLE_PLACES_API_KEY=${GOOGLE_PLACES_API_KEY:-}
      - OWM_API_KEY=${OWM_API_KEY:-}
      - LOG_LEVEL=${LOG_LEVEL:-INFO}
    depends_on:
      postgres:
        condition: service_healthy
      chromadb:
        condition: service_healthy
      redis:
        condition: service_healthy
      ollama:
        condition: service_healthy
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/api/health"]
      interval: 10s
      timeout: 5s
      retries: 5
      start_period: 30s
    networks:
      - travel-planner-net
    restart: unless-stopped

  postgres:
    image: postgres:16-alpine
    ports:
      - "${POSTGRES_PORT:-5432}:5432"
    environment:
      - POSTGRES_DB=${POSTGRES_DB:-platform}
      - POSTGRES_USER=${POSTGRES_USER:-platform}
      - POSTGRES_PASSWORD=${POSTGRES_PASSWORD:-platform}
    volumes:
      - pgdata:/var/lib/postgresql/data
      - ./migrations:/docker-entrypoint-initdb.d:ro
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U ${POSTGRES_USER:-platform} -d ${POSTGRES_DB:-platform}"]
      interval: 5s
      timeout: 5s
      retries: 5
    networks:
      - travel-planner-net
    restart: unless-stopped

  chromadb:
    image: chromadb/chroma:latest
    ports:
      - "${CHROMA_PORT:-8001}:8000"
    volumes:
      - chromadata:/chroma/chroma
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/api/v1/heartbeat"]
      interval: 10s
      timeout: 5s
      retries: 5
    networks:
      - travel-planner-net
    restart: unless-stopped

  redis:
    image: redis:7-alpine
    ports:
      - "${REDIS_PORT:-6379}:6379"
    volumes:
      - redisdata:/data
    command: redis-server --appendonly yes
    healthcheck:
      test: ["CMD", "redis-cli", "ping"]
      interval: 5s
      timeout: 3s
      retries: 5
    networks:
      - travel-planner-net
    restart: unless-stopped

  ollama:
    image: ollama/ollama:latest
    ports:
      - "${OLLAMA_PORT:-11434}:11434"
    volumes:
      - ollama-models:/root/.ollama
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:11434/api/tags"]
      interval: 10s
      timeout: 5s
      retries: 10
      start_period: 60s
    networks:
      - travel-planner-net
    restart: unless-stopped

volumes:
  pgdata:
  chromadata:
  redisdata:
  ollama-models:
  model-cache:

networks:
  travel-planner-net:
    driver: bridge
```

### .env File Template

```env
# Ports
FRONTEND_PORT=3000
API_PORT=8000
POSTGRES_PORT=5432
CHROMA_PORT=8001
REDIS_PORT=6379
OLLAMA_PORT=11434

# Database
POSTGRES_DB=platform
POSTGRES_USER=platform
POSTGRES_PASSWORD=platform

# External API Keys (leave empty to use mock providers)
AMADEUS_API_KEY=
AMADEUS_API_SECRET=
HOTELS_API_KEY=
GOOGLE_PLACES_API_KEY=
OWM_API_KEY=

# Application
LOG_LEVEL=INFO
```

---

## Data Scraper Design

### Data Sources Per City

| City | Cost-of-Living Source | Activities Source | Visa Source | Transport Source |
|---|---|---|---|---|
| Toronto | Numbeo, StatsCan | Google Places, TripAdvisor | IRCC (Canada) | TTC, Uber estimates |
| Dubai | Numbeo, CEIC | Google Places, VisitDubai | UAE ICA | RTA, Careem estimates |
| Kuala Lumpur | Numbeo, DOSM | Google Places, Tourism Malaysia | Malaysia Immigration | RapidKL, Grab estimates |
| Dhaka | Numbeo, BBS | Google Places, local guides | Bangladesh Immigration | Local taxi rates, Pathao |

### Document Schema Per Category

Each scraped document is stored as a ChromaDB document with the following metadata structure:

```python
# Document structure for ingestion
{
    "id": "{city}_{category}_{chunk_index}",
    "content": "Chunked text content (max 500 chars)",
    "metadata": {
        "city": "Toronto",
        "category": "cost_of_living",  # One of the 8 categories
        "subcategory": "accommodation",  # Optional subcategory
        "source_url": "https://...",
        "scraped_at": "2024-01-15T10:30:00Z",
        "currency": "USD",
        "confidence": "high",  # high | medium | low
    }
}
```

### Data Categories and Fields

| Category | Key Fields Collected |
|---|---|
| `cost_of_living` | Average meal costs (budget/mid/premium), grocery prices, utility costs, rent ranges |
| `activities` | Attraction names, entry fees, opening hours, ratings, categories, GPS coordinates |
| `visa_rules` | Visa types, requirements by nationality, processing times, fees, exemptions |
| `travel_tips` | Safety tips, cultural norms, best seasons, local customs, tipping practices |
| `transport` | Taxi base fare, per-km rate, bus/metro pass costs, rental car daily rates, airport transfer costs |
| `hotels` | Price ranges by star rating, popular areas, average nightly rates by season |
| `food_costs` | Street food costs, casual dining, fine dining, popular local dishes, dietary options |
| `weather` | Monthly avg temperatures, rainfall, humidity, best travel months, seasonal events |

### Chunking Strategy

1. Raw text is cleaned (HTML stripped, whitespace normalized)
2. Text is split into 500-character chunks with 50-character overlap (matching `RAGEngine` defaults)
3. Each chunk inherits the parent document's metadata
4. Chunks are embedded using `all-MiniLM-L6-v2` (384-dimensional vectors)
5. Chunks are stored in the appropriate ChromaDB collection based on category

### Metadata-Filtered Retrieval

Agents query ChromaDB with metadata filters to retrieve only relevant documents:

```python
# Budget_Agent retrieves cost-of-living data for specific cities
results = collection.query(
    query_embeddings=[query_embedding],
    n_results=5,
    where={"city": {"$in": ["Toronto", "Dubai"]}},
    where_document={"$contains": "accommodation"},
)

# Activities_Agent retrieves activities for a specific city and interest
results = collection.query(
    query_embeddings=[query_embedding],
    n_results=10,
    where={"$and": [{"city": "Dubai"}, {"category": "activities"}]},
)
```

---

## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system — essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

### Property 1: Budget allocation sums to total budget

*For any* valid TravelRequest with a positive budget, the BudgetAllocation produced by the Budget_Agent shall have category amounts (flights + accommodation + transport + activities + food + miscellaneous) that sum to the total budget within a tolerance of ±$0.01.

**Validates: Requirements 2.1, 7.6**

### Property 2: Miscellaneous buffer minimum

*For any* BudgetAllocation produced by the Budget_Agent, the miscellaneous category shall be at least 5% of the total budget.

**Validates: Requirements 2.5**

### Property 3: Per-person budget computation

*For any* TravelRequest where per_person_budget is specified, the computed total budget shall equal per_person_budget multiplied by the total number of travelers (adults + children).

**Validates: Requirements 1.5**

### Property 4: Input validation correctness

*For any* TravelRequest, the Planner_Agent validation shall accept the request if and only if it has a positive budget, at least one adult traveler, at least one destination, and start_date strictly before end_date. Invalid requests shall produce an error response identifying each invalid field.

**Validates: Requirements 1.1, 1.2, 10.4, 10.5**

### Property 5: Dual plan output structure

*For any* valid TravelRequest that completes processing, the Composer_Agent shall produce exactly two plans: one with plan_type "cost_optimized" and one with plan_type "experience_optimized". Each plan shall contain non-null flight_details, hotel_details, transport_mode, itinerary, cost_breakdown, total_cost, and confidence_score.

**Validates: Requirements 7.1, 7.2, 8.1**

### Property 6: Confidence score range

*For any* TravelPlan produced by the Composer_Agent, the confidence_score shall be a float in the range [0.0, 1.0].

**Validates: Requirements 7.4**

### Property 7: Plan budget adherence

*For any* TravelPlan produced by the Composer_Agent, the total_cost shall be within ±10% of the user-specified budget.

**Validates: Requirements 7.5, 2.4**

### Property 8: Cost breakdown consistency

*For any* TravelPlan, the sum of all fields in cost_breakdown (flights + accommodation + transport + activities + food + miscellaneous) shall equal the reported total_cost within a tolerance of ±$0.01.

**Validates: Requirements 7.6**

### Property 9: JSON round-trip serialization

*For any* valid DualPlanResponse, serializing to JSON via `model.model_dump_json()` and then deserializing via `DualPlanResponse.model_validate_json()` shall produce an equivalent object.

**Validates: Requirements 8.4**

### Property 10: RAG document ingestion round-trip

*For any* text document ingested into the RAG_Layer, retrieving the document by querying with its original content shall return chunks whose concatenated text contains the original content, and re-ingesting the retrieved text shall produce embedding vectors with cosine similarity > 0.95 to the original embeddings.

**Validates: Requirements 15.4**

### Property 11: Agent fallback resilience

*For any* agent (Flight, Hotel, Activities) that encounters an external API failure, the agent shall still produce a valid result using mock/cached data, and the result's data_source field shall be set to "mock".

**Validates: Requirements 13.1, 13.3, 3.4, 4.4, 6.7**

### Property 12: Itinerary day structure

*For any* DaySchedule in an ActivityResults itinerary, the day shall have exactly three time slots (morning, afternoon, evening), each containing an ActivityEntry with non-negative estimated_cost, positive duration_hours, and non-negative travel_time_minutes. Each day shall have a non-negative food_cost.

**Validates: Requirements 6.1, 6.3, 6.4**

### Property 13: Cost-optimized activities are cheaper

*For any* pair of ActivityResults (cost_optimized and experience_optimized) generated from the same TravelRequest, the total_activity_cost of the cost_optimized plan shall be less than or equal to the total_activity_cost of the experience_optimized plan.

**Validates: Requirements 6.5, 6.6**

### Property 14: Transport cost scales with travelers

*For any* TransportResults computed for N travelers using per-person transport modes (public_transport), the total_cost shall be proportional to N. Specifically, computing transport for 2N travelers shall produce a total_cost for per-person modes that is approximately 2× the cost for N travelers.

**Validates: Requirements 5.6**

### Property 15: Scraper refresh idempotence

*For any* city and data category, running the Data_Scraper in "refresh" mode shall not increase the total document count for that city/category combination in ChromaDB. The count after refresh shall equal the count after the initial ingestion.

**Validates: Requirements 17.5**

### Property 16: Mock provider schema conformance

*For any* MockProvider, the data it returns shall pass the same Pydantic model validation as data from the corresponding real API integration (FlightResults, HotelResults, ActivityResults).

**Validates: Requirements 19.10**

### Property 17: Agent output data completeness

*For any* FlightOption returned by the Flight_Agent, all required fields (airline, departure_time, arrival_time, price, stops) shall be non-null. *For any* HotelOption, all required fields (name, star_rating, price_per_night, total_cost, location) shall be non-null. *For any* TransportOption, all required fields (city, mode, estimated_daily_cost, total_cost, convenience_rating, airport_transfer_cost) shall be non-null.

**Validates: Requirements 3.3, 4.3, 5.5, 6.3**

### Property 18: Scraper report completeness

*For any* Data_Scraper execution, the ScraperReport shall list every requested city, and for each city the report shall include the count of documents ingested and any failures encountered. The sum of documents_ingested across all cities shall equal total_documents.

**Validates: Requirements 17.2, 17.7**

### Property 19: Budget infeasibility detection

*For any* valid TravelRequest where the total budget is less than the minimum viable cost (cheapest flights + cheapest hotels + minimal transport + minimal food), the Budget_Agent shall return a BudgetAllocation with `feasible=False` and a non-null `infeasibility_report` containing a `minimum_viable_cost` greater than the budget, a `minimum_breakdown` with non-negative values for each category, and at least one suggestion.

**Validates: Requirements 2.1, 2.3**

### Property 20: Budget infeasibility short-circuit

*For any* valid TravelRequest that produces a BudgetAllocation with `feasible=False`, the Planner_Agent shall return a DualPlanResponse with `status="budget_infeasible"` without invoking Flight_Agent, Hotel_Agent, Transport_Agent, Activities_Agent, or Composer_Agent.

**Validates: Requirements 2.1, 10.5**

### Property 21: DualPlanResponse status-field consistency

*For any* DualPlanResponse, if `status="success"` then both `cost_optimized` and `experience_optimized` shall be non-null. If `status="budget_infeasible"` then `infeasibility_report` shall be non-null. If `status="partial"` then at least one plan shall be non-null and `warnings` shall be non-empty.

**Validates: Requirements 7.1, 8.1, 8.3**

### Property 22: Fallback data file schema conformance

*For any* JSON file produced by the Fallback_Data_Scraper at `data/fallback/{city}/{category}.json`, the file contents shall pass Pydantic model validation for the corresponding Mock_Provider schema (FlightResults, HotelResults, or ActivityResults).

**Validates: Requirements 20.10**

### Property 23: Session record completeness

*For any* completed travel planning session, the Session_Record published to the Redis pub/sub channel shall contain non-null values for: session_id, request_json (the original TravelRequest), response_json (the DualPlanResponse), created_at, and elapsed_seconds. The agent_outputs_json shall contain keys for budget_allocation, flight_results, hotel_results, transport_results, and activity_results.

**Validates: Requirements 21.1, 21.2**

### Property 24: Feedback rating range validation

*For any* feedback request submitted to POST /api/feedback, the system shall accept ratings in the integer range [1, 5] and reject ratings outside this range with an HTTP 400 response.

**Validates: Requirements 22.2, 22.4**

---

## Error Handling

### Error Categories

| Category | HTTP Status | Example | Handling Strategy |
|---|---|---|---|
| Validation Error | 400 | Missing budget, invalid dates | Return descriptive error per field via Pydantic ValidationError |
| Budget Infeasible | 200 | Budget $500 for 7-day Dubai trip | Return DualPlanResponse with status="budget_infeasible" and infeasibility_report (not 400, since the request is valid — the budget just can't cover the trip) |
| External API Failure | N/A (internal) | Amadeus timeout, 429 rate limit | Retry with exponential backoff (max 3), then fallback to mock |
| LLM Failure | 500 | Ollama connection refused | Retry once, then return error with partial results if available |
| RAG Retrieval Failure | N/A (internal) | ChromaDB unavailable | Continue without RAG context, reduce confidence score |
| Budget Overrun | N/A (internal) | Plan exceeds budget by >10% | Trigger rebalancing (max 3 iterations), then return partial plan with warnings |
| Timeout | 504 | Plan generation exceeds 15s | Return partial results with timeout indicator |
| Internal Error | 500 | Unexpected exception | Log full traceback, return generic error message |

### Retry Strategy

```python
RETRY_CONFIG = {
    "max_retries": 3,
    "backoff_base_ms": 500,
    "backoff_multiplier": 2.0,
    "backoff_max_ms": 5000,
    "retryable_status_codes": [429, 500, 502, 503, 504],
}

async def retry_with_backoff(func, *args, **kwargs):
    for attempt in range(RETRY_CONFIG["max_retries"] + 1):
        try:
            return await func(*args, **kwargs)
        except RetryableError as e:
            if attempt == RETRY_CONFIG["max_retries"]:
                raise
            wait_ms = min(
                RETRY_CONFIG["backoff_base_ms"] * (RETRY_CONFIG["backoff_multiplier"] ** attempt),
                RETRY_CONFIG["backoff_max_ms"],
            )
            await asyncio.sleep(wait_ms / 1000)
```

### Graceful Degradation

When components fail, the system degrades gracefully:

1. **API failure** → Mock data (flagged in output, confidence reduced by 0.1 per source)
2. **RAG failure** → Continue without contextual data (confidence reduced by 0.05)
3. **LLM failure** → Return error (cannot generate plans without LLM reasoning)
4. **Redis failure** → Skip caching, proceed with direct API calls
5. **PostgreSQL failure** → Skip memory persistence, proceed with stateless operation

---

## Testing Strategy

### Dual Testing Approach

The testing strategy combines unit tests for specific examples and edge cases with property-based tests for universal correctness guarantees. Both are complementary and necessary.

### Unit Tests

Unit tests verify specific examples, integration points, and edge cases:

- Validation of specific valid/invalid TravelRequest examples
- API endpoint response codes for known inputs
- Mock provider data format verification
- Scraper error handling for specific failure scenarios
- Frontend component rendering with known props

### Property-Based Tests

Property-based tests verify universal properties across randomly generated inputs. The project uses `hypothesis` (already in `requirements.txt`) as the property-based testing library.

**Configuration:**
- Minimum 100 iterations per property test (`@settings(max_examples=100)`)
- Each test is tagged with a comment referencing the design property
- Tag format: `# Feature: ai-travel-planner, Property {N}: {title}`

**Property Test Mapping:**

| Property | Test File | Description |
|---|---|---|
| Property 1 | `tests/property/test_budget.py` | Budget allocation sum invariant |
| Property 2 | `tests/property/test_budget.py` | Miscellaneous buffer minimum |
| Property 3 | `tests/property/test_validation.py` | Per-person budget computation |
| Property 4 | `tests/property/test_validation.py` | Input validation correctness |
| Property 5 | `tests/property/test_composer.py` | Dual plan output structure |
| Property 6 | `tests/property/test_composer.py` | Confidence score range |
| Property 7 | `tests/property/test_composer.py` | Plan budget adherence |
| Property 8 | `tests/property/test_composer.py` | Cost breakdown consistency |
| Property 9 | `tests/property/test_serialization.py` | JSON round-trip |
| Property 10 | `tests/property/test_rag.py` | RAG ingestion round-trip |
| Property 11 | `tests/property/test_resilience.py` | Agent fallback resilience |
| Property 12 | `tests/property/test_activities.py` | Itinerary day structure |
| Property 13 | `tests/property/test_activities.py` | Cost-optimized cheaper than experience |
| Property 14 | `tests/property/test_transport.py` | Transport cost scales with travelers |
| Property 15 | `tests/property/test_scraper.py` | Scraper refresh idempotence |
| Property 16 | `tests/property/test_mock_providers.py` | Mock provider schema conformance |
| Property 17 | `tests/property/test_data_completeness.py` | Agent output data completeness |
| Property 18 | `tests/property/test_scraper.py` | Scraper report completeness |
| Property 19 | `tests/property/test_budget.py` | Budget infeasibility detection |
| Property 20 | `tests/property/test_planner.py` | Budget infeasibility short-circuit |
| Property 21 | `tests/property/test_serialization.py` | DualPlanResponse status-field consistency |
| Property 22 | `tests/property/test_fallback_scraper.py` | Fallback data file schema conformance |
| Property 23 | `tests/property/test_session_pipeline.py` | Session record completeness |
| Property 24 | `tests/property/test_feedback.py` | Feedback rating range validation |

**Example Property Test:**

```python
# tests/property/test_budget.py
from hypothesis import given, settings
from hypothesis import strategies as st

# Feature: ai-travel-planner, Property 1: Budget allocation sums to total budget
@given(total_budget=st.floats(min_value=100.0, max_value=1_000_000.0, allow_nan=False, allow_infinity=False))
@settings(max_examples=100)
def test_budget_allocation_sum_equals_total(total_budget: float):
    allocation = allocate_budget_deterministic(total_budget)
    category_sum = (
        allocation.flights + allocation.accommodation + allocation.transport
        + allocation.activities + allocation.food + allocation.miscellaneous
    )
    assert abs(category_sum - allocation.total_budget) < 0.01

# Feature: ai-travel-planner, Property 2: Miscellaneous buffer minimum
@given(total_budget=st.floats(min_value=100.0, max_value=1_000_000.0, allow_nan=False, allow_infinity=False))
@settings(max_examples=100)
def test_miscellaneous_buffer_minimum(total_budget: float):
    allocation = allocate_budget_deterministic(total_budget)
    assert allocation.miscellaneous >= total_budget * 0.05 - 0.01
```

**Example Round-Trip Property Test:**

```python
# tests/property/test_serialization.py
from hypothesis import given, settings
from hypothesis import strategies as st

# Feature: ai-travel-planner, Property 9: JSON round-trip serialization
@given(data=st.from_type(DualPlanResponse))
@settings(max_examples=100)
def test_json_round_trip(data: DualPlanResponse):
    json_str = data.model_dump_json()
    restored = DualPlanResponse.model_validate_json(json_str)
    assert restored == data
```

### Test Execution

- Unit tests: `pytest tests/unit/ -v`
- Property tests: `pytest tests/property/ -v`
- All tests: `pytest tests/ -v`
- Property tests use `--run` flag for CI (no watch mode)

---

## Fallback Data Scraper Design

The fallback data scraper is a standalone CLI tool at `tools/fallback_scraper.py`, separate from the RAG scraper (`tools/scraper.py`). Its purpose is to pre-scrape real travel data from external APIs and store it as local JSON files that Mock_Providers load at runtime.

### Design Rationale

Hotel details, flight routes, activity listings, transport costs, and food costs for a given city are historically stable — rates may vary 10-20% seasonally, but the data is "good enough" for demo/fallback scenarios. By pre-scraping this data periodically (e.g., monthly), Mock_Providers serve realistic data without requiring live API access.

### CLI Interface

```bash
python tools/fallback_scraper.py --cities Toronto,Dubai,"Kuala Lumpur",Dhaka \
    --categories flights,hotels,activities,transport,food_costs \
    --output-dir data/fallback/
```

### Output Directory Structure

```
data/fallback/
├── toronto/
│   ├── flights.json
│   ├── hotels.json
│   ├── activities.json
│   ├── transport.json
│   └── food_costs.json
├── dubai/
│   ├── flights.json
│   ├── hotels.json
│   ├── activities.json
│   ├── transport.json
│   └── food_costs.json
├── kuala-lumpur/
│   ├── flights.json
│   ├── hotels.json
│   ├── activities.json
│   ├── transport.json
│   └── food_costs.json
├── dhaka/
│   ├── flights.json
│   ├── hotels.json
│   ├── activities.json
│   ├── transport.json
│   └── food_costs.json
└── scrape_summary.csv
```

### Scraper Data Flow

```mermaid
sequenceDiagram
    participant OP as Operator
    participant CLI as tools/fallback_scraper.py
    participant AMADEUS as Amadeus API
    participant HOTELS_API as Hotels API
    participant GPLACES as Google Places API
    participant FS as Filesystem (data/fallback/)

    OP->>CLI: python tools/fallback_scraper.py --cities ... --output-dir data/fallback/

    loop For each city
        loop For each category
            CLI->>CLI: Check API key availability
            alt API key available
                alt category == flights
                    CLI->>AMADEUS: Fetch flight data for city
                    AMADEUS-->>CLI: Flight results
                else category == hotels
                    CLI->>HOTELS_API: Fetch hotel data for city
                    HOTELS_API-->>CLI: Hotel results
                else category == activities
                    CLI->>GPLACES: Fetch activity data for city
                    GPLACES-->>CLI: Activity results
                else category == transport or food_costs
                    CLI->>CLI: Use seed data generators
                end
                CLI->>CLI: Normalize to Pydantic schema
                CLI->>FS: Write data/fallback/{city}/{category}.json
            else API key not available
                CLI->>CLI: Log warning, skip category
            end
        end
    end

    CLI->>FS: Write data/fallback/scrape_summary.csv
    CLI->>OP: Print summary to stdout
```

### MockProvider Integration

Mock_Providers load data from `data/fallback/{city}/{category}.json` at runtime:

```python
class MockFlightProvider(BaseFlightProvider):
    FALLBACK_DIR = Path("data/fallback")

    async def search_flights(self, origin: str, destination: str, **kwargs) -> FlightResults:
        city_dir = self._normalize_city(destination)
        fallback_path = self.FALLBACK_DIR / city_dir / "flights.json"
        if fallback_path.exists():
            data = json.loads(fallback_path.read_text())
            return FlightResults.model_validate(data)
        # Fall back to hardcoded minimal data if file missing
        return self._hardcoded_fallback(origin, destination)

    def _normalize_city(self, city: str) -> str:
        return city.lower().replace(" ", "-")
```

The same pattern applies to `MockHotelProvider`, `MockActivityProvider`, etc.

---

## Data Pipeline Architecture

The data pipeline captures all system interactions during travel planning sessions for future AI/ML model training. It uses a Redis pub/sub pattern with a background consumer that persists records to PostgreSQL.

### SessionRecord Model

```python
class APIInteraction(BaseModel):
    """A single external API request/response pair."""
    provider: str = Field(..., description="amadeus | hotels | google_places | openweathermap")
    endpoint: str
    request_params: dict
    response_status: int
    response_data: dict
    elapsed_ms: float

class AgentOutputs(BaseModel):
    """Intermediate outputs from all agents."""
    budget_allocation: Optional[dict] = None
    flight_results: Optional[dict] = None
    hotel_results: Optional[dict] = None
    transport_results: Optional[dict] = None
    activity_results: Optional[dict] = None

class SessionRecord(BaseModel):
    """Complete record of a travel planning session."""
    session_id: str = Field(..., description="Unique session identifier (UUID)")
    user_id: Optional[str] = Field(None, description="Optional user identifier")
    request_json: dict = Field(..., description="The original TravelRequest as dict")
    api_interactions: list[APIInteraction] = Field(default_factory=list)
    agent_outputs: AgentOutputs = Field(default_factory=AgentOutputs)
    response_json: dict = Field(..., description="The final DualPlanResponse as dict")
    feedback_rating: Optional[int] = Field(None, ge=1, le=5)
    feedback_comment: Optional[str] = None
    created_at: datetime = Field(default_factory=datetime.utcnow)
    elapsed_seconds: float = Field(..., ge=0)
```

### FeedbackRequest Model

```python
class FeedbackRequest(BaseModel):
    """User feedback on a generated plan."""
    session_id: str = Field(..., min_length=1)
    rating: int = Field(..., ge=1, le=5, description="Star rating 1-5")
    comment: Optional[str] = Field(None, max_length=2000)
```

### Redis Pub/Sub Channel Design

- Channel name: `travel_planner:sessions`
- Message format: JSON-serialized `SessionRecord`
- Publisher: The FastAPI plan endpoint, after returning the response to the user
- Subscriber: A background asyncio task running within the API service process

### Consumer Service Design

The consumer runs as a background asyncio task within the FastAPI application (not a separate container). It is started during the FastAPI lifespan and subscribes to the Redis pub/sub channel:

```python
async def session_consumer(redis_client, db_pool):
    """Background task that consumes SessionRecords from Redis pub/sub and writes to PostgreSQL."""
    pubsub = redis_client.pubsub()
    await pubsub.subscribe("travel_planner:sessions")
    async for message in pubsub.listen():
        if message["type"] == "message":
            try:
                record = SessionRecord.model_validate_json(message["data"])
                await write_session_record(db_pool, record)
            except Exception as e:
                logger.error(f"Failed to persist session {message.get('data', '')[:50]}: {e}")
                # Retry up to 3 times with exponential backoff
                await retry_write(db_pool, message["data"], max_retries=3)
```

### PostgreSQL session_records Table Schema

```sql
CREATE TABLE IF NOT EXISTS session_records (
    session_id      VARCHAR(64) PRIMARY KEY,
    user_id         VARCHAR(64),
    request_json    JSONB NOT NULL,
    api_interactions_json JSONB DEFAULT '[]',
    agent_outputs_json    JSONB DEFAULT '{}',
    response_json   JSONB NOT NULL,
    feedback_rating SMALLINT CHECK (feedback_rating BETWEEN 1 AND 5),
    feedback_comment TEXT,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    elapsed_seconds FLOAT NOT NULL DEFAULT 0
);

CREATE INDEX idx_session_records_user_id ON session_records(user_id);
CREATE INDEX idx_session_records_created_at ON session_records(created_at);
CREATE INDEX idx_session_records_feedback ON session_records(feedback_rating) WHERE feedback_rating IS NOT NULL;
```

### Feedback Endpoint Design

```
POST /api/feedback
Content-Type: application/json

{
    "session_id": "abc-123-def",
    "rating": 4,
    "comment": "Great plans, but hotel options could be better"
}

Response 200: { "status": "ok", "message": "Feedback recorded" }
Response 400: { "detail": "Rating must be between 1 and 5" }
Response 404: { "detail": "Session abc-123-def not found" }
```

### Data Pipeline Sequence Diagram

```mermaid
sequenceDiagram
    actor User
    participant FE as React Frontend
    participant API as FastAPI Gateway
    participant PL as Planner_Agent
    participant REDIS_PS as Redis Pub/Sub
    participant CONSUMER as Session Consumer<br/>(Background Task)
    participant PG as PostgreSQL

    User->>FE: Submit travel request
    FE->>API: POST /api/plan
    API->>PL: generate_plan(request)
    Note over API: Collect API interactions<br/>and agent outputs during processing
    PL-->>API: DualPlanResponse
    API-->>FE: HTTP 200 + plans
    FE-->>User: Display plans

    API->>API: Build SessionRecord
    API->>REDIS_PS: PUBLISH travel_planner:sessions (SessionRecord JSON)
    Note over API: Non-blocking, fire-and-forget

    REDIS_PS->>CONSUMER: Message received
    CONSUMER->>PG: INSERT INTO session_records
    Note over CONSUMER: Retry up to 3x on failure

    User->>FE: Rate plan (1-5 stars)
    FE->>API: POST /api/feedback { session_id, rating, comment }
    API->>PG: UPDATE session_records SET feedback_rating, feedback_comment
    API-->>FE: HTTP 200 { status: "ok" }
    FE-->>User: Show confirmation
```

### Data Pipeline Architecture Diagram

```mermaid
flowchart LR
    subgraph "API Service"
        PLAN_EP["POST /api/plan"]
        FEEDBACK_EP["POST /api/feedback"]
        PUBLISHER["Session Publisher"]
        CONSUMER["Session Consumer<br/>(Background Task)"]
    end

    subgraph "Message Broker"
        REDIS_CH["Redis Pub/Sub<br/>travel_planner:sessions"]
    end

    subgraph "Storage"
        PG_TABLE["PostgreSQL<br/>session_records table"]
    end

    subgraph "Future Extension"
        ML["ML Training Pipeline<br/>(reads from session_records)"]
    end

    PLAN_EP --> PUBLISHER
    PUBLISHER --> REDIS_CH
    REDIS_CH --> CONSUMER
    CONSUMER --> PG_TABLE
    FEEDBACK_EP --> PG_TABLE
    PG_TABLE -.->|"future"| ML
```

### Docker Compose Note

The session consumer runs as a background asyncio task within the API service container — no additional container is needed. It is started during the FastAPI lifespan event:

```python
@asynccontextmanager
async def lifespan(app: FastAPI):
    # ... existing startup (Redis, ChromaDB, Ollama connections)
    consumer_task = asyncio.create_task(session_consumer(redis_client, db_pool))
    yield
    consumer_task.cancel()
```

---

## Sample Plan Outputs

The following examples illustrate the expected JSON output structure for different scenarios. These serve as reference implementations for the Composer_Agent and as test fixtures for validation.

### Example 1: 3-Day Family Trip to Dubai (Budget: $3,000)

**Request:**
- Family of 4 (2 adults, 2 children)
- Destinations: Dubai
- Dates: 2026-06-15 to 2026-06-18 (3 days)
- Interests: adventure, family, shopping
- Budget: $3,000 USD

**Response:**

```json
{
  "status": "success",
  "request_id": "req-dubai-family-001",
  "generated_at": "2026-05-01T14:30:00Z",
  "warnings": [],
  "cost_optimized": {
    "plan_type": "cost_optimized",
    "total_cost": 2890.00,
    "currency": "USD",
    "cost_breakdown": {
      "flights": 1120.00,
      "accommodation": 540.00,
      "transport": 150.00,
      "activities": 280.00,
      "food": 450.00,
      "miscellaneous": 350.00
    },
    "flight_details": [
      {
        "airline": "FlyDubai",
        "departure_time": "2026-06-15T06:30:00Z",
        "arrival_time": "2026-06-15T14:45:00Z",
        "price": 280.00,
        "currency": "USD",
        "stops": 1,
        "duration_minutes": 495,
        "booking_url": null,
        "data_source": "mock"
      },
      {
        "airline": "FlyDubai",
        "departure_time": "2026-06-18T22:00:00Z",
        "arrival_time": "2026-06-19T06:15:00Z",
        "price": 280.00,
        "currency": "USD",
        "stops": 1,
        "duration_minutes": 495,
        "booking_url": null,
        "data_source": "mock"
      }
    ],
    "hotel_details": [
      {
        "name": "Rove Downtown Dubai",
        "star_rating": 3,
        "price_per_night": 90.00,
        "total_cost": 270.00,
        "currency": "USD",
        "location": "Downtown Dubai",
        "amenities": ["wifi", "pool", "breakfast"],
        "booking_url": null,
        "data_source": "mock"
      },
      {
        "name": "Rove Downtown Dubai",
        "star_rating": 3,
        "price_per_night": 90.00,
        "total_cost": 270.00,
        "currency": "USD",
        "location": "Downtown Dubai",
        "amenities": ["wifi", "pool", "breakfast"],
        "booking_url": null,
        "data_source": "mock"
      }
    ],
    "transport_mode": "public_transport",
    "transport_cost": 150.00,
    "itinerary": [
      {
        "day": 1,
        "city": "Dubai",
        "date": "2026-06-15",
        "morning": {
          "name": "Dubai Museum (Al Fahidi Fort)",
          "estimated_cost": 5.00,
          "duration_hours": 2.0,
          "travel_time_minutes": 20,
          "category": "history",
          "data_source": "mock"
        },
        "afternoon": {
          "name": "Dubai Mall & Aquarium (free viewing)",
          "estimated_cost": 0.00,
          "duration_hours": 3.0,
          "travel_time_minutes": 25,
          "category": "shopping",
          "data_source": "mock"
        },
        "evening": {
          "name": "Dubai Fountain Show (free)",
          "estimated_cost": 0.00,
          "duration_hours": 1.5,
          "travel_time_minutes": 5,
          "category": "family",
          "data_source": "mock"
        },
        "food_cost": 50.00
      },
      {
        "day": 2,
        "city": "Dubai",
        "date": "2026-06-16",
        "morning": {
          "name": "Jumeirah Beach (public section)",
          "estimated_cost": 0.00,
          "duration_hours": 3.0,
          "travel_time_minutes": 30,
          "category": "adventure",
          "data_source": "mock"
        },
        "afternoon": {
          "name": "Global Village",
          "estimated_cost": 20.00,
          "duration_hours": 3.5,
          "travel_time_minutes": 35,
          "category": "family",
          "data_source": "mock"
        },
        "evening": {
          "name": "Al Seef Heritage District walk",
          "estimated_cost": 0.00,
          "duration_hours": 2.0,
          "travel_time_minutes": 20,
          "category": "history",
          "data_source": "mock"
        },
        "food_cost": 50.00
      },
      {
        "day": 3,
        "city": "Dubai",
        "date": "2026-06-17",
        "morning": {
          "name": "Dubai Creek Abra Ride",
          "estimated_cost": 2.00,
          "duration_hours": 1.5,
          "travel_time_minutes": 15,
          "category": "adventure",
          "data_source": "mock"
        },
        "afternoon": {
          "name": "Ibn Battuta Mall",
          "estimated_cost": 0.00,
          "duration_hours": 2.5,
          "travel_time_minutes": 30,
          "category": "shopping",
          "data_source": "mock"
        },
        "evening": {
          "name": "Deira Night Souk",
          "estimated_cost": 0.00,
          "duration_hours": 2.0,
          "travel_time_minutes": 20,
          "category": "shopping",
          "data_source": "mock"
        },
        "food_cost": 50.00
      }
    ],
    "confidence_score": 0.82,
    "data_sources": ["mock"]
  },
  "experience_optimized": {
    "plan_type": "experience_optimized",
    "total_cost": 2980.00,
    "currency": "USD",
    "cost_breakdown": {
      "flights": 1400.00,
      "accommodation": 720.00,
      "transport": 200.00,
      "activities": 310.00,
      "food": 200.00,
      "miscellaneous": 150.00
    },
    "flight_details": [
      {
        "airline": "Emirates",
        "departure_time": "2026-06-15T08:00:00Z",
        "arrival_time": "2026-06-15T14:30:00Z",
        "price": 350.00,
        "currency": "USD",
        "stops": 0,
        "duration_minutes": 390,
        "booking_url": null,
        "data_source": "mock"
      },
      {
        "airline": "Emirates",
        "departure_time": "2026-06-18T20:00:00Z",
        "arrival_time": "2026-06-19T02:30:00Z",
        "price": 350.00,
        "currency": "USD",
        "stops": 0,
        "duration_minutes": 390,
        "booking_url": null,
        "data_source": "mock"
      }
    ],
    "hotel_details": [
      {
        "name": "Atlantis The Palm",
        "star_rating": 5,
        "price_per_night": 240.00,
        "total_cost": 720.00,
        "currency": "USD",
        "location": "Palm Jumeirah",
        "amenities": ["wifi", "pool", "spa", "waterpark", "breakfast", "beach"],
        "booking_url": null,
        "data_source": "mock"
      }
    ],
    "transport_mode": "taxi",
    "transport_cost": 200.00,
    "itinerary": [
      {
        "day": 1,
        "city": "Dubai",
        "date": "2026-06-15",
        "morning": {
          "name": "Atlantis Aquaventure Waterpark",
          "estimated_cost": 80.00,
          "duration_hours": 3.0,
          "travel_time_minutes": 5,
          "category": "adventure",
          "data_source": "mock"
        },
        "afternoon": {
          "name": "The Lost Chambers Aquarium",
          "estimated_cost": 30.00,
          "duration_hours": 2.0,
          "travel_time_minutes": 5,
          "category": "family",
          "data_source": "mock"
        },
        "evening": {
          "name": "Dhow Cruise Dinner (Marina)",
          "estimated_cost": 0.00,
          "duration_hours": 2.5,
          "travel_time_minutes": 25,
          "category": "family",
          "data_source": "mock"
        },
        "food_cost": 70.00
      },
      {
        "day": 2,
        "city": "Dubai",
        "date": "2026-06-16",
        "morning": {
          "name": "Desert Safari with Dune Bashing",
          "estimated_cost": 60.00,
          "duration_hours": 4.0,
          "travel_time_minutes": 45,
          "category": "adventure",
          "data_source": "mock"
        },
        "afternoon": {
          "name": "Dubai Mall VR Park",
          "estimated_cost": 40.00,
          "duration_hours": 2.5,
          "travel_time_minutes": 30,
          "category": "family",
          "data_source": "mock"
        },
        "evening": {
          "name": "At.mosphere Burj Khalifa Dinner",
          "estimated_cost": 0.00,
          "duration_hours": 2.0,
          "travel_time_minutes": 15,
          "category": "shopping",
          "data_source": "mock"
        },
        "food_cost": 90.00
      },
      {
        "day": 3,
        "city": "Dubai",
        "date": "2026-06-17",
        "morning": {
          "name": "Burj Khalifa At The Top (124th floor)",
          "estimated_cost": 45.00,
          "duration_hours": 2.0,
          "travel_time_minutes": 20,
          "category": "adventure",
          "data_source": "mock"
        },
        "afternoon": {
          "name": "Gold Souk & Spice Souk guided tour",
          "estimated_cost": 25.00,
          "duration_hours": 2.5,
          "travel_time_minutes": 25,
          "category": "shopping",
          "data_source": "mock"
        },
        "evening": {
          "name": "La Perle by Dragone Show",
          "estimated_cost": 30.00,
          "duration_hours": 2.0,
          "travel_time_minutes": 20,
          "category": "family",
          "data_source": "mock"
        },
        "food_cost": 40.00
      }
    ],
    "confidence_score": 0.78,
    "data_sources": ["mock"]
  },
  "infeasibility_report": null
}
```


### Example 2: 7-Day Multi-City Trip to Istanbul + Cappadocia (Budget: $2,500)

**Request:**
- 2 adults, 1 child
- Destinations: Istanbul, Cappadocia
- Dates: 2026-06-01 to 2026-06-08 (7 days)
- Interests: history, nature, adventure
- Budget: $2,500 USD

**Response:**

```json
{
  "status": "success",
  "request_id": "req-turkey-multi-002",
  "generated_at": "2026-05-01T15:00:00Z",
  "warnings": [],
  "cost_optimized": {
    "plan_type": "cost_optimized",
    "total_cost": 2420.00,
    "currency": "USD",
    "cost_breakdown": {
      "flights": 780.00,
      "accommodation": 560.00,
      "transport": 180.00,
      "activities": 250.00,
      "food": 420.00,
      "miscellaneous": 230.00
    },
    "flight_details": [
      {
        "airline": "Pegasus Airlines",
        "departure_time": "2026-06-01T05:30:00Z",
        "arrival_time": "2026-06-01T11:00:00Z",
        "price": 180.00,
        "currency": "USD",
        "stops": 1,
        "duration_minutes": 330,
        "booking_url": null,
        "data_source": "mock"
      },
      {
        "airline": "Turkish Airlines (Domestic)",
        "departure_time": "2026-06-05T08:00:00Z",
        "arrival_time": "2026-06-05T09:30:00Z",
        "price": 60.00,
        "currency": "USD",
        "stops": 0,
        "duration_minutes": 90,
        "booking_url": null,
        "data_source": "mock"
      },
      {
        "airline": "Pegasus Airlines",
        "departure_time": "2026-06-08T16:00:00Z",
        "arrival_time": "2026-06-08T22:30:00Z",
        "price": 180.00,
        "currency": "USD",
        "stops": 1,
        "duration_minutes": 390,
        "booking_url": null,
        "data_source": "mock"
      }
    ],
    "hotel_details": [
      {
        "name": "Sultanahmet Budget Hotel",
        "star_rating": 3,
        "price_per_night": 55.00,
        "total_cost": 220.00,
        "currency": "USD",
        "location": "Sultanahmet, Istanbul",
        "amenities": ["wifi", "breakfast"],
        "booking_url": null,
        "data_source": "mock"
      },
      {
        "name": "Cappadocia Cave Hostel",
        "star_rating": 3,
        "price_per_night": 45.00,
        "total_cost": 135.00,
        "currency": "USD",
        "location": "Göreme, Cappadocia",
        "amenities": ["wifi", "breakfast", "terrace"],
        "booking_url": null,
        "data_source": "mock"
      }
    ],
    "transport_mode": "public_transport",
    "transport_cost": 180.00,
    "itinerary": [
      {
        "day": 1,
        "city": "Istanbul",
        "date": "2026-06-01",
        "morning": {
          "name": "Hagia Sophia",
          "estimated_cost": 15.00,
          "duration_hours": 2.0,
          "travel_time_minutes": 15,
          "category": "history",
          "data_source": "mock"
        },
        "afternoon": {
          "name": "Blue Mosque (free entry)",
          "estimated_cost": 0.00,
          "duration_hours": 1.5,
          "travel_time_minutes": 5,
          "category": "history",
          "data_source": "mock"
        },
        "evening": {
          "name": "Sultanahmet Square walk",
          "estimated_cost": 0.00,
          "duration_hours": 2.0,
          "travel_time_minutes": 5,
          "category": "history",
          "data_source": "mock"
        },
        "food_cost": 30.00
      },
      {
        "day": 2,
        "city": "Istanbul",
        "date": "2026-06-02",
        "morning": {
          "name": "Topkapi Palace",
          "estimated_cost": 20.00,
          "duration_hours": 3.0,
          "travel_time_minutes": 10,
          "category": "history",
          "data_source": "mock"
        },
        "afternoon": {
          "name": "Grand Bazaar",
          "estimated_cost": 0.00,
          "duration_hours": 2.5,
          "travel_time_minutes": 15,
          "category": "history",
          "data_source": "mock"
        },
        "evening": {
          "name": "Galata Bridge sunset walk",
          "estimated_cost": 0.00,
          "duration_hours": 1.5,
          "travel_time_minutes": 20,
          "category": "nature",
          "data_source": "mock"
        },
        "food_cost": 30.00
      },
      {
        "day": 3,
        "city": "Istanbul",
        "date": "2026-06-03",
        "morning": {
          "name": "Basilica Cistern",
          "estimated_cost": 15.00,
          "duration_hours": 1.5,
          "travel_time_minutes": 10,
          "category": "history",
          "data_source": "mock"
        },
        "afternoon": {
          "name": "Bosphorus public ferry ride",
          "estimated_cost": 3.00,
          "duration_hours": 2.0,
          "travel_time_minutes": 20,
          "category": "nature",
          "data_source": "mock"
        },
        "evening": {
          "name": "Istiklal Avenue & Taksim Square",
          "estimated_cost": 0.00,
          "duration_hours": 2.0,
          "travel_time_minutes": 25,
          "category": "history",
          "data_source": "mock"
        },
        "food_cost": 30.00
      },
      {
        "day": 4,
        "city": "Istanbul",
        "date": "2026-06-04",
        "morning": {
          "name": "Dolmabahçe Palace",
          "estimated_cost": 12.00,
          "duration_hours": 2.5,
          "travel_time_minutes": 20,
          "category": "history",
          "data_source": "mock"
        },
        "afternoon": {
          "name": "Princes' Islands ferry (Büyükada)",
          "estimated_cost": 5.00,
          "duration_hours": 4.0,
          "travel_time_minutes": 60,
          "category": "nature",
          "data_source": "mock"
        },
        "evening": {
          "name": "Kadıköy food market walk",
          "estimated_cost": 0.00,
          "duration_hours": 2.0,
          "travel_time_minutes": 30,
          "category": "nature",
          "data_source": "mock"
        },
        "food_cost": 30.00
      },
      {
        "day": 5,
        "city": "Cappadocia",
        "date": "2026-06-05",
        "morning": {
          "name": "Göreme Open Air Museum",
          "estimated_cost": 15.00,
          "duration_hours": 2.5,
          "travel_time_minutes": 10,
          "category": "history",
          "data_source": "mock"
        },
        "afternoon": {
          "name": "Rose Valley hike",
          "estimated_cost": 0.00,
          "duration_hours": 3.0,
          "travel_time_minutes": 15,
          "category": "nature",
          "data_source": "mock"
        },
        "evening": {
          "name": "Sunset at Göreme viewpoint",
          "estimated_cost": 0.00,
          "duration_hours": 1.5,
          "travel_time_minutes": 10,
          "category": "nature",
          "data_source": "mock"
        },
        "food_cost": 25.00
      },
      {
        "day": 6,
        "city": "Cappadocia",
        "date": "2026-06-06",
        "morning": {
          "name": "Derinkuyu Underground City",
          "estimated_cost": 10.00,
          "duration_hours": 2.0,
          "travel_time_minutes": 30,
          "category": "history",
          "data_source": "mock"
        },
        "afternoon": {
          "name": "Pigeon Valley hike",
          "estimated_cost": 0.00,
          "duration_hours": 2.5,
          "travel_time_minutes": 15,
          "category": "adventure",
          "data_source": "mock"
        },
        "evening": {
          "name": "Uçhisar Castle sunset",
          "estimated_cost": 5.00,
          "duration_hours": 1.5,
          "travel_time_minutes": 20,
          "category": "nature",
          "data_source": "mock"
        },
        "food_cost": 25.00
      },
      {
        "day": 7,
        "city": "Cappadocia",
        "date": "2026-06-07",
        "morning": {
          "name": "Ihlara Valley hike",
          "estimated_cost": 8.00,
          "duration_hours": 3.0,
          "travel_time_minutes": 45,
          "category": "adventure",
          "data_source": "mock"
        },
        "afternoon": {
          "name": "Avanos pottery workshop",
          "estimated_cost": 10.00,
          "duration_hours": 2.0,
          "travel_time_minutes": 20,
          "category": "history",
          "data_source": "mock"
        },
        "evening": {
          "name": "Local cave restaurant dinner",
          "estimated_cost": 0.00,
          "duration_hours": 2.0,
          "travel_time_minutes": 10,
          "category": "nature",
          "data_source": "mock"
        },
        "food_cost": 25.00
      }
    ],
    "confidence_score": 0.80,
    "data_sources": ["mock"]
  },
  "experience_optimized": {
    "plan_type": "experience_optimized",
    "total_cost": 2490.00,
    "currency": "USD",
    "cost_breakdown": {
      "flights": 900.00,
      "accommodation": 700.00,
      "transport": 220.00,
      "activities": 320.00,
      "food": 225.00,
      "miscellaneous": 125.00
    },
    "flight_details": [
      {
        "airline": "Turkish Airlines",
        "departure_time": "2026-06-01T09:00:00Z",
        "arrival_time": "2026-06-01T13:30:00Z",
        "price": 280.00,
        "currency": "USD",
        "stops": 0,
        "duration_minutes": 270,
        "booking_url": null,
        "data_source": "mock"
      },
      {
        "airline": "Turkish Airlines (Domestic)",
        "departure_time": "2026-06-05T10:00:00Z",
        "arrival_time": "2026-06-05T11:30:00Z",
        "price": 80.00,
        "currency": "USD",
        "stops": 0,
        "duration_minutes": 90,
        "booking_url": null,
        "data_source": "mock"
      },
      {
        "airline": "Turkish Airlines",
        "departure_time": "2026-06-08T14:00:00Z",
        "arrival_time": "2026-06-08T18:30:00Z",
        "price": 280.00,
        "currency": "USD",
        "stops": 0,
        "duration_minutes": 270,
        "booking_url": null,
        "data_source": "mock"
      }
    ],
    "hotel_details": [
      {
        "name": "Four Seasons Sultanahmet",
        "star_rating": 5,
        "price_per_night": 120.00,
        "total_cost": 480.00,
        "currency": "USD",
        "location": "Sultanahmet, Istanbul",
        "amenities": ["wifi", "spa", "restaurant", "concierge", "breakfast"],
        "booking_url": null,
        "data_source": "mock"
      },
      {
        "name": "Museum Hotel Cappadocia",
        "star_rating": 5,
        "price_per_night": 110.00,
        "total_cost": 330.00,
        "currency": "USD",
        "location": "Uçhisar, Cappadocia",
        "amenities": ["wifi", "pool", "spa", "restaurant", "cave_room", "breakfast"],
        "booking_url": null,
        "data_source": "mock"
      }
    ],
    "transport_mode": "taxi",
    "transport_cost": 220.00,
    "itinerary": [
      {
        "day": 1,
        "city": "Istanbul",
        "date": "2026-06-01",
        "morning": {
          "name": "Private guided Hagia Sophia tour",
          "estimated_cost": 40.00,
          "duration_hours": 2.5,
          "travel_time_minutes": 10,
          "category": "history",
          "data_source": "mock"
        },
        "afternoon": {
          "name": "Blue Mosque + Hippodrome guided walk",
          "estimated_cost": 20.00,
          "duration_hours": 2.0,
          "travel_time_minutes": 5,
          "category": "history",
          "data_source": "mock"
        },
        "evening": {
          "name": "Rooftop dinner with Bosphorus view",
          "estimated_cost": 0.00,
          "duration_hours": 2.5,
          "travel_time_minutes": 15,
          "category": "nature",
          "data_source": "mock"
        },
        "food_cost": 40.00
      },
      {
        "day": 2,
        "city": "Istanbul",
        "date": "2026-06-02",
        "morning": {
          "name": "Topkapi Palace with Harem (guided)",
          "estimated_cost": 35.00,
          "duration_hours": 3.0,
          "travel_time_minutes": 10,
          "category": "history",
          "data_source": "mock"
        },
        "afternoon": {
          "name": "Private Bosphorus yacht cruise",
          "estimated_cost": 50.00,
          "duration_hours": 3.0,
          "travel_time_minutes": 20,
          "category": "adventure",
          "data_source": "mock"
        },
        "evening": {
          "name": "Turkish cooking class",
          "estimated_cost": 30.00,
          "duration_hours": 2.5,
          "travel_time_minutes": 15,
          "category": "history",
          "data_source": "mock"
        },
        "food_cost": 35.00
      },
      {
        "day": 3,
        "city": "Istanbul",
        "date": "2026-06-03",
        "morning": {
          "name": "Chora Church mosaics tour",
          "estimated_cost": 15.00,
          "duration_hours": 2.0,
          "travel_time_minutes": 25,
          "category": "history",
          "data_source": "mock"
        },
        "afternoon": {
          "name": "Princes' Islands private boat tour",
          "estimated_cost": 40.00,
          "duration_hours": 4.0,
          "travel_time_minutes": 30,
          "category": "nature",
          "data_source": "mock"
        },
        "evening": {
          "name": "Whirling Dervishes ceremony",
          "estimated_cost": 25.00,
          "duration_hours": 1.5,
          "travel_time_minutes": 20,
          "category": "history",
          "data_source": "mock"
        },
        "food_cost": 35.00
      },
      {
        "day": 4,
        "city": "Istanbul",
        "date": "2026-06-04",
        "morning": {
          "name": "Dolmabahçe Palace VIP tour",
          "estimated_cost": 20.00,
          "duration_hours": 2.5,
          "travel_time_minutes": 15,
          "category": "history",
          "data_source": "mock"
        },
        "afternoon": {
          "name": "Grand Bazaar guided shopping tour",
          "estimated_cost": 15.00,
          "duration_hours": 2.5,
          "travel_time_minutes": 20,
          "category": "history",
          "data_source": "mock"
        },
        "evening": {
          "name": "Galata Tower sunset visit",
          "estimated_cost": 10.00,
          "duration_hours": 1.5,
          "travel_time_minutes": 15,
          "category": "nature",
          "data_source": "mock"
        },
        "food_cost": 35.00
      },
      {
        "day": 5,
        "city": "Cappadocia",
        "date": "2026-06-05",
        "morning": {
          "name": "Hot Air Balloon ride at sunrise",
          "estimated_cost": 180.00,
          "duration_hours": 1.5,
          "travel_time_minutes": 15,
          "category": "adventure",
          "data_source": "mock"
        },
        "afternoon": {
          "name": "Göreme Open Air Museum (guided)",
          "estimated_cost": 25.00,
          "duration_hours": 2.5,
          "travel_time_minutes": 10,
          "category": "history",
          "data_source": "mock"
        },
        "evening": {
          "name": "Cave wine tasting experience",
          "estimated_cost": 20.00,
          "duration_hours": 2.0,
          "travel_time_minutes": 15,
          "category": "nature",
          "data_source": "mock"
        },
        "food_cost": 30.00
      },
      {
        "day": 6,
        "city": "Cappadocia",
        "date": "2026-06-06",
        "morning": {
          "name": "ATV quad bike tour through valleys",
          "estimated_cost": 45.00,
          "duration_hours": 2.5,
          "travel_time_minutes": 10,
          "category": "adventure",
          "data_source": "mock"
        },
        "afternoon": {
          "name": "Derinkuyu Underground City (guided)",
          "estimated_cost": 15.00,
          "duration_hours": 2.0,
          "travel_time_minutes": 30,
          "category": "history",
          "data_source": "mock"
        },
        "evening": {
          "name": "Turkish Night show with dinner",
          "estimated_cost": 35.00,
          "duration_hours": 3.0,
          "travel_time_minutes": 15,
          "category": "history",
          "data_source": "mock"
        },
        "food_cost": 25.00
      },
      {
        "day": 7,
        "city": "Cappadocia",
        "date": "2026-06-07",
        "morning": {
          "name": "Horseback riding through Love Valley",
          "estimated_cost": 40.00,
          "duration_hours": 2.5,
          "travel_time_minutes": 15,
          "category": "adventure",
          "data_source": "mock"
        },
        "afternoon": {
          "name": "Pottery masterclass in Avanos",
          "estimated_cost": 20.00,
          "duration_hours": 2.0,
          "travel_time_minutes": 20,
          "category": "history",
          "data_source": "mock"
        },
        "evening": {
          "name": "Sunset dinner at Uçhisar Castle viewpoint",
          "estimated_cost": 0.00,
          "duration_hours": 2.0,
          "travel_time_minutes": 10,
          "category": "nature",
          "data_source": "mock"
        },
        "food_cost": 25.00
      }
    ],
    "confidence_score": 0.76,
    "data_sources": ["mock"]
  },
  "infeasibility_report": null
}
```


### Example 3: Budget Infeasible — $500 for Dubai (with Alternative Plan)

**Request:**
- 2 adults
- Destinations: Dubai
- Budget: $500 USD
- Dates: 2026-06-15 to 2026-06-22 (7 days)
- Interests: adventure, shopping

This example demonstrates the new infeasibility response that includes an `alternative_plan` — a cheapest-possible 3-day plan using budget options.

**Response:**

```json
{
  "status": "budget_infeasible",
  "request_id": "req-dubai-budget-003",
  "generated_at": "2026-05-01T16:00:00Z",
  "warnings": [],
  "cost_optimized": null,
  "experience_optimized": null,
  "infeasibility_report": {
    "minimum_viable_cost": 2350.00,
    "currency": "USD",
    "minimum_breakdown": {
      "flights": 1200.00,
      "accommodation": 700.00,
      "transport": 150.00,
      "food": 300.00
    },
    "suggestions": [
      "Increase budget to at least $2,350 USD",
      "Reduce trip duration from 7 to 3 days (minimum viable: ~$890)",
      "Consider alternative destinations with lower cost-of-living (e.g., Kuala Lumpur, Dhaka)",
      "Reduce number of travelers"
    ],
    "alternative_plan": {
      "plan_type": "cost_optimized",
      "total_cost": 890.00,
      "currency": "USD",
      "cost_breakdown": {
        "flights": 450.00,
        "accommodation": 180.00,
        "transport": 40.00,
        "activities": 20.00,
        "food": 90.00,
        "miscellaneous": 110.00
      },
      "flight_details": [
        {
          "airline": "Air Arabia",
          "departure_time": "2026-06-15T03:00:00Z",
          "arrival_time": "2026-06-15T12:30:00Z",
          "price": 115.00,
          "currency": "USD",
          "stops": 1,
          "duration_minutes": 570,
          "booking_url": null,
          "data_source": "mock"
        },
        {
          "airline": "Air Arabia",
          "departure_time": "2026-06-18T01:00:00Z",
          "arrival_time": "2026-06-18T10:30:00Z",
          "price": 110.00,
          "currency": "USD",
          "stops": 1,
          "duration_minutes": 570,
          "booking_url": null,
          "data_source": "mock"
        }
      ],
      "hotel_details": [
        {
          "name": "Dubai Youth Hostel (Deira)",
          "star_rating": 1,
          "price_per_night": 30.00,
          "total_cost": 90.00,
          "currency": "USD",
          "location": "Deira, Dubai",
          "amenities": ["wifi"],
          "booking_url": null,
          "data_source": "mock"
        },
        {
          "name": "Dubai Youth Hostel (Deira)",
          "star_rating": 1,
          "price_per_night": 30.00,
          "total_cost": 90.00,
          "currency": "USD",
          "location": "Deira, Dubai",
          "amenities": ["wifi"],
          "booking_url": null,
          "data_source": "mock"
        }
      ],
      "transport_mode": "public_transport",
      "transport_cost": 40.00,
      "itinerary": [
        {
          "day": 1,
          "city": "Dubai",
          "date": "2026-06-15",
          "morning": {
            "name": "Al Fahidi Historical Neighbourhood (free)",
            "estimated_cost": 0.00,
            "duration_hours": 2.0,
            "travel_time_minutes": 15,
            "category": "history",
            "data_source": "mock"
          },
          "afternoon": {
            "name": "Dubai Creek Abra ride",
            "estimated_cost": 1.00,
            "duration_hours": 1.5,
            "travel_time_minutes": 10,
            "category": "adventure",
            "data_source": "mock"
          },
          "evening": {
            "name": "Deira Gold & Spice Souk walk",
            "estimated_cost": 0.00,
            "duration_hours": 2.0,
            "travel_time_minutes": 10,
            "category": "shopping",
            "data_source": "mock"
          },
          "food_cost": 15.00
        },
        {
          "day": 2,
          "city": "Dubai",
          "date": "2026-06-16",
          "morning": {
            "name": "Jumeirah Beach (public section, free)",
            "estimated_cost": 0.00,
            "duration_hours": 3.0,
            "travel_time_minutes": 25,
            "category": "adventure",
            "data_source": "mock"
          },
          "afternoon": {
            "name": "Dubai Mall window shopping & fountain show",
            "estimated_cost": 0.00,
            "duration_hours": 3.0,
            "travel_time_minutes": 30,
            "category": "shopping",
            "data_source": "mock"
          },
          "evening": {
            "name": "JBR Walk (free)",
            "estimated_cost": 0.00,
            "duration_hours": 2.0,
            "travel_time_minutes": 15,
            "category": "shopping",
            "data_source": "mock"
          },
          "food_cost": 15.00
        },
        {
          "day": 3,
          "city": "Dubai",
          "date": "2026-06-17",
          "morning": {
            "name": "Dubai Museum (Al Fahidi Fort)",
            "estimated_cost": 3.00,
            "duration_hours": 1.5,
            "travel_time_minutes": 15,
            "category": "history",
            "data_source": "mock"
          },
          "afternoon": {
            "name": "Karama Market & Meena Bazaar",
            "estimated_cost": 0.00,
            "duration_hours": 2.5,
            "travel_time_minutes": 15,
            "category": "shopping",
            "data_source": "mock"
          },
          "evening": {
            "name": "Al Seef Heritage District walk",
            "estimated_cost": 0.00,
            "duration_hours": 2.0,
            "travel_time_minutes": 10,
            "category": "history",
            "data_source": "mock"
          },
          "food_cost": 15.00
        }
      ],
      "confidence_score": 0.70,
      "data_sources": ["mock"]
    }
  }
}
```

This alternative plan demonstrates the cheapest possible 3-day trip to Dubai for 2 adults:
- Cheapest available flights (budget carriers with layovers)
- Lowest-cost accommodation (hostels/budget hotels)
- Public transport only (Dubai Metro + buses)
- Free or near-free activities (public beaches, free museum sections, souk walks, mall window shopping)
- Budget street food ($7.50 per person per day)