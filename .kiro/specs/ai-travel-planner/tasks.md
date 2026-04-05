# Implementation Plan: AI Travel Planner

## Overview

Incremental implementation of a multi-agent, budget-constrained travel planning system. The backend uses Python (FastAPI, LangChain, LangGraph, CrewAI), the frontend uses React + TypeScript + Tailwind + Recharts, and all services are orchestrated via Docker Compose. Tasks build from foundational data models and infrastructure through agent implementation, API endpoints, frontend, and deployment.

## Tasks

- [x] 1. Project scaffolding and dependency setup
  - [x] 1.1 Create backend directory structure and install dependencies
    - Create directories: `travel_planner/models/`, `travel_planner/services/`, `travel_planner/integrations/`, `travel_planner/travel_agents/`, `travel_planner/routes/`, `tools/`, `tools/seed_data/`
    - Update `pyproject.toml` and `requirements.txt` with new dependencies: `fastapi`, `uvicorn`, `pydantic>=2.0`, `langchain`, `langchain-community`, `langgraph`, `crewai`, `chromadb`, `redis`, `httpx`, `sentence-transformers`, `hypothesis`
    - Create `travel_planner/__init__.py` for the package
    - _Requirements: 10.1, 10.2, 10.3, 18.1_

  - [x] 1.2 Scaffold React frontend project
    - Initialize React + TypeScript project in `frontend/` using Vite
    - Install dependencies: `react-router-dom`, `tailwindcss`, `recharts`, `@tailwindcss/forms`
    - Configure Tailwind CSS
    - Create directory structure: `frontend/src/components/`, `frontend/src/pages/`, `frontend/src/hooks/`, `frontend/src/types/`
    - Create `frontend/Dockerfile` (nginx:alpine serving the build)
    - _Requirements: 16.1, 16.7_

  - [x] 1.3 Create `.env` template file
    - Create `.env.example` with all configurable parameters: ports, DB credentials, API keys (empty defaults for mock fallback), LOG_LEVEL, ollama model
    - _Requirements: 18.6_

- [x] 2. Pydantic data models
  - [x] 2.1 Implement core request/response models in `travel_planner/models/travel_models.py`
    - Implement `FoodPreference`, `TransportPreference` enums
    - Implement `TravelersInfo`, `TravelRequest` with all validators (`validate_dates`, `compute_total_budget`), `trip_duration_days` property
    - Implement `QueryRequest`, `QueryResponse`
    - Implement `ScraperRequest`, `ScraperCityReport`, `ScraperReport`
    - _Requirements: 1.1, 1.3, 1.4, 1.5, 1.6, 9.1, 17.1_

  - [x] 2.2 Implement budget models in `travel_planner/models/budget_models.py`
    - Implement `MinimumCostBreakdown`, `BudgetInfeasibilityReport`, `BudgetAllocation` with validators (`validate_sum`, `validate_misc_buffer`, `validate_infeasibility_report`)
    - Implement `BudgetRequest`
    - _Requirements: 2.1, 2.5_

  - [x] 2.3 Implement agent output models in `travel_planner/models/agent_models.py`
    - Implement `RouteSegment`, `FlightOption`, `FlightResults`, `FlightSearchRequest`
    - Implement `DestinationStay`, `HotelOption`, `HotelResults`, `HotelSearchRequest`
    - Implement `TransportOption`, `TransportResults`, `TransportRequest`
    - Implement `ActivityEntry`, `DaySchedule`, `ActivityResults`, `ActivityPlanRequest`, `DestinationDays`
    - _Requirements: 3.3, 4.3, 5.5, 6.1, 6.3_

  - [x] 2.4 Implement plan output models in `travel_planner/models/plan_models.py`
    - Implement `CostBreakdown` with `total` property
    - Implement `TravelPlan` with `validate_cost_sum` validator
    - Implement `DualPlanResponse` with `validate_status_fields` validator
    - Implement `PlannerResult`, `AgentTraceEntry`, `ComposerInput`
    - _Requirements: 7.1, 7.2, 7.3, 7.4, 7.6, 8.1_


  - [ ]* 2.5 Write property tests for data models
    - [ ]* 2.5.1 Property test for Property 3: Per-person budget computation
      - **Property 3: Per-person budget computation**
      - **Validates: Requirements 1.5**
    - [ ]* 2.5.2 Property test for Property 4: Input validation correctness
      - **Property 4: Input validation correctness**
      - **Validates: Requirements 1.1, 1.2, 10.4, 10.5**
    - [ ]* 2.5.3 Property test for Property 9: JSON round-trip serialization
      - **Property 9: JSON round-trip serialization**
      - **Validates: Requirements 8.4**
    - [ ]* 2.5.4 Property test for Property 21: DualPlanResponse status-field consistency
      - **Property 21: DualPlanResponse status-field consistency**
      - **Validates: Requirements 7.1, 8.1, 8.3**

- [x] 3. Core services
  - [x] 3.1 Implement cache service in `travel_planner/services/cache_service.py`
    - Create `CacheService` class wrapping Redis with async get/set/delete
    - Support TTL-based expiry (default 3600s)
    - Handle Redis connection failures gracefully (skip caching, log warning)
    - _Requirements: 13.4, 3.5_

  - [x] 3.2 Implement RAG service in `travel_planner/services/rag_service.py`
    - Create `RAGService` class wrapping ChromaDB with `HuggingFaceEmbeddings` (`all-MiniLM-L6-v2`)
    - Implement `retrieve_context(query, collection, city_filter, k=5)` method
    - Implement `ingest(documents, collection, metadata)` and `update_document(doc_id, content, metadata)` methods
    - Configure chunking: 500-char chunks, 50-char overlap
    - Handle ChromaDB unavailability gracefully (return empty context, log warning)
    - _Requirements: 15.1, 15.2, 15.3_

  - [x] 3.3 Implement observability service in `travel_planner/services/observability.py`
    - Create structured JSON logger for agent inputs, outputs, and decision rationale
    - Log external API calls with endpoint, params, status, and response time
    - Create `AgentTraceEntry` recording for full plan reconstruction
    - Track cost deviations between estimated and actual prices
    - _Requirements: 12.1, 12.2, 12.3, 12.4_

  - [x] 3.4 Implement retry utility in `travel_planner/services/retry.py`
    - Create `retry_with_backoff` async decorator with configurable max_retries (3), backoff_base_ms (500), backoff_multiplier (2.0), retryable status codes (429, 500, 502, 503, 504)
    - _Requirements: 13.2_

- [x] 4. Checkpoint — Verify models and core services
  - Ensure all tests pass, ask the user if questions arise.

- [x] 5. API integration layer
  - [x] 5.1 Implement base provider ABC in `travel_planner/integrations/base_provider.py`
    - Create `BaseFlightProvider`, `BaseHotelProvider`, `BaseActivityProvider`, `BaseWeatherProvider` abstract base classes
    - Define abstract methods matching each provider's search interface
    - _Requirements: 19.10_

  - [x] 5.2 Implement Amadeus flight client in `travel_planner/integrations/amadeus_client.py`
    - Create `AmadeusClient` implementing `BaseFlightProvider`
    - Implement `search_flights(origin, destination, dates, passengers)` returning `FlightResults`
    - Detect API availability via `AMADEUS_API_KEY` env var presence
    - Integrate with cache service and retry utility
    - Throttle requests to ≤5/second
    - _Requirements: 19.1, 3.1, 3.5_

  - [x] 5.3 Implement Hotels client in `travel_planner/integrations/hotels_client.py`
    - Create `HotelsClient` implementing `BaseHotelProvider`
    - Implement `search_hotels(city, dates, max_price, star_rating)` returning `HotelResults`
    - Detect API availability via `HOTELS_API_KEY` env var
    - Integrate with cache service and retry utility
    - _Requirements: 19.3, 4.1_

  - [x] 5.4 Implement Google Places client in `travel_planner/integrations/google_places_client.py`
    - Create `GooglePlacesClient` implementing `BaseActivityProvider`
    - Implement `search_activities(city, interests, max_results)` returning activity data
    - Detect API availability via `GOOGLE_PLACES_API_KEY` env var
    - Integrate with cache service and retry utility
    - _Requirements: 19.5, 6.1_

  - [x] 5.5 Implement OpenWeatherMap client in `travel_planner/integrations/openweathermap_client.py`
    - Create `OpenWeatherMapClient` implementing `BaseWeatherProvider`
    - Implement `get_forecast(city, start_date, end_date)` returning weather data
    - Proceed without weather data if API unavailable
    - _Requirements: 19.7, 19.8_

  - [x] 5.6 Implement mock providers in `travel_planner/integrations/mock_provider.py`
    - Create `MockFlightProvider`, `MockHotelProvider`, `MockActivityProvider`, `MockWeatherProvider` implementing the respective ABCs
    - Load data from `data/fallback/{city}/{category}.json` files when available
    - If fallback data file is missing for a city/category, fall back to hardcoded minimal sample data
    - Return realistic sample data conforming to the same Pydantic schemas as live providers
    - Flag all returned data with `data_source="mock"`
    - _Requirements: 19.2, 19.4, 19.6, 19.10, 19.11, 13.1_

  - [ ]* 5.7 Write property test for Property 16: Mock provider schema conformance
    - **Property 16: Mock provider schema conformance**
    - **Validates: Requirements 19.10**

- [x] 6. LangChain / LangGraph / CrewAI setup
  - [x] 6.1 Configure LangChain tools and prompt templates in `travel_planner/travel_agents/tools.py`
    - Define LangChain `Tool` wrappers for: `flight_search`, `hotel_search`, `activities_search`, `weather_forecast`, `rag_retrieve`, `cache_lookup`
    - _Requirements: 19.1, 19.3, 19.5, 15.2_

  - [x] 6.2 Configure LangChain prompt templates in `travel_planner/travel_agents/prompts.py`
    - Create `ChatPromptTemplate` for each agent: `budget_agent_prompt`, `flight_agent_prompt`, `hotel_agent_prompt`, `transport_agent_prompt`, `activities_agent_prompt`, `composer_agent_prompt`
    - Include system prompts, context injection placeholders, and format instructions
    - _Requirements: 2.1, 3.1, 4.1, 5.1, 6.1, 7.1_

  - [x] 6.3 Configure LangChain output parsers in `travel_planner/travel_agents/parsers.py`
    - Create `PydanticOutputParser` instances for: `BudgetAllocation`, `FlightResults`, `HotelResults`, `TransportResults`, `ActivityResults`, `DualPlanResponse`
    - _Requirements: 8.1_

  - [x] 6.4 Configure LangChain memory in `travel_planner/travel_agents/memory.py`
    - Implement short-term `ConversationBufferMemory` with Redis backend (TTL 3600s)
    - Implement `RetrievalQA` chain for Q&A mode using ChromaDB retriever (k=5)
    - _Requirements: 9.1, 9.4_

  - [x] 6.5 Implement LangGraph state machine in `travel_planner/travel_agents/graph.py`
    - Define `PlannerState` TypedDict with all state fields
    - Implement node functions: `validate_node`, `budget_node`, `budget_infeasible_node`, `flight_node`, `hotel_node`, `transport_node`, `activities_node`, `compose_node`, `rebalance_node`
    - Implement conditional edge functions: `has_validation_errors`, `is_budget_feasible`, `should_rebalance`
    - Wire the graph: validate → budget → (infeasible → END | parallel agents → compose → (rebalance loop | END))
    - Compile the graph as `planner_graph`
    - _Requirements: 11.1, 2.4, 7.5_

  - [x] 6.6 Define CrewAI agents and crew in `travel_planner/travel_agents/crew.py`
    - Define 7 CrewAI `Agent` instances with roles, goals, backstories, tools, and delegation settings as specified in the design
    - Define `Task` instances for budget, flight, hotel, transport, activities, compose with context dependencies
    - Create `travel_crew` with `Process.hierarchical` and `planner_crew_agent` as manager
    - _Requirements: 11.1_

- [x] 7. Checkpoint — Verify framework integration
  - Ensure all tests pass, ask the user if questions arise.

- [x] 8. Implement individual agents
  - [x] 8.1 Implement Budget_Agent in `travel_planner/travel_agents/budget_agent.py`
    - Implement `allocate_budget(request, cost_data)` following the design's allocation algorithm
    - Step 0: Budget feasibility check (compute minimum_viable_cost, return infeasibility report if budget < minimum)
    - Step 1-5: Reserve miscellaneous buffer (≥5%), compute proportions from cost-of-living index, apply preference adjustments, normalize
    - Implement `rebalance(allocation, actual_costs)` following the design's rebalancing algorithm
    - Integrate with RAG service for cost-of-living data retrieval
    - Use LLM (Ollama, temperature=0.3) for allocation rationale
    - _Requirements: 2.1, 2.2, 2.3, 2.4, 2.5_

  - [ ]* 8.1.1 Write property tests for Budget_Agent
    - [ ]* 8.1.1a Property test for Property 1: Budget allocation sums to total budget
      - **Property 1: Budget allocation sums to total budget**
      - **Validates: Requirements 2.1, 7.6**
    - [ ]* 8.1.1b Property test for Property 2: Miscellaneous buffer minimum
      - **Property 2: Miscellaneous buffer minimum**
      - **Validates: Requirements 2.5**
    - [ ]* 8.1.1c Property test for Property 19: Budget infeasibility detection
      - **Property 19: Budget infeasibility detection**
      - **Validates: Requirements 2.1, 2.3**

  - [x] 8.2 Implement Flight_Agent in `travel_planner/travel_agents/flight_agent.py`
    - Implement `search_flights(request: FlightSearchRequest)` returning `FlightResults`
    - Check Redis cache first, then call Amadeus API (or mock fallback)
    - Return ≥3 cheapest and ≥3 best-rated options per route segment
    - Support round-trip and multi-city routing
    - Use LLM (temperature=0.2) for ranking
    - _Requirements: 3.1, 3.2, 3.3, 3.4, 3.5, 19.1, 19.2_

  - [x] 8.3 Implement Hotel_Agent in `travel_planner/travel_agents/hotel_agent.py`
    - Implement `search_hotels(request: HotelSearchRequest)` returning `HotelResults`
    - Check Redis cache first, then call Hotels API (or mock fallback)
    - Filter by star rating preference, return ≥2 options per destination per plan type
    - Use LLM (temperature=0.2) for ranking by value-for-money and quality
    - _Requirements: 4.1, 4.2, 4.3, 4.4, 4.5, 19.3, 19.4_

  - [x] 8.4 Implement Transport_Agent in `travel_planner/travel_agents/transport_agent.py`
    - Implement `evaluate_transport(request: TransportRequest)` returning `TransportResults`
    - Evaluate taxi, rental_car, public_transport for each destination
    - Compute costs from RAG-retrieved city transport data
    - Include airport transfer costs, factor in number of travelers
    - Use LLM (temperature=0.3) for mode selection reasoning
    - _Requirements: 5.1, 5.2, 5.3, 5.4, 5.5, 5.6_

  - [ ]* 8.4.1 Write property test for Property 14: Transport cost scales with travelers
    - **Property 14: Transport cost scales with travelers**
    - **Validates: Requirements 5.6**

  - [x] 8.5 Implement Activities_Agent in `travel_planner/travel_agents/activities_agent.py`
    - Implement `plan_activities(request: ActivityPlanRequest)` returning `ActivityResults`
    - Build day-by-day itinerary with morning/afternoon/evening time slots
    - Select activities based on user interests, include cost, duration, travel time
    - Include food cost estimates per day from RAG data
    - Differentiate cost_optimized (free/low-cost) vs experience_optimized (premium/curated)
    - Optionally use weather data for outdoor activity scheduling
    - Use LLM (temperature=0.5) for itinerary construction
    - _Requirements: 6.1, 6.2, 6.3, 6.4, 6.5, 6.6, 6.7, 19.5, 19.6, 19.7, 19.8_

  - [ ]* 8.5.1 Write property tests for Activities_Agent
    - [ ]* 8.5.1a Property test for Property 12: Itinerary day structure
      - **Property 12: Itinerary day structure**
      - **Validates: Requirements 6.1, 6.3, 6.4**
    - [ ]* 8.5.1b Property test for Property 13: Cost-optimized activities are cheaper
      - **Property 13: Cost-optimized activities are cheaper**
      - **Validates: Requirements 6.5, 6.6**

  - [x] 8.6 Implement Composer_Agent in `travel_planner/travel_agents/composer_agent.py`
    - Implement `compose_plans(state: ComposerInput)` returning `DualPlanResponse`
    - Select cheapest components for cost plan, best-rated for experience plan
    - Build `CostBreakdown` for each plan, validate sum equals total_cost
    - Compute confidence scores (reduce by 0.1 per fallback source, by deviation)
    - Validate budget adherence (±10%), trigger rebalancing if exceeded (max 3 iterations)
    - Return `status="partial"` with warnings if still over budget after rebalancing
    - Use LLM (temperature=0.3) for plan narratives and confidence scoring
    - _Requirements: 7.1, 7.2, 7.3, 7.4, 7.5, 7.6, 8.1, 13.3_

  - [ ]* 8.6.1 Write property tests for Composer_Agent
    - [ ]* 8.6.1a Property test for Property 5: Dual plan output structure
      - **Property 5: Dual plan output structure**
      - **Validates: Requirements 7.1, 7.2, 8.1**
    - [ ]* 8.6.1b Property test for Property 6: Confidence score range
      - **Property 6: Confidence score range**
      - **Validates: Requirements 7.4**
    - [ ]* 8.6.1c Property test for Property 7: Plan budget adherence
      - **Property 7: Plan budget adherence**
      - **Validates: Requirements 7.5, 2.4**
    - [ ]* 8.6.1d Property test for Property 8: Cost breakdown consistency
      - **Property 8: Cost breakdown consistency**
      - **Validates: Requirements 7.6**

  - [x] 8.7 Implement Planner_Agent (orchestrator) in `travel_planner/travel_agents/planner_agent.py`
    - Implement `generate_plan(request: TravelRequest)` as the top-level entry point
    - Validate input, call Budget_Agent, check feasibility (short-circuit if infeasible)
    - Dispatch Flight, Hotel, Transport, Activities agents concurrently via `asyncio.gather`
    - Call Composer_Agent after all parallel agents complete
    - Handle agent failures gracefully (log error, continue with fallback data)
    - Record trace entries for full plan reconstruction
    - _Requirements: 1.1, 1.2, 1.5, 1.6, 11.1, 11.2, 11.3_

  - [ ]* 8.7.1 Write property tests for Planner_Agent
    - [ ]* 8.7.1a Property test for Property 11: Agent fallback resilience
      - **Property 11: Agent fallback resilience**
      - **Validates: Requirements 13.1, 13.3, 3.4, 4.4, 6.7**
    - [ ]* 8.7.1b Property test for Property 17: Agent output data completeness
      - **Property 17: Agent output data completeness**
      - **Validates: Requirements 3.3, 4.3, 5.5, 6.3**
    - [ ]* 8.7.1c Property test for Property 20: Budget infeasibility short-circuit
      - **Property 20: Budget infeasibility short-circuit**
      - **Validates: Requirements 2.1, 10.5**

- [x] 9. Checkpoint — Verify all agents
  - Ensure all tests pass, ask the user if questions arise.

- [x] 10. FastAPI endpoints
  - [x] 10.1 Implement app factory and dependency injection in `travel_planner/main.py` and `travel_planner/dependencies.py`
    - Create FastAPI app with lifespan handler (initialize Redis, ChromaDB, Ollama connections on startup)
    - Create dependency injection functions for `CacheService`, `RAGService`, `PlannerAgent`, `RetrievalQA` chain
    - Configure CORS middleware (allowed origins: frontend domain)
    - _Requirements: 10.1, 10.2, 10.3, 14.2_

  - [x] 10.2 Implement POST /api/plan endpoint in `travel_planner/routes/plan.py`
    - Accept `TravelRequest` body, validate via Pydantic
    - Call `PlannerAgent.generate_plan()`, return `DualPlanResponse`
    - Return HTTP 400 with descriptive error body for invalid requests
    - Return HTTP 200 with plans (status: success, partial, or budget_infeasible)
    - _Requirements: 10.1, 10.4, 10.5_

  - [x] 10.3 Implement POST /api/query endpoint in `travel_planner/routes/query.py`
    - Accept `QueryRequest` body, invoke `RetrievalQA` chain
    - Return `QueryResponse` with answer, sources, and confidence
    - Return "Insufficient data available" when RAG finds no relevant context
    - _Requirements: 9.1, 9.2, 9.3, 9.4, 9.5, 10.2_

  - [x] 10.4 Implement GET /api/health endpoint in `travel_planner/routes/health.py`
    - Check connectivity to Redis, ChromaDB, Ollama, PostgreSQL
    - Return service status JSON
    - _Requirements: 10.3_

- [x] 11. Data scraper CLI tool
  - [x] 11.1 Implement standalone scraper CLI in `tools/scraper.py`
    - Create a standalone CLI tool invoked via `python tools/scraper.py` with argparse
    - CLI arguments: `--cities` (default: Toronto,Dubai,"Kuala Lumpur",Dhaka), `--mode` (initial|refresh, default: initial), `--output-dir` (default: data/exports/)
    - For each city: collect/generate structured travel data across all 8 categories (cost_of_living, activities, visa_rules, travel_tips, transport, hotels, food_costs, weather)
    - After collecting data for a city, load it into ChromaDB via the RAG service (ingest in initial mode, update in refresh mode)
    - After loading each city, export a CSV file to `{output_dir}/{city_name}.csv` with columns: `category`, `subcategory`, `content`, `source`, `scraped_at`
    - Print a summary to stdout after completion: documents loaded per city, CSV files written, any failures
    - Log failures per city/category, continue processing remaining cities
    - _Requirements: 17.1, 17.2, 17.3, 17.4, 17.5, 17.6, 17.7_

  - [x] 11.2 Create seed data generators in `tools/seed_data/`
    - Create Python modules that generate realistic structured seed data for Toronto, Dubai, Kuala Lumpur, Dhaka
    - Cover all 8 data categories with realistic values (prices, attraction names, visa rules, transport costs, etc.)
    - The scraper CLI uses these generators when web sources are unavailable
    - _Requirements: 17.1, 17.2_

  - [ ]* 11.3 Write property tests for scraper
    - [ ]* 11.3.1 Property test for Property 15: Scraper refresh idempotence
      - **Property 15: Scraper refresh idempotence**
      - **Validates: Requirements 17.5**
    - [ ]* 11.3.2 Property test for Property 18: Scraper report completeness
      - **Property 18: Scraper report completeness**
      - **Validates: Requirements 17.2, 17.7**

  - [ ]* 11.4 Write property test for Property 10: RAG document ingestion round-trip
    - **Property 10: RAG document ingestion round-trip**
    - **Validates: Requirements 15.4**

  - [x] 11.5 Implement fallback data scraper CLI in `tools/fallback_scraper.py`
    - Create a standalone CLI tool invoked via `python tools/fallback_scraper.py` with argparse
    - CLI arguments: `--cities` (default: Toronto,Dubai,"Kuala Lumpur",Dhaka), `--categories` (default: flights,hotels,activities,transport,food_costs), `--output-dir` (default: data/fallback/)
    - For each city and category: check API key availability, scrape from external API if key present, skip with warning if not
    - Normalize city names to lowercase hyphen-separated format for directory names (e.g., "Kuala Lumpur" → "kuala-lumpur")
    - Store scraped data as JSON files at `data/fallback/{city}/{category}.json` conforming to the corresponding Pydantic schemas
    - Export a CSV summary to `{output-dir}/scrape_summary.csv` with columns: city, category, record_count, data_source, scraped_at
    - Print a summary to stdout after completion
    - _Requirements: 20.1, 20.2, 20.3, 20.4, 20.5, 20.6, 20.7, 20.8, 20.9, 20.10_

  - [x] 11.6 Create initial fallback data files for Toronto, Dubai, Kuala Lumpur, Dhaka
    - Generate realistic fallback JSON data files for all 4 cities across all 5 categories (flights, hotels, activities, transport, food_costs)
    - Store in `data/fallback/{city}/{category}.json` directory structure
    - Ensure each JSON file conforms to the corresponding Pydantic schema (FlightResults, HotelResults, etc.)
    - These serve as baseline fallback data even without running the scraper with API keys
    - _Requirements: 20.5, 20.10_

  - [ ]* 11.7 Write property test for Property 22: Fallback data file schema conformance
    - **Property 22: Fallback data file schema conformance**
    - **Validates: Requirements 20.10**

- [x] 12. Checkpoint — Verify API endpoints and scraper
  - Ensure all tests pass, ask the user if questions arise.

- [x] 12.5 Session data pipeline and feedback
  - [x] 12.5.1 Implement SessionRecord and FeedbackRequest models in `travel_planner/models/session_models.py`
    - Implement `APIInteraction`, `AgentOutputs`, `SessionRecord`, `FeedbackRequest` Pydantic models
    - _Requirements: 21.1, 21.2, 22.1_

  - [x] 12.5.2 Create session_records migration in `migrations/002_session_records.sql`
    - Create `session_records` table with columns: session_id (PK), user_id, request_json (JSONB), api_interactions_json (JSONB), agent_outputs_json (JSONB), response_json (JSONB), feedback_rating, feedback_comment, created_at, elapsed_seconds
    - Create indexes on user_id, created_at, and feedback_rating
    - _Requirements: 21.5_

  - [x] 12.5.3 Implement session publisher in `travel_planner/services/session_publisher.py`
    - Create `SessionPublisher` class that publishes `SessionRecord` JSON to Redis pub/sub channel `travel_planner:sessions`
    - Handle publish failures gracefully (log and continue, do not block the API response)
    - Integrate into the POST /api/plan endpoint to publish after returning the response
    - _Requirements: 21.3, 21.6_

  - [x] 12.5.4 Implement session consumer in `travel_planner/services/session_consumer.py`
    - Create `session_consumer` async function that subscribes to `travel_planner:sessions` Redis pub/sub channel
    - Write received `SessionRecord` to PostgreSQL `session_records` table
    - Retry up to 3 times with exponential backoff on PostgreSQL write failures
    - Start as a background asyncio task during FastAPI lifespan
    - _Requirements: 21.4, 21.7_

  - [x] 12.5.5 Implement POST /api/feedback endpoint in `travel_planner/routes/feedback.py`
    - Accept `FeedbackRequest` body with session_id, rating (1-5), and optional comment
    - Update the corresponding `session_records` row with feedback_rating and feedback_comment
    - Return HTTP 404 if session_id not found, HTTP 400 if rating out of range, HTTP 200 on success
    - _Requirements: 22.1, 22.2, 22.3, 22.4, 22.5_

  - [ ]* 12.5.6 Write property tests for session pipeline and feedback
    - [ ]* 12.5.6a Property test for Property 23: Session record completeness
      - **Property 23: Session record completeness**
      - **Validates: Requirements 21.1, 21.2**
    - [ ]* 12.5.6b Property test for Property 24: Feedback rating range validation
      - **Property 24: Feedback rating range validation**
      - **Validates: Requirements 22.2, 22.4**

- [x] 13. React frontend implementation
  - [x] 13.1 Implement TypeScript types and API client
    - Create `frontend/src/types/travel.ts` with TypeScript interfaces mirroring all Pydantic models: `TravelRequest`, `TravelPlan`, `DualPlanResponse`, `CostBreakdown`, `DaySchedule`, `ActivityEntry`, `QueryRequest`, `QueryResponse`, etc.
    - Create `frontend/src/api/apiClient.ts` with fetch wrapper for POST /api/plan, POST /api/query, GET /api/health
    - _Requirements: 16.1, 10.1, 10.2_

  - [x] 13.2 Implement custom hooks
    - Create `frontend/src/hooks/usePlanGeneration.ts` — manages plan request state, loading, error, and `responseStatus` ("success" | "budget_infeasible" | "partial")
    - Create `frontend/src/hooks/useQueryChat.ts` — manages Q&A chat state, message history, loading
    - _Requirements: 16.2, 16.6_

  - [x] 13.3 Implement UI primitive components
    - Create `Card`, `Button`, `FormInput`, `FormSelect`, `DatePicker`, `Badge`, `Tabs` components in `frontend/src/components/ui/`
    - Style with Tailwind CSS, ensure responsive design (320px–1920px)
    - _Requirements: 16.7_

  - [x] 13.4 Implement TravelRequestForm component
    - Create `frontend/src/components/TravelRequestForm.tsx`
    - Fields: budget, adults, children, start_date, end_date, destinations (multi-input), hotel_class, food_preference, activity_interests, transport_preference
    - Client-side validation of all required fields before submission
    - _Requirements: 16.1, 16.10_

  - [x] 13.5 Implement LoadingOverlay component
    - Create `frontend/src/components/LoadingOverlay.tsx` with progress indicators during plan generation
    - _Requirements: 16.2_

  - [x] 13.6 Implement PlanComparisonView component
    - Create `frontend/src/components/PlanComparisonView.tsx` with side-by-side layout for cost-optimized and experience-optimized plans
    - Display plan_type, total_cost, confidence_score, transport_mode, data_sources
    - Handle `status="budget_infeasible"` — show infeasibility message with minimum cost, breakdown, and suggestions
    - Handle `status="partial"` — show warning banner with budget overrun details
    - _Requirements: 16.3, 16.9_

  - [x] 13.7 Implement ItineraryTimeline component
    - Create `frontend/src/components/ItineraryTimeline.tsx` showing day-by-day activities organized by morning, afternoon, evening time slots
    - Display activity name, cost, duration, travel time, and daily food cost
    - _Requirements: 16.4_

  - [x] 13.8 Implement CostVisualization component
    - Create `frontend/src/components/CostVisualization.tsx` using Recharts
    - Render bar chart and/or pie chart showing cost breakdown by category (flights, accommodation, transport, activities, food, miscellaneous)
    - _Requirements: 16.5_

  - [x] 13.9 Implement ChatInterface component
    - Create `frontend/src/components/ChatInterface.tsx` with text input, message history display, and loading state
    - Connect to `useQueryChat` hook for POST /api/query calls
    - Display "Insufficient data available" responses appropriately
    - _Requirements: 16.6_

  - [x] 13.10 Implement ExportPanel component
    - Create `frontend/src/components/ExportPanel.tsx` with buttons to download plan as JSON or CSV
    - _Requirements: 16.8_

  - [x] 13.11 Implement pages and routing
    - Create `frontend/src/pages/HomePage.tsx` containing `TravelRequestForm`
    - Create `frontend/src/pages/PlanResultsPage.tsx` containing `PlanComparisonView`, `ChatInterface`, `ExportPanel`
    - Create `frontend/src/App.tsx` with React Router, layout shell, and route definitions
    - _Requirements: 16.1, 16.3, 16.6_

- [x] 14. Checkpoint — Verify frontend builds and renders
  - Ensure all tests pass, ask the user if questions arise.

- [x] 15. Docker Compose deployment
  - [x] 15.1 Update Docker Compose configuration
    - Update `docker-compose.yml` to define all services: frontend, api, postgres, chromadb, redis, ollama
    - Configure health checks for each service as specified in the design
    - Configure dependency ordering (api depends on postgres, chromadb, redis, ollama; frontend depends on api)
    - Define named volumes: pgdata, chromadata, redisdata, ollama-models, model-cache
    - Define bridge network: travel-planner-net
    - Read all configurable parameters from `.env` file
    - _Requirements: 18.1, 18.2, 18.3, 18.4, 18.5, 18.6, 18.7, 18.8_

  - [x] 15.2 Create/update backend Dockerfile
    - Update `Dockerfile` for the FastAPI API service (python:3.11-slim base, install dependencies, copy app code, expose port 8000)
    - _Requirements: 18.1_

  - [x] 15.3 Wire everything together
    - Ensure frontend API client points to the correct API gateway URL (configurable via env)
    - Ensure all agent services are initialized via FastAPI lifespan with proper dependency injection
    - Verify the full flow: frontend → API → agents → external APIs/mock → compose → response → frontend render
    - _Requirements: 10.1, 10.5, 11.1, 18.2_

- [x] 16. Final checkpoint — Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.
  - Prepare a detailed how the entire code base works assuming no prior knowledge with official document or good tutorial or concepts document to understand the respective code better.
  - Prepare a professional README.md in the root directory for github with key details, use cases, features, technologies, quick start describing how to build and run with contributor details listed my details.

## Notes

- Tasks marked with `*` are optional and can be skipped for faster MVP
- Each task references specific requirements for traceability
- Checkpoints ensure incremental validation
- Property tests validate universal correctness properties from the design document (24 properties)
- The backend uses Python (FastAPI, LangChain, LangGraph, CrewAI) and the frontend uses TypeScript (React, Tailwind, Recharts)
- Mock providers are first-class fallbacks — they load pre-scraped data from `data/fallback/` JSON files, and the system works without any external API keys configured
- The session data pipeline captures all interactions for future AI/ML model training via Redis pub/sub and PostgreSQL
