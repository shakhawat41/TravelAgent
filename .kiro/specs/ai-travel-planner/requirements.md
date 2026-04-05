# Requirements Document

## Introduction

The AI Travel Planner is a budget-constrained, multi-agent system that generates two complete end-to-end travel plans (Cost-Optimized and Experience-Optimized) based on user budget, travel preferences, destinations, number of travelers, timeline, and interests. Each plan includes flights, accommodations, transport, activities, daily itinerary, food cost estimates, total cost breakdown, and a budget adherence/confidence score. The system uses a multi-agent architecture where specialized agents (flight, hotel, transport, activities, budget, composer) collaborate to produce optimized travel itineraries. A Q&A mode allows users to ask natural language questions about travel options.

## Glossary

- **Planner_Agent**: The central orchestrator agent that validates user inputs, coordinates all other agents, and manages the end-to-end plan generation workflow.
- **Flight_Agent**: The agent responsible for searching and ranking flight options using external or mock flight APIs.
- **Hotel_Agent**: The agent responsible for searching and ranking accommodation options within the allocated budget range.
- **Transport_Agent**: The agent responsible for computing intra-city transport options (taxi, rental car, public transport) and airport transfers.
- **Activities_Agent**: The agent responsible for constructing day-by-day itineraries with activities, costs, and travel times between locations.
- **Budget_Agent**: The agent responsible for allocating the total budget across categories (flights, stay, transport, activities, food, miscellaneous) and rebalancing when overruns are detected.
- **Composer_Agent**: The final-plan composer agent that merges outputs from all agents into two structured travel plans and validates total costs.
- **Travel_Request**: A JSON object containing user-provided travel parameters including budget, travelers, destinations, dates, and preferences.
- **Cost_Optimized_Plan**: A travel plan that prioritizes minimizing total expenditure while meeting all user requirements.
- **Experience_Optimized_Plan**: A travel plan that prioritizes quality of experience and comfort within the user budget.
- **Confidence_Score**: A numeric value between 0 and 1 representing the estimated accuracy of cost predictions in a generated plan.
- **Budget_Adherence**: The degree to which a generated plan's total cost stays within the user-specified budget, measured as a percentage deviation.
- **Data_Integration_Layer**: The service layer that interfaces with external travel APIs (or mock/stub datasets) for flights, hotels, activities, and cost data.
- **RAG_Layer**: The retrieval-augmented generation layer that pulls contextual information such as visa rules, local travel tips, and city-level data from a vector database.
- **Itinerary**: A day-by-day schedule of activities, meals, and transport organized into morning, afternoon, and evening time slots.
- **API_Gateway**: The backend API layer (FastAPI/ExpressJS) exposing endpoints for plan generation, comparison, querying, and health checks.
- **Frontend_App**: The React-based single-page application that provides the user interface for submitting travel requests, viewing generated plans, and interacting with the Q&A chat.
- **Plan_Comparison_View**: The side-by-side UI layout that displays the Cost_Optimized_Plan and Experience_Optimized_Plan for visual comparison.
- **Itinerary_Timeline**: A visual day-by-day timeline component in the Frontend_App that displays activities, meals, and transport in chronological order.
- **Cost_Visualization**: Chart-based UI components (bar charts, pie charts, or similar) that display cost breakdowns by category for each plan.
- **Chat_Interface**: The conversational UI panel in the Frontend_App that allows users to submit natural language queries and view responses from the Q&A mode.
- **Data_Scraper**: The utility service that collects city-level travel data from public sources and loads it into the RAG_Layer vector database.
- **Seed_Dataset**: The collection of pre-loaded travel data documents covering example destinations (Toronto, Dubai, Kuala Lumpur, Dhaka) stored in the vector database.
- **Docker_Compose_Stack**: The docker-compose configuration that defines and orchestrates all services (Frontend_App, API_Gateway, vector database, Redis, Ollama) as a single deployable unit.
- **Redis_Cache**: The Redis service used for caching API responses, session data, and intermediate agent results.
- **Ollama_Service**: The Ollama container providing local LLM inference for agent reasoning and Q&A responses.
- **Amadeus_API**: The external Amadeus flight search API used by the Flight_Agent for real-time flight data.
- **Hotels_API**: The external hotel search API (Booking.com or RapidAPI Hotels) used by the Hotel_Agent for real-time accommodation data.
- **Google_Places_API**: The Google Places API used by the Activities_Agent for real-time activity and attraction data.
- **OpenWeatherMap_API**: The OpenWeatherMap API used optionally for weather forecast data at destination cities.
- **Mock_Provider**: A local stub implementation that loads pre-scraped data from Fallback_Data_Files when an external API is unavailable, rate-limited, or not configured.
- **Fallback_Data_Scraper**: A standalone CLI tool at `tools/fallback_scraper.py` that pre-scrapes real travel data from external APIs and stores it as JSON files in `data/fallback/` for use by Mock_Providers.
- **Fallback_Data_Files**: JSON files stored in `data/fallback/{city}/{category}.json` containing pre-scraped travel data (flights, hotels, activities, transport, food costs) organized by city and category.
- **Session_Record**: A structured data object capturing all inputs, intermediate outputs, API interactions, final response, and user feedback for a single travel planning session.
- **Session_Data_Pipeline**: The system that captures Session_Records, publishes them to a Redis pub/sub channel, and persists them to PostgreSQL for future AI/ML model training.
- **Feedback_Endpoint**: The POST /api/feedback endpoint that accepts user ratings and optional comments on generated travel plans.

## Requirements

### Requirement 1: Travel Request Input Validation

**User Story:** As a traveler, I want to submit my travel preferences in a structured format, so that the system can generate personalized travel plans.

#### Acceptance Criteria

1. WHEN a Travel_Request is submitted, THE Planner_Agent SHALL validate that the request contains a positive numeric budget, at least one adult traveler, at least one destination, and valid start and end travel dates where the start date precedes the end date.
2. IF a Travel_Request is missing required fields or contains invalid values, THEN THE Planner_Agent SHALL return a descriptive error message identifying each invalid or missing field.
3. WHEN a valid Travel_Request is submitted, THE Planner_Agent SHALL accept the following optional preferences: hotel class, food type, activity interests, transport preference, and visa/passport constraints.
4. THE Planner_Agent SHALL support budget specification as either a total budget or a per-person budget.
5. WHEN a per-person budget is provided, THE Planner_Agent SHALL compute the total budget by multiplying the per-person budget by the total number of travelers (adults plus children).
6. THE Planner_Agent SHALL support single-destination and multi-destination (multi-city) travel requests.

### Requirement 2: Budget Allocation

**User Story:** As a traveler, I want the system to intelligently distribute my budget across travel categories, so that I get a balanced and realistic travel plan.

#### Acceptance Criteria

1. WHEN a valid Travel_Request is received, THE Budget_Agent SHALL split the total budget into the following categories: flights, accommodation, transport, activities, food, and a miscellaneous buffer.
2. THE Budget_Agent SHALL allocate budget proportions based on destination cost-of-living data and the user's stated preferences.
3. WHEN the Budget_Agent detects that a category allocation exceeds available options, THE Budget_Agent SHALL redistribute the surplus to other categories.
4. IF the total estimated cost across all categories exceeds the user budget by more than 10%, THEN THE Budget_Agent SHALL trigger a rebalancing pass to reduce costs in flexible categories.
5. THE Budget_Agent SHALL reserve a minimum of 5% of the total budget as a miscellaneous buffer.

### Requirement 3: Flight Search and Selection

**User Story:** As a traveler, I want the system to find suitable flight options, so that I can travel to my destinations within budget.

#### Acceptance Criteria

1. WHEN the Planner_Agent initiates plan generation, THE Flight_Agent SHALL fetch at least 3 cheapest and at least 3 highest-rated flight options for each route segment.
2. THE Flight_Agent SHALL support round-trip and multi-city flight routing.
3. WHEN flight data is retrieved, THE Flight_Agent SHALL return for each option: airline name, departure and arrival times, total price, and number of stops.
4. IF the Flight_Agent fails to retrieve data from the external flight API, THEN THE Flight_Agent SHALL fall back to cached or mock flight datasets.
5. THE Flight_Agent SHALL respect external API rate limits by throttling requests to stay within the allowed request quota.

### Requirement 4: Hotel and Accommodation Search

**User Story:** As a traveler, I want the system to find accommodations matching my preferences and budget, so that I have a comfortable stay.

#### Acceptance Criteria

1. WHEN the Budget_Agent provides an accommodation budget allocation, THE Hotel_Agent SHALL search for hotels within that budget range at each destination.
2. THE Hotel_Agent SHALL filter results based on the user's hotel class preference (e.g., 3-star, 4-star, 5-star).
3. WHEN hotel data is retrieved, THE Hotel_Agent SHALL return for each option: hotel name, star rating, price per night, total stay cost, and location.
4. IF the Hotel_Agent fails to retrieve data from the external hotel API, THEN THE Hotel_Agent SHALL fall back to cached or mock hotel datasets.
5. THE Hotel_Agent SHALL return at least 2 accommodation options per destination for each plan type.

### Requirement 5: Transport Optimization

**User Story:** As a traveler, I want the system to recommend the most suitable intra-city transport options, so that I can move around efficiently within budget.

#### Acceptance Criteria

1. WHEN generating a travel plan, THE Transport_Agent SHALL evaluate taxi, rental car, and public transport options for each destination city.
2. THE Transport_Agent SHALL compute estimated costs for each transport mode based on city-level cost models.
3. WHEN the user's transport preference is "optimize_cost", THE Transport_Agent SHALL select the lowest-cost combination of transport modes.
4. THE Transport_Agent SHALL estimate airport transfer costs for each destination.
5. WHEN multiple transport modes are available, THE Transport_Agent SHALL return a cost comparison including estimated total cost and convenience rating for each mode.
6. THE Transport_Agent SHALL factor in the number of travelers when computing per-trip and per-day transport costs.

### Requirement 6: Activities and Itinerary Planning

**User Story:** As a traveler, I want a day-by-day itinerary with curated activities, so that I can make the most of my trip.

#### Acceptance Criteria

1. WHEN generating a travel plan, THE Activities_Agent SHALL construct a day-by-day itinerary with activities organized into morning, afternoon, and evening time slots.
2. THE Activities_Agent SHALL select activities based on the user's stated interests (e.g., history, nature, adventure, family, shopping, beaches, museums).
3. THE Activities_Agent SHALL include estimated cost, duration, and travel time between consecutive activities for each activity entry.
4. THE Activities_Agent SHALL include food and meal cost estimates for each day based on city-level cost-of-living data and the user's food preference.
5. WHEN generating the Experience_Optimized_Plan, THE Activities_Agent SHALL prioritize unique, highly-rated, and curated experiences over cost savings.
6. WHEN generating the Cost_Optimized_Plan, THE Activities_Agent SHALL prioritize free or low-cost activities and budget dining options.
7. IF an activity provider API is unavailable, THEN THE Activities_Agent SHALL fall back to cached or mock activity datasets.

### Requirement 7: Dual Plan Generation

**User Story:** As a traveler, I want to receive two contrasting travel plans, so that I can compare cost-saving and experience-focused options.

#### Acceptance Criteria

1. WHEN a valid Travel_Request is processed, THE Composer_Agent SHALL produce exactly two plans: one Cost_Optimized_Plan and one Experience_Optimized_Plan.
2. THE Composer_Agent SHALL include in each plan: flight details, hotel details, transport mode and cost, daily itinerary with activities, food cost estimates, and a complete cost breakdown by category.
3. THE Composer_Agent SHALL compute and include a total cost for each plan.
4. THE Composer_Agent SHALL compute and include a Confidence_Score between 0 and 1 for each plan.
5. EACH generated plan SHALL have a total cost within ±10% of the user-specified budget.
6. THE Composer_Agent SHALL validate that the sum of all category costs equals the reported total cost for each plan.

### Requirement 8: Plan Output Format

**User Story:** As a traveler, I want the travel plans in a structured format, so that I can easily read and compare them.

#### Acceptance Criteria

1. THE Composer_Agent SHALL output each plan as a JSON object containing: plan_type, total_cost, currency, cost_breakdown, itinerary, hotel_details, flight_details, transport_mode, and confidence_score.
2. THE Composer_Agent SHALL support output in JSON, CSV, and screen-display formats.
3. THE API_Gateway SHALL serialize the Plan output using a defined JSON schema.
4. THE Composer_Agent SHALL format the Plan output such that parsing the JSON output and re-serializing it produces an equivalent JSON object (round-trip property).

### Requirement 9: Q&A Mode

**User Story:** As a traveler, I want to ask natural language questions about travel options, so that I can get quick answers without generating a full plan.

#### Acceptance Criteria

1. WHEN a natural language query is submitted to the POST /query endpoint, THE API_Gateway SHALL return a relevant, contextual answer.
2. THE API_Gateway SHALL support questions about cost comparisons (e.g., "What is the cheapest week to travel to Paris in June?").
3. THE API_Gateway SHALL support questions about activity recommendations (e.g., "Recommend child-friendly activities in Istanbul").
4. THE RAG_Layer SHALL retrieve contextual information (visa rules, local travel tips, city-level data) from the vector database to augment query responses.
5. IF the RAG_Layer cannot find relevant context for a query, THEN THE API_Gateway SHALL return a response indicating that insufficient data is available for the query.

### Requirement 10: API Endpoints

**User Story:** As a developer integrating with the AI Travel Planner, I want well-defined API endpoints, so that I can programmatically generate plans and query travel data.

#### Acceptance Criteria

1. THE API_Gateway SHALL expose a POST /plan endpoint that accepts a Travel_Request and returns two travel plans.
2. THE API_Gateway SHALL expose a POST /query endpoint that accepts a natural language question and returns a contextual answer.
3. THE API_Gateway SHALL expose a GET /health endpoint that returns the current service status.
4. WHEN the POST /plan endpoint receives an invalid Travel_Request, THE API_Gateway SHALL return an HTTP 400 response with a descriptive error body.
5. WHEN the POST /plan endpoint receives a valid Travel_Request, THE API_Gateway SHALL return an HTTP 200 response containing both the Cost_Optimized_Plan and the Experience_Optimized_Plan.

### Requirement 11: Multi-Agent Concurrency

**User Story:** As a system operator, I want the agents to run concurrently, so that plan generation completes within acceptable time limits.

#### Acceptance Criteria

1. THE Planner_Agent SHALL execute independent agent tasks (Flight_Agent, Hotel_Agent, Transport_Agent, Activities_Agent) concurrently where no data dependencies exist.
2. WHEN using mock APIs, THE system SHALL complete plan generation within 8 seconds at the 95th percentile.
3. WHEN using live APIs, THE system SHALL complete plan generation within 15 seconds at the 95th percentile.
4. THE system SHALL support at least 10 simultaneous planning requests without degradation beyond the stated latency targets.

### Requirement 12: Observability and Logging

**User Story:** As a system operator, I want full observability into agent decisions and API calls, so that I can debug issues and ensure reproducibility.

#### Acceptance Criteria

1. THE system SHALL log each agent's input, output, and decision rationale in a structured JSON format.
2. THE system SHALL log all external API calls including endpoint, request parameters, response status, and response time.
3. THE system SHALL track cost deviations between estimated and actual API-returned prices.
4. WHEN a plan is generated, THE system SHALL produce a trace that allows full reconstruction of all agent decisions for that plan.
5. THE system SHALL integrate with an observability platform (Langfuse, Prometheus, or equivalent) for metrics collection and monitoring.

### Requirement 13: Resilience and Fallback

**User Story:** As a traveler, I want the system to still produce plans even when external APIs are unavailable, so that I always get a result.

#### Acceptance Criteria

1. IF an external API call fails or times out, THEN THE responsible agent SHALL fall back to cached or mock datasets and continue plan generation.
2. IF an external API returns a rate-limit error, THEN THE responsible agent SHALL retry the request after a backoff period, up to a maximum of 3 retries.
3. WHEN a fallback dataset is used, THE Composer_Agent SHALL indicate in the plan output which data sources used fallback data.
4. THE system SHALL maintain cached datasets that are refreshed at a configurable interval.

### Requirement 14: Data Security

**User Story:** As a traveler, I want my personal travel data to be handled securely, so that my information is protected.

#### Acceptance Criteria

1. THE system SHALL encrypt sensitive traveler data (user identifiers, travel dates, destinations) at rest and in transit.
2. THE system SHALL transmit all API requests and responses over HTTPS.
3. THE system SHALL not store or process credit card or payment information.
4. THE system SHALL retain traveler request data only for the duration needed to generate and return the travel plans, unless the user explicitly opts into data retention.

### Requirement 15: RAG-Based Contextual Retrieval

**User Story:** As a traveler, I want the system to provide contextual travel tips and visa information, so that I can plan with awareness of local conditions.

#### Acceptance Criteria

1. THE RAG_Layer SHALL store and retrieve city-level travel information including visa rules, local travel tips, and cost-of-living data from a vector database.
2. WHEN generating a travel plan, THE RAG_Layer SHALL provide relevant contextual data to the Activities_Agent and Budget_Agent.
3. WHEN a document is ingested into the RAG_Layer, THE RAG_Layer SHALL produce vector embeddings and store them in the vector database.
4. FOR ALL documents ingested into the RAG_Layer, retrieving a document by its content and re-ingesting the retrieved text SHALL produce equivalent vector embeddings (round-trip property).

### Requirement 16: Professional React Frontend

**User Story:** As a traveler, I want a professional, visually appealing web interface, so that I can easily submit travel requests, compare plans, and interact with the system.

#### Acceptance Criteria

1. THE Frontend_App SHALL provide a travel request input form with fields for budget, number of travelers (adults and children), start date, end date, destinations, hotel class preference, food preference, activity interests, and transport preference.
2. WHEN the user submits a valid travel request, THE Frontend_App SHALL display a loading state with progress indicators while plan generation is in progress.
3. WHEN two plans are returned from the API_Gateway, THE Frontend_App SHALL display the Cost_Optimized_Plan and Experience_Optimized_Plan in a Plan_Comparison_View with side-by-side layout.
4. THE Frontend_App SHALL render each plan's Itinerary as an Itinerary_Timeline showing day-by-day activities organized by morning, afternoon, and evening time slots.
5. THE Frontend_App SHALL render cost breakdowns for each plan as Cost_Visualization charts (bar chart, pie chart, or equivalent) grouped by category (flights, accommodation, transport, activities, food, miscellaneous).
6. THE Frontend_App SHALL include a Chat_Interface panel where users can type natural language queries and view contextual responses from the Q&A mode.
7. THE Frontend_App SHALL be responsive and render correctly on screen widths from 320px (mobile) to 1920px (desktop).
8. THE Frontend_App SHALL provide export functionality that allows users to download a generated plan as a JSON file or a CSV file.
9. WHEN the API_Gateway returns an error response, THE Frontend_App SHALL display a user-friendly error message describing the issue.
10. THE Frontend_App SHALL validate all required form fields on the client side before submitting the travel request to the API_Gateway.

### Requirement 17: Data Scraper for RAG Pre-Loading

**User Story:** As a system operator, I want to pre-load the vector database with travel data for example destinations, so that the system provides rich contextual answers from the first use.

#### Acceptance Criteria

1. THE Data_Scraper SHALL collect city-level travel data for the following example destinations: Toronto, Dubai, Kuala Lumpur, and Dhaka as initial list and the list can be extended to include other cities later.
2. THE Data_Scraper SHALL collect the following data categories for each destination: cost-of-living data, popular activities and attractions, visa rules, local travel tips, transport options and costs, hotel price ranges, food cost estimates, and weather patterns.
3. WHEN the Data_Scraper completes data collection for a destination, THE Data_Scraper SHALL store each collected data document in the RAG_Layer vector database as a vectorized document.
4. THE Data_Scraper SHALL support execution as a one-time setup command or as an on-demand refresh command.
5. WHEN the Data_Scraper is run in refresh mode, THE Data_Scraper SHALL update existing documents in the vector database rather than creating duplicates.
6. IF the Data_Scraper fails to collect data for a specific category or destination, THEN THE Data_Scraper SHALL log the failure with a descriptive error message and continue processing remaining destinations and categories.
7. THE Data_Scraper SHALL produce a summary report after execution listing the number of documents ingested per destination and any failures encountered.

### Requirement 18: Docker Compose Single-Command Deployment

**User Story:** As a developer or system operator, I want to start and stop the entire AI Travel Planner system with a single command, so that setup and teardown are simple and reproducible.

#### Acceptance Criteria

1. THE Docker_Compose_Stack SHALL define services for: Frontend_App, API_Gateway, a vector database (ChromaDB or Qdrant), Redis_Cache, and Ollama_Service.
2. WHEN the command "docker-compose up" is executed, THE Docker_Compose_Stack SHALL start all defined services and make the system fully operational.
3. WHEN the command "docker-compose down" is executed, THE Docker_Compose_Stack SHALL stop and remove all running service containers.
4. THE Docker_Compose_Stack SHALL define health checks for each service and configure dependency ordering so that dependent services wait for their dependencies to become healthy before starting.
5. THE Docker_Compose_Stack SHALL be compatible with Docker Desktop on macOS, Windows, and Linux.
6. THE Docker_Compose_Stack SHALL read all configurable parameters (API keys, model names, port mappings, database paths) from a single .env file.
7. THE Docker_Compose_Stack SHALL expose the Frontend_App on a configurable host port (default 3000) and the API_Gateway on a configurable host port (default 8000).
8. THE Docker_Compose_Stack SHALL persist vector database data and Redis_Cache data using named Docker volumes so that data survives container restarts.

### Requirement 19: Professional API Integrations

**User Story:** As a traveler, I want the system to use real travel data from professional APIs, so that the generated plans reflect accurate, up-to-date pricing and availability.

#### Acceptance Criteria

1. THE Flight_Agent SHALL integrate with the Amadeus_API to search for real-time flight options for each route segment.
2. IF the Amadeus_API is unavailable, not configured, or rate-limited, THEN THE Flight_Agent SHALL fall back to a Mock_Provider that returns realistic sample flight data.
3. THE Hotel_Agent SHALL integrate with the Hotels_API (Booking.com or RapidAPI Hotels) to search for real-time accommodation options at each destination.
4. IF the Hotels_API is unavailable, not configured, or rate-limited, THEN THE Hotel_Agent SHALL fall back to a Mock_Provider that returns realistic sample hotel data.
5. THE Activities_Agent SHALL integrate with the Google_Places_API to search for activities, attractions, and points of interest at each destination.
6. IF the Google_Places_API is unavailable, not configured, or rate-limited, THEN THE Activities_Agent SHALL fall back to a Mock_Provider that returns realistic sample activity data.
7. WHERE the OpenWeatherMap_API is configured, THE Activities_Agent SHALL retrieve weather forecast data for each destination to inform itinerary planning.
8. IF the OpenWeatherMap_API is unavailable or not configured, THEN THE Activities_Agent SHALL proceed without weather data and omit weather-based recommendations.
9. THE system SHALL detect API availability by checking for the presence of valid API keys in the environment configuration and by handling HTTP error responses gracefully.
10. EACH Mock_Provider SHALL load its data from Fallback_Data_Files at `data/fallback/{city}/{category}.json` and return data that conforms to the same schema as the corresponding real API integration, so that downstream agents process mock and real data identically.
11. IF a Fallback_Data_File is missing for a requested city and category, THEN THE Mock_Provider SHALL fall back to hardcoded minimal sample data.

### Requirement 20: Fallback Data Scraper

**User Story:** As a system operator, I want to pre-scrape real travel data from external APIs and store it as local JSON files, so that Mock_Providers serve realistic data without requiring live API access at runtime.

#### Acceptance Criteria

1. THE Fallback_Data_Scraper SHALL be a standalone CLI tool at `tools/fallback_scraper.py` invoked via `python tools/fallback_scraper.py`.
2. THE Fallback_Data_Scraper SHALL accept CLI arguments for `--cities` (default: Toronto, Dubai, "Kuala Lumpur", Dhaka), `--categories` (default: flights, hotels, activities, transport, food_costs), and `--output-dir` (default: data/fallback/).
3. WHEN API keys are available in the environment configuration, THE Fallback_Data_Scraper SHALL scrape real data from the corresponding external APIs (Amadeus_API, Hotels_API, Google_Places_API).
4. IF an API key is not available for a given provider, THEN THE Fallback_Data_Scraper SHALL skip that provider and log a warning indicating which data source was skipped.
5. THE Fallback_Data_Scraper SHALL store scraped data as JSON files organized by city and category at `data/fallback/{city}/{category}.json` (e.g., `data/fallback/dubai/flights.json`, `data/fallback/toronto/hotels.json`).
6. THE Fallback_Data_Scraper SHALL normalize city names to lowercase, hyphen-separated format for directory names (e.g., "Kuala Lumpur" becomes "kuala-lumpur").
7. WHEN the Fallback_Data_Scraper completes execution, THE Fallback_Data_Scraper SHALL export a CSV summary to `{output-dir}/scrape_summary.csv` listing each city, category, record count, data source, and scrape timestamp.
8. THE Fallback_Data_Scraper SHALL support periodic execution (e.g., monthly) to refresh fallback data by overwriting existing JSON files.
9. WHEN the Fallback_Data_Scraper completes, THE Fallback_Data_Scraper SHALL print a summary to stdout listing the number of records scraped per city per category and any failures encountered.
10. EACH JSON file produced by the Fallback_Data_Scraper SHALL conform to the same Pydantic schema used by the corresponding Mock_Provider, so that Mock_Providers can load the files directly without transformation.

### Requirement 21: Session Data Capture

**User Story:** As a system operator, I want to capture all system interactions during a travel planning session, so that the data can be used for future AI/ML model training and system improvement.

#### Acceptance Criteria

1. WHEN a travel planning session completes (plan delivered or error returned), THE system SHALL create a Session_Record containing: the original TravelRequest input, all external API request/response pairs, all agent intermediate outputs (budget allocation, flight results, hotel results, transport results, activity results), and the final DualPlanResponse output.
2. THE Session_Record SHALL include session metadata: a unique session_id, an optional user_id, request timestamp, response timestamp, and total elapsed time in seconds.
3. WHEN a Session_Record is created, THE system SHALL publish the Session_Record as a message to a Redis pub/sub channel named `travel_planner:sessions`.
4. THE system SHALL run a background consumer that subscribes to the `travel_planner:sessions` Redis pub/sub channel and writes each received Session_Record to a `session_records` table in PostgreSQL.
5. THE `session_records` table SHALL store: session_id (primary key), user_id, request_json, api_interactions_json, agent_outputs_json, response_json, feedback_rating, feedback_comment, created_at, and elapsed_seconds.
6. IF the Redis pub/sub publish fails, THEN THE system SHALL log the failure and continue returning the plan to the user without blocking the response.
7. IF the background consumer fails to write to PostgreSQL, THEN THE consumer SHALL log the failure with the session_id and retry up to 3 times with exponential backoff.

### Requirement 22: Feedback Collection

**User Story:** As a traveler, I want to rate the generated travel plans, so that the system can collect feedback for future improvement.

#### Acceptance Criteria

1. THE API_Gateway SHALL expose a POST /api/feedback endpoint that accepts a JSON body containing: session_id (required), rating (required, integer 1-5), and comment (optional, string).
2. WHEN a valid feedback request is received, THE API_Gateway SHALL update the corresponding Session_Record in the `session_records` table with the provided rating and comment.
3. IF the session_id in a feedback request does not match any existing Session_Record, THEN THE API_Gateway SHALL return an HTTP 404 response with a descriptive error message.
4. IF the rating value is outside the range 1-5, THEN THE API_Gateway SHALL return an HTTP 400 response with a descriptive error message.
5. THE API_Gateway SHALL return an HTTP 200 response with a confirmation message when feedback is successfully recorded.
