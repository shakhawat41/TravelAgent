"""CrewAI agent and crew definitions for the travel planner.

Provides a factory function ``create_travel_crew`` that builds all seven
CrewAI agents, their associated tasks (with context dependencies), and
the hierarchical crew.  The factory accepts an LLM instance and a dict
of pre-built LangChain ``Tool`` objects so that nothing is instantiated
at module level.
"""

from crewai import Agent, Crew, Process, Task
from langchain_core.tools import Tool


def create_travel_crew(llm, tools: dict[str, Tool]) -> Crew:
    """Create the CrewAI crew with all agents and tasks.

    Args:
        llm: The LLM instance (e.g., ``ChatOllama`` or ``Ollama``).
        tools: Dict mapping tool names to LangChain ``Tool`` instances.
            Expected keys: ``"flight_search"``, ``"hotel_search"``,
            ``"activities_search"``, ``"weather_forecast"``,
            ``"rag_retrieve"``, ``"cache_lookup"``.

    Returns:
        A fully-configured ``Crew`` ready to be kicked off.
    """

    # -- Resolve tool references ------------------------------------------------
    flight_search_tool = tools["flight_search"]
    hotel_search_tool = tools["hotel_search"]
    activities_search_tool = tools["activities_search"]
    weather_tool = tools["weather_forecast"]
    rag_retrieval_tool = tools["rag_retrieve"]
    cache_tool = tools["cache_lookup"]

    # -- Agent definitions ------------------------------------------------------

    planner_crew_agent = Agent(
        role="Travel Plan Orchestrator",
        goal=(
            "Validate travel requests and coordinate all specialist agents "
            "to produce two optimized travel plans"
        ),
        backstory=(
            "You are a seasoned travel planning coordinator with 20 years of "
            "experience managing complex multi-destination trips. You excel at "
            "breaking down travel requests into actionable tasks and ensuring "
            "all components come together seamlessly."
        ),
        tools=[],
        llm=llm,
        verbose=True,
        allow_delegation=True,
        memory=True,
    )

    budget_crew_agent = Agent(
        role="Travel Budget Analyst",
        goal=(
            "Allocate travel budgets optimally across categories based on "
            "destination costs and traveler preferences"
        ),
        backstory=(
            "You are a financial analyst specializing in travel economics. "
            "You have deep knowledge of cost-of-living indices across global "
            "cities and can balance budgets to maximize value while maintaining "
            "a safety buffer."
        ),
        tools=[rag_retrieval_tool, cache_tool],
        llm=llm,
        verbose=True,
        allow_delegation=False,
        memory=True,
    )

    flight_crew_agent = Agent(
        role="Flight Search Specialist",
        goal=(
            "Find the best flight options balancing cost and quality for "
            "each route segment"
        ),
        backstory=(
            "You are an airline industry expert who knows how to find the "
            "best deals across carriers. You understand routing, layovers, "
            "and seasonal pricing patterns."
        ),
        tools=[flight_search_tool, cache_tool],
        llm=llm,
        verbose=True,
        allow_delegation=False,
        memory=False,
    )

    hotel_crew_agent = Agent(
        role="Accommodation Specialist",
        goal=(
            "Find the best hotel options matching budget constraints and "
            "quality preferences"
        ),
        backstory=(
            "You are a hospitality industry expert with extensive knowledge "
            "of hotel chains, boutique properties, and local accommodations "
            "worldwide."
        ),
        tools=[hotel_search_tool, cache_tool],
        llm=llm,
        verbose=True,
        allow_delegation=False,
        memory=False,
    )

    transport_crew_agent = Agent(
        role="Transport Logistics Analyst",
        goal=(
            "Evaluate and recommend the most suitable intra-city transport "
            "options for each destination"
        ),
        backstory=(
            "You are an urban mobility expert who understands public transit "
            "systems, taxi economics, and rental car markets across global "
            "cities."
        ),
        tools=[rag_retrieval_tool, cache_tool],
        llm=llm,
        verbose=True,
        allow_delegation=False,
        memory=False,
    )

    activities_crew_agent = Agent(
        role="Itinerary Curator",
        goal=(
            "Create engaging day-by-day itineraries with curated activities "
            "matching traveler interests and budget"
        ),
        backstory=(
            "You are a travel content creator and local experience curator. "
            "You know the hidden gems and must-see attractions in cities "
            "worldwide, and you excel at building balanced daily schedules."
        ),
        tools=[activities_search_tool, weather_tool, rag_retrieval_tool, cache_tool],
        llm=llm,
        verbose=True,
        allow_delegation=False,
        memory=True,
    )

    composer_crew_agent = Agent(
        role="Travel Plan Composer",
        goal=(
            "Merge all agent outputs into two polished, validated travel "
            "plans with accurate cost breakdowns"
        ),
        backstory=(
            "You are a detail-oriented travel plan editor who ensures every "
            "number adds up, every itinerary flows logically, and every plan "
            "meets the traveler's budget constraints."
        ),
        tools=[],
        llm=llm,
        verbose=True,
        allow_delegation=False,
        memory=False,
    )

    # -- Task definitions -------------------------------------------------------

    budget_task = Task(
        description=(
            "Allocate the total budget of {budget} {currency} across "
            "categories for destinations: {destinations}. Use cost-of-living "
            "data from the knowledge base. Reserve at least 5% for "
            "miscellaneous."
        ),
        expected_output=(
            "A JSON BudgetAllocation with per-category amounts summing to "
            "the total budget."
        ),
        agent=budget_crew_agent,
    )

    flight_task = Task(
        description=(
            "Search for flights for routes: {routes}. Return at least 3 "
            "cheapest and 3 best-rated options per segment."
        ),
        expected_output=(
            "A JSON FlightResults with cheapest_options and "
            "best_rated_options lists."
        ),
        agent=flight_crew_agent,
        context=[budget_task],
    )

    hotel_task = Task(
        description=(
            "Search for hotels at {destinations} within the accommodation "
            "budget. Filter by {hotel_class}-star if specified."
        ),
        expected_output=(
            "A JSON HotelResults with at least 2 cost options and 2 "
            "experience options per destination."
        ),
        agent=hotel_crew_agent,
        context=[budget_task],
    )

    transport_task = Task(
        description=(
            "Evaluate taxi, rental car, and public transport for "
            "{destinations} with {num_travelers} travelers."
        ),
        expected_output=(
            "A JSON TransportResults with options per city and a "
            "recommended mode."
        ),
        agent=transport_crew_agent,
        context=[budget_task],
    )

    activities_task = Task(
        description=(
            "Build day-by-day itineraries for {destinations} based on "
            "interests: {interests}. Create both cost-optimized and "
            "experience-optimized versions."
        ),
        expected_output=(
            "Two JSON ActivityResults (cost and experience) with daily "
            "schedules."
        ),
        agent=activities_crew_agent,
        context=[budget_task],
    )

    compose_task = Task(
        description=(
            "Merge all agent outputs into two complete travel plans. "
            "Validate that costs sum correctly and each plan is within "
            "±10% of the budget. Compute confidence scores."
        ),
        expected_output=(
            "A JSON DualPlanResponse with cost_optimized and "
            "experience_optimized TravelPlan objects."
        ),
        agent=composer_crew_agent,
        context=[budget_task, flight_task, hotel_task, transport_task, activities_task],
    )

    # -- Crew configuration -----------------------------------------------------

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
        tasks=[
            budget_task,
            flight_task,
            hotel_task,
            transport_task,
            activities_task,
            compose_task,
        ],
        process=Process.hierarchical,
        manager_agent=planner_crew_agent,
        verbose=True,
        memory=True,
    )

    return travel_crew
