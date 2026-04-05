"""LangChain output parsers for agent structured outputs."""

from langchain_core.output_parsers import PydanticOutputParser

from travel_planner.models import (
    ActivityResults,
    BudgetAllocation,
    DualPlanResponse,
    FlightResults,
    HotelResults,
    TransportResults,
)

budget_parser = PydanticOutputParser(pydantic_object=BudgetAllocation)
flight_parser = PydanticOutputParser(pydantic_object=FlightResults)
hotel_parser = PydanticOutputParser(pydantic_object=HotelResults)
transport_parser = PydanticOutputParser(pydantic_object=TransportResults)
activity_parser = PydanticOutputParser(pydantic_object=ActivityResults)
composer_parser = PydanticOutputParser(pydantic_object=DualPlanResponse)
