"""Configuration loader for the Multi-Agent Ollama Platform."""

from pathlib import Path

import yaml
from pydantic import ValidationError

from platform.models import PlatformConfig


class ConfigLoader:
    """Loads and validates platform configuration from YAML files."""

    def load(self, path: str) -> PlatformConfig:
        """Load and validate a YAML configuration file.

        Args:
            path: Path to the YAML configuration file.

        Returns:
            A validated PlatformConfig instance.

        Raises:
            FileNotFoundError: If the configuration file does not exist.
            ValueError: If the YAML is invalid or fails Pydantic validation.
        """
        file_path = Path(path)

        if not file_path.exists():
            raise FileNotFoundError(
                f"Configuration file not found: {path}"
            )

        raw_text = file_path.read_text(encoding="utf-8")

        try:
            data = yaml.safe_load(raw_text)
        except yaml.YAMLError as exc:
            raise ValueError(
                f"Invalid YAML syntax in {path}: {exc}"
            ) from exc

        if data is None:
            data = {}

        if not isinstance(data, dict):
            raise ValueError(
                f"Invalid YAML structure in {path}: expected a mapping at the top level"
            )

        try:
            config = PlatformConfig(**data)
        except ValidationError as exc:
            errors = "; ".join(
                f"{'.'.join(str(loc) for loc in e['loc'])}: {e['msg']}"
                for e in exc.errors()
            )
            raise ValueError(
                f"Configuration validation failed for {path}: {errors}"
            ) from exc

        return config

    def validate(self, config: PlatformConfig) -> list[str]:
        """Perform semantic validation on a loaded configuration.

        Checks for issues that Pydantic schema validation cannot catch,
        such as duplicate agent IDs or empty agent lists.

        Args:
            config: A PlatformConfig instance to validate.

        Returns:
            A list of validation error messages. Empty list means valid.
        """
        errors: list[str] = []

        # Check for duplicate agent IDs
        agent_ids = [agent.agent_id for agent in config.agents]
        seen: set[str] = set()
        for agent_id in agent_ids:
            if agent_id in seen:
                errors.append(f"Duplicate agent ID: '{agent_id}'")
            seen.add(agent_id)

        # Check for empty agent IDs
        for i, agent in enumerate(config.agents):
            if not agent.agent_id.strip():
                errors.append(f"Agent at index {i} has an empty agent_id")

        # Check for empty roles
        for agent in config.agents:
            if not agent.role.strip():
                errors.append(
                    f"Agent '{agent.agent_id}' has an empty role"
                )

        # Check for empty system prompts
        for agent in config.agents:
            if not agent.system_prompt.strip():
                errors.append(
                    f"Agent '{agent.agent_id}' has an empty system_prompt"
                )

        # Check for empty model references
        for agent in config.agents:
            if not agent.model.strip():
                errors.append(
                    f"Agent '{agent.agent_id}' has an empty model"
                )

        # Check inference params ranges
        for agent in config.agents:
            params = agent.inference_params
            if not (0.0 <= params.temperature <= 2.0):
                errors.append(
                    f"Agent '{agent.agent_id}' has temperature "
                    f"{params.temperature} outside valid range [0.0, 2.0]"
                )
            if not (0.0 <= params.top_p <= 1.0):
                errors.append(
                    f"Agent '{agent.agent_id}' has top_p "
                    f"{params.top_p} outside valid range [0.0, 1.0]"
                )
            if params.max_tokens <= 0:
                errors.append(
                    f"Agent '{agent.agent_id}' has non-positive max_tokens: "
                    f"{params.max_tokens}"
                )

        # Check timeout and retry values
        for agent in config.agents:
            if agent.timeout <= 0:
                errors.append(
                    f"Agent '{agent.agent_id}' has non-positive timeout: "
                    f"{agent.timeout}"
                )
            if agent.max_retries < 0:
                errors.append(
                    f"Agent '{agent.agent_id}' has negative max_retries: "
                    f"{agent.max_retries}"
                )

        return errors
