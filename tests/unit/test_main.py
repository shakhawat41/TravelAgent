"""Unit tests for platform.main — config loading, arg parsing, and startup."""

import sys
import textwrap
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from platform.main import load_and_validate_config, parse_args


class TestParseArgs:
    """Tests for CLI argument parsing."""

    def test_default_config_path(self):
        args = parse_args([])
        assert args.config == "config.yaml"

    def test_custom_config_path(self):
        args = parse_args(["--config", "my_config.yml"])
        assert args.config == "my_config.yml"


class TestLoadAndValidateConfig:
    """Tests for config loading and validation."""

    def test_missing_file_exits(self, tmp_path):
        missing = str(tmp_path / "nonexistent.yaml")
        with pytest.raises(SystemExit) as exc_info:
            load_and_validate_config(missing)
        assert exc_info.value.code == 1

    def test_invalid_yaml_exits(self, tmp_path):
        bad_yaml = tmp_path / "bad.yaml"
        bad_yaml.write_text(": : :\n  - [invalid", encoding="utf-8")
        with pytest.raises(SystemExit) as exc_info:
            load_and_validate_config(str(bad_yaml))
        assert exc_info.value.code == 1

    def test_valid_config_loads(self, tmp_path):
        config_file = tmp_path / "config.yaml"
        config_file.write_text(
            textwrap.dedent("""\
                agents:
                  - agent_id: test-agent
                    role: research
                    system_prompt: You are a test agent.
                    model: llama3
                ollama:
                  base_url: http://localhost:11434
                memory:
                  db_host: localhost
                  db_port: 5432
                  db_name: platform
                  db_user: platform
                  db_password: platform
                  token_limit: 4096
            """),
            encoding="utf-8",
        )
        config = load_and_validate_config(str(config_file))
        assert len(config.agents) == 1
        assert config.agents[0].agent_id == "test-agent"
        assert config.ollama.base_url == "http://localhost:11434"

    def test_validation_errors_exit(self, tmp_path):
        config_file = tmp_path / "config.yaml"
        # Duplicate agent IDs trigger semantic validation error
        config_file.write_text(
            textwrap.dedent("""\
                agents:
                  - agent_id: dup
                    role: research
                    system_prompt: prompt
                    model: llama3
                  - agent_id: dup
                    role: writer
                    system_prompt: prompt
                    model: llama3
            """),
            encoding="utf-8",
        )
        with pytest.raises(SystemExit) as exc_info:
            load_and_validate_config(str(config_file))
        assert exc_info.value.code == 1

    def test_web_config_defaults(self, tmp_path):
        config_file = tmp_path / "config.yaml"
        config_file.write_text(
            textwrap.dedent("""\
                agents:
                  - agent_id: a1
                    role: research
                    system_prompt: prompt
                    model: llama3
            """),
            encoding="utf-8",
        )
        config = load_and_validate_config(str(config_file))
        assert config.web.timeout == 10.0
        assert config.web.rate_limit == 1.0
        assert config.web.search_api_key is None

    def test_web_config_custom(self, tmp_path):
        config_file = tmp_path / "config.yaml"
        config_file.write_text(
            textwrap.dedent("""\
                agents:
                  - agent_id: a1
                    role: research
                    system_prompt: prompt
                    model: llama3
                web:
                  timeout: 30.0
                  rate_limit: 5.0
                  search_api_key: my-key
            """),
            encoding="utf-8",
        )
        config = load_and_validate_config(str(config_file))
        assert config.web.timeout == 30.0
        assert config.web.rate_limit == 5.0
        assert config.web.search_api_key == "my-key"
