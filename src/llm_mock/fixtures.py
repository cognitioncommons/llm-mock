"""
Fixture management for mock responses.

Loads and matches fixtures from YAML/JSON files to provide
deterministic responses for testing.
"""

import json
import hashlib
import re
from pathlib import Path
from typing import Optional, Any
from dataclasses import dataclass, field

import yaml


@dataclass
class Fixture:
    """A mock response fixture."""
    id: str
    match: dict  # Matching criteria
    response: dict  # Response to return
    delay_ms: int = 0  # Simulated latency
    error: Optional[dict] = None  # Error to inject
    stream: bool = False  # Whether to stream response
    metadata: dict = field(default_factory=dict)


@dataclass
class MatchResult:
    """Result of matching a request against fixtures."""
    matched: bool
    fixture: Optional[Fixture] = None
    score: float = 0.0  # How well it matched (0-1)


class FixtureManager:
    """Manages fixture loading and matching."""

    def __init__(self, fixtures_dir: Optional[Path] = None):
        self.fixtures: list[Fixture] = []
        self.default_response: Optional[dict] = None
        self.default_delay_ms: int = 0

        if fixtures_dir:
            self.load_directory(fixtures_dir)

    def load_directory(self, path: Path) -> int:
        """Load all fixtures from a directory."""
        count = 0
        path = Path(path)

        for file in path.glob("*.yaml"):
            count += self.load_file(file)
        for file in path.glob("*.yml"):
            count += self.load_file(file)
        for file in path.glob("*.json"):
            count += self.load_file(file)

        return count

    def load_file(self, path: Path) -> int:
        """Load fixtures from a YAML or JSON file."""
        path = Path(path)
        count = 0

        with open(path) as f:
            if path.suffix in ('.yaml', '.yml'):
                data = yaml.safe_load(f)
            else:
                data = json.load(f)

        if isinstance(data, list):
            for item in data:
                self.add_fixture(item)
                count += 1
        elif isinstance(data, dict):
            if 'fixtures' in data:
                for item in data['fixtures']:
                    self.add_fixture(item)
                    count += 1
            else:
                self.add_fixture(data)
                count += 1

        return count

    def add_fixture(self, data: dict) -> Fixture:
        """Add a fixture from a dictionary."""
        fixture = Fixture(
            id=data.get('id', self._generate_id(data)),
            match=data.get('match', {}),
            response=data.get('response', {}),
            delay_ms=data.get('delay_ms', self.default_delay_ms),
            error=data.get('error'),
            stream=data.get('stream', False),
            metadata=data.get('metadata', {}),
        )
        self.fixtures.append(fixture)
        return fixture

    def _generate_id(self, data: dict) -> str:
        """Generate a unique ID for a fixture."""
        content = json.dumps(data, sort_keys=True)
        return hashlib.md5(content.encode()).hexdigest()[:8]

    def set_default_response(self, response: dict):
        """Set a default response for unmatched requests."""
        self.default_response = response

    def match(self, request: dict, api_type: str = "openai") -> MatchResult:
        """
        Find the best matching fixture for a request.

        Args:
            request: The incoming request body
            api_type: "openai" or "anthropic"

        Returns:
            MatchResult with the best matching fixture (if any)
        """
        best_match: Optional[Fixture] = None
        best_score = 0.0

        for fixture in self.fixtures:
            score = self._compute_match_score(request, fixture.match, api_type)
            if score > best_score:
                best_score = score
                best_match = fixture

        if best_match and best_score > 0:
            return MatchResult(matched=True, fixture=best_match, score=best_score)

        return MatchResult(matched=False)

    def _compute_match_score(
        self,
        request: dict,
        criteria: dict,
        api_type: str
    ) -> float:
        """Compute how well a request matches the criteria."""
        if not criteria:
            return 0.1  # Empty criteria matches everything weakly

        total_criteria = 0
        matched_criteria = 0

        # Model matching
        if 'model' in criteria:
            total_criteria += 1
            req_model = request.get('model', '')
            if criteria['model'] == req_model:
                matched_criteria += 1
            elif re.match(criteria['model'], req_model):
                matched_criteria += 0.8

        # Message content matching
        if 'content_contains' in criteria:
            total_criteria += 1
            messages = request.get('messages', [])
            content = ' '.join(
                m.get('content', '') for m in messages
                if isinstance(m.get('content'), str)
            )
            if criteria['content_contains'].lower() in content.lower():
                matched_criteria += 1

        # Message content regex matching
        if 'content_matches' in criteria:
            total_criteria += 1
            messages = request.get('messages', [])
            content = ' '.join(
                m.get('content', '') for m in messages
                if isinstance(m.get('content'), str)
            )
            if re.search(criteria['content_matches'], content, re.IGNORECASE):
                matched_criteria += 1

        # Role matching (e.g., must have system message)
        if 'has_role' in criteria:
            total_criteria += 1
            messages = request.get('messages', [])
            roles = {m.get('role') for m in messages}
            if criteria['has_role'] in roles:
                matched_criteria += 1

        # Max tokens matching
        if 'max_tokens' in criteria:
            total_criteria += 1
            req_tokens = request.get('max_tokens', 0)
            if criteria['max_tokens'] == req_tokens:
                matched_criteria += 1

        # Tool/function matching
        if 'has_tools' in criteria:
            total_criteria += 1
            tools = request.get('tools', [])
            if criteria['has_tools'] and tools:
                matched_criteria += 1
            elif not criteria['has_tools'] and not tools:
                matched_criteria += 1

        if total_criteria == 0:
            return 0.0

        return matched_criteria / total_criteria

    def get_response(self, fixture: Fixture, request: dict, api_type: str) -> dict:
        """
        Generate a response from a fixture.

        Supports variable substitution from request.
        """
        response = fixture.response.copy()

        # Variable substitution
        if 'content' in response:
            response['content'] = self._substitute_variables(
                response['content'],
                request
            )

        return response

    def _substitute_variables(self, content: str, request: dict) -> str:
        """Substitute variables in content from request."""
        # Extract last user message
        messages = request.get('messages', [])
        user_messages = [m for m in messages if m.get('role') == 'user']
        last_user = user_messages[-1].get('content', '') if user_messages else ''

        # Replace placeholders
        content = content.replace('{{user_message}}', last_user)
        content = content.replace('{{model}}', request.get('model', 'unknown'))

        return content


def create_default_fixtures() -> list[dict]:
    """Create a set of default fixtures for common scenarios."""
    return [
        {
            'id': 'hello',
            'match': {
                'content_contains': 'hello',
            },
            'response': {
                'content': 'Hello! How can I help you today?',
            },
        },
        {
            'id': 'coding',
            'match': {
                'content_contains': 'code',
            },
            'response': {
                'content': 'Here is some example code:\n\n```python\nprint("Hello, World!")\n```',
            },
        },
        {
            'id': 'error_rate_limit',
            'match': {
                'content_contains': 'trigger_rate_limit',
            },
            'error': {
                'type': 'rate_limit_error',
                'message': 'Rate limit exceeded. Please retry after 60 seconds.',
                'status_code': 429,
            },
        },
        {
            'id': 'default',
            'match': {},
            'response': {
                'content': 'This is a mock response from llm-mock.',
            },
        },
    ]
