"""
Command-line interface for llm-mock.
"""

import json
from pathlib import Path
from typing import Optional

import click
import yaml


@click.group()
def main():
    """
    Mock LLM API server for testing and development.

    Simulates OpenAI and Anthropic APIs with deterministic responses
    for testing LLM applications.

    Examples:

        llm-mock serve --port 8080

        llm-mock serve --fixtures ./responses/

        llm-mock init ./fixtures

        # Then use with any OpenAI client:
        # OPENAI_BASE_URL=http://localhost:8080/v1 python my_app.py
    """
    pass


@click.command()
@click.option("--port", "-p", default=8080, help="Port to serve on")
@click.option("--host", "-h", default="127.0.0.1", help="Host to bind to")
@click.option("--fixtures", "-f", type=click.Path(exists=True), help="Fixtures directory")
@click.option("--delay", "-d", default=0, type=int, help="Default response delay in ms")
@click.option("--reload", is_flag=True, help="Enable auto-reload for development")
def serve(port: int, host: str, fixtures: Optional[str], delay: int, reload: bool):
    """
    Start the mock LLM API server.

    The server implements both OpenAI and Anthropic API formats.
    """
    import uvicorn
    from .server import create_app

    click.echo(f"Starting llm-mock server on {host}:{port}")
    if fixtures:
        click.echo(f"Loading fixtures from: {fixtures}")

    app = create_app(fixtures_dir=fixtures, default_delay_ms=delay)

    click.echo(f"\nOpenAI endpoint: http://{host}:{port}/v1/chat/completions")
    click.echo(f"Anthropic endpoint: http://{host}:{port}/v1/messages")
    click.echo("\nPress Ctrl+C to stop\n")

    uvicorn.run(
        app,
        host=host,
        port=port,
        reload=reload,
        log_level="info",
    )


@click.command()
@click.argument("directory", type=click.Path())
def init(directory: str):
    """
    Initialize a fixtures directory with example fixtures.

    Creates example YAML files demonstrating different fixture patterns.
    """
    from .fixtures import create_default_fixtures

    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)

    # Create example fixtures file
    fixtures = {
        'description': 'Example fixtures for llm-mock',
        'fixtures': create_default_fixtures() + [
            {
                'id': 'weather',
                'match': {
                    'content_contains': 'weather',
                },
                'response': {
                    'content': 'The weather today is sunny with a high of 72°F.',
                },
                'delay_ms': 100,
            },
            {
                'id': 'json_response',
                'match': {
                    'content_contains': 'json',
                },
                'response': {
                    'content': '{"status": "success", "data": {"id": 123, "name": "example"}}',
                },
            },
            {
                'id': 'long_response',
                'match': {
                    'content_contains': 'story',
                },
                'response': {
                    'content': '''Once upon a time, in a land far away, there lived a curious programmer who wanted to test their LLM application without spending money on API calls.

They discovered llm-mock, a simple tool that could simulate any LLM API response. With this tool, they could:

1. Test their application's error handling
2. Verify streaming responses work correctly
3. Check that their prompts were being formatted properly
4. Run integration tests without network dependencies

And they coded happily ever after.

The End.''',
                },
                'stream': True,
            },
        ]
    }

    fixtures_file = path / "fixtures.yaml"
    with open(fixtures_file, "w") as f:
        yaml.dump(fixtures, f, default_flow_style=False, sort_keys=False)

    click.echo(f"Created fixtures directory: {directory}")
    click.echo(f"  - {fixtures_file}")
    click.echo("\nEdit fixtures.yaml to customize responses.")
    click.echo(f"\nTo start the server:\n  llm-mock serve --fixtures {directory}")


@click.command()
@click.option("--fixtures", "-f", type=click.Path(exists=True), required=True, help="Fixtures directory")
def list_fixtures(fixtures: str):
    """
    List all loaded fixtures.
    """
    from .fixtures import FixtureManager

    manager = FixtureManager(Path(fixtures))

    click.echo(f"\nLoaded {len(manager.fixtures)} fixtures:\n")

    for fixture in manager.fixtures:
        match_desc = ", ".join(f"{k}={v}" for k, v in fixture.match.items()) or "(any)"
        click.echo(f"  [{fixture.id}]")
        click.echo(f"    Match: {match_desc}")
        preview = fixture.response.get('content', '')[:50]
        if len(fixture.response.get('content', '')) > 50:
            preview += "..."
        click.echo(f"    Response: {preview}")
        if fixture.error:
            click.echo(f"    Error: {fixture.error.get('type', 'error')}")
        if fixture.delay_ms:
            click.echo(f"    Delay: {fixture.delay_ms}ms")
        click.echo()


@click.command()
@click.argument("prompt")
@click.option("--fixtures", "-f", type=click.Path(exists=True), help="Fixtures directory")
@click.option("--model", "-m", default="gpt-4o", help="Model name for request")
def test(prompt: str, fixtures: Optional[str], model: str):
    """
    Test which fixture would match a given prompt.

    Useful for debugging fixture matching.
    """
    from .fixtures import FixtureManager, create_default_fixtures

    if fixtures:
        manager = FixtureManager(Path(fixtures))
    else:
        manager = FixtureManager()
        for f in create_default_fixtures():
            manager.add_fixture(f)

    # Build a test request
    request = {
        "model": model,
        "messages": [
            {"role": "user", "content": prompt}
        ],
    }

    result = manager.match(request, "openai")

    if result.matched:
        click.echo(f"\nMatched fixture: [{result.fixture.id}]")
        click.echo(f"Match score: {result.score:.1%}")
        click.echo(f"\nResponse would be:")
        content = manager.get_response(result.fixture, request, "openai").get('content', '')
        click.echo(content)
    else:
        click.echo("\nNo fixture matched. Default response would be used.")


# Add commands to main group
main.add_command(serve)
main.add_command(init)
main.add_command(list_fixtures, name="list")
main.add_command(test)


if __name__ == "__main__":
    main()
