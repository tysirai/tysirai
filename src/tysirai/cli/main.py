"""Root command of the `tysirai` command line interface.

Built on: typer.
"""

from typing import Annotated

import typer

from tysirai import __version__

app = typer.Typer(
    name="tysirai",
    help="TysirAI: validate, describe and run model graphs.",
    no_args_is_help=True,
    add_completion=False,
)


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"tysirai {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            callback=_version_callback,
            is_eager=True,
            help="Show the version and exit.",
        ),
    ] = False,
) -> None:
    """TysirAI command line interface."""
