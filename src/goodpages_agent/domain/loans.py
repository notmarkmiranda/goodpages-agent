"""Library loans: mentioned only when the reader has library holds on."""

from goodpages_agent.domain.types import UpNextSettings


def loan_days_to_mention(settings: UpNextSettings) -> int | None:
    """The reader's own loan length when a pick may mention it, else None."""
    return settings.loan_days if settings.library_holds else None
