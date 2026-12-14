"""Reconcile application defaults, rating precision and prediction identity.

Historical integer rating values may already have lost fractional precision;
widening the columns cannot recover it.
"""

from alembic import op
import sqlalchemy as sa

revision = "e203c0060013"
down_revision = "e203c0060012"
branch_labels = None
depends_on = None


def upgrade() -> None:
    defaults = {
        "canonical_matches": {"status": "upcoming"},
        "upcoming_matches": {"is_live": "0"},
        "rating_runs": {
            "status": "running",
            "matches_processed": "0",
            "games_processed": "0",
            "players_processed": "0",
        },
        "entity_ratings": {"games_played": "0"},
        "automation_runs": {
            "trigger_source": "scheduler",
            "status": "running",
            "commands_total": "0",
            "commands_failed": "0",
        },
        "model_artifacts": {"status": "registered"},
        "canonical_predictions": {"prediction_status": "active"},
    }
    for table, columns in defaults.items():
        for column, default in columns.items():
            op.alter_column(table, column, server_default=default)

    for column in ("rating_value", "rd", "sigma"):
        op.alter_column(
            "entity_ratings", column, type_=sa.Double(),
            postgresql_using=f'"{column}"::double precision',
        )
    for table in ("model_artifacts", "canonical_predictions"):
        op.alter_column(table, "model_version", type_=sa.Text())


def downgrade() -> None:
    raise RuntimeError("Schema reconciliation is forward-only; narrowing values may lose data")
